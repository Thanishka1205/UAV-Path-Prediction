import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt

# Configuration
DATA_DIR = r"C:\Users\HP\.cache\kagglehub\datasets\lukpellant\droneflight-obs-avoidanceairsimrgbdepth10k-320x320\versions\1\data_collected_potential_final_v58_mod25_320x320_cmds"
BATCH_SIZE = 16
EPOCHS = 20
TEST_SPLIT = 0.2

# File Paths
rgb_dir = os.path.join(DATA_DIR, 'rgb')
depth_dir = os.path.join(DATA_DIR, 'depth')
cmd_dir = os.path.join(DATA_DIR, 'commands')

def get_file_lists():
    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, '*.png')))
    # The depth and command files correspond directly to the rgb files by filename prefix
    depth_files = [os.path.join(depth_dir, os.path.basename(f).replace('.png', '.npy')) for f in rgb_files]
    cmd_files = [os.path.join(cmd_dir, os.path.basename(f).replace('.png', '.npy')) for f in rgb_files]
    
    # Verify correspondence on the first few files to ensure paths are correct
    for d, c in zip(depth_files[:5], cmd_files[:5]):
        if not os.path.exists(d):
            print(f"Warning: Depth file not found {d}")
        if not os.path.exists(c):
            print(f"Warning: Command file not found {c}")
            
    return rgb_files, depth_files, cmd_files

def load_npy(file_path):
    # Decode path and load numpy array
    fp = file_path.numpy().decode('utf-8')
    data = np.load(fp).astype(np.float32)
    return data

@tf.function
def process_path(rgb_path, depth_path, cmd_path):
    # 1. Load RGB
    rgb_data = tf.io.read_file(rgb_path)
    rgb = tf.image.decode_png(rgb_data, channels=3)
    rgb = tf.cast(rgb, tf.float32) / 255.0  # Normalize to [0, 1]
    rgb = tf.image.resize(rgb, [320, 320])
    
    # 2. Load Depth (via py_function since it's a .npy file)
    depth = tf.py_function(func=load_npy, inp=[depth_path], Tout=tf.float32)
    # The depth depends on how it was saved. Typically it's (320, 320) or (320, 320, 1). Ensure it's (320, 320, 1)
    depth = tf.reshape(depth, [320, 320, 1])
    
    # 3. Concatenate RGB and Depth to form (320, 320, 4)
    image_4ch = tf.concat([rgb, depth], axis=-1)
    
    # 4. Load Commands (labels)
    cmd = tf.py_function(func=load_npy, inp=[cmd_path], Tout=tf.float32)
    cmd = tf.reshape(cmd, [4]) # vx, vy, vz, yaw_rate
    
    return image_4ch, cmd

def build_dataset(rgb_files, depth_files, cmd_files, batch_size=BATCH_SIZE):
    dataset = tf.data.Dataset.from_tensor_slices((rgb_files, depth_files, cmd_files))
    
    # Map the parsing function
    # AUTOTUNE allows tf to automatically manage multi-threading for the loaders
    dataset = dataset.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

def build_cnn_model(input_shape=(320, 320, 4)):
    """
    Builds a custom CNN architecture to extract features from a 4-channel image
    and regress 4 continuous outputs for drone control.
    """
    model = models.Sequential([
        layers.InputLayer(input_shape=input_shape),
        
        # Conv Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        
        # Conv Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        
        # Conv Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        
        # Conv Block 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.GlobalAveragePooling2D(),
        
        # Fully Connected Block
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        
        # Output: 4 continuous values (vx, vy, vz, yaw_rate)
        layers.Dense(4, activation='linear')
    ])
    
    # Compile with Adam optimizer to minimize the Mean Squared Error (Standard for continuous regression)
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
    return model

if __name__ == "__main__":
    print("Gathering data files...")
    rgb_files, depth_files, cmd_files = get_file_lists()
    
    num_samples = len(rgb_files)
    print(f"Total samples found: {num_samples}")
    
    if num_samples == 0:
        print("Error: No data found. Please check your data directory path.")
        exit(1)
        
    # Split Into Train and Validation
    split_idx = int(num_samples * (1 - TEST_SPLIT))
    
    # Shuffle files before splitting securely
    np.random.seed(42)  # for reproducibility
    indices = np.random.permutation(num_samples)
    rgb_files = np.array(rgb_files)[indices]
    depth_files = np.array(depth_files)[indices]
    cmd_files = np.array(cmd_files)[indices]
    
    train_rgb = rgb_files[:split_idx]
    train_depth = depth_files[:split_idx]
    train_cmd = cmd_files[:split_idx]
    
    val_rgb = rgb_files[split_idx:]
    val_depth = depth_files[split_idx:]
    val_cmd = cmd_files[split_idx:]
    
    print(f"Training on {len(train_rgb)} samples, Validating on {len(val_rgb)} samples")
    
    # Dataset generation takes chunks of files efficiently so it doesn't overload memory buffer
    train_ds = build_dataset(train_rgb, train_depth, train_cmd)
    val_ds = build_dataset(val_rgb, val_depth, val_cmd)
    
    # Build the Model
    print("Building CNN Model...")
    model = build_cnn_model()
    model.summary()
    
    # Setup Callbacks to auto-save weights locally
    checkpoint = callbacks.ModelCheckpoint('classical_cnn.h5', save_best_only=True, monitor='val_loss', mode='min', verbose=1)
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    
    # Train
    print("Starting Training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop]
    )
    
    print("Training Complete! Best model saved as 'classical_cnn.h5'")
    
    # Plotting and saving the training history graph
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['loss'], label='Training Loss (MSE)')
    plt.plot(history.history['val_loss'], label='Validation Loss (MSE)')
    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_loss_graph.png')
    print("Loss graph securely saved as 'training_loss_graph.png'")
