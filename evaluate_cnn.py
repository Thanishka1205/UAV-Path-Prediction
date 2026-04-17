import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from train_cnn import build_dataset, get_file_lists, TEST_SPLIT, BATCH_SIZE

def generate_3d_flight_path(true_cmds, pred_cmds, num_steps=50, save_path="3d_flight_path.png"):
    """
    Simulates drone trajectory by integrating velocities (vx, vy, vz) over time.
    """
    # Initialize start positions
    true_pos = np.zeros((num_steps + 1, 3))
    pred_pos = np.zeros((num_steps + 1, 3))
    
    # Integration: pos_new = pos_old + velocity
    for i in range(num_steps):
        true_pos[i+1] = true_pos[i] + true_cmds[i][:3]
        pred_pos[i+1] = pred_pos[i] + pred_cmds[i][:3]
        
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot true path in blue
    ax.plot(true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], 
            label='Ground Truth Trajectory', color='blue', linewidth=2, marker='o', markersize=3)
            
    # Plot predicted path in red
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], pred_pos[:, 2], 
            label='Predicted CNN Trajectory', color='red', linewidth=2, linestyle='--', marker='x', markersize=3)
            
    ax.set_title('3D Flight Path Visualization (Integrated Velocities)')
    ax.set_xlabel('X Position')
    ax.set_ylabel('Y Position')
    ax.set_zlabel('Z Position / Altitude')
    ax.legend()
    
    plt.savefig(save_path)
    print(f"3D Flight Path graph securely saved as '{save_path}'")

def print_comparison_table(mse, mae):
    print("\n--- PERFORMANCE METRICS (COMPARISON BASELINE) ---")
    print("-" * 50)
    print(f"| Metric                     | CNN Model Score    |")
    print("-" * 50)
    print(f"| Mean Squared Error (MSE)   | {mse:<18.4f} |")
    print(f"| Mean Absolute Error (MAE)  | {mae:<18.4f} |")
    print("-" * 50)
    print("These numbers are ready to be used in your PPT/Report table!")

if __name__ == "__main__":
    print("Gathering data files...")
    rgb_files, depth_files, cmd_files = get_file_lists()
    
    num_samples = len(rgb_files)
    split_idx = int(num_samples * (1 - TEST_SPLIT))
    
    # Use same random seed as train_cnn.py to get the exact same validation split
    np.random.seed(42)
    indices = np.random.permutation(num_samples)
    val_rgb_files = np.array(rgb_files)[indices][split_idx:]
    val_depth_files = np.array(depth_files)[indices][split_idx:]
    val_cmd_files = np.array(cmd_files)[indices][split_idx:]
    
    print(f"Evaluating on Test Split: {len(val_rgb_files)} samples...")
    val_ds = build_dataset(val_rgb_files, val_depth_files, val_cmd_files, batch_size=BATCH_SIZE)
    
    # 1. Load trained classical_cnn.h5
    model_path = 'classical_cnn.h5'
    if not os.path.exists(model_path):
        if os.path.exists('cnn_best_model.keras'):
            model_path = 'cnn_best_model.keras'
            print(f"Note: '{model_path}' found from previous run. Using it for evaluation.")
        else:
            print("Error: Could not find trained model. Please run train_cnn.py first.")
            exit(1)
            
    model = load_model(model_path)
    print(f"\nModel {model_path} loaded successfully. Evaluating performance...")
    
    # 2. Performance Metrics
    loss, mae_metric = model.evaluate(val_ds, verbose=0)
    mse = loss # Because compile configuration loss='mean_squared_error'
    
    # 3. Print Comparison Table
    print_comparison_table(mse, mae_metric)
    
    # 4. Predictions on sequential flight path images
    print("\n--- 3D PREDICTIONS vs GROUND TRUTH ---")
    print("Extracting a continuous 50-frame flight block for 3D simulation...")
    
    # We take the last 50 images from the UNSHUFFLED original lists for chronological frames
    seq_rgb_files = rgb_files[-50:]
    seq_depth_files = depth_files[-50:]
    seq_cmd_files = cmd_files[-50:]
    
    seq_true_labels = []
    for cmd_f in seq_cmd_files:
        seq_true_labels.append(np.load(cmd_f).astype(np.float32))
    seq_true_labels = np.array(seq_true_labels)
    
    seq_ds = build_dataset(seq_rgb_files, seq_depth_files, seq_cmd_files, batch_size=50)
    seq_images_batch, _ = next(iter(seq_ds))
    
    seq_preds = model.predict(seq_images_batch, verbose=0)
    
    for i in range(5):
        print(f"Frame {i+1}:")
        print(f"  Predicted [vx, vy, vz, yaw]: {seq_preds[i]}")
        print(f"  Ground Truth               : {seq_true_labels[i]}")
        print()
        
    print("Generating physically accurate 3D Flight Path from sequential frames...")
    # 5. 3D Flight Path Visualization
    generate_3d_flight_path(seq_true_labels, seq_preds)
