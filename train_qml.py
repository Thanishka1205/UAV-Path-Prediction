import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt
import pennylane as qml
import logging
import warnings

# =========================
# 🔇 Silence warnings
# =========================
tf.get_logger().setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# =========================
# 📦 Import dataset logic
# =========================
from train_cnn import build_dataset, get_file_lists, EPOCHS, TEST_SPLIT, BATCH_SIZE

# =========================
# ⚛️ Quantum Setup
# =========================
n_qubits = 4
n_layers = 3

dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="tf")
def qnode(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# =========================
# ⚛️ QML Layer
# =========================
class QKerasLayer(tf.keras.layers.Layer):
    def __init__(self, n_layers, n_qubits, **kwargs):
        super().__init__(**kwargs)
        self.n_layers = n_layers
        self.n_qubits = n_qubits

    def build(self, input_shape):
        self.q_weights = self.add_weight(
            shape=(self.n_layers, self.n_qubits, 3),
            initializer=tf.keras.initializers.RandomUniform(0, 2*np.pi),
            trainable=True,
            name="q_weights"
        )

    def call(self, inputs):
        # Cast BOTH to plain tf.Tensor so PennyLane can unambiguously dispatch
        inputs_tf = tf.cast(inputs, tf.float32)
        weights_tf = tf.identity(tf.cast(self.q_weights, tf.float32))
        q_out = qnode(inputs_tf, weights_tf)
        q_out = tf.stack(q_out, axis=-1)
        return tf.cast(tf.math.real(q_out), tf.float32)

# ================================================
# 🧠 Quantum Head Model (for fast eager training)
# ================================================
class QuantumHeadModel(tf.keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Classical compression
        self.dense1 = layers.Dense(32, activation='relu', name='dense1')
        self.dense2 = layers.Dense(n_qubits, activation='tanh', name='dense2')
        
        # Quantum layer
        self.qlayer = QKerasLayer(n_layers, n_qubits, name='qlayer')
        
        # Output
        self.out_layer = layers.Dense(4, activation='linear', name='out_layer')

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)
        
        x = x * np.pi  # scale for AngleEmbedding
        
        x = self.qlayer(x)
        return self.out_layer(x)

# ============================
# 🧠 Hybrid Model (CNN + QML)
# ============================
class HybridModel(tf.keras.Model):
    def __init__(self, feature_extractor, **kwargs):
        super().__init__(**kwargs)
        
        self.feature_extractor = feature_extractor
        
        # Classical compression
        self.dense1 = layers.Dense(32, activation='relu', name='dense1')
        self.dense2 = layers.Dense(n_qubits, activation='tanh', name='dense2')
        
        # Quantum layer
        self.qlayer = QKerasLayer(n_layers, n_qubits, name='qlayer')
        
        # Output
        self.out_layer = layers.Dense(4, activation='linear', name='out_layer')

    def call(self, inputs):
        x = self.feature_extractor(inputs)
        x = self.dense1(x)
        x = self.dense2(x)
        
        x = x * np.pi  # scale for AngleEmbedding
        
        x = self.qlayer(x)
        return self.out_layer(x)

# ==============================
# 🧠 Load CNN Feature Extractor
# ==============================
def load_feature_extractor():
    if not os.path.exists('classical_cnn.h5'):
        raise FileNotFoundError("Train classical CNN first!")

    base_model = tf.keras.models.load_model('classical_cnn.h5')

    inputs = tf.keras.Input(shape=(320, 320, 4))
    x = inputs

    for layer in base_model.layers:
        x = layer(x)
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            break

    model = tf.keras.Model(inputs, x)
    model.trainable = False
    return model

# Function used by app.py to fetch the full model for Inference
def build_hqnn_model():
    feature_extractor = load_feature_extractor()
    model = HybridModel(feature_extractor)
    model.compile(loss='mse')
    model.build(input_shape=(None, 320, 320, 4))
    return model

# ==========================
# 🚀 MAIN TRAINING PIPELINE
# ==========================
if __name__ == "__main__":

    print("📂 Loading dataset...")
    rgb_files, depth_files, cmd_files = get_file_lists()
    num_samples = len(rgb_files)

    # Shuffle + split
    indices = np.random.permutation(num_samples)
    split_idx = int(num_samples * (1 - TEST_SPLIT))

    train_rgb = np.array(rgb_files)[indices][:split_idx]
    train_depth = np.array(depth_files)[indices][:split_idx]
    train_cmd = np.array(cmd_files)[indices][:split_idx]

    val_rgb = np.array(rgb_files)[indices][split_idx:]
    val_depth = np.array(depth_files)[indices][split_idx:]
    val_cmd = np.array(cmd_files)[indices][split_idx:]

    train_ds = build_dataset(train_rgb, train_depth, train_cmd, BATCH_SIZE)
    val_ds = build_dataset(val_rgb, val_depth, val_cmd, BATCH_SIZE)

    print("🧠 Loading CNN feature extractor...")
    feature_extractor = load_feature_extractor()

    # =========================
    # ⚡ PRE-EXTRACT FEATURES (VERY IMPORTANT)
    # =========================
    print("⚡ Extracting features (FAST TRAINING MODE)...")

    train_features = feature_extractor.predict(train_ds, verbose=1)
    train_labels = np.concatenate([y for x, y in train_ds], axis=0)

    val_features = feature_extractor.predict(val_ds, verbose=1)
    val_labels = np.concatenate([y for x, y in val_ds], axis=0)

    # ============================
    # ⚛️ Train Quantum Head ONLY
    # ============================
    print("⚛️ Training Quantum Head...")

    model = QuantumHeadModel()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.005),
        loss='mse',
        metrics=['mae'],
        run_eagerly=True
    )

    checkpoint = callbacks.ModelCheckpoint(
        'best_hqnn.weights.h5',
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )

    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    history = model.fit(
        train_features,
        train_labels,
        validation_data=(val_features, val_labels),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop]
    )

    # =========================
    # 📊 Plot Loss
    # =========================
    plt.figure(figsize=(8, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Hybrid QML Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.legend()
    plt.grid()
    plt.savefig('hqnn_loss.png')

    print("✅ Training complete! Model + graph saved.")