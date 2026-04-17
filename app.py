import streamlit as st
import os
import warnings
import logging
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model

# Silence TF noise
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

# Import dataset helpers
from train_cnn import build_dataset, get_file_lists, TEST_SPLIT, BATCH_SIZE

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Drone AI Dashboard",
    layout="wide",
    page_icon="🚁"
)

st.title("🚁 Drone Obstacle Avoidance — AI Dashboard")
st.caption("Classical CNN vs Hybrid Quantum Neural Network (HQNN) · Real-time Inference & 3D Trajectory Comparison")

# ─────────────────────────────────────────────
# Model Loading (Cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_cnn_model():
    if os.path.exists('classical_cnn.h5'):
        return load_model('classical_cnn.h5')
    elif os.path.exists('cnn_best_model.keras'):
        return load_model('cnn_best_model.keras')
    return None

@st.cache_resource
def load_qml_model():
    """Load the full Hybrid QML model (feature_extractor + quantum head) and restore weights."""
    try:
        import pennylane  # ensure pennylane is importable
        from train_qml import load_feature_extractor, QuantumHeadModel, HybridModel

        if not os.path.exists('best_hqnn.weights.h5'):
            return None, "Weights file 'best_hqnn.weights.h5' not found. Run train_qml.py first."

        feature_extractor = load_feature_extractor()

        # Build QuantumHeadModel and load weights
        q_head = QuantumHeadModel()
        # Warm-up with a dummy forward pass so weights are created
        dummy = np.zeros((1, feature_extractor.output_shape[-1]), dtype=np.float32)
        _ = q_head(dummy)
        q_head.load_weights('best_hqnn.weights.h5')

        # Wrap into full end-to-end HybridModel
        hybrid = HybridModel(feature_extractor)
        # Warm-up
        dummy_img = np.zeros((1, 320, 320, 4), dtype=np.float32)
        _ = hybrid(dummy_img)

        # Copy weights from q_head to hybrid (they share the same layer names)
        for layer in hybrid.layers:
            try:
                src = q_head.get_layer(layer.name)
                layer.set_weights(src.get_weights())
            except (ValueError, AttributeError):
                pass  # feature_extractor layers won't exist in q_head — that's fine

        return hybrid, None
    except Exception as e:
        return None, str(e)

cnn_model = load_cnn_model()
qml_model, qml_error = load_qml_model()

if cnn_model is None:
    st.error("❌ Classical CNN model not found! Please run `train_cnn.py` first.")
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR — Analytics
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Analytics")

    # Training Loss Graphs
    st.subheader("Training Loss Graphs")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if os.path.exists('training_loss_graph.png'):
            st.image('training_loss_graph.png', caption="CNN Loss", use_container_width=True)
        else:
            st.warning("CNN loss graph missing.")
    with col_s2:
        if os.path.exists('hqnn_loss.png'):
            st.image('hqnn_loss.png', caption="QML Loss", use_container_width=True)
        else:
            st.info("QML loss graph missing. Run train_qml.py.")

    st.divider()

    # Performance Metrics
    st.subheader("Performance Metrics")

    # Initialize session state for results
    if "cnn_metrics" not in st.session_state:
        st.session_state.cnn_metrics = None
    if "hqnn_metrics" not in st.session_state:
        st.session_state.hqnn_metrics = None

    if st.button("Evaluate CNN (takes ~20s)"):
        with st.spinner("Evaluating CNN..."):
            rgb_files, depth_files, cmd_files = get_file_lists()
            num_samples = len(rgb_files)
            split_idx = int(num_samples * (1 - TEST_SPLIT))
            np.random.seed(42)
            indices = np.random.permutation(num_samples)
            val_rgb   = np.array(rgb_files)[indices][split_idx:]
            val_depth = np.array(depth_files)[indices][split_idx:]
            val_cmd   = np.array(cmd_files)[indices][split_idx:]
            val_ds = build_dataset(val_rgb, val_depth, val_cmd, batch_size=BATCH_SIZE)
            loss, mae = cnn_model.evaluate(val_ds, verbose=0)
            st.session_state.cnn_metrics = {"mse": loss, "mae": mae}

    if st.button("Evaluate HQNN (takes ~20s)"):
        if qml_model is None:
            st.warning(f"⚠️ QML model not loaded: {qml_error}")
        else:
            with st.spinner("Evaluating HQNN..."):
                rgb_files, depth_files, cmd_files = get_file_lists()
                num_samples = len(rgb_files)
                split_idx = int(num_samples * (1 - TEST_SPLIT))
                np.random.seed(42)
                indices = np.random.permutation(num_samples)
                val_rgb   = np.array(rgb_files)[indices][split_idx:]
                val_depth = np.array(depth_files)[indices][split_idx:]
                val_cmd   = np.array(cmd_files)[indices][split_idx:]
                val_ds = build_dataset(val_rgb, val_depth, val_cmd, batch_size=BATCH_SIZE)
                all_preds, all_labels = [], []
                for x_batch, y_batch in val_ds:
                    all_preds.append(qml_model.predict(x_batch, verbose=0))
                    all_labels.append(y_batch.numpy())
                all_preds  = np.concatenate(all_preds,  axis=0)
                all_labels = np.concatenate(all_labels, axis=0)
                st.session_state.hqnn_metrics = {
                    "mse": float(np.mean((all_preds - all_labels) ** 2)),
                    "mae": float(np.mean(np.abs(all_preds - all_labels)))
                }

    # Always render whatever results are stored — persists across button clicks
    if st.session_state.cnn_metrics:
        m = st.session_state.cnn_metrics
        st.success("✅ CNN Evaluation")
        st.metric("MSE (CNN)", f"{m['mse']:.4f}")
        st.metric("MAE (CNN)", f"{m['mae']:.4f}")

    if st.session_state.hqnn_metrics:
        m = st.session_state.hqnn_metrics
        st.success("✅ HQNN Evaluation")
        st.metric("MSE (HQNN)", f"{m['mse']:.4f}")
        st.metric("MAE (HQNN)", f"{m['mae']:.4f}")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🚀 Instant Predictor (CNN vs QML)",
    "🗺️ 3D Flight Path — CNN",
    "⚛️ CNN vs QML — 3D Trajectory Comparison"
])

# ══════════════════════════════════════════════
# TAB 1 — Runtime Inference: CNN & QML side-by-side
# ══════════════════════════════════════════════
with tab1:
    st.markdown("### Predict Flight Commands from a Single Frame")
    st.write("Upload an RGB image and its Depth map. Get instant predictions from **both** the Classical CNN and the Hybrid QML model.")

    col1, col2 = st.columns(2)
    with col1:
        uploaded_rgb = st.file_uploader("📷 Upload RGB Image (.png)", type=["png", "jpg"])
    with col2:
        uploaded_depth = st.file_uploader("📡 Upload Depth Map (.npy)", type=["npy"])

    if uploaded_rgb and uploaded_depth:
        # ── Preprocess ──────────────────────────
        image = Image.open(uploaded_rgb).convert('RGB')
        st.image(image, caption="Drone Camera View", width=320)

        rgb_arr = np.array(image.resize((320, 320))) / 255.0
        depth_data = np.load(uploaded_depth).astype(np.float32)
        if len(depth_data.shape) == 2:
            depth_data = np.expand_dims(depth_data, axis=-1)
        depth_data = tf.image.resize(depth_data, [320, 320]).numpy()

        input_tensor = np.concatenate([rgb_arr, depth_data], axis=-1)
        input_tensor = np.expand_dims(input_tensor, axis=0).astype(np.float32)

        # ── CNN Prediction ──────────────────────
        cnn_pred = cnn_model.predict(input_tensor, verbose=0)[0]

        st.markdown("---")
        st.markdown("#### 🧠 Classical CNN Prediction")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Forward Vx",  f"{cnn_pred[0]:.4f}")
        c2.metric("Lateral Vy",  f"{cnn_pred[1]:.4f}")
        c3.metric("Vertical Vz", f"{cnn_pred[2]:.4f}")
        c4.metric("Yaw Rate",    f"{cnn_pred[3]:.4f}")

        # ── QML Prediction ──────────────────────
        if qml_model is not None:
            st.markdown("#### ⚛️ Hybrid QML (HQNN) Prediction")
            qml_pred = qml_model.predict(input_tensor, verbose=0)[0]
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Forward Vx",  f"{qml_pred[0]:.4f}", delta=f"{qml_pred[0]-cnn_pred[0]:.4f}")
            q2.metric("Lateral Vy",  f"{qml_pred[1]:.4f}", delta=f"{qml_pred[1]-cnn_pred[1]:.4f}")
            q3.metric("Vertical Vz", f"{qml_pred[2]:.4f}", delta=f"{qml_pred[2]-cnn_pred[2]:.4f}")
            q4.metric("Yaw Rate",    f"{qml_pred[3]:.4f}", delta=f"{qml_pred[3]-cnn_pred[3]:.4f}")
            st.caption("Δ = QML − CNN difference per command")
        else:
            st.warning(f"⚠️ QML model unavailable: {qml_error}")

# ── shared helper ──────────────────────────────────────────────────────────
def preprocess_upload(uploaded_rgb, uploaded_depth):
    """Returns a (1,320,320,4) float32 tensor ready for model.predict."""
    img = Image.open(uploaded_rgb).convert('RGB')
    rgb_arr = np.array(img.resize((320, 320))) / 255.0
    depth_data = np.load(uploaded_depth).astype(np.float32)
    if depth_data.ndim == 2:
        depth_data = np.expand_dims(depth_data, axis=-1)
    depth_data = tf.image.resize(depth_data, [320, 320]).numpy()
    inp = np.concatenate([rgb_arr, depth_data], axis=-1)
    return np.expand_dims(inp, axis=0).astype(np.float32)

def simulate_trajectory(velocity, steps=50, noise_scale=0.05):
    """
    Integrate a constant predicted velocity [vx,vy,vz] forward over `steps`.
    A small Gaussian drift is added each step so the path curves naturally.
    """
    pos = np.zeros((steps + 1, 3))
    rng = np.random.default_rng(seed=0)
    for i in range(steps):
        noise = rng.normal(0, noise_scale, size=3)
        pos[i + 1] = pos[i] + velocity + noise
    return pos

# ══════════════════════════════════════════════
# TAB 2 — 3D Flight Path from uploaded input (CNN)
# ══════════════════════════════════════════════
with tab2:
    st.markdown("### 3D Flight Path — Classical CNN")
    st.write("Upload your drone image and depth map. The CNN will predict the flight commands and simulate a 3D trajectory.")

    col_t2a, col_t2b, col_t2c = st.columns(3)
    with col_t2a:
        t2_rgb   = st.file_uploader("📷 RGB Image (.png)", type=["png","jpg"], key="t2_rgb")
    with col_t2b:
        t2_depth = st.file_uploader("📡 Depth Map (.npy)",  type=["npy"], key="t2_depth")
    with col_t2c:
        t2_cmd   = st.file_uploader("🎯 Ground Truth Command (.npy)", type=["npy"], key="t2_cmd")
    if t2_cmd:
        st.caption("✅ Ground truth path will be shown in blue.")
    else:
        st.caption("")

    if t2_rgb and t2_depth:
        if st.button("Generate CNN 3D Trajectory", type="primary"):
            with st.spinner("Predicting and simulating..."):
                inp = preprocess_upload(t2_rgb, t2_depth)
                pred = cnn_model.predict(inp, verbose=0)[0]  # [vx, vy, vz, yaw]

                st.markdown("**Predicted velocity commands:**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Vx (Forward)",  f"{pred[0]:.4f}")
                c2.metric("Vy (Lateral)",  f"{pred[1]:.4f}")
                c3.metric("Vz (Altitude)", f"{pred[2]:.4f}")
                c4.metric("Yaw Rate",      f"{pred[3]:.4f}")

                traj = simulate_trajectory(pred[:3])

                fig = plt.figure(figsize=(10, 7))
                ax  = fig.add_subplot(111, projection='3d')
                ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                        color='tomato', lw=2.5, marker='o', ms=3,
                        label='CNN Simulated Path')
                ax.scatter(*traj[0],  color='green', s=100, zorder=5, label='Start')
                ax.scatter(*traj[-1], color='red',   s=100, marker='*', zorder=5, label='End')
                if t2_cmd:
                    gt_vel = np.load(t2_cmd).astype(np.float32)[:3]
                    traj_gt = simulate_trajectory(gt_vel)
                    ax.plot(traj_gt[:, 0], traj_gt[:, 1], traj_gt[:, 2],
                            color='royalblue', lw=2.5, linestyle='-', label='Ground Truth')
                ax.set_title('CNN — 3D Simulated Trajectory (from uploaded frame)', fontweight='bold')
                ax.set_xlabel('X (Forward)'); ax.set_ylabel('Y (Lateral)'); ax.set_zlabel('Z (Altitude)')
                ax.legend(); plt.tight_layout()
                st.pyplot(fig)
    

# ── shared: load 50-frame sequence from dataset ────────────────────────────
@st.cache_data
def get_all_files():
    return get_file_lists()



# ══════════════════════════════════════════════
# TAB 3 — CNN vs QML: 50-frame sequential comparison
# ══════════════════════════════════════════════
with tab3:
    st.markdown("### ⚛️ Classical CNN vs Hybrid QML — 3D Trajectory Comparison")
    st.write(
        "Select a starting frame. Both models run on the **same 50-frame sequence** — "
        "their integrated trajectories are plotted alongside Ground Truth."
    )

    
    if qml_model is None:
        st.error(f"❌ QML model not loaded: {qml_error}")
    else:
        all_rgb, all_depth, all_cmd = get_all_files()
        max_start = max(0, len(all_rgb) - 50)

        start_t3 = st.slider(
            "📍 Starting frame index", min_value=0, max_value=max_start,
            value=max_start, step=1, key="slider_t3",
            help="Adjust to explore different flight segments"
        )
        st.caption(f"Frames **{start_t3}** → **{start_t3+49}** out of {len(all_rgb)} total")

        if st.button("Generate CNN vs QML 3D Comparison", type="primary", key="btn_t3"):
            with st.spinner("Running both models on 50 sequential frames..."):
                seq_rgb   = all_rgb[start_t3 : start_t3 + 50]
                seq_depth = all_depth[start_t3 : start_t3 + 50]
                seq_cmd   = all_cmd[start_t3 : start_t3 + 50]

                true_labels = np.array([np.load(f).astype(np.float32) for f in seq_cmd])
                seq_ds = build_dataset(seq_rgb, seq_depth, seq_cmd, batch_size=50)
                images_batch, _ = next(iter(seq_ds))

                preds_cnn = cnn_model.predict(images_batch, verbose=0)
                preds_qml = qml_model.predict(images_batch, verbose=0)

                # Integrate
                true_pos = np.zeros((51, 3))
                cnn_pos  = np.zeros((51, 3))
                qml_pos  = np.zeros((51, 3))
                for i in range(50):
                    true_pos[i+1] = true_pos[i] + true_labels[i][:3]
                    cnn_pos[i+1]  = cnn_pos[i]  + preds_cnn[i][:3]
                    qml_pos[i+1]  = qml_pos[i]  + preds_qml[i][:3]

                # Plot
                fig = plt.figure(figsize=(13, 9))
                ax  = fig.add_subplot(111, projection='3d')

                ax.plot(*true_pos.T, color='royalblue', lw=2.5, marker='o', ms=3,
                        label='Ground Truth')
                ax.plot(*cnn_pos.T,  color='tomato', lw=2, linestyle='--',
                        label='Classical CNN')
                ax.plot(*qml_pos.T,  color='limegreen', lw=2.5, linestyle='-.',
                        label='Hybrid QML (HQNN)')

                ax.scatter(*true_pos[0],  color='green',     s=140, zorder=5, label='Start')
                ax.scatter(*true_pos[-1], color='royalblue', s=140, marker='*', zorder=5)
                ax.scatter(*cnn_pos[-1],  color='tomato',    s=100, marker='*', zorder=5)
                ax.scatter(*qml_pos[-1],  color='limegreen', s=100, marker='*', zorder=5)

                ax.set_title(
                    f'UAV 3D Trajectory: CNN vs Hybrid Quantum AI\n(frames {start_t3}–{start_t3+49})',
                    fontsize=13, fontweight='bold')
                ax.set_xlabel('X (Forward)'); ax.set_ylabel('Y (Lateral)'); ax.set_zlabel('Z (Altitude)')
                ax.legend(fontsize=11); plt.tight_layout()
                st.pyplot(fig)

                # Deviation metrics
                st.markdown("#### 📏 Average Deviation from Ground Truth")
                cnn_err = np.mean(np.linalg.norm(cnn_pos - true_pos, axis=1))
                qml_err = np.mean(np.linalg.norm(qml_pos - true_pos, axis=1))
                winner  = "⚛️ QML" if qml_err < cnn_err else "🧠 CNN"

                m1, m2, m3 = st.columns(3)
                m1.metric("CNN Avg Deviation",  f"{cnn_err:.4f} m")
                m2.metric("QML Avg Deviation",  f"{qml_err:.4f} m")
                m3.metric("Better Model", winner,
                          delta=f"{abs(cnn_err - qml_err):.4f} m")

