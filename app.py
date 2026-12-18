"""Streamlit web dashboard for EuroSAT Satellite Land-Cover Classification.

Launch locally (requires Python 3.10–3.12 with dependencies installed):
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from src import config
from src.dashboard_helpers import (
    build_class_reference_rows,
    build_probability_rows,
    get_evaluation_state,
    get_training_state,
)
from src.model import (
    ModelError,
    ModelWeightsNotFoundError,
    TensorFlowUnavailableError,
    get_model_status,
    load_trained_model,
)
from src.predict import (
    PredictionResult,
    load_rgb_image,
    predict_image,
    resize_to_model_input,
)


# ---------------------------------------------------------------------------
# Page Configuration & Subtle Research-Oriented Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EuroSAT Land-Cover Explorer",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #0f2027 0%, #203a43 55%, #2c5364 100%);
        color: #f4f7f9;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        color: #cfe0e8;
        font-size: 0.98rem;
    }
    .prediction-card {
        padding: 1.15rem 1.25rem;
        border-radius: 10px;
        background-color: rgba(44, 83, 100, 0.12);
        border-left: 5px solid #2e86ab;
        margin-bottom: 1rem;
    }
    .prediction-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.8;
        margin-bottom: 0.2rem;
    }
    .prediction-value {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
    }
    .small-caption {
        font-size: 0.85rem;
        opacity: 0.82;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading EfficientNetV2-L model weights...")
def _cached_load_model(weights_path: str) -> Any:
    """Cache the loaded TensorFlow model across Streamlit reruns."""
    return load_trained_model(weights_path)


def _render_sidebar(model_status: Dict[str, Any]) -> None:
    """Render sidebar with runtime status, specs, and workflow quickstart."""
    with st.sidebar:
        st.header("System Status")
        if model_status["ready_for_inference"]:
            st.success("Model ready for live inference")
            st.caption(f"Weights: `{model_status['weights_path']}`")
        elif not model_status["weights_found"]:
            st.warning("Model weights not found")
            st.caption(
                "Live predictions are disabled until `satellite-classification.h5` "
                "is placed in `models/`."
            )
        else:
            st.warning("TensorFlow unavailable")
            st.caption(model_status["message"])

        st.divider()
        st.subheader("Model Specifications")
        st.markdown(
            f"""
            - **Dataset:** EuroSAT RGB (`{config.NUM_CLASSES}` classes)
            - **Input Shape:** `{config.INPUT_SHAPE[0]}×{config.INPUT_SHAPE[1]}×{config.INPUT_SHAPE[2]}`
            - **Backbone:** EfficientNetV2-L (TF Hub)
            - **Feature Vector:** `{config.FEATURE_VECTOR_DIM}`-d
            - **Splits:** 60% train / 20% test / 20% val
            """
        )

        st.divider()
        st.subheader("Reproduce Training (Colab)")
        st.code("python -m src.train --epochs 5 --batch-size 64", language="bash")
        st.caption(
            "Copy `models/satellite-classification.h5` and `results/` back into "
            "this folder to unlock live predictions and reproduced analytics."
        )


def _render_probability_chart(prob_rows: List[Dict[str, Any]]) -> None:
    """Plot horizontal bar chart of all 10 class probabilities."""
    # Reverse order so rank 1 appears at the top of the horizontal chart
    ordered = list(reversed(prob_rows))
    labels = [row["Land-Cover Class"] for row in ordered]
    values = [row["Confidence (%)"] for row in ordered]
    colors = [row["Color"] for row in ordered]

    try:
        import plotly.graph_objects as go  # type: ignore

        fig = go.Figure(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
                hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
            )
        )
        fig.update_layout(
            title="Predicted Probability Across All 10 EuroSAT Classes",
            xaxis_title="Confidence (%)",
            xaxis=dict(range=[0, max(105.0, max(values) + 12.0)]),
            yaxis_title=None,
            height=410,
            margin=dict(l=10, r=30, t=45, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        import pandas as pd  # type: ignore

        df = pd.DataFrame(prob_rows)[["Land-Cover Class", "Confidence (%)"]]
        st.bar_chart(df.set_index("Land-Cover Class"))


def _render_predict_tab(model_status: Dict[str, Any]) -> None:
    """Render image upload, 64x64 preview, prediction card, and probability chart."""
    st.subheader("Upload Satellite Imagery for Land-Cover Classification")
    st.write(
        "Upload a `.png`, `.jpg`, or `.jpeg` satellite patch. The image is converted "
        "to RGB and resized to `64×64` (preserving the `[0, 255]` pixel scale used "
        "during model training)."
    )

    uploaded_file = st.file_uploader(
        "Choose a satellite image file",
        type=["png", "jpg", "jpeg"],
        help="Supported formats: PNG, JPG, JPEG.",
    )

    if uploaded_file is None:
        st.info("Upload an image above to inspect the model input and run classification.")
        sample_grid = config.PROJECT_ROOT / "sample-images.png"
        if sample_grid.is_file():
            with st.expander("View Reference EuroSAT Dataset Sample Grid"):
                st.image(
                    str(sample_grid),
                    caption="Sample EuroSAT RGB patches from the original notebook.",
                    use_container_width=True,
                )
        return

    try:
        rgb_image = load_rgb_image(uploaded_file)
        model_input_preview = resize_to_model_input(rgb_image)
    except Exception as exc:
        st.error(f"Could not read the uploaded image: {exc}")
        return

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(
            rgb_image,
            caption=f"Uploaded Image ({rgb_image.size[0]}×{rgb_image.size[1]} RGB)",
            use_container_width=True,
        )
    with img_col2:
        st.image(
            model_input_preview,
            caption="Preprocessed Model Input (64×64 RGB)",
            width=256,
        )
        st.caption(
            "Shown enlarged for inspection; actual tensor fed to EfficientNetV2-L "
            "is `(1, 64, 64, 3)`."
        )

    st.divider()

    if not model_status["ready_for_inference"]:
        st.warning(
            "**Live prediction unavailable:** " + model_status["message"]
        )
        st.markdown(
            """
            To enable real predictions without fabricating results:
            1. Train the model in Google Colab using `python -m src.train --epochs 5 --batch-size 64`.
            2. Place the generated `satellite-classification.h5` file into `models/`.
            3. Run Streamlit in a Python `3.10–3.12` environment with `requirements.txt` installed.
            """
        )
        return

    try:
        model = _cached_load_model(model_status["weights_path"])
        result: PredictionResult = predict_image(uploaded_file, model=model)
    except (ModelWeightsNotFoundError, TensorFlowUnavailableError, ModelError) as exc:
        st.error(f"Model inference error: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error during prediction: {exc}")
        return

    top_col1, top_col2 = st.columns([2, 1])
    with top_col1:
        st.markdown(
            f"""
            <div class="prediction-card">
                <div class="prediction-label">Predicted Land-Cover Class</div>
                <div class="prediction-value">{result.display_name} ({result.predicted_class})</div>
                <div class="small-caption">{result.description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_col2:
        st.metric(
            label="Model Confidence",
            value=f"{result.confidence * 100.0:.2f}%",
            help=f"Softmax probability assigned to class index {result.class_index}.",
        )
        st.progress(min(max(result.confidence, 0.0), 1.0))

    prob_rows = build_probability_rows(result)
    _render_probability_chart(prob_rows)

    with st.expander("Detailed Class Probability Table"):
        st.dataframe(
            [
                {
                    "Rank": r["Rank"],
                    "Land-Cover Class": r["Land-Cover Class"],
                    "Class Code": r["Class Code"],
                    "Confidence (%)": f"{r['Confidence (%)']:.2f}%",
                }
                for r in prob_rows
            ],
            use_container_width=True,
            hide_index=True,
        )


def _render_confusion_matrix_chart(cm_data: Dict[str, Any]) -> None:
    """Render an interactive row-normalized confusion matrix heatmap."""
    labels = cm_data.get("labels", list(config.EUROSAT_CLASSES))
    norm_matrix = cm_data.get("normalized", [])
    raw_counts = cm_data.get("raw_counts", [])

    if not norm_matrix:
        st.info("Confusion matrix array not present in evaluation JSON.")
        return

    try:
        import plotly.graph_objects as go  # type: ignore

        text_grid = []
        for r_idx, row in enumerate(norm_matrix):
            text_row = []
            for c_idx, val in enumerate(row):
                count = raw_counts[r_idx][c_idx] if raw_counts else ""
                text_row.append(f"{val:.2f}\n({count})" if count != "" else f"{val:.2f}")
            text_grid.append(text_row)

        fig = go.Figure(
            data=go.Heatmap(
                z=norm_matrix,
                x=labels,
                y=labels,
                zmin=0.0,
                zmax=1.0,
                colorscale="YlGnBu",
                text=text_grid,
                texttemplate="%{text}",
                hovertemplate=(
                    "True: %{y}<br>Predicted: %{x}<br>"
                    "Row Proportion: %{z:.3f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            title="Row-Normalized Confusion Matrix (Reproduced Test Split)",
            xaxis_title="Predicted Class",
            yaxis_title="True Class",
            yaxis=dict(autorange="reversed"),
            height=620,
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        if config.CONFUSION_MATRIX_PATH.is_file():
            st.image(str(config.CONFUSION_MATRIX_PATH), use_container_width=True)


def _render_evaluation_tab() -> None:
    """Render reproduced evaluation metrics and separate historical baseline."""
    eval_state = get_evaluation_state()

    st.subheader("Reproduced Test-Split Evaluation (`train[60%:80%]`)")
    if not eval_state["available"]:
        st.info(eval_state["status_message"])
        st.code("python -m src.evaluate", language="bash")
    else:
        rep = eval_state["reproduced"]
        metrics = rep["metrics"]
        dataset = rep["dataset"]

        st.caption(
            f"Evaluated `{dataset.get('num_samples', 'N/A')}` test images using "
            f"`{rep.get('model_path')}` at `{rep.get('evaluated_at_utc')}`."
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Test Accuracy", f"{metrics.get('accuracy', 0.0) * 100:.2f}%")
        m2.metric("Macro F1", f"{metrics.get('macro_f1', 0.0):.4f}")
        m3.metric("Weighted F1", f"{metrics.get('weighted_f1', 0.0):.4f}")
        m4.metric("Macro Precision", f"{metrics.get('macro_precision', 0.0):.4f}")
        m5.metric("Macro Recall", f"{metrics.get('macro_recall', 0.0):.4f}")

        st.markdown("#### Confusion Matrix (Row-Normalized)")
        _render_confusion_matrix_chart(rep.get("confusion_matrix", {}))

        per_class_rows = rep.get("per_class_rows", [])
        if per_class_rows:
            st.markdown("#### Per-Class Precision, Recall & F1 Score")
            formatted_rows = [
                {
                    "Land-Cover Class": r["Land-Cover Class"],
                    "Code": r["Code"],
                    "Precision": f"{r['Precision']:.4f}",
                    "Recall": f"{r['Recall']:.4f}",
                    "F1 Score": f"{r['F1 Score']:.4f}",
                    "Support": r["Support"],
                }
                for r in per_class_rows
            ]
            st.dataframe(formatted_rows, use_container_width=True, hide_index=True)

            try:
                import plotly.express as px  # type: ignore

                fig = px.bar(
                    per_class_rows,
                    x="Land-Cover Class",
                    y="F1 Score",
                    color="F1 Score",
                    color_continuous_scale="Tealgrn",
                    range_y=[0, 1.05],
                    title="Per-Class F1 Score (Reproduced Test Split)",
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                pass

    st.divider()
    st.subheader("Historical Baseline Reference (Original Colab Notebook)")
    st.caption(
        "Read-only metrics recorded in the original author's notebook output "
        "(`Satellite_Image_Classification_With_Tensorflow.ipynb`). Kept strictly "
        "separate from reproduced evaluation results above."
    )
    baseline = eval_state["baseline"]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Recorded Test Accuracy", f"{baseline['test_accuracy'] * 100:.2f}%")
    b2.metric("Recorded Macro F1", f"{baseline['test_macro_f1']:.4f}")
    b3.metric(
        f"Best Val Accuracy (Epoch {baseline['best_checkpoint_epoch']})",
        f"{baseline['best_val_accuracy'] * 100:.2f}%",
    )
    b4.metric("Total Parameters", f"{baseline['total_params']:,}")

    legacy_cm = config.PROJECT_ROOT / "confusion-matrix.png"
    if legacy_cm.is_file():
        with st.expander("View Original Notebook Static Confusion Matrix Artifact"):
            st.warning(
                "Note: The original notebook normalized this static plot by column "
                "sums (`axis=0`) instead of row sums (`axis=1`). `src/evaluate.py` "
                "fixes this bug with true row-normalization."
            )
            st.image(str(legacy_cm), use_container_width=True)


def _render_training_tab() -> None:
    """Render reproduced training/validation curves and dataset balance."""
    training_state = get_training_state()

    st.subheader("Training & Validation Analytics")
    if not training_state["available"]:
        st.info(training_state["status_message"])
        st.code("python -m src.train --epochs 5 --batch-size 64", language="bash")
    else:
        meta = training_state["metadata"]
        history = training_state["history"]
        st.caption(
            f"Reproduced training run (`{meta.get('epochs_completed')}` epochs, "
            f"batch size `{meta.get('batch_size')}`, completed `{meta.get('trained_at_utc')}`)."
        )

        epochs = list(range(1, len(history.get("loss", [])) + 1))
        try:
            import plotly.graph_objects as go  # type: ignore

            c1, c2 = st.columns(2)
            with c1:
                acc_fig = go.Figure()
                if "accuracy" in history:
                    acc_fig.add_trace(go.Scatter(x=epochs, y=history["accuracy"], mode="lines+markers", name="Train Accuracy"))
                if "val_accuracy" in history:
                    acc_fig.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"], mode="lines+markers", name="Validation Accuracy"))
                acc_fig.update_layout(
                    title="Accuracy per Epoch",
                    xaxis_title="Epoch",
                    yaxis_title="Accuracy",
                    height=380,
                )
                st.plotly_chart(acc_fig, use_container_width=True)

            with c2:
                loss_fig = go.Figure()
                if "loss" in history:
                    loss_fig.add_trace(go.Scatter(x=epochs, y=history["loss"], mode="lines+markers", name="Train Loss"))
                if "val_loss" in history:
                    loss_fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"], mode="lines+markers", name="Validation Loss"))
                loss_fig.update_layout(
                    title="Loss per Epoch",
                    xaxis_title="Epoch",
                    yaxis_title="Categorical Cross-Entropy",
                    height=380,
                )
                st.plotly_chart(loss_fig, use_container_width=True)
        except ImportError:
            if training_state["curves_image_path"] is not None:
                st.image(str(training_state["curves_image_path"]), use_container_width=True)

    st.divider()
    class_dist_img = config.PROJECT_ROOT / "class_samples.png"
    if class_dist_img.is_file():
        st.subheader("EuroSAT Dataset Class Distribution")
        st.image(
            str(class_dist_img),
            caption="Sample counts across all 10 EuroSAT classes (27,000 total patches).",
            use_container_width=True,
        )


def _render_overview_tab() -> None:
    """Render project explanation, pipeline walkthrough, and attribution."""
    st.subheader("Project & Architecture Overview")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            #### 1. EuroSAT Dataset
            - **Source:** Sentinel-2 satellite imagery curated for land-use and land-cover classification.
            - **Configuration Used:** `eurosat/rgb` via TensorFlow Datasets (`27,000` labeled `64×64` RGB patches).
            - **Dataset Splits:**
              - **Training:** `60%` (`16,200` images)
              - **Testing (Held-out):** `20%` (`5,400` images)
              - **Validation:** `20%` (`5,400` images)
            """
        )
    with col2:
        st.markdown(
            """
            #### 2. EfficientNetV2-L Classifier
            - **Feature Extractor:** TensorFlow Hub `efficientnet_v2_imagenet1k_l/feature_vector/2` (`1,280`-dim output, `trainable=True`).
            - **Classification Head:** `Dense(10, activation="softmax")`.
            - **Training Setup:** Adam optimizer, categorical cross-entropy loss, batch size `64`, `5` epochs, best checkpoint saved on lowest validation loss.
            - **Total Parameters:** `117,759,658`.
            """
        )

    st.markdown(
        """
        #### 3. Classification Pipeline
        ```text
        Uploaded Image (.png/.jpg/.jpeg)
            │
            ▼  src/predict.py
        Convert to RGB ──▶ Resize to 64×64 ──▶ Preserve [0, 255] float32 scale
            │
            ▼  src/model.py
        EfficientNetV2-L Feature Extractor (1280-d) ──▶ Dense(10, softmax)
            │
            ▼
        Top Predicted Land-Cover Class + Confidence Score + All 10 Class Probabilities
        ```
        """
    )

    st.markdown("#### 4. EuroSAT Land-Cover Classes (Exact TFDS Label Order)")
    st.dataframe(build_class_reference_rows(), use_container_width=True, hide_index=True)

    st.info(
        "**Attribution & Scope:** This project builds upon the original "
        "`Satellite-Image-Classification-With-Tensorflow` notebook and preserves its "
        "EfficientNetV2 architecture while adding modular inference (`src/`), bug fixes, "
        "row-normalized evaluation metrics, and this interactive Streamlit dashboard."
    )


def main() -> None:
    """Main Streamlit entrypoint."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🛰️ EuroSAT Land-Cover Explorer</h1>
            <p>Interactive Sentinel-2 RGB satellite patch classification, confidence analysis, and reproducible evaluation powered by EfficientNetV2-L.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_status = get_model_status()
    _render_sidebar(model_status)

    tab_predict, tab_eval, tab_train, tab_overview = st.tabs(
        [
            "🔍 Predict & Visualize",
            "📊 Model Evaluation",
            "📈 Training Analytics",
            "📘 Project Overview",
        ]
    )

    with tab_predict:
        _render_predict_tab(model_status)
    with tab_eval:
        _render_evaluation_tab()
    with tab_train:
        _render_training_tab()
    with tab_overview:
        _render_overview_tab()


if __name__ == "__main__":
    main()

