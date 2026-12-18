# EuroSAT Land-Cover Explorer — Satellite Image Classification with TensorFlow

A modular TensorFlow + Streamlit application for multi-class land-use and land-cover classification on the **EuroSAT** satellite imagery dataset using a fine-tuned **EfficientNetV2-L** backbone.

This project builds on the original [`Satellite-Image-Classification-With-Tensorflow`](https://github.com/Overlrd/Satellite-Image-Classification-With-Tensorflow) notebook—preserving its EfficientNetV2 architecture and dataset splits while fixing notebook bugs and adding modular inference, Colab-ready training/evaluation scripts, row-normalized confusion matrices, and an interactive Streamlit dashboard.

---

## Objectives

- **Preserve Original Model Integrity:** Keep the exact EfficientNetV2-L TensorFlow Hub feature extractor (`1,280`-dim) + `Dense(10, softmax)` classifier and `[0, 255]` RGB preprocessing pipeline.
- **Interactive Inference UI:** Provide a clean Streamlit interface (`app.py`) for uploading `.png`/`.jpg`/`.jpeg` satellite patches, previewing the `64×64` model input, and visualizing the predicted class, confidence score, and probability distribution across all 10 classes.
- **Honest, Reproducible Evaluation:** Separate historical metrics recorded in the original notebook from newly reproduced evaluation runs (`results/evaluation_metrics.json`), without ever fabricating weights or predictions when `.h5` weights are absent.
- **Modular Code & Bug Fixes:** Refactor notebook logic into testable Python modules under `src/` and fix issues in the original notebook (directory creation, loop `savefig()` calls, and confusion matrix normalization).

---

## EuroSAT Dataset Details

- **Source:** TensorFlow Datasets (`tfds.load("eurosat")`), which defaults to the **`eurosat/rgb`** configuration (derived from Sentinel-2 satellite imagery).
- **Channels & Resolution:** `27,000` labeled **3-channel RGB** patches of size **`64 × 64 × 3`** (*note: this project uses the 3-band RGB configuration rather than the 13-band multispectral `eurosat/all` variant*).
- **Dataset Splits:**
  - **Training:** `60%` (`16,200` images, `train[:60%]`)
  - **Testing (Held-out):** `20%` (`5,400` images, `train[60%:80%]`)
  - **Validation:** `20%` (`5,400` images, `train[80%:]`)
- **Classes (exact TFDS `label.names` index order `0–9`):**

| Index | Class Code | Display Name | Description |
| :---: | :--- | :--- | :--- |
| 0 | `AnnualCrop` | Annual Crop | Seasonal agricultural fields planted and harvested within a single year |
| 1 | `Forest` | Forest | Dense tree cover including broadleaf, coniferous, and mixed woodlands |
| 2 | `HerbaceousVegetation` | Herbaceous Vegetation | Natural grasslands, shrubland, and non-woody open vegetation |
| 3 | `Highway` | Highway | Major roads, motorways, interchanges, and transport corridors |
| 4 | `Industrial` | Industrial | Factories, warehouses, commercial complexes, and large industrial roofs |
| 5 | `Pasture` | Pasture | Managed grazing meadows and fenced agricultural grasslands |
| 6 | `PermanentCrop` | Permanent Crop | Orchards, vineyards, and long-term agricultural plantations |
| 7 | `Residential` | Residential | Urban and suburban housing neighborhoods |
| 8 | `River` | River | Flowing freshwater channels, streams, and riverbanks |
| 9 | `SeaLake` | Sea / Lake | Inland lakes, reservoirs, and coastal open water |

![EuroSAT Class Distribution](./class_samples.png)

---

## EfficientNetV2 Architecture

The model preserves the exact architecture defined in the original notebook:

1. **Backbone:** TensorFlow Hub [`efficientnet_v2_imagenet1k_l/feature_vector/2`](https://tfhub.dev/google/imagenet/efficientnet_v2_imagenet1k_l/feature_vector/2) wrapped in `hub.KerasLayer(..., output_shape=[1280], trainable=True)`.
2. **Classification Head:** `tf.keras.layers.Dense(10, activation="softmax")`.
3. **Input Shape:** `(None, 64, 64, 3)` with raw `[0, 255]` RGB pixel values (cast to `float32`, without `/ 255.0` scaling, matching the original training pipeline).
4. **Parameters:** `117,759,658` total (`117,247,082` trainable, `512,576` non-trainable).
5. **Compatibility Note:** `src/model.py` automatically sets `TF_USE_LEGACY_KERAS=1` before importing TensorFlow so `hub.KerasLayer` works seamlessly with `tf-keras` on TensorFlow `2.16+` and Google Colab.

---

## System Architecture & Project Workflow

```text
[ Google Colab / Python 3.10–3.12 ]
   python -m src.train ──▶ EuroSAT 60/20/20 Split ──▶ EfficientNetV2-L
                                 │
                                 ├──▶ models/satellite-classification.h5
                                 ├──▶ results/training_history.json & training_curves.png
                                 ▼
   python -m src.evaluate (on untouched 20% test split)
                                 ├──▶ results/evaluation_metrics.json
                                 └──▶ results/confusion_matrix_reproduced.png

[ Interactive Streamlit UI: app.py ]
   Uploaded Image (.png/.jpg/.jpeg)
        │
        ▼  src/predict.py
   Convert to RGB ──▶ Resize 64×64 ([0, 255] float32)
        │
        ▼  src/model.py (loads models/satellite-classification.h5)
   Predicted Land-Cover Class + Confidence Score + 10-Class Probability Chart
```

---

## Project Folder Structure

```text
EuroSAT-Image-Classification-with-TensorFlow/
├── app.py                                           # Streamlit web dashboard (4 interactive tabs)
├── requirements.txt                                 # Python dependencies (TF 2.15–2.18, tf-keras, Streamlit >=1.40)
├── .gitignore                                       # Ignores venvs, caches, .h5 weights, and generated artifacts
├── README.md                                        # Project documentation and usage guide
├── Satellite_Image_Classification_With_Tensorflow.ipynb  # Original notebook with bug fixes applied
├── class_samples.png                                # Dataset class count bar plot (from original notebook)
├── sample-images.png                                # Sample EuroSAT RGB batch grid (from original notebook)
├── predicted-sample-images.png                      # Sample test predictions grid (from original notebook)
├── confusion-matrix.png                             # Original notebook static confusion matrix artifact
├── models/
│   └── .gitkeep                                     # Place trained `satellite-classification.h5` here (gitignored)
├── results/
│   └── .gitkeep                                     # Generated metrics JSON & evaluation/training plots (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py                                    # Paths, verified EuroSAT labels, model specs & baseline constants
│   ├── model.py                                     # Architecture builder, TF/Keras 2 compatibility & safe loader
│   ├── predict.py                                   # RGB/64×64 preprocessing & structured 10-class inference
│   ├── train.py                                     # Colab-ready training pipeline (60/20/20 split, curves & history)
│   ├── evaluate.py                                  # Untouched test-split evaluation & row-normalized confusion matrix
│   └── dashboard_helpers.py                         # Pure-Python artifact loaders & chart/table formatters for app.py
└── tests/
    ├── test_stage2.py                               # Model spec, preprocessing, class mapping & missing-weights tests
    ├── test_stage3.py                               # Training pipeline, metrics math & row-normalized CM tests
    ├── test_stage4.py                               # Dashboard helper & app.py syntax tests
    └── test_stage5.py                               # Notebook bug-fix, requirements & .gitignore verification tests
```

---

## Installation Instructions

> **Python Version Requirement:** TensorFlow (`2.15–2.18`) requires **Python `3.10`, `3.11`, or `3.12`**. Official TensorFlow wheels are not available for Python `3.14+`.

```powershell
# 1. Create and activate a Python 3.11 virtual environment (Windows PowerShell)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install all dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproducing Model Results (Google Colab Training & Evaluation)

Because trained `.h5` weights are not included in this repository (and local machines without a GPU or on Python `3.14` cannot train efficiently), you can train and evaluate the model in **Google Colab**:

1. Open Google Colab and enable a GPU runtime (**Runtime → Change runtime type → T4 GPU**).
2. Upload or clone this repository into Colab and navigate into the folder:
   ```bash
   %cd EuroSAT-Image-Classification-with-TensorFlow
   ```
3. Install compatible packages in Colab:
   ```bash
   !pip install -q tf-keras tensorflow-hub tensorflow-datasets scikit-learn matplotlib seaborn
   ```
4. Train on the `60%` training split (`5` epochs, batch size `64`) and automatically evaluate the best checkpoint on the untouched `20%` test split (`5,400` images):
   ```bash
   !python -m src.train --epochs 5 --batch-size 64
   ```
   *(If you already have `models/satellite-classification.h5` and only want to run evaluation: `!python -m src.evaluate`.)*
5. Download the generated artifacts back to your local workspace:
   ```python
   from google.colab import files
   !zip -r trained_artifacts.zip models/satellite-classification.h5 results/
   files.download("trained_artifacts.zip")
   ```
6. Extract `trained_artifacts.zip` into the project root so `models/satellite-classification.h5`, `results/evaluation_metrics.json`, `results/training_history.json`, `results/training_curves.png`, and `results/confusion_matrix_reproduced.png` are in place.

---

## Launching the Streamlit Dashboard

After activating your Python `3.10–3.12` environment:

```powershell
streamlit run app.py
```

The dashboard includes four tabs:
- **Predict & Visualize:** Upload `.png`, `.jpg`, or `.jpeg` satellite patches; inspect the original vs. `64×64` model input; view predicted land-cover class, confidence score, and an interactive probability bar chart across all 10 classes. *(If `models/satellite-classification.h5` is missing, predictions are safely disabled with setup instructions rather than fabricated.)*
- **Model Evaluation:** Displays reproduced test accuracy, macro/weighted F1, precision, recall, interactive row-normalized confusion matrix, and per-class metrics from `results/evaluation_metrics.json`, clearly separated from the historical baseline reference.
- **Training Analytics:** Interactive epoch-by-epoch training/validation accuracy and loss curves from `results/training_history.json`, plus dataset class balance.
- **Project Overview:** Concise architecture, dataset, and pipeline reference.

---

## Evaluation Metrics & Visual Artifacts

### 1. Reproduced Evaluation Results
- **Status:** Pending until `python -m src.train` or `python -m src.evaluate` is executed with trained `.h5` weights.
- When executed, metrics are saved to `results/evaluation_metrics.json` and `results/confusion_matrix_reproduced.png`, including:
  - Overall `accuracy`, `macro_f1`, `weighted_f1`, `macro_precision`, `macro_recall`, `weighted_precision`, `weighted_recall`
  - Per-class `precision`, `recall`, `f1_score`, and `support`
  - Row-normalized confusion matrix (`normalization: "true_row"`)

### 2. Historical Baseline Reference (Original Notebook Output)
The metrics below are **read-only values recorded in the original author's Colab notebook output** (`TensorFlow 2.8.2`, 5 epochs, `5,400` test samples) and are not newly reproduced claims:

| Metric | Recorded Notebook Output |
| :--- | :---: |
| Test Accuracy (`train[60%:80%]`) | `96.72%` (`0.9672222`) |
| Test Macro F1 Score | `0.9663` (`0.9663193`) |
| Best Validation Accuracy (Epoch 4) | `96.37%` (`0.9637`) |
| Best Validation Loss (Epoch 4) | `0.1021` |

**Original Notebook Visual Artifacts:**

| Sample Training Batch | Sample Test Predictions |
| :---: | :---: |
| ![Sample EuroSAT Images](./sample-images.png) | ![Predicted Sample Images](./predicted-sample-images.png) |

> **Note on Original `confusion-matrix.png`:** The static [confusion-matrix.png](./confusion-matrix.png) from the original notebook divided rows by column sums (`axis=0`) instead of row sums (`axis=1`). Both `src/evaluate.py` and the updated notebook now apply true row-normalization (`axis=1`) so each row sums to `1.0`.

---

## Running Unit Tests

Run all automated tests (works even without TensorFlow or `.h5` weights; optional image/plot tests skip cleanly if `pillow`, `numpy`, or `matplotlib` are absent):

```powershell
python -m unittest discover -s tests -v
```

---

## Limitations & Future Improvements

### Current Limitations
- **No Pre-bundled Weights:** `models/satellite-classification.h5` (~450+ MB) is excluded from git; users must train in Colab or supply compatible weights locally.
- **RGB Only (`64×64×3`):** Uses `eurosat/rgb` rather than all 13 Sentinel-2 spectral bands (`eurosat/all`), discarding near-infrared and short-wave infrared signals useful for vegetation and water separation.
- **Domain & Resolution Constraints:** Non-satellite photos or high-resolution scenes resized to `64×64` may experience domain shift relative to EuroSAT's 10 m/pixel Sentinel-2 patches.
- **Python Version Constraint:** Local TensorFlow execution requires Python `3.10–3.12` (not Python `3.14`).

### Potential Future Improvements
- Add **Grad-CAM** spatial saliency overlays in `app.py` to highlight image regions driving each prediction.
- Support **batch CSV/ZIP inference** for evaluating directories of satellite tiles.
- Add **13-band GeoTIFF / `eurosat/all`** spectral support and data augmentation experiments (comparing against the preserved baseline).

---

## Attribution & References

- **Original Project:** [`Overlrd/Satellite-Image-Classification-With-Tensorflow`](https://github.com/Overlrd/Satellite-Image-Classification-With-Tensorflow) — original notebook structure, EfficientNetV2-L TF Hub setup, and initial EuroSAT experiments.
- **EuroSAT Dataset:** Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE JSTARS.
- **EfficientNetV2:** Tan, M., & Le, Q. V. (2021). *EfficientNetV2: Smaller Models and Faster Training*. ICML.
