# ECG Arrhythmia Classification using the MIT-BIH Arrhythmia Database

**Course:** NSBB 552 — Data Analytics, Spring 2026  
**Institution:** Loma Linda University  
**Authors:** Darren Kersey & Terence Killebrew  
**Dataset:** [MIT-BIH Arrhythmia Database — PhysioNet](https://physionet.org/content/mitdb/1.0.0/)

---

## Project Overview

Cardiac arrhythmias are a leading cause of sudden cardiac death worldwide. This project builds an automated beat-level ECG arrhythmia classification pipeline using the MIT-BIH Arrhythmia Database — one of the most widely used cardiac research datasets in existence, with over 500 research sites worldwide since its release in 1980.

We extract five features from each of ~109,000 annotated heartbeats across 47 patients, train a Random Forest classifier with patient-level evaluation, and compare results against a dummy baseline to test the following null hypothesis:

> **H₀:** Beat-level morphological and temporal features extracted from the MIT-BIH ECG recordings cannot distinguish normal beats from abnormal beats at a rate better than chance.

**Result:** The Random Forest classifier achieves a test F1 of 0.800 versus a dummy baseline of 0.667 — a 20% improvement — providing preliminary evidence to reject H₀.

---

## Repository Structure

```
Data-Analytics-Final-Project/
├── NSBB552_ECG_Arrhythmia_Final.ipynb   ← Main notebook (start here)
├── AGENTS.md                             ← AI agent context file
├── requirements.txt                      ← Python dependencies
├── src/
│   ├── __init__.py
│   ├── ecg_io.py                         ← T1: Data loading & visualization
│   ├── features.py                       ← T2: Beat-level feature extraction
│   ├── build_dataset.py                  ← T2: Full dataset builder
│   ├── splits.py                         ← T3: Patient-level train/val/test split
│   └── model.py                          ← T4: Classifier training & evaluation
├── data/
│   ├── features/
│   │   └── all_beats.parquet             ← Combined feature table (109k beats)
│   ├── splits/
│   │   └── splits.csv                    ← Patient-level split assignments
│   └── models/
│       ├── baseline.pkl                  ← Trained Random Forest pipeline
│       ├── patient_metrics.csv           ← Final evaluation results
│       ├── patient_metrics_knn_baseline.csv  ← Preserved KNN baseline results
│       ├── confusion_val.npy             ← Val confusion matrix (RF)
│       ├── confusion_test.npy            ← Test confusion matrix (RF)
│       ├── confusion_val_rf_improved.npy
│       └── confusion_test_rf_improved.npy
├── notebooks/
│   └── qc/                               ← Quality control plots (auto-generated)
└── physionet.org/
    └── files/mitdb/1.0.0/                ← MIT-BIH wfdb records (auto-downloaded)
```

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/darrenkersey220/Data-Analytics-Final-Project.git
cd Data-Analytics-Final-Project
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or on the NRP Nautilus JupyterHub:

```bash
pip install -r requirements.txt --user
```

### 3. Open and run the notebook

Open `NSBB552_ECG_Arrhythmia_Final.ipynb` in JupyterLab or Jupyter Notebook and run all cells top to bottom. The notebook will:

- Automatically download all 48 MIT-BIH records from PhysioNet on first run
- Load cached pipeline outputs if they exist, or rebuild them from scratch
- Display all results, visualizations, and evaluation metrics inline

> **Note:** Run the notebook from the repository root directory so all relative paths resolve correctly.

---

## Pipeline Overview

The project is structured as four sequential tasks:

### T1 — Data Loading & Visualization (`src/ecg_io.py`)
Loads raw ECG signals and cardiologist annotations using the `wfdb` library. Produces quality control plots of any record with beat annotations overlaid.

### T2 — Beat-Level Feature Extraction (`src/features.py`, `src/build_dataset.py`)
For each annotated beat, extracts a ±200ms window (±72 samples at 360 Hz) centered on the R-peak and computes five features:

| Feature | Description |
|---------|-------------|
| `rr_interval` | Time in seconds to the next beat |
| `prev_rr_interval` | Time in seconds from the previous beat |
| `peak_amplitude` | Maximum signal value in the window |
| `window_mean` | Mean signal value: x̄ = (1/N) × Σ xᵢ |
| `window_std` | Population std: σ = √((1/N) × Σ(xᵢ - x̄)²) |

Output: `data/features/all_beats.parquet` — one row per beat with label.

### T3 — Patient-Level Split (`src/splits.py`)
Partitions 47 patients into train/val/test at a 70/15/15 ratio, splitting **by patient ID** to prevent data leakage. Stratifies on rare arrhythmia class presence.

Output: `data/splits/splits.csv`

### T4 — Classification & Evaluation (`src/model.py`)
Trains a `StandardScaler → RandomForestClassifier(n_estimators=100, class_weight='balanced')` pipeline on the train split. Evaluates at the patient level using a 10% threshold rule: a patient is flagged abnormal if more than 10% of their beats are predicted abnormal. Compares against a `DummyClassifier(strategy='most_frequent')` baseline.

Output: `data/models/baseline.pkl`, `data/models/patient_metrics.csv`

---

## Results

| Metric | KNN Baseline | Random Forest | Dummy Baseline |
|--------|-------------|---------------|----------------|
| Test F1 | 0.933* | **0.800** | 0.667 |
| Recall (Normal) | 0.0 | **0.5** | 0.0 |
| Recall (Abnormal) | 1.0 | 1.0 | 1.0 |

*KNN F1 was identical to the dummy baseline — both predicted every patient as abnormal.

The Random Forest with threshold-based aggregation meaningfully outperforms the dummy baseline, providing preliminary evidence to reject H₀. See the notebook Discussion section for full interpretation and limitations.

---

## Key Methodological Decisions

**Patient-level splitting:** Beats from the same patient never appear in both training and test sets. Random beat-level splitting causes data leakage and inflates accuracy artificially.

**Threshold-based aggregation:** A patient is flagged abnormal only if >10% of their beats are predicted abnormal (`ABNORMAL_THRESHOLD = 0.10`). The any-beat rule (flag if ≥1 beat abnormal) caused the KNN classifier to predict everyone as abnormal — identical to the dummy baseline.

**class_weight='balanced':** Addresses class imbalance by weighting minority class (normal) beats more heavily during Random Forest training.

---

## Development Workflow

This project was developed using an **agentic coding workflow**:

- **Claude (Anthropic)** — project architecture, prompt engineering, result interpretation
- **Gemini CLI** — code generation and test-driven implementation using structured prompts on the NRP Nautilus JupyterHub cluster

Prompts followed the Ground → Constrain → Plan-then-diff → Verify pattern from NSBB 552 Unit II (Dr. M. Frasch).

---

## Requirements

```
wfdb
numpy
pandas
matplotlib
scipy
scikit-learn
pyarrow
pytest
```

---

## Data

The MIT-BIH Arrhythmia Database is freely available on PhysioNet with no credentialing required:

> Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng in Med and Biol* 20(3):45-50 (May-June 2001). PMID: 11446209

> Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215-e220 (2000).

The notebook downloads the data automatically on first run via `wfdb.dl_database()`.

---

## References

1. Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng in Med and Biol* 20(3):45-50 (2001).
2. Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215-e220 (2000).
3. Pedregosa F, et al. Scikit-learn: Machine Learning in Python. *JMLR* 12:2825-2830 (2011).
4. wfdb Python package: https://github.com/MIT-LCP/wfdb-python
5. Frasch MG. Unit II: Contemporary Coding Practice. NSBB 552, Loma Linda University, Spring 2026.
