[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/D0cr33lW)

# Cattle Muzzle Biometric Identification

**DA5402 — Machine Learning Operations**  
**Assignment 3 & 4**

**Author:** Pawar Devesh Pramod | ME22B176  

---

## Overview

A fully reproducible MLOps pipeline for individual cattle identification using muzzle print biometrics. Cattle muzzle patterns are unique to each individual — analogous to human fingerprints — making them a viable non-intrusive biometric.

The pipeline classifies muzzle images across **19 Indian cattle breeds** from a dataset of **1,223 annotated images** with significant class imbalance (8.1× ratio). Five model architectures are systematically compared, all tracked and versioned with DVC.

---

## Results

| Model | Val Macro F1 | Test Macro F1 |
|---|---|---|
| SVM (HOG + SIFT) | 0.180 | 0.2181 |
| MLP (HOG + SIFT) | 0.157 | 0.1006 |
| MobileNetV2 fine-tuned | 0.235 | 0.169 |
| YOLOv8s-cls | 0.297 | 0.3048 |
| CNN + SVM (MobileNet features) | 0.310 | 0.2881 |

---

## Project Structure

```
cattle-biometric-dvc/
├── src/
│   ├── prepare_data.py       
│   ├── transform.py         
│   ├── train_svm.py          
│   ├── train_mlp.py         
│   ├── train_cnn_svm.py     
│   ├── train_mobilenet.py   
│   ├── train_yolo.py         
│   ├── evaluate.py           
│   └── features.py          
├── data/        
├── models/                  
├── metrics/
│   └── plots/                 
├── config.yaml   
├── dvc_remote_storage.zip    # zipped dvc_remote folder 
├── Report.pdf
├── README.md
├── Screencast.mp4           
├── dvc.yaml                  # DVC pipeline definition
├── requirements.txt          # Python dependencies
└── .dvc/
    └── config                # DVC remote storage 
```

---

## Setup

### 1. Clone the repository

```bash
git clone <url>
cd cattle-biometric-dvc
git lfs fetch --all 
```

### 2. Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate       
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Pull data and model weights from DVC remote

```bash
unzip dvc_remote_storage.zip
dvc remote modify myremote url “PATH_TO_UNZIPED_DIRECTORY”
dvc pull
```
Note: Kindly ignore the **"ERROR: failed to pull data from the cloud - Checkout failed for following targets"** as those folders and files will generated once we run the pipeline.


---

## Running the Pipeline

### Run all stages end-to-end

```bash
dvc repro
dvc repro --force # to run entrie pipeline regardless of cached results
```



### Run a specific stage

```bash
dvc repro train_svm        # re-run only SVM training
dvc repro evaluate         # re-run only evaluation
```

### View metrics

```bash
dvc metrics show           # all model val metrics
dvc metrics diff           # compare current vs previous run
```

### View plots

```bash
dvc plots show metrics/plots/f1_per_class.json
```

---

## Dataset Versions

All dataset states are tracked with DVC and tagged in Git:

| Git Tag | Contents | Train Images |
|---|---|---|
| `data-v0` | Original raw dataset | — |
| `data-v1` | Labeled with Pascal VOC XML | — |
| `data-v2` | XML-cropped, resized 224×224 | — |
| `data-v3` | Stratified 90/10 split | — |
| `data-v3.1` | 80/10/10 train/val/test split | 823 |
| `data-v3.2` | Session-aware split (fixes leakage) | 823 |
| `data-v4` | HOG+SIFT features + minority oversampling | 968 |

### Checkout a specific dataset version

```bash
git checkout data-v3.2
dvc checkout
```

---

## Pipeline Stages

```
data/labeled  (source)
      │
      ▼
  prepare       →  data/splits (train/val/test)
      │
      ▼
  transform     →  data/features (HOG, SIFT, labels)
                   data/processed/v3_augmented
      │
      ├──────────────────────────────────────┐
      ▼                                      ▼
  train_svm                             train_cnn_svm
  train_mlp  ←── (needs tfidf.pkl)     train_mobilenet
  train_yolo                            
      │
      └──────────────────┐
                         ▼
                     evaluate  →  metrics/test_metrics.json
                                  metrics/plots/
```

---

## Key Engineering Decisions

**Session-aware splitting** — Images from the same photo session (e.g. `cow_001_a`, `cow_001_b`) are grouped before splitting. Naive random splitting caused data leakage, inflating val accuracy by 15+ F1 points.

**Intermediate CNN features** — The best model (CNN+SVM) uses MobileNetV2 layer 14 output (texture) concatenated with final layer output (semantics), both L2-normalised. This outperforms fine-tuning on a dataset this small.

**Focal Loss** — The MobileNet fine-tuning uses Focal Loss (γ=2.0) with per-class alpha weights to handle the 8.1× class imbalance.

**TF-IDF on SIFT BoW** — The SIFT bag-of-words component is TF-IDF weighted. The transformer is fitted on the train split only and saved for consistent application to val and test.

---



## Configuration

All hyperparameters are in `config.yaml`. Changing any value automatically invalidates only the downstream DVC stages that depend on it.

---

## AI Disclosuer Appendix
1. The codes assisted by AI are flagged as **"Assisted by <AI_name>"** 
2. Claude AI has assisted in formatting the Report.pdf and README.md.

