# Assisted by Claude AI

import os, yaml
import json
import pickle
import logging
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.svm import SVC, LinearSVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, classification_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# CONFIG = {
#     "train_dir"  : "/kaggle/input/datasets/deveshppawar/cnn-model-v3/data/splits/train",
#     "val_dir"    : "/kaggle/input/datasets/deveshppawar/cnn-model-v3/data/splits/val",
#     "model_out"  : "/kaggle/working/models/cnn_svm_model.pkl",
#     "img_size"   : 224,
#     "batch_size" : 32,
#     "seed"       : 42,
#     # Grid search space
#     "pca_dims"   : [64, 128, 256, 512, ],   # None = no PCA
#     "svm_C_rbf"  : [1, 10, 50, 100],
#     "svm_gamma"  : [0.001, 0.0001, "scale"],
#     "svm_C_lin"  : [0.01, 0.1, 1, 10],
# }
with open("config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)
cnn_param = CONFIG["train_cnn_svm"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED   = cnn_param["seed"]
data_cfg = CONFIG["data"]
train_dir = Path(data_cfg["splits_dir_path"]) / "train"
val_dir   = Path(data_cfg["splits_dir_path"]) / "val"
model_out = Path(data_cfg["models_dir_path"]) / "cnn_svm.pkl"

class IntermediateExtractor(nn.Module):
    def __init__(self, layer_idx=14):
        super().__init__()
        base        = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
        self.early  = nn.Sequential(*list(base.features[:layer_idx]))
        self.final  = nn.Sequential(*list(base.features[layer_idx:]))
        self.pool   = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        early_feat  = self.early(x)
        final_feat  = self.final(early_feat)
        early_vec   = self.pool(early_feat).flatten(1)   
        final_vec   = self.pool(final_feat).flatten(1)   
        early_norm  = F.normalize(early_vec, dim=1)
        final_norm  = F.normalize(final_vec, dim=1)
        return torch.cat([early_norm, final_norm], dim=1)

def build_extractor():
    ext = IntermediateExtractor(layer_idx=14).to(DEVICE).eval()
    for p in ext.parameters():
        p.requires_grad = False
    with torch.no_grad():
        dummy   = torch.zeros(1, 3, 224, 224).to(DEVICE)
        out_dim = ext(dummy).shape[1]
    log.info(f"Extractor ready | Output dim: {out_dim}")
    return ext


def make_transform():
    return transforms.Compose([
        transforms.Resize((cnn_param["img_size"], cnn_param["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        ),
    ])


def extract_features(data_dir, extractor, transform, class_to_idx):
    ds     = datasets.ImageFolder(str(data_dir), transform=transform)
    loader = DataLoader(
        ds, batch_size=cnn_param["batch_size"],
        shuffle=False, num_workers=cnn_param["num_workers"], pin_memory=True
    )
    feats, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            f = extractor(imgs.to(DEVICE)).cpu().numpy()
            feats.append(f)
            labels.extend(
                [class_to_idx[ds.classes[l]] for l in lbls.numpy()]
            )
    return np.vstack(feats), np.array(labels)

def grid_search(X_tr_sc, X_va_sc, y_train, y_val, cw_d):
    best_f1, best_config = 0.0, {}

    print(f'\n{"PCA":>12} | {"C":>6} | {"gamma":>10} | {"kernel":>8} | {"val F1":>8}')
    print("-" * 58)

    for n_components in cnn_param["pca_dims"]:
        if n_components:
            pca = PCA(n_components=n_components, random_state=SEED)
            Xtr_pca = pca.fit_transform(X_tr_sc)
            Xva_pca = pca.transform(X_va_sc)
            var_exp = pca.explained_variance_ratio_.sum()
            dim_label = f"{n_components}d({var_exp:.0%})"
        else:
            Xtr_pca, Xva_pca = X_tr_sc, X_va_sc
            dim_label = "full"

        for C in cnn_param["svm_C_rbf"]:
            for gamma in cnn_param["svm_gamma"]:
                svm = SVC(C=C, gamma=gamma, kernel="rbf",
                          class_weight=cw_d, random_state=SEED)
                svm.fit(Xtr_pca, y_train)
                f1  = f1_score(y_val, svm.predict(Xva_pca),
                               average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1     = f1
                    best_config = {"n_components": n_components,
                                   "C": C, "gamma": gamma, "kernel": "rbf"}
                    print(f"{dim_label:>12} | {C:>6} | {str(gamma):>10} | "
                          f'{"rbf":>8} | {f1:>8.4f}  ✓')

        for C in cnn_param["svm_C_lin"]:
            lin = LinearSVC(C=C, class_weight=cw_d,
                            max_iter=3000, random_state=SEED)
            lin.fit(Xtr_pca, y_train)
            f1  = f1_score(y_val, lin.predict(Xva_pca),
                           average="macro", zero_division=0)
            if f1 > best_f1:
                best_f1     = f1
                best_config = {"n_components": n_components,
                               "C": C, "gamma": None, "kernel": "linear"}
                print(f"{dim_label:>12} | {C:>6} | {'N/A':>10} | "
                      f'{"linear":>8} | {f1:>8.4f}  ✓')

    print(f"\nBest config   : {best_config}")
    print(f"Best val Macro F1 : {best_f1:.4f}")
    return best_config, best_f1


log.info(f"Device: {DEVICE}")

transform = make_transform()
extractor = build_extractor()
train_base = datasets.ImageFolder(train_dir)
class_to_idx = {cls: i for i, cls in enumerate(sorted(train_base.classes))}
idx_to_class = {i: cls for cls, i in class_to_idx.items()}
num_classes  = len(class_to_idx)
log.info(f"Classes ({num_classes}): {sorted(class_to_idx.keys())}")

log.info("Extracting train features...")
X_train, y_train = extract_features(
    train_dir, extractor, transform, class_to_idx
)
log.info(f"  Train : {X_train.shape}")

log.info("Extracting val features...")
X_val, y_val = extract_features(
    val_dir, extractor, transform, class_to_idx
)
log.info(f"  Val   : {X_val.shape}")

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_va_sc = scaler.transform(X_val)

cw_arr = compute_class_weight(
    "balanced", classes=np.unique(y_train), y=y_train
)
cw_d = dict(zip(np.unique(y_train).tolist(), cw_arr.tolist()))

best_config, best_val_f1 = grid_search(
    X_tr_sc, X_va_sc, y_train, y_val, cw_d
)

n_comp = best_config["n_components"]
if n_comp:
    pca_rep  = PCA(n_components=n_comp, random_state=SEED)
    Xtr_rep  = pca_rep.fit_transform(X_tr_sc)
    Xva_rep  = pca_rep.transform(X_va_sc)
else:
    Xtr_rep, Xva_rep = X_tr_sc, X_va_sc

if best_config["kernel"] == "linear":
    rep_clf = LinearSVC(C=best_config["C"], class_weight=cw_d,
                        max_iter=3000, random_state=SEED)
else:
    rep_clf = SVC(C=best_config["C"], gamma=best_config["gamma"],
                  kernel="rbf", class_weight=cw_d, random_state=SEED)
rep_clf.fit(Xtr_rep, y_train)
val_preds   = rep_clf.predict(Xva_rep)

macro_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
micro_f1 = f1_score(y_val, val_preds, average="micro", zero_division=0)
per_cls_f1 = f1_score(y_val, val_preds, average=None, zero_division=0)

print(f'  Macro F1    : {macro_f1:.4f}')
print(f'  Micro F1 : {micro_f1:.4f}')

present_labels = sorted(set(y_val.tolist()) | set(val_preds.tolist()))
present_names  = [idx_to_class[i] for i in present_labels]
    
report = classification_report(
    y_val, val_preds,
    labels = present_labels,
    target_names= present_names,
    zero_division=0
)
log.info("Validation Set Classification Report ")
log.info(report)
log.info("Retraining on train+val combined for final model...")
X_tv = np.vstack([X_train, X_val])
y_tv = np.concatenate([y_train, y_val])

scaler_f = StandardScaler()
X_tv_sc  = scaler_f.fit_transform(X_tv)

if n_comp:
    pca_f = PCA(n_components=n_comp, random_state=SEED)
    X_tv_pca = pca_f.fit_transform(X_tv_sc)
    log.info(
        f"PCA: {X_tv_sc.shape[1]}d -> {n_comp}d "
        f"(variance: {pca_f.explained_variance_ratio_.sum():.1%})"
    )
else:
    X_tv_pca = X_tv_sc
    pca_f = None

cw_tv  = compute_class_weight(
    "balanced", classes=np.unique(y_tv), y=y_tv
)
cw_tv_d = dict(zip(np.unique(y_tv).tolist(), cw_tv.tolist()))

if best_config["kernel"] == "linear":
    base    = LinearSVC(C=best_config["C"], class_weight=cw_tv_d,
                        max_iter=3000, random_state=SEED)
    model_f = CalibratedClassifierCV(base, cv=3)
else:
    model_f = SVC(C=best_config["C"], gamma=best_config["gamma"],
                  kernel="rbf", class_weight=cw_tv_d,
                  probability=True, random_state=SEED)
model_f.fit(X_tv_pca, y_tv)
model_path = model_out
model_path.parent.mkdir(parents=True, exist_ok=True)

Path("metrics").mkdir(exist_ok=True)
metrics = {
    "val_macro_f1" : round(macro_f1, 4),
    "val_micro_f1" : round(micro_f1, 4),
    "best_config"  : {k: str(v) for k, v in best_config.items()},
    "num_classes"  : num_classes,
}
with open("metrics/cnn_val_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
log.info("Metrics saved → metrics/cnn_val_metrics.json")
with open(model_path, "wb") as f:
    pickle.dump({
        "model" : model_f,
        "scaler" : scaler_f,
        "pca" : pca_f,
        "class_to_idx" : class_to_idx,
        "idx_to_class" : idx_to_class,
        "num_classes"  : num_classes,
        "best_config"  : best_config,
        "val_macro_f1" : round(macro_f1, 4),
    }, f)
log.info(f"Model saved -> {model_path}")

