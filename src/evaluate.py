# Assisted by Claude AI

import yaml, json, pickle, logging
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


with open("config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)

data_cfg    = CONFIG["data"]
params      = CONFIG["params"]
cnn_param   = CONFIG["train_cnn_svm"]
mob_param   = CONFIG["train_mobilenet"]
svm_param   = CONFIG["train_svm"]
mlp_param   = CONFIG["train_mlp"]
yolo_param  = CONFIG["train_yolo"]

TEST_DIR    = Path(data_cfg["splits_dir_path"]) / "test"
SPLITS_DIR  = Path(data_cfg["splits_dir_path"])
FEATURES_DIR= Path(data_cfg["features_dir_path"])
MODELS_DIR  = Path(data_cfg["models_dir_path"])
METRICS_DIR = Path("metrics")
PLOTS_DIR   = METRICS_DIR / "plots"

METRICS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True,   exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Device : {DEVICE}")
log.info(f"Test   : {TEST_DIR}")

IMG_SIZE = cnn_param["img_size"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

class IntermediateExtractor(nn.Module):
    """
    Concatenates mid-level texture (layer 14) + final semantic features.
    Must be identical to train_cnn.py.
    Assisted by Claude AI
    """
    def __init__(self, layer_idx=14):
        super().__init__()
        base       = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )
        self.early = nn.Sequential(*list(base.features[:layer_idx]))
        self.final = nn.Sequential(*list(base.features[layer_idx:]))
        self.pool  = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        early_feat = self.early(x)
        final_feat = self.final(early_feat)
        early_norm = F.normalize(self.pool(early_feat).flatten(1), dim=1)
        final_norm = F.normalize(self.pool(final_feat).flatten(1), dim=1)
        return torch.cat([early_norm, final_norm], dim=1)


def build_mobilenet_head(num_classes, dropout):
    """Must be identical to train_mobilenet.py."""
    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
    )
    in_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_feats, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(p=dropout / 2),
        nn.Linear(512, num_classes),
    )
    return model



# Shared plot helpers
def plot_confusion_matrix(cm, class_names, save_path, title, macro_f1):
    fig_size = max(10, len(class_names) * 0.65)
    fig, ax  = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]),
                        ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > thresh else "black")
    ax.set_title(f"{title}\nMacro F1 = {macro_f1:.4f}", fontsize=11, pad=12)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True",      fontsize=9)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Saved -> {save_path}")


def save_report(macro_f1, micro_f1, weighted_f1, report_str, save_path):
    with open(save_path, "w") as f:
        f.write(f"Test Macro F1    : {macro_f1:.4f}\n")
        f.write(f"Test Micro F1    : {micro_f1:.4f}\n")
        f.write(f"Test Weighted F1 : {weighted_f1:.4f}\n\n")
        f.write(report_str)
    log.info(f"  Saved -> {save_path}")


def compute_metrics(y_true, y_pred, label_list, name_list):
    """Returns dict of all metrics + per-class F1."""
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    per_cls_f1  = f1_score(y_true, y_pred, labels=label_list,
                            average=None, zero_division=0)
    report = classification_report(
        y_true, y_pred, labels=label_list,
        target_names=name_list, zero_division=0
    )
    return {
        "macro_f1"    : macro_f1,
        "micro_f1"    : micro_f1,
        "weighted_f1" : weighted_f1,
        "per_cls_f1"  : per_cls_f1,
        "report"      : report,
    }


# Helper: get integer class map from test folder
def get_class_map():
    ds = datasets.ImageFolder(str(TEST_DIR))
    class_to_idx = {cls: i for i, cls in enumerate(sorted(ds.classes))}
    idx_to_class = {i: cls for cls, i in class_to_idx.items()}
    return class_to_idx, idx_to_class, len(class_to_idx)


def make_result_dict(m, name_list, per_cls_f1):
    return {
        "test_macro_f1"    : round(float(m["macro_f1"]),    4),
        "test_micro_f1"    : round(float(m["micro_f1"]),    4),
        "test_weighted_f1" : round(float(m["weighted_f1"]), 4),
        "per_class_f1"     : {
            cls: round(float(s), 4)
            for cls, s in zip(name_list, per_cls_f1)
        },
    }

# 1. SVM (HOG/SIFT features)
def evaluate_svm():
    model_path = MODELS_DIR / "svm_model.pkl"
    le_path    = MODELS_DIR / "svm_label_encoder.pkl"
    if not model_path.exists():
        log.warning("SVM model not found — skipping.")
        return None

    log.info("\n" + "="*50)
    log.info("Evaluating SVM")

    from features import load_features

    pipeline = pickle.load(open(model_path, "rb"))
    le = pickle.load(open(le_path,    "rb"))

    X_test, y_test = load_features(str(FEATURES_DIR), "test", svm_param)
    preds = le.inverse_transform(pipeline.predict(X_test))

    all_classes    = sorted(le.classes_)
    m = compute_metrics(y_test, preds, all_classes, all_classes)

    log.info(f"Macro F1 : {m['macro_f1']:.4f}")
    log.info(f"Micro F1 : {m['micro_f1']:.4f}")
    log.info(f"Weighted F1 : {m['weighted_f1']:.4f}")
    log.info(f"\n{m['report']}")

    cm = confusion_matrix(y_test, preds, labels=all_classes)
    plot_confusion_matrix(cm, all_classes,
                          PLOTS_DIR / "confusion_svm.png", "SVM", m["macro_f1"])
    save_report(m["macro_f1"], m["micro_f1"], m["weighted_f1"],
                m["report"], PLOTS_DIR / "classification_report_svm.txt")

    return make_result_dict(m, all_classes, m["per_cls_f1"])


# 2. MLP (HOG/SIFT features)
def evaluate_mlp():
    model_path = MODELS_DIR / "mlp_model.pkl"
    le_path = MODELS_DIR / "mlp_label_encoder.pkl"
    if not model_path.exists():
        log.warning("MLP model not found — skipping.")
        return None

    log.info("\n" + "="*50)
    log.info("Evaluating MLP")

    from features import load_features

    pipeline = pickle.load(open(model_path, "rb"))
    le = pickle.load(open(le_path,    "rb"))

    X_test, y_test = load_features(str(FEATURES_DIR), "test", mlp_param)
    preds = le.inverse_transform(pipeline.predict(X_test))

    all_classes = sorted(le.classes_)
    m = compute_metrics(y_test, preds, all_classes, all_classes)

    log.info(f"Macro F1 : {m['macro_f1']:.4f}")
    log.info(f"Micro F1    : {m['micro_f1']:.4f}")
    log.info(f"Weighted F1 : {m['weighted_f1']:.4f}")
    log.info(f"\n{m['report']}")

    cm = confusion_matrix(y_test, preds, labels=all_classes)
    plot_confusion_matrix(cm, all_classes,
                          PLOTS_DIR / "confusion_mlp.png", "MLP", m["macro_f1"])
    save_report(m["macro_f1"], m["micro_f1"], m["weighted_f1"],
                m["report"], PLOTS_DIR / "classification_report_mlp.txt")

    return make_result_dict(m, all_classes, m["per_cls_f1"])


# 3. CNN + SVM (intermediate MobileNet features)
def evaluate_cnn_svm(class_to_idx, idx_to_class, num_classes):
    model_path = MODELS_DIR / "cnn_svm.pkl"
    if not model_path.exists():
        log.warning("CNN+SVM model not found — skipping.")
        return None

    log.info("\n" + "="*50)
    log.info("Evaluating CNN + SVM")

    artifact = pickle.load(open(model_path, "rb"))
    svm, scaler, pca = artifact["model"], artifact["scaler"], artifact["pca"]

    # ── Use the class map saved in the model, not from test folder ──
    # The test folder may be missing classes the model was trained on,
    # causing KeyError when mapping prediction indices to names.
    model_class_to_idx = artifact["class_to_idx"]   # {class_name: int}
    model_idx_to_class = artifact["idx_to_class"]    # {int: class_name}

    extractor = IntermediateExtractor(layer_idx=14).to(DEVICE).eval()
    for p in extractor.parameters():
        p.requires_grad = False

    ds = datasets.ImageFolder(str(TEST_DIR), transform=eval_transform)
    loader = DataLoader(ds, batch_size=cnn_param["batch_size"], shuffle=False,
                        num_workers=cnn_param.get("num_workers", 0),
                        pin_memory=True)

    feats, y_test = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            feats.append(extractor(imgs.to(DEVICE)).cpu().numpy())
            for l in lbls.numpy():
                cls_name = ds.classes[l]
                if cls_name in model_class_to_idx:
                    y_test.append(model_class_to_idx[cls_name])

    X     = np.vstack(feats)
    y_test = np.array(y_test)
    X_sc  = scaler.transform(X)
    X_pca = pca.transform(X_sc) if pca is not None else X_sc
    preds = svm.predict(X_pca)

    present_labels = sorted(set(y_test.tolist()) | set(preds.tolist()))
    present_names  = [model_idx_to_class[i] for i in present_labels]
    m = compute_metrics(y_test, preds, present_labels, present_names)

    log.info(f"Macro F1    : {m['macro_f1']:.4f}")
    log.info(f"Micro F1    : {m['micro_f1']:.4f}")
    log.info(f"Weighted F1 : {m['weighted_f1']:.4f}")
    log.info(f"\n{m['report']}")

    cm = confusion_matrix(y_test, preds, labels=present_labels)
    plot_confusion_matrix(cm, present_names,
                          PLOTS_DIR / "confusion_cnn_svm.png",
                          "CNN + SVM", m["macro_f1"])
    save_report(m["macro_f1"], m["micro_f1"], m["weighted_f1"],
                m["report"], PLOTS_DIR / "classification_report_cnn_svm.txt")

    return make_result_dict(m, present_names, m["per_cls_f1"])

# 4. MobileNet fine-tuned
def evaluate_mobilenet(class_to_idx, idx_to_class, num_classes):
    model_path = MODELS_DIR / "mobilenet_best.pt"
    if not model_path.exists():
        log.warning("MobileNet model not found — skipping.")
        return None

    log.info("\n" + "="*50)
    log.info("Evaluating MobileNetV2 fine-tuned")

    ckpt = torch.load(model_path, map_location=DEVICE)

    # ── Use the class map saved in the checkpoint ──
    model_class_to_idx = ckpt["class_to_idx"]   # {class_name: int}
    model_idx_to_class = ckpt["idx_to_class"]    # {int: class_name}
    model_num_classes  = ckpt["num_classes"]

    model = build_mobilenet_head(model_num_classes, mob_param.get("dropout", 0.5))
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE).eval()
    log.info(f"Checkpoint epoch {ckpt['epoch']} | val F1={ckpt['val_f1']:.4f}")

    ds = datasets.ImageFolder(str(TEST_DIR), transform=eval_transform)
    loader = DataLoader(ds, batch_size=mob_param["batch_size"], shuffle=False,
                        num_workers=mob_param.get("num_workers", 0),
                        pin_memory=True)

    preds_all, y_test = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            preds_all.extend(model(imgs.to(DEVICE)).argmax(1).cpu().numpy())
            for l in lbls.numpy():
                cls_name = ds.classes[l]
                if cls_name in model_class_to_idx:
                    y_test.append(model_class_to_idx[cls_name])

    y_test = np.array(y_test)
    preds  = np.array(preds_all)

    present_labels = sorted(set(y_test.tolist()) | set(preds.tolist()))
    present_names  = [model_idx_to_class[i] for i in present_labels]
    m = compute_metrics(y_test, preds, present_labels, present_names)

    log.info(f"Macro F1    : {m['macro_f1']:.4f}")
    log.info(f"Micro F1    : {m['micro_f1']:.4f}")
    log.info(f"Weighted F1 : {m['weighted_f1']:.4f}")
    log.info(f"\n{m['report']}")

    cm = confusion_matrix(y_test, preds, labels=present_labels)
    plot_confusion_matrix(cm, present_names,
                          PLOTS_DIR / "confusion_mobilenet.png",
                          "MobileNetV2 Fine-tuned", m["macro_f1"])
    save_report(m["macro_f1"], m["micro_f1"], m["weighted_f1"],
                m["report"], PLOTS_DIR / "classification_report_mobilenet.txt")

    result = make_result_dict(m, present_names, m["per_cls_f1"])
    result["val_macro_f1"] = round(float(ckpt["val_f1"]), 4)
    return result

# 5. YOLO
def evaluate_yolo():
    model_path = MODELS_DIR / "yolo_best.pt"
    if not model_path.exists():
        log.warning("YOLO model not found — skipping.")
        return None

    log.info("\n" + "="*50)
    log.info("Evaluating YOLO")

    try:
        from ultralytics import YOLO
    except ImportError:
        log.warning("ultralytics not installed — skipping YOLO evaluation.")
        return None

    model        = YOLO(str(model_path))
    yolo_classes = model.names                         

    # Build alphabetical global map (consistent with all other models)
    all_class_names  = sorted(yolo_classes.values())
    global_class_map = {name: i for i, name in enumerate(all_class_names)}

    # YOLO internal index -> global index
    yolo_to_global = {
        yolo_idx: global_class_map[name]
        for yolo_idx, name in yolo_classes.items()
        if name in global_class_map
    }

    preds_all, y_test = [], []

    for class_name in all_class_names:
        class_dir = TEST_DIR / class_name
        if not class_dir.exists():
            log.warning(f"  Test dir missing for: {class_name}")
            continue
        true_label = global_class_map[class_name]

        images = (list(class_dir.glob("*.jpg")) +
                  list(class_dir.glob("*.jpeg")) +
                  list(class_dir.glob("*.png")))

        # Batch predict for speed
        BATCH = 32
        for i in range(0, len(images), BATCH):
            batch   = [str(p) for p in images[i: i + BATCH]]
            results = model.predict(batch, verbose=False,
                                    device=yolo_param["device"])
            for result in results:
                if result.probs is None:
                    preds_all.append(0)
                else:
                    yolo_pred   = int(result.probs.top1)
                    global_pred = yolo_to_global.get(yolo_pred, 0)
                    preds_all.append(global_pred)
                y_test.append(true_label)

    y_test = np.array(y_test)
    preds  = np.array(preds_all)

    present_labels = sorted(set(y_test.tolist()) | set(preds.tolist()))
    present_names  = [all_class_names[i] for i in present_labels]
    m = compute_metrics(y_test, preds, present_labels, present_names)

    log.info(f"Macro F1 : {m['macro_f1']:.4f}")
    log.info(f"Micro F1 : {m['micro_f1']:.4f}")
    log.info(f"Weighted F1 : {m['weighted_f1']:.4f}")
    log.info(f"\n{m['report']}")

    cm = confusion_matrix(y_test, preds, labels=present_labels)
    plot_confusion_matrix(cm, present_names,
                          PLOTS_DIR / "confusion_yolo.png",
                          "YOLOv8 Classification", m["macro_f1"])
    save_report(m["macro_f1"], m["micro_f1"], m["weighted_f1"],
                m["report"], PLOTS_DIR / "classification_report_yolo.txt")

    return make_result_dict(m, present_names, m["per_cls_f1"])


# Summary plots
def plot_f1_comparison(results, save_path):
    names  = list(results.keys())
    scores = [results[n]["test_macro_f1"] for n in names]
    colors = ["#4575b4" if s == max(scores) else "#91bfdb" for s in scores]

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.8), 5))
    bars = ax.bar(names, scores, color=colors, edgecolor="white", width=0.55)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1", fontsize=10)
    ax.set_title("Model Comparison — Test Set Macro F1", fontsize=12)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                score + 0.012, f"{score:.4f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved -> {save_path}")


def plot_per_class_f1(per_class_scores, save_path):
    model_names = list(per_class_scores.keys())
    all_classes = sorted(set(
        cls for scores in per_class_scores.values() for cls in scores
    ))
    x      = np.arange(len(all_classes))
    width  = 0.8 / max(len(model_names), 1)
    colors = ["#4575b4", "#d73027", "#1a9850", "#984ea3", "#ff7f00"]

    fig, ax = plt.subplots(figsize=(max(14, len(all_classes) * 0.8), 6))
    for i, (name, scores) in enumerate(per_class_scores.items()):
        vals = [scores.get(cls, 0.0) for cls in all_classes]
        ax.bar(x + i * width, vals, width,
               label=name, color=colors[i % len(colors)], alpha=0.85)

    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(all_classes, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("F1 Score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class F1 Score — Test Set (All Models)", fontsize=12)
    ax.legend(fontsize=8, loc="upper right")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved -> {save_path}")


# Main
class_to_idx, idx_to_class, num_classes = get_class_map()
log.info(f"Test classes : {num_classes}")

all_results = {}

for name, fn, kwargs in [
    ("SVM",       evaluate_svm,       {}),
    ("MLP",       evaluate_mlp,       {}),
    ("CNN+SVM",   evaluate_cnn_svm,   {"class_to_idx": class_to_idx,
                                       "idx_to_class": idx_to_class,
                                       "num_classes"  : num_classes}),
    ("MobileNet", evaluate_mobilenet, {"class_to_idx": class_to_idx,
                                       "idx_to_class": idx_to_class,
                                       "num_classes"  : num_classes}),
    ("YOLO",      evaluate_yolo,      {}),
]:
    result = fn(**kwargs)
    if result:
        all_results[name] = result

if not all_results:
    log.error("No models were evaluated. Check that model files exist.")
    raise SystemExit(1)

#  Summary table 
print(f'\n{"="*65}')
print(f'  FINAL TEST SET EVALUATION SUMMARY')
print(f'{"="*65}')
print(f'  {"Model":<15} | {"Macro F1":>9} | {"Micro F1":>9} | {"Weighted F1":>11}')
print(f'  {"-"*57}')
for name, r in all_results.items():
    print(f'  {name:<15} | {r["test_macro_f1"]:>9.4f} | '
          f'{r["test_micro_f1"]:>9.4f} | {r["test_weighted_f1"]:>11.4f}')
print(f'{"="*65}\n')

best_model = max(all_results.items(), key=lambda x: x[1]["test_macro_f1"])
log.info(f"Best model    : {best_model[0]}")
log.info(f"Best Macro F1 : {best_model[1]['test_macro_f1']:.4f}")

#  metrics/test_metrics.json -> dvc metrics show 
test_metrics = {
    "best_model"         : best_model[0],
    "best_test_macro_f1" : best_model[1]["test_macro_f1"],
    "models"             : all_results,
}
with open(METRICS_DIR / "test_metrics.json", "w") as f:
    json.dump(test_metrics, f, indent=2)
log.info("Metrics -> metrics/test_metrics.json")

#  metrics/plots/f1_per_class.json -> dvc plots show 
f1_plot_rows = [
    {"class": cls, "model": model_name, "f1_score": score}
    for model_name, r in all_results.items()
    for cls, score in r["per_class_f1"].items()
]
with open(PLOTS_DIR / "f1_per_class.json", "w") as f:
    json.dump(f1_plot_rows, f, indent=2)
log.info("DVC plots -> metrics/plots/f1_per_class.json")

#  Visual plots 
plot_f1_comparison(all_results, PLOTS_DIR / "f1_comparison.png")
plot_per_class_f1(
    {name: r["per_class_f1"] for name, r in all_results.items()},
    PLOTS_DIR / "per_class_f1_comparison.png"
)

log.info("\n Evaluation complete.")
log.info("  dvc metrics show")
log.info("  dvc plots show metrics/plots/f1_per_class.json")