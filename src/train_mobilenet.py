# Assisted by Claude AI

import json, yaml
import pickle
import logging
import numpy as np
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import f1_score, classification_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
# CONFIG = {
#     "train_dir"      : "/kaggle/input/datasets/deveshppawar/cnn-model-v3/data/splits/train",
#     "val_dir"        : "/kaggle/input/datasets/deveshppawar/cnn-model-v3/data/splits/val",
#     "model_out"      : "/kaggle/working/models/mobilenet_best.pt",
#     "img_size"       : 224,
#     "batch_size"     : 16,
#     "seed"           : 42,
#     "dropout"        : 0.5,
#     # Phase 1 — head only
#     "phase1_epochs"  : 15,
#     "phase1_lr"      : 1e-3,
#     # Phase 2 — unfreeze last N backbone layers
#     "phase2_epochs"  : 35,
#     "phase2_lr_head" : 3e-4,
#     "phase2_lr_back" : 1e-5,
#     "unfreeze_layers": 5,
#     "weight_decay"   : 1e-3,
#     "patience"       : 10,
#     "focal_gamma"    : 2.0,
#     "label_smoothing": 0.1,
# }
with open("config.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)
mobile_net_params = CONFIG["train_mobilenet"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = mobile_net_params["seed"]
data_cfg = CONFIG["data"]
train_dir = Path(data_cfg["splits_dir_path"]) / "train"
val_dir   = Path(data_cfg["splits_dir_path"]) / "val"
model_out = Path(data_cfg["models_dir_path"]) / "mobilenet_best.pt"
torch.manual_seed(SEED)
np.random.seed(SEED)
g = torch.Generator()
g.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha   # per-class weight tensor [C]
        self.gamma = gamma
        self.label_smoothing = label_smoothing


    def forward(self, logits, targets):
        ce   = nn.functional.cross_entropy(
            logits, targets, weight=self.alpha,label_smoothing = self.label_smoothing, reduction="none"
        )
        p_t  = torch.exp(-ce)
        loss = (1 - p_t) ** self.gamma * ce
        return loss.mean()


def build_model(num_classes, dropout):
    model    = models.mobilenet_v2(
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


def freeze_backbone(model):
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_n(model, n):
    layers = list(model.features.children())
    for layer in layers[-n:]:
        for p in layer.parameters():
            p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"  Trainable params: {trainable:,}")


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    loss_sum, preds_all, labels_all = 0.0, [], []

    with torch.set_grad_enabled(is_train):
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            out  = model(imgs)
            loss = criterion(out, lbls)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum   += loss.item() * imgs.size(0)
            preds_all.extend(out.argmax(1).cpu().numpy())
            labels_all.extend(lbls.cpu().numpy())

    f1 = f1_score(labels_all, preds_all, average="macro", zero_division=0)
    return loss_sum / len(loader.dataset), f1


log.info(f"Device: {DEVICE}")

IMG_SIZE = mobile_net_params["img_size"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=20),
    transforms.RandomPerspective(distortion_scale=0.3, p=0.3),
    transforms.ColorJitter(brightness=0.4, contrast=0.4,
                           saturation=0.3, hue=0.08),
    transforms.RandomAutocontrast(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Datasets
train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
val_ds   = datasets.ImageFolder(val_dir, transform=eval_transform)

NUM_CLASSES  = len(train_ds.classes)
class_to_idx = {cls: i for i, cls in enumerate(sorted(train_ds.classes))}
idx_to_class = {i: cls for cls, i in class_to_idx.items()}

log.info(f"Classes : {NUM_CLASSES}")
log.info(f"Train images: {len(train_ds)}")
log.info(f"Val images: {len(val_ds)}")

# WeightedRandomSampler — oversamples minority classes per batch
label_counts  = Counter(train_ds.targets)
total_samples = len(train_ds)
class_weights = {
    c: total_samples / (NUM_CLASSES * cnt)
    for c, cnt in label_counts.items()
}
sample_w = [class_weights[l] for l in train_ds.targets]
sampler  = WeightedRandomSampler(sample_w, len(sample_w), replacement=True)

weight_tensor = torch.tensor(
    [class_weights[train_ds.class_to_idx[train_ds.classes[i]]]
     for i in range(NUM_CLASSES)],
    dtype=torch.float
).to(DEVICE)

train_loader = DataLoader(train_ds, batch_size=mobile_net_params["batch_size"],
                          sampler=sampler, num_workers=mobile_net_params["num_workers"], pin_memory=True, generator=g)
val_loader = DataLoader(val_ds, batch_size=mobile_net_params["batch_size"],
                          shuffle=False, num_workers=mobile_net_params["num_workers"], pin_memory=True)

# Build model
model = build_model(NUM_CLASSES, mobile_net_params["dropout"]).to(DEVICE)
criterion = FocalLoss(alpha=weight_tensor, gamma=mobile_net_params["focal_gamma"], label_smoothing = mobile_net_params["label_smoothing"])

MODEL_PATH = Path(model_out)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
best_val_f1 = 0.0
best_epoch = 0
patience_count = 0
history = {"train_f1": [], "val_f1": [], "phase": []}
global_epoch = 0

# Phase 1: head only 
log.info(f"Phase 1 — head only ({mobile_net_params['phase1_epochs']} epochs)")
freeze_backbone(model)

opt1 = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=float(mobile_net_params["phase1_lr"]), weight_decay=float(mobile_net_params["weight_decay"])
)
sch1 = optim.lr_scheduler.CosineAnnealingLR(
    opt1, T_max=mobile_net_params["phase1_epochs"], eta_min=1e-6
)

print(f'\n{"Ep":>4} | {"Train F1":>9} | {"Val F1":>8} | {"Best":>4}')
print("-" * 35)

for ep in range(1, mobile_net_params["phase1_epochs"] + 1):
    global_epoch += 1
    t_loss, t_f1 = run_epoch(model, train_loader, criterion, opt1)
    v_loss, v_f1 = run_epoch(model, val_loader,   criterion)
    sch1.step()

    history["train_f1"].append(t_f1)
    history["val_f1"].append(v_f1)
    history["phase"].append(1)

    is_best = v_f1 > best_val_f1
    if is_best:
        best_val_f1, best_epoch, patience_count = v_f1, global_epoch, 0
        torch.save({
            "model_state_dict": model.state_dict(),
            "val_f1" : v_f1,
            "epoch" : global_epoch,
            "class_to_idx" : class_to_idx,
            "idx_to_class" : idx_to_class,
            "num_classes" : NUM_CLASSES,
            "config" : mobile_net_params,
        }, MODEL_PATH)
    else:
        patience_count += 1

    flag = " OK" if is_best else ""
    print(f"{global_epoch:4d} | {t_f1:9.4f} | {v_f1:8.4f} |{flag}")

    if patience_count >= mobile_net_params["patience"]:
        log.info(f"Early stopping at epoch {global_epoch}.")
        patience_count = 0
        break

log.info(f"Phase 1 done. Best val F1: {best_val_f1:.4f}")

# Phase 2: unfreeze last N backbone layers 
log.info(f"Phase 2 — unfreeze last {mobile_net_params['unfreeze_layers']} layers "
         f"({mobile_net_params['phase2_epochs']} epochs)")

# Load best phase-1 weights before unfreezing
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
unfreeze_last_n(model, mobile_net_params["unfreeze_layers"])

opt2 = optim.AdamW([
    {"params": [p for p in model.features.parameters() if p.requires_grad],
     "lr": float(mobile_net_params["phase2_lr_back"])},
    {"params": model.classifier.parameters(),
     "lr": float(mobile_net_params["phase2_lr_head"])},
], weight_decay=float(mobile_net_params["weight_decay"]))
sch2 = optim.lr_scheduler.CosineAnnealingLR(
    opt2, T_max=mobile_net_params["phase2_epochs"], eta_min=1e-7
)

print(f'\n{"Ep":>4} | {"Train F1":>9} | {"Val F1":>8} | {"Best":>4}')
print("-" * 35)

for ep in range(1, mobile_net_params["phase2_epochs"] + 1):
    global_epoch += 1
    t_loss, t_f1 = run_epoch(model, train_loader, criterion, opt2)
    v_loss, v_f1 = run_epoch(model, val_loader,   criterion)
    sch2.step()

    history["train_f1"].append(t_f1)
    history["val_f1"].append(v_f1)
    history["phase"].append(2)

    is_best = v_f1 > best_val_f1
    if is_best:
        best_val_f1, best_epoch, patience_count = v_f1, global_epoch, 0
        torch.save({
            "model_state_dict": model.state_dict(),
            "val_f1"          : v_f1,
            "epoch"           : global_epoch,
            "class_to_idx"    : class_to_idx,
            "idx_to_class"    : idx_to_class,
            "num_classes"     : NUM_CLASSES,
            "config"          : mobile_net_params,
        }, MODEL_PATH)
    else:
        patience_count += 1

    flag = " OK" if is_best else ""
    print(f"{global_epoch:4d} | {t_f1:9.4f} | {v_f1:8.4f} |{flag}")

    if patience_count >= mobile_net_params["patience"]:
        log.info(f"Early stopping at epoch {global_epoch}.")
        break

# Final val report 
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

log.info(f"\nLoaded best checkpoint — epoch {ckpt['epoch']} | "
         f"val F1={ckpt['val_f1']:.4f}")

preds_all, labels_all = [], []
with torch.no_grad():
    for imgs, lbls in val_loader:
        out = model(imgs.to(DEVICE))
        preds_all.extend(out.argmax(1).cpu().numpy())
        labels_all.extend(lbls.numpy())

macro_f1    = f1_score(labels_all, preds_all, average="macro", zero_division=0)
micro_f1 = f1_score(labels_all, preds_all, average="micro", zero_division=0)

present_labels = sorted(set(labels_all) | set(preds_all))
present_names  = [idx_to_class[i] for i in present_labels]
per_cls_f1     = f1_score(
    labels_all, preds_all,
    labels=present_labels, average=None, zero_division=0
)

print(f'\n{"="*55}')
print(f'  VAL RESULTS — MobileNetV2 Fine-tuned')
print(f'  Macro F1    : {macro_f1:.4f}')
print(f'  Micro F1 : {micro_f1:.4f}')
print(f'  Best epoch  : {best_epoch}')
print(f'{"="*55}\n')

   
report = classification_report(
    labels_all, preds_all,
    labels  = present_labels,
    target_names= present_names,
    zero_division=0
)
log.info("Classification Report ")
log.info(report)

# Save metrics
Path("metrics").mkdir(exist_ok=True)
metrics = {
    "val_macro_f1": round(macro_f1, 4),
    "val_micro_f1": round(micro_f1, 4),
    "best_epoch": best_epoch,
    "config": mobile_net_params,
}

with open("metrics/mobilenet_val_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
log.info("Metrics saved -> metrics/mobilenet_val_metrics.json")
log.info(f"Model saved   -> {MODEL_PATH}")