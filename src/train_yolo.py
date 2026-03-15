from ultralytics import YOLO
import torch
from pathlib import Path
import json, logging, yaml
import numpy as np
from sklearn.metrics import f1_score as sk_f1

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

with open("config.yaml") as f:
    config = yaml.safe_load(f)

params      = config["params"]
yolo_params = config["train_yolo"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR  = Path("models")
SPLITS_DIR  = Path(config["data"]["splits_dir_path"])
METRICS_DIR = Path("metrics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(yolo_params["seed"])
np.random.seed(yolo_params["seed"])

BEST_PT = OUTPUT_DIR / "yolo_best.pt"

if BEST_PT.exists():
    logging.info(f"Found existing weights at {BEST_PT} — skipping training")
    model = YOLO(str(BEST_PT))

else:
    logging.info("No pre-trained weights found — training from scratch on CPU")
    logging.warning("This will be slow without GPU. Consider copying yolo_best.pt from Kaggle.")

    model = YOLO(yolo_params["backbone"])
    results = model.train(
        data        = str(SPLITS_DIR),
        epochs      = yolo_params["epochs"],
        imgsz       = yolo_params["imgsz"],
        batch       = yolo_params["batch"],
        lr0         = yolo_params["lr0"],
        lrf         = yolo_params["lrf"],
        dropout     = yolo_params["dropout"],
        patience    = yolo_params["patience"],
        workers     = yolo_params["workers"],               # 0 workers on CPU
        device      = DEVICE,
        project     = str(OUTPUT_DIR / "yolo_runs"),
        name        = yolo_params["name"],
        exist_ok    = yolo_params["exist_ok"],
        verbose     = yolo_params["verbose"],
        seed        = yolo_params["seed"],
        hsv_h       = yolo_params["hsv_h"],
        hsv_s       = yolo_params["hsv_s"],
        hsv_v       = yolo_params["hsv_v"],
        degrees     = yolo_params["degrees"],
        fliplr      = yolo_params["fliplr"],
        flipud      = yolo_params["flipud"],
        translate   = yolo_params["translate"],
        scale       = yolo_params["scale"],
        mosaic      = yolo_params["mosaic"],
        mixup       = yolo_params["mixup"],
        auto_augment= False,
        erasing     = 0.0,
    )
    logging.info(f"Training complete — {results.save_dir}")

    # Copy best weights to models/ root for DVC tracking
    import shutil
    trained_best = "runs/classify/models/yolo_runs/yolov8s_cattle/weights/best.pt" # always hardcoded
    shutil.copy(trained_best, BEST_PT)
    model = YOLO(str(BEST_PT))

# Validation inference 
yolo_classes = model.names
class_names  = [yolo_classes[i] for i in range(len(yolo_classes))]
NUM_CLASSES  = len(class_names)
logging.info(f"Classes ({NUM_CLASSES}): {class_names}")

all_preds, all_labels = [], []

for class_idx, class_name in yolo_classes.items():
    class_dir = SPLITS_DIR / "val" / class_name
    if not class_dir.exists():
        logging.warning(f"Val dir missing: {class_name}")
        continue

    images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpeg"))
    for img_path in images:
        result = model.predict(str(img_path), verbose=False, device=yolo_params["device"])[0]
        if result.probs is None:
            continue
        all_preds.append(int(result.probs.top1))
        all_labels.append(class_idx)

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

val_f1_macro  = sk_f1(all_labels, all_preds, average="macro", zero_division=0)
val_f1_micro  = sk_f1(all_labels, all_preds, average="micro", zero_division=0)
val_acc = float(np.mean(all_preds == all_labels))

logging.info(f"Val Macro F1 : {val_f1_macro:.4f}")
logging.info(f"Val Micro F1 : {val_f1_micro:.4f}")
logging.info(f"Val Accuracy : {val_acc:.4f}")

metrics = {
    "macro_f1"   : round(val_f1_macro, 4),
    "micro_f1"   : round(val_f1_micro, 4),
    "accuracy"   : round(val_acc, 4),
    "num_classes": NUM_CLASSES,
    "samples"    : int(len(all_labels)),
    "device"     : yolo_params["device"],
    "weights"    : str(BEST_PT)
}

with open(METRICS_DIR / "yolo_val_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

logging.info("Metrics saved metrics/yolo_val_metrics.json")


