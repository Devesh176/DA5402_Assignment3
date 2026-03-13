import yaml, os, cv2, json, shutil, logging, re
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)

#  Load config 
def load_config(file="config.yaml"):
    try:
        with open(file, "r") as f:
            config = yaml.safe_load(f)
            logging.info("Loaded configuration")
            return config
    except Exception as e:
        logging.error(f"Failed to load config: {e}")
        raise SystemExit(1)

config   = load_config()
params   = config["params"]
data_cfg = config["data"]

# XML Parser 
def parse_voc_xml(xml_path):
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        obj  = root.find("object")
        if obj is None:
            return None
        bbox = obj.find("bndbox")
        xmin = int(float(bbox.find("xmin").text))
        ymin = int(float(bbox.find("ymin").text))
        xmax = int(float(bbox.find("xmax").text))
        ymax = int(float(bbox.find("ymax").text))
        return xmin, ymin, xmax, ymax
    except Exception as e:
        logging.warning(f"XML parse error {xml_path}: {e}")
        return None

# Session ID extractor
def get_session_id(filename):
    """Groups _a/_b/_c variants of the same photo session.
    Ensures no session leaks across train/val/test splits."""
    stem = Path(filename).stem                  
    return re.sub(r'_[a-zA-Z]$', '', stem)      

# Stats 
stats = {"total": 0, "detected": 0, "failed": 0, "failed_files": [], "no_xml": [], "valid_classes": 0, "dropped_classes": []}

exts= (".jpg", ".jpeg", ".png")
resized_dir = Path(data_cfg["resized_dir_path"])

# Main Processing  
for class_dir in sorted(Path(data_cfg["labeled_dir_path"]).iterdir()):
    if not class_dir.is_dir():
        continue

    for img_path in sorted(class_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue

        stats["total"] += 1
        xml_path = img_path.with_suffix(".xml")

        if not xml_path.exists():
            logging.warning(f"No XML for: {img_path.name}")
            stats["failed"] += 1
            stats["no_xml"].append(str(img_path))
            continue

        bbox = parse_voc_xml(xml_path)
        if bbox is None:
            logging.warning(f"Bad XML for: {img_path.name}")
            stats["failed"] += 1
            stats["failed_files"].append(str(img_path))
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            logging.warning(f"Cannot read image: {img_path.name}")
            stats["failed"] += 1
            stats["failed_files"].append(str(img_path))
            continue

        h, w = img.shape[:2]
        xmin, ymin, xmax, ymax = bbox

        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(w, xmax)
        ymax = min(h, ymax)

        if xmax <= xmin or ymax <= ymin:
            logging.warning(f"Degenerate box in: {img_path.name}")
            stats["failed"] += 1
            stats["failed_files"].append(str(img_path))
            continue

        cropped = img[ymin:ymax, xmin:xmax]
        resized = cv2.resize(cropped, tuple(params["img_size"]))

        out_path = resized_dir / class_dir.name.strip() / img_path.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), resized)
        stats["detected"] += 1

# Filter valid classes after processing 
def count_images(directory):
    return sum(1 for f in directory.iterdir()
               if f.suffix.lower() in exts)

all_class_dirs = [d for d in resized_dir.iterdir() if d.is_dir()]

# Sanity check
valid_classes = []
for d in all_class_dirs:
    count = count_images(d)
    if count >= params["min_images_per_class"]:
        valid_classes.append(d)
    else:
        stats["dropped_classes"].append({"class": d.name, "images": count})
        logging.warning(f"Dropping class '{d.name}' — only {count} images after cropping")

stats["valid_classes"] = len(valid_classes)

# Collect all images and labels 
all_images, all_labels = [], []
for class_dir in valid_classes:
    for img in sorted(class_dir.iterdir()):
        if img.suffix.lower() in exts:
            all_images.append(str(img))
            all_labels.append(class_dir.name.strip())

# Session-aware splitting 
sessions = defaultdict(list)
for img_path, label in zip(all_images, all_labels):
    session_id = get_session_id(Path(img_path).name)
    sessions[session_id].append((img_path, label))

session_ids    = list(sessions.keys())
session_labels = [sessions[s][0][1] for s in session_ids]

logging.info(f"Total unique sessions: {len(session_ids)}")

# Split sessions — not individual images
s_trainval, s_test = train_test_split(
    session_ids,
    test_size=params["test_split"],
    stratify=session_labels,
    random_state=params["seed"]
)

s_train, s_val = train_test_split(
    s_trainval,
    test_size=params["val_split"],
    stratify=[sessions[s][0][1] for s in s_trainval],
    random_state=params["seed"]
)

logging.info(f"Sessions — train: {len(s_train)} | val: {len(s_val)} | test: {len(s_test)}")

# Expand sessions back to individual image paths
def expand_sessions(session_list):
    images, labels = [], []
    for s in session_list:
        for img_path, label in sessions[s]:
            images.append(img_path)
            labels.append(label)
    return images, labels

X_train, y_train = expand_sessions(s_train)
X_val,   y_val   = expand_sessions(s_val)
X_test,  y_test  = expand_sessions(s_test)

logging.info(f"Images — train: {len(X_train)} | val: {len(X_val)} | test: {len(X_test)}")

# Save class names 
class_names = sorted(set(all_labels))
Path(data_cfg["splits_dir_path"]).mkdir(parents=True, exist_ok=True)
with open(Path(data_cfg["splits_dir_path"]) / "class_names.txt", "w") as f:
    f.write("\n".join(class_names))

# Copy files into split folders 
def save_split(image_paths, labels, split_name):
    for img_path, label in zip(image_paths, labels):
        dest = Path(data_cfg["splits_dir_path"]) / split_name / label / Path(img_path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(img_path, dest)

# Clear old splits first to avoid stale files from previous runs
splits_dir = Path(data_cfg["splits_dir_path"])
if splits_dir.exists():
    shutil.rmtree(splits_dir)
    logging.info("Cleared old splits directory")

save_split(X_train, y_train, "train")
save_split(X_val,   y_val,   "val")
save_split(X_test,  y_test,  "test")

# Minority class oversampling — train split only 
# Assisted by Claude AI
import random
import numpy as np
random.seed(params["seed"])
np.random.seed(params["seed"])

def augment_image(img):
    """
    Targeted augmentation for minority class oversampling.
    Keeps augmentations conservative — no distortions that
    alter muzzle texture patterns.
    """
    # Random horizontal flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    # Small rotation only — muzzle patterns are rotation-sensitive
    angle = random.uniform(-20, 20)
    h, w  = img.shape[:2]
    M     = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img   = cv2.warpAffine(img, M, (w, h),
                            borderMode=cv2.BORDER_REFLECT)

    # Brightness and contrast jitter
    alpha = 1.0 + random.uniform(-0.25, 0.25)   # contrast
    beta  = random.uniform(-30, 30)              # brightness
    img   = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # Gaussian noise — simulates different camera conditions
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img

def oversample_minority_classes(splits_dir, params, exts):
    """
    For each class in train/ with fewer than oversample_threshold images,
    generate augmented copies until reaching oversample_target.
    Only operates on train/ — val/ and test/ are never touched.
    """
    threshold = params["oversample_threshold"]
    target    = params["oversample_target"]
    train_dir = Path(splits_dir) / "train"

    oversample_stats = {}

    for class_dir in sorted(train_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        existing = [
            f for f in class_dir.iterdir()
            if f.suffix.lower() in exts
        ]
        count = len(existing)

        if count >= threshold:
            continue    # class has enough images — skip

        needed = target - count
        logging.info(
            f"Oversampling '{class_dir.name}': "
            f"{count} → {target} (+{needed} augmented)"
        )

        generated = 0
        # Cycle through existing images repeatedly if needed
        while generated < needed:
            src_path = existing[generated % len(existing)]
            img      = cv2.imread(str(src_path))

            if img is None:
                generated += 1
                continue

            aug      = augment_image(img)
            aug_name = f"os_{generated:04d}_{src_path.name}"
            cv2.imwrite(str(class_dir / aug_name), aug)
            generated += 1

        oversample_stats[class_dir.name] = {
            "original" : count,
            "generated": needed,
            "total"    : target
        }

    return oversample_stats

# Run oversampling 
logging.info("Starting minority class oversampling on train split...")
oversample_stats = oversample_minority_classes(
    data_cfg["splits_dir_path"],
    params,
    exts
)
logging.info(f"Oversampling complete: {len(oversample_stats)} classes augmented")

# Verify final train class distribution 
train_dir = Path(data_cfg["splits_dir_path"]) / "train"
final_distribution = {}
for class_dir in sorted(train_dir.iterdir()):
    if class_dir.is_dir():
        count = sum(
            1 for f in class_dir.iterdir()
            if f.suffix.lower() in exts
        )
        final_distribution[class_dir.name] = count

logging.info("Final train distribution after oversampling:")
for cls, count in sorted(final_distribution.items(),
                          key=lambda x: x[1]):
    marker = " ← oversampled" if cls in oversample_stats else ""
    logging.info(f"  {cls:<20} {count:>4}{marker}")


# Save manifest 
manifest = {
    "train": [{"path": p, "label": l} for p, l in zip(X_train, y_train)],
    "val":   [{"path": p, "label": l} for p, l in zip(X_val,   y_val)],    
    "test":  [{"path": p, "label": l} for p, l in zip(X_test,  y_test)]
}
with open(splits_dir / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

# Save metrics 
Path("metrics").mkdir(exist_ok=True)
stats["train_samples"] = len(X_train)
stats["val_samples"] = len(X_val)
stats["test_samples"] = len(X_test)
stats["num_classes"] = len(class_names)
stats["total_sessions"] = len(session_ids)
stats["train_sessions"] = len(s_train)
stats["val_sessions"] = len(s_val)
stats["test_sessions"] = len(s_test)
stats["oversample_stats"] = oversample_stats
stats["final_train_distribution"] = final_distribution
stats["train_samples_after_os"] = sum(final_distribution.values())

json.dump(stats, open("metrics/dataset_stats.json", "w"), indent=2)

# Updated logging
logging.info(f"Processing rate : {stats['detected']}/{stats['total']}")
logging.info(f"Valid classes : {stats['valid_classes']}")
logging.info(f"Train (original) : {stats['train_samples']}")
logging.info(f"Train (after OS) : {stats['train_samples_after_os']}")
logging.info(f"Val samples : {stats['val_samples']}")
logging.info(f"Test samples : {stats['test_samples']}")
logging.info(f"Classes oversampled: {len(oversample_stats)}")
