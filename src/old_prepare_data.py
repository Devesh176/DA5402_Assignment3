import yaml
from pathlib import Path
import os, cv2, json, shutil
from dotenv import load_dotenv
import logging
from inference import get_roboflow_model
from sklearn.model_selection import train_test_split

load_dotenv()
logging.basicConfig(level=logging.INFO)

# load configuration
def load_config(file="config.yaml"):
    try:
        with open(file, "r") as f:
            config = yaml.safe_load(f)
            print("Loaded configuration")
        return config
    except Exception as e:
        print("Encountered an error while loading the config file:", e)
        return None 
config = load_config()
params = config["params"]


logging.info("Loading the model...")
try:
    model = get_roboflow_model(
        model_id="cattle-muzzle-dataset/3",
        api_key=os.getenv("ROBOFLOW_API_KEY")  
    )
    logging.info("Successfully loaded the model")
except Exception as e:
    logging.info(f"While loading the roboflow model encountered error: {e} ")
    raise SystemExit(1)

stats = {"total": 0, "detected": 0, "failed": 0, "failed_files": []}
exts = ('*.png', '*.jpg', '*.jpeg')

# helper function to recursively load images
def load_all_images(directory):
    imgs = set()

    for ext in exts:
        for img_path in directory.glob(ext):
            # stats["total"] += 1
            imgs.add(img_path)

    for path in directory.glob("*"):
        if path.is_dir():
            imgs.update(load_all_images(path))

    return imgs


for class_dir in Path(config["data"]["raw_dir_path"]).iterdir():
    
    if not class_dir.is_dir():
        continue
    logging.info(f"Processing the class: {class_dir}")
    imgs = load_all_images(class_dir)
    stats["total"] += len(imgs)
    for img_path in imgs:
        result = model.infer(str(img_path))[0]
       
        if result.predictions:
            top_conf = result.predictions[0].confidence
            logging.info(f"CONF {top_conf:.3f} | {img_path.name}")
        else:
            logging.info(f"CONF None (no predictions) | {img_path.name}")
        if result.predictions and result.predictions[0].confidence >= params["min_detection_confidence"]:
            p = result.predictions[0]
            img = cv2.imread(str(img_path))
            if img is None:
                logging.warning(f"Could not read: {img_path}")
                stats["failed"] += 1
                stats["failed_files"].append(str(img_path))
                continue

            h, w = img.shape[:2]
            p = result.predictions[0]

            x1 = max(0, int(p.x - p.width / 2))
            y1 = max(0, int(p.y - p.height / 2))
            x2 = min(w, int(p.x + p.width / 2))   # clamp to width
            y2 = min(h, int(p.y + p.height / 2))  # clamp to height

            # This guard catches exactly what happened with Brindawan_75_b.jpeg
            if x2 <= x1 or y2 <= y1:
                logging.warning(f"Degenerate box, skipping: {img_path} → ({x1},{y1},{x2},{y2})")
                stats["failed"] += 1
                stats["failed_files"].append(str(img_path))
                continue

            cropped = img[y1:y2, x1:x2]
            # resized = cv2.resize(cropped, tuple(params["img_size"]))

            # logging.info(f"Image path: {img_path}")
            # logging.info(f"img shape: {img.shape if img is not None else 'None'}")
            # logging.info(f"Box: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
            # logging.info(f"Cropped shape: {cropped.shape}")
            
            resized = cv2.resize(cropped, tuple(params["img_size"]))
            # save to v1_resized maintaining class structure
            out_path = Path(config["data"]["resized_dir_path"]) / class_dir.name / img_path.name
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), resized)
            stats["detected"] += 1
        else:
            stats["failed"] += 1
            stats["failed_files"].append(str(img_path))
    

# helper function to count images in directory 
def count_images(directory):
    return sum(len(list(directory.glob(f"*{ext}"))) 
               for ext in [".jpg", ".jpeg", ".png"])

valid_classes = [
    d for d in Path(config["data"]["resized_dir_path"]).iterdir()
    if d.is_dir() and count_images(d) >= params["min_images_per_class"]
]

stats["valid_classes"] = len(valid_classes)
stats["dropped_classes"] = []

all_images, all_labels = [], []
for class_dir in valid_classes:
    for img in class_dir.glob("*.jpg"):
        all_images.append(str(img))
        all_labels.append(class_dir.name)

X_train, X_test, y_train, y_test = train_test_split(
    all_images, all_labels,
    test_size=params["test_split"],
    stratify=all_labels,
    random_state=params["seed"]
)

def save_split(image_paths, labels, split_name, splits_dir):
    for img_path, label in zip(image_paths, labels):
        dest = Path(splits_dir) / split_name / label / Path(img_path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(img_path, dest)

save_split(X_train, y_train, "train", config["data"]["splits_dir_path"])
save_split(X_test,  y_test,  "test",  config["data"]["splits_dir_path"])
json.dump(stats, open("metrics/dataset_stats.json", "w"), indent=2)
logging.info(f"Detection rate: {stats['detected']}/{stats['total']}")
logging.info(f"Valid classes after detection: {stats['valid_classes']}")