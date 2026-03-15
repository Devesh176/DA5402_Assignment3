import yaml, cv2, json, logging, shutil
import numpy as np
from pathlib import Path
from skimage.feature import hog
from skimage import color
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
import pickle

logging.basicConfig(level=logging.INFO)

# Config 
def load_config(file="config.yaml"):
    try:
        with open(file, "r") as f:
            config = yaml.safe_load(f)
            logging.info("Loaded configuration")
            return config
    except Exception as e:
        logging.error(f"Failed to load config: {e}")
        raise SystemExit(1)

config = load_config()
params = config["params"]
data_cfg = config["data"]
exts = (".jpg", ".jpeg", ".png")
splits_dir  = Path(data_cfg["splits_dir_path"])
features_dir = Path(data_cfg["features_dir_path"])
aug_dir = Path(data_cfg["augmented_dir_path"])
# features_dir.mkdir(parents=True, exist_ok=True)

# helper function to load files
def load_split(split_name):
    imgs, labels = [], []
    split_path = splits_dir / split_name
    for class_dir in sorted(split_path.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                logging.warning(f"Cannot read: {img_path}")
                continue
            imgs.append(img)
            labels.append(class_dir.name.strip())
    return imgs, labels

logging.info("Loading train and test splits...")
train_images, train_labels = load_split("train")
test_images, test_labels = load_split("test")
val_images, val_labels = load_split("val")
logging.info(f"Train: {len(train_images)} | Val : {len(val_images)} | Test: {len(test_images)}")


# HOG FEATURES
logging.info("Extracting HOG features.")
# Helper function to convert into grayscale, extract HOG descriptor. Returns 1D feature vector.
def extract_hog(img, params):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = hog(gray, orientations=params["hog_orientations"], pixels_per_cell=tuple(params["hog_pixels_per_cell"]), cells_per_block=tuple(params["hog_cells_per_block"]),
        block_norm="L2-Hys", feature_vector=True)
    return features

hog_train = np.array([extract_hog(img, params) for img in train_images])
hog_val = np.array([extract_hog(img, params) for img in val_images])
hog_test  = np.array([extract_hog(img, params) for img in test_images])

logging.info(f"HOG feature vector size: {hog_train.shape[1]}")
Path(features_dir).mkdir(exist_ok=True)
np.save(features_dir / "hog_train.npy", hog_train)
np.save(features_dir / "hog_val.npy",   hog_val) 
np.save(features_dir / "hog_test.npy",  hog_test)
logging.info("HOG features saved.")

# SIFT(Scale Invariant Feature Transform) and BAG OF WORDS FEATURES
logging.info("Extracting SIFT descriptors...")

sift = cv2.SIFT_create(nfeatures=params["sift_max_keypoints"])

# function to return raw SIFT descriptors for one image.
def get_sift_descriptors(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, descriptors = sift.detectAndCompute(gray, None)
    return descriptors

# build vocabulary of all descriptors from train set.
logging.info("Building SIFT vocabulary (KMeans)...")
all_descriptors = []
for img in train_images:
    desc = get_sift_descriptors(img)
    if desc is not None:
        all_descriptors.append(desc)

# Stack all descriptors into one big matrix
all_descriptors = np.vstack(all_descriptors)
logging.info(f"Total SIFT descriptors for vocabulary: {all_descriptors.shape[0]}")

kmeans = MiniBatchKMeans(
    n_clusters=params["sift_n_clusters"],
    random_state=params["seed"],
    batch_size=1000,
    n_init=3
)
kmeans.fit(all_descriptors)
logging.info(f"Vocabulary built: {params['sift_n_clusters']} visual words")

# Save vocabulary — needed by evaluate.py and inference
pickle.dump(kmeans, open(features_dir / "sift_vocabulary.pkl", "wb"))
# Encode each image as a histogram of visual words
def encode_bow(img, kmeans, n_clusters):
    desc = get_sift_descriptors(img)
    if desc is None:
        return np.zeros(n_clusters)
    word_ids = kmeans.predict(desc)
    histogram, _ = np.histogram(word_ids, bins=np.arange(n_clusters + 1))
    histogram = histogram.astype(float)
    if histogram.sum() > 0:
        histogram /= histogram.sum()
    return histogram

sift_train = np.array([encode_bow(img, kmeans, params["sift_n_clusters"]) for img in train_images])
sift_val = np.array([encode_bow(img, kmeans, params["sift_n_clusters"]) for img in val_images])
sift_test = np.array([encode_bow(img, kmeans, params["sift_n_clusters"]) for img in test_images])

logging.info(f"SIFT BoW feature vector size: {sift_train.shape[1]}")

np.save(features_dir / "sift_train.npy", sift_train)
np.save(features_dir / "sift_val.npy", sift_val)
np.save(features_dir / "sift_test.npy",  sift_test)
logging.info("SIFT BoW features saved.")

np.save(features_dir / "train_labels.npy", np.array(train_labels))
np.save(features_dir / "val_labels.npy",   np.array(val_labels))  
np.save(features_dir / "test_labels.npy",  np.array(test_labels))
logging.info("Labels saved.")

logging.info("Generating augmented images for CNN.")

import random
random.seed(params["seed"])
np.random.seed(params["seed"])

def augment_image(img, params):
    # Random horizontal flip
    if params["aug_horizontal_flip"] and random.random() > 0.5:
        img = cv2.flip(img, 1)

    # Random rotation
    angle = random.uniform(-params["aug_rotation_degrees"],
                            params["aug_rotation_degrees"])
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h),
                          borderMode=cv2.BORDER_REFLECT)

    # Random brightness/contrast
    alpha = 1.0 + random.uniform(-params["aug_contrast"], params["aug_contrast"])
    beta  = random.uniform(-params["aug_brightness"], params["aug_brightness"]) * 255
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    return img

# Copy originals + add one augmented version per image
for class_dir in sorted((splits_dir / "train").iterdir()):
    if not class_dir.is_dir():
        continue
    out_class_dir = aug_dir / class_dir.name.strip()
    out_class_dir.mkdir(parents=True, exist_ok=True)

    for img_path in sorted(class_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Save original
        shutil.copy(str(img_path), str(out_class_dir / img_path.name))

        # Save one augmented version
        aug = augment_image(img, params)
        aug_name = img_path.stem + "_aug" + img_path.suffix
        cv2.imwrite(str(out_class_dir / aug_name), aug)

logging.info(f"Augmented images saved to {aug_dir}")

summary = {
    "hog_feature_size"  : int(hog_train.shape[1]),
    "sift_feature_size" : int(sift_train.shape[1]),
    "sift_vocab_size"   : params["sift_n_clusters"],
    "train_samples"     : len(train_images),
    "val_samples"       : len(val_images),
    "test_samples"      : len(test_images),
    "augmented_train"   : len(train_images) * 2
}
json.dump(summary, open("metrics/transform_stats.json", "w"), indent=2)
logging.info(f"Transform complete: {summary}")