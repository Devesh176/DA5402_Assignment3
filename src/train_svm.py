import yaml, pickle, json, logging
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from features import load_features
from sklearn.metrics import f1_score
from sklearn.decomposition import PCA

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

config = yaml.safe_load(open("config.yaml"))
params = config["params"]
svm_params = config["train_svm"]
features_dir = config["data"]["features_dir_path"]

X_train, y_train = load_features(features_dir, "train", svm_params)
X_test,  y_test  = load_features(features_dir, "test",  svm_params)

logging.info(f"X_train: {X_train.shape} | X_test: {X_test.shape}")

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)


pickle.dump(le, open("models/svm_label_encoder.pkl", "wb"))

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca",    PCA(n_components=params["pca_components"],
                   random_state=params["seed"])),
    ("svm",    SVC(
        C=svm_params["C"],
        kernel=svm_params["kernel"],
        gamma=svm_params["gamma"],
        probability=True,
        random_state=params["seed"]
    ))
])

logging.info("Training SVM...")
# Fit on encoded labels
pipeline.fit(X_train, y_train_enc)

Path("models").mkdir(exist_ok=True)
pickle.dump(pipeline, open("models/svm_model.pkl", "wb"))
logging.info("SVM model saved to models/svm_model.pkl")

# Quick train accuracy for sanity check — NOT the final metric
train_acc = pipeline.score(X_train, y_train)
logging.info(f"Train accuracy (sanity check): {train_acc:.4f}")

X_val, y_val = load_features(features_dir, "val", svm_params)
y_val_enc = le.transform(y_val)
# Decode for metrics
val_preds = le.inverse_transform(pipeline.predict(X_val))
val_f1_macro  = f1_score(y_val, val_preds, average="macro")
val_f1_micro = f1_score(y_val, val_preds, average="micro")

# val_f1 = f1_score(y_val, pipeline.predict(X_val), average="macro")
logging.info(f"min_images_per_class: {params["min_images_per_class"]}")
logging.info(f"SVM Params: {svm_params}")
logging.info(f"Validation Macro F1: {val_f1_macro:.4f}")
json.dump({"val_macro_f1": val_f1_macro, "val_micro_f1": val_f1_micro}, open("metrics/svm_val_metrics.json", "w"))