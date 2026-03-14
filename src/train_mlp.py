import yaml, pickle, json, logging
import numpy as np
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score
from features import load_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

config = yaml.safe_load(open("config.yaml"))
params = config["params"]
mlp_params = config["train_mlp"]
features_dir = config["data"]["features_dir_path"]

logging.info(f"MLP Params: {mlp_params}")

X_train, y_train = load_features(features_dir, "train", mlp_params)
X_val, y_val = load_features(features_dir, "val", mlp_params)

logging.info(f"X_train: {X_train.shape} | X_val: {X_val.shape}")

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_val_enc   = le.transform(y_val)        

pickle.dump(le, open("models/mlp_label_encoder.pkl", "wb"))
logging.info(f"Classes: {list(le.classes_)}")

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=tuple(mlp_params["hidden_layer_sizes"]),
        activation=mlp_params["activation"],
        learning_rate_init=mlp_params["learning_rate_init"],
        max_iter=mlp_params["max_iter"],
        random_state=params["seed"],
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        verbose=False
    ))
])

logging.info("Training MLP...")
pipeline.fit(X_train, y_train_enc)      

Path("models").mkdir(exist_ok=True)
pickle.dump(pipeline, open("models/mlp_model.pkl", "wb"))
logging.info("MLP model saved to models/mlp_model.pkl")

train_preds = le.inverse_transform(pipeline.predict(X_train))
val_preds = le.inverse_transform(pipeline.predict(X_val))

train_acc = np.mean(train_preds == y_train)
val_f1_macro = f1_score(y_val, val_preds, average="macro")
val_f1_micro = f1_score(y_val, val_preds, average="micro")
logging.info(f"Train accuracy (sanity check) : {train_acc:.4f}")
logging.info(f"Validation Macro F1 : {val_f1_macro:.4f}")

json.dump({"val_macro_f1": val_f1_macro, "val_micro_f1": val_f1_micro, "train_accuracy": train_acc}, open("metrics/mlp_val_metrics.json", "w"), indent=2)