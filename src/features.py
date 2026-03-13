# src/features.py
# Assisted by Claude AI

import numpy as np
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfTransformer
import logging

def load_features(features_dir, split, params):
    """
    Loads HOG + SIFT features for a given split,
    concatenates them, and applies TF-IDF weighting to the BoW component.
    
    Returns X (feature matrix), y (labels)
    """
    features_dir = Path(features_dir)

    hog   = np.load(features_dir / f"hog_{split}.npy")
    sift  = np.load(features_dir / f"sift_{split}.npy")
    labels = np.load(features_dir / f"{split}_labels.npy")

    # TF-IDF weighting on SIFT BoW component only
    if params.get("tfidf_weighting", False):
        tfidf_path = features_dir / "tfidf_transformer.pkl"

        if split == "train":
            # Fit TF-IDF on train, save for test reuse
            # CRITICAL: never fit on test data
            tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True)
            sift = tfidf.fit_transform(sift).toarray()
            pickle.dump(tfidf, open(tfidf_path, "wb"))
            logging.info("TF-IDF fitted on train and saved.")
        else:
            # Load already-fitted transformer — apply only
            tfidf = pickle.load(open(tfidf_path, "rb"))
            sift = tfidf.transform(sift).toarray()
            logging.info("TF-IDF loaded and applied to test.")

    # Concatenate HOG + weighted SIFT
    X = np.hstack([hog, sift])
    logging.info(f"{split} feature matrix: {X.shape}")
    return X, labels