"""
Train domain-specialized spam classifiers for both pipelines.

For each domain (sms, email, youtube) we train:
  - classical_<domain>.pkl  : TF-IDF + metadata features → LR
  - neural_<domain>.pkl     : DistilBERT embeddings + metadata → LR

Feature extractors are also saved so they can be loaded at inference time:
  - classical_extractor_<domain>.pkl
  - neural_extractor_<domain>.pkl

Run:
    uv run scripts/train.py
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from noisehawk.features.embeddings import NeuralFeatureExtractor
from noisehawk.features.tfidf import ClassicalFeatureExtractor
from noisehawk.models.classifier import SpamClassifier

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "results" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = ["sms", "email", "youtube"]
RANDOM_STATE = 42


def save_obj(obj, path: Path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"[save] {path.name}")


def train_domain(domain: str, df: pd.DataFrame):
    print(f"\n{'=' * 50}")
    print(f"  Domain: {domain.upper()}  ({len(df)} samples)")
    print(f"{'=' * 50}")

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df, df["label"], test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )

    # -----------------------------------------------------------------------
    # Classical pipeline
    # -----------------------------------------------------------------------
    print("\n[classical] Extracting TF-IDF features...")
    clf_extractor = ClassicalFeatureExtractor()
    X_train_c = clf_extractor.fit_transform(X_train_df)
    X_test_c = clf_extractor.transform(X_test_df)

    print("[classical] Training LR classifier...")
    clf_model = SpamClassifier(model_type="lr")
    clf_model.fit(X_train_c, y_train)

    report_c = clf_model.evaluate(X_test_c, y_test)
    spam_f1 = report_c["spam"]["f1-score"]
    print(f"[classical] Spam F1: {spam_f1:.4f}")

    save_obj(clf_extractor, MODELS_DIR / f"classical_extractor_{domain}.pkl")
    clf_model.save(MODELS_DIR / f"classical_{domain}.pkl")

    # -----------------------------------------------------------------------
    # Neural pipeline
    # -----------------------------------------------------------------------
    print("\n[neural] Extracting DistilBERT embeddings...")
    neu_extractor = NeuralFeatureExtractor()
    X_train_n = neu_extractor.fit_transform(X_train_df)
    X_test_n = neu_extractor.transform(X_test_df)

    print("[neural] Training LR classifier on embeddings...")
    neu_model = SpamClassifier(model_type="lr")
    neu_model.fit(X_train_n, y_train)

    report_n = neu_model.evaluate(X_test_n, y_test)
    spam_f1_n = report_n["spam"]["f1-score"]
    print(f"[neural] Spam F1: {spam_f1_n:.4f}")

    save_obj(neu_extractor, MODELS_DIR / f"neural_extractor_{domain}.pkl")
    neu_model.save(MODELS_DIR / f"neural_{domain}.pkl")

    # Save test split for evaluation script
    X_test_df.to_parquet(MODELS_DIR / f"test_{domain}.parquet", index=False)
    pd.DataFrame({"label": y_test.values}).to_parquet(
        MODELS_DIR / f"test_labels_{domain}.parquet", index=False
    )

    print(
        f"\n[summary] {domain} | Classical F1: {spam_f1:.4f} | Neural F1: {spam_f1_n:.4f}"
    )


def main():
    all_parquet = PROCESSED_DIR / "all.parquet"
    if not all_parquet.exists():
        raise FileNotFoundError(
            "Processed data not found. Run scripts/prepare_data.py first."
        )

    full_df = pd.read_parquet(all_parquet)
    print(f"Loaded {len(full_df)} total samples across all domains.\n")

    for domain in DOMAINS:
        domain_df = full_df[full_df["domain"] == domain].copy()
        if len(domain_df) == 0:
            print(f"[warn] No data for domain '{domain}', skipping.")
            continue
        train_domain(domain, domain_df)

    print("\n=== Training complete ===")


if __name__ == "__main__":
    main()
