"""
Neural feature extraction: DistilBERT [CLS] embeddings + metadata + domain one-hot.

Final feature matrix (numpy array):
    [DistilBERT CLS embedding (768-d) | metadata features | domain one-hot]
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

load_dotenv()

METADATA_COLS = [
    "url_count",
    "email_count",
    "caps_ratio",
    "exclaim_count",
    "punct_density",
    "digit_ratio",
    "char_count",
    "word_count",
    "avg_word_len",
]

DOMAINS = ["sms", "email", "youtube"]
MODEL_ID = "distilbert-base-uncased"
CACHE_DIR = (
    Path(__file__).resolve().parent.parent.parent / "results" / "embedding_cache"
)


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _cache_key(texts: list[str]) -> str:
    """Deterministic hash of the text list for cache lookups."""
    h = hashlib.md5()
    for t in texts:
        h.update(t.encode("utf-8", errors="replace"))
    return h.hexdigest()


def extract_cls_embeddings(
    texts: list[str],
    batch_size: int = 32,
    max_length: int = 128,
) -> np.ndarray:
    """
    Encode a list of texts into DistilBERT [CLS] embeddings.

    Results are cached to disk keyed by a hash of the input texts.
    Subsequent calls with the same texts return instantly from cache.

    Args:
        texts      : list of raw (or cleaned) strings
        batch_size : number of texts per forward pass
        max_length : token truncation length

    Returns:
        numpy array of shape (len(texts), 768)
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{_cache_key(texts)}.npy"

    if cache_path.exists():
        print(f"[cache] Loading DistilBERT embeddings from {cache_path.name}")
        return np.load(cache_path)

    device = _get_device()
    print(f"[embed] Encoding {len(texts)} texts with {MODEL_ID} on {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()

    all_embeddings = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding batches"):
            batch = texts[i : i + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            output = model(**encoded)
            # [CLS] token is the first token in the last hidden state
            cls_embeddings = output.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_embeddings)

    embeddings = np.vstack(all_embeddings)
    np.save(cache_path, embeddings)
    print(f"[cache] Saved embeddings → {cache_path.name}")
    return embeddings


class NeuralFeatureExtractor:
    """
    Transforms a DataFrame into a feature matrix using DistilBERT embeddings
    combined with metadata features and domain one-hot encoding.

    fit() computes and caches embeddings for the training set.
    transform() computes/loads embeddings for any split.
    """

    def __init__(self, batch_size: int = 32, max_length: int = 128):
        self.batch_size = batch_size
        self.max_length = max_length
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(
            categories=[DOMAINS], sparse_output=False, handle_unknown="ignore"
        )

    def fit(self, df: pd.DataFrame) -> "NeuralFeatureExtractor":
        embeddings = extract_cls_embeddings(
            df["clean_text"].tolist(),
            batch_size=self.batch_size,
            max_length=self.max_length,
        )
        self.scaler.fit(df[METADATA_COLS].values)
        self.ohe.fit(df[["domain"]])
        # Store embedding dim for reference
        self.embedding_dim = embeddings.shape[1]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        embeddings = extract_cls_embeddings(
            df["clean_text"].tolist(),
            batch_size=self.batch_size,
            max_length=self.max_length,
        )
        meta_mat = self.scaler.transform(df[METADATA_COLS].values)
        domain_mat = self.ohe.transform(df[["domain"]])
        return np.concatenate([embeddings, meta_mat, domain_mat], axis=1)  # type: ignore[call-overload]

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)
