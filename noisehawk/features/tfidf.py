"""
Classical feature extraction: TF-IDF + metadata + domain one-hot.

The final feature matrix is a dense numpy array:
    [TF-IDF sparse (to dense) | metadata features | domain one-hot]
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


class ClassicalFeatureExtractor:
    """
    Fits on training data and transforms any split into a dense feature matrix.

    Attributes set after fit():
        tfidf       : fitted TfidfVectorizer
        scaler      : fitted StandardScaler (metadata)
        ohe         : fitted OneHotEncoder (domain)
    """

    def __init__(self, max_features: int = 20_000, ngram_range: tuple = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,  # log(1+tf) — dampens very frequent terms
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"\w{2,}",  # ignore single-character tokens
        )
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(
            categories=[DOMAINS], sparse_output=False, handle_unknown="ignore"
        )

    def fit(self, df: pd.DataFrame) -> "ClassicalFeatureExtractor":
        self.tfidf.fit(df["clean_text"])
        self.scaler.fit(df[METADATA_COLS].values)
        self.ohe.fit(df[["domain"]])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        tfidf_mat = self.tfidf.transform(df["clean_text"])  # sparse
        meta_mat = self.scaler.transform(df[METADATA_COLS].values)  # dense
        domain_mat = self.ohe.transform(df[["domain"]])  # dense

        # Combine: convert TF-IDF to dense then concatenate with metadata and domain
        dense = np.concatenate([tfidf_mat.toarray(), meta_mat, domain_mat], axis=1)  # type: ignore[call-overload]
        return dense

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)
