"""
Text preprocessing and metadata feature extraction.

Metadata features extracted per message (before any text cleaning):
    url_count       : number of URLs
    email_count     : number of email addresses
    caps_ratio      : ratio of uppercase letters to total letters
    exclaim_count   : number of exclamation marks
    punct_density   : punctuation characters / total characters
    digit_ratio     : digit characters / total characters
    char_count      : raw character count
    word_count      : word count
    avg_word_len    : average word length
"""

import re
import string

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Metadata features
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.IGNORECASE)


def extract_metadata(texts: pd.Series) -> pd.DataFrame:
    """Return a DataFrame of hand-crafted metadata features for each text."""
    records = []
    for text in texts:
        text = str(text)
        letters = [c for c in text if c.isalpha()]
        words = text.split()

        url_count = len(_URL_RE.findall(text))
        email_count = len(_EMAIL_RE.findall(text))
        caps_ratio = sum(1 for c in letters if c.isupper()) / max(len(letters), 1)
        exclaim_count = text.count("!")
        punct_density = sum(1 for c in text if c in string.punctuation) / max(
            len(text), 1
        )
        digit_ratio = sum(1 for c in text if c.isdigit()) / max(len(text), 1)
        char_count = len(text)
        word_count = len(words)
        avg_word_len = np.mean([len(w) for w in words]) if words else 0.0

        records.append(
            {
                "url_count": url_count,
                "email_count": email_count,
                "caps_ratio": caps_ratio,
                "exclaim_count": exclaim_count,
                "punct_density": punct_density,
                "digit_ratio": digit_ratio,
                "char_count": char_count,
                "word_count": word_count,
                "avg_word_len": avg_word_len,
            }
        )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Normalise raw text for TF-IDF vectorisation."""
    text = str(text).lower()
    # Replace URLs and emails with tokens so TF-IDF sees them as features
    text = _URL_RE.sub(" __url__ ", text)
    text = _EMAIL_RE.sub(" __email__ ", text)
    # Remove residual HTML tags (mainly from email corpus)
    text = re.sub(r"<[^>]+>", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cleaned text and metadata features to the dataframe.

    Input columns expected: text, label, domain
    New columns added:      clean_text, + all metadata feature columns
    """
    df = df.copy()
    df["clean_text"] = df["text"].apply(clean_text)

    meta = extract_metadata(df["text"])
    df = pd.concat([df.reset_index(drop=True), meta.reset_index(drop=True)], axis=1)

    return df
