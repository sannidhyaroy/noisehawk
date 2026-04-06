"""
Raw dataset loaders.

Each loader returns a DataFrame with exactly three columns:
    text   : str  — raw message content
    label  : int  — 0 = ham, 1 = spam
    domain : str  — 'sms' | 'email' | 'youtube'
"""

import email
import email.policy
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "raw"


# ---------------------------------------------------------------------------
# SMS Spam Collection
# ---------------------------------------------------------------------------


def load_sms() -> pd.DataFrame:
    path = RAW_DIR / "sms" / "SMSSpamCollection"
    if not path.exists():
        raise FileNotFoundError(
            f"SMS dataset not found at {path}. Run scripts/download_data.py first."
        )

    df = pd.read_csv(
        path, sep="\t", header=None, names=["label_str", "text"], encoding="utf-8"
    )
    df["label"] = (df["label_str"] == "spam").astype(int)
    df["domain"] = "sms"
    return df[["text", "label", "domain"]].dropna()


# ---------------------------------------------------------------------------
# SpamAssassin Email Corpus
# ---------------------------------------------------------------------------

# Folder name → label
_EMAIL_LABEL = {
    "easy_ham": 0,
    "hard_ham": 0,
    "spam": 1,
    "spam_2": 1,
}


def _parse_email_file(path: Path) -> str:
    """Extract plain-text body from a raw email file."""
    try:
        raw = path.read_bytes()
        msg = email.message_from_bytes(raw, policy=email.policy.default)

        body_parts = []
        if msg.is_multipart():
            for part in msg.walk():
                ct = part.get_content_type()
                if ct == "text/plain":
                    body_parts.append(part.get_content())
                elif ct == "text/html" and not body_parts:
                    # Fall back to HTML stripped of tags if no plain part
                    html = part.get_content()
                    body_parts.append(re.sub(r"<[^>]+>", " ", html))
        else:
            body_parts.append(msg.get_content())

        return " ".join(body_parts).strip()
    except Exception:
        return ""


def load_email() -> pd.DataFrame:
    email_dir = RAW_DIR / "email"
    if not email_dir.exists():
        raise FileNotFoundError(
            f"Email dataset not found at {email_dir}. Run scripts/download_data.py first."
        )

    records = []
    for folder_name, label in _EMAIL_LABEL.items():
        folder = email_dir / folder_name
        if not folder.exists():
            continue
        for fpath in folder.iterdir():
            if fpath.name.startswith("."):
                continue
            text = _parse_email_file(fpath)
            if text:
                records.append({"text": text, "label": label, "domain": "email"})

    if not records:
        raise RuntimeError("No email files found. Check the email dataset directory.")

    return pd.DataFrame(records).dropna()


# ---------------------------------------------------------------------------
# YouTube Spam Collection
# ---------------------------------------------------------------------------


def load_youtube() -> pd.DataFrame:
    yt_dir = RAW_DIR / "youtube"
    if not yt_dir.exists():
        raise FileNotFoundError(
            f"YouTube dataset not found at {yt_dir}. Run scripts/download_data.py first."
        )

    csv_files = sorted(yt_dir.rglob("Youtube*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No YouTube CSV files found. Run scripts/download_data.py first."
        )

    frames = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
        # Columns: COMMENT_ID, AUTHOR, DATE, CONTENT, CLASS
        if "CONTENT" not in df.columns or "CLASS" not in df.columns:
            continue
        sub = df[["CONTENT", "CLASS"]].rename(
            columns={"CONTENT": "text", "CLASS": "label"}
        )
        sub["domain"] = "youtube"
        frames.append(sub)

    if not frames:
        raise RuntimeError("Could not parse any YouTube CSV files.")

    return pd.concat(frames, ignore_index=True).dropna()


# ---------------------------------------------------------------------------
# Combined loader
# ---------------------------------------------------------------------------


def load_all() -> pd.DataFrame:
    """Load and concatenate all three domains into a single DataFrame."""
    frames = []
    loaders = [("SMS", load_sms), ("Email", load_email), ("YouTube", load_youtube)]
    for name, fn in loaders:
        try:
            df = fn()
            print(f"[ok] {name}: {len(df)} samples ({df['label'].sum()} spam)")
            frames.append(df)
        except Exception as exc:
            print(f"[warn] {name} failed to load: {exc}")

    if not frames:
        raise RuntimeError("No datasets loaded. Run scripts/download_data.py first.")

    combined = pd.concat(frames, ignore_index=True)
    combined["label"] = combined["label"].astype(int)
    return combined
