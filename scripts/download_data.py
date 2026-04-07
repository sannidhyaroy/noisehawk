"""
Download all three datasets required by NoiseHawk:
  - SMS Spam Collection      (UCI ML Repository)
  - SpamAssassin Email Corpus (Apache SpamAssassin public corpus)
  - YouTube Spam Collection  (UCI ML Repository)

Run:
    uv run scripts/download_data.py
"""

import tarfile
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path, desc: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[skip] {desc} already downloaded.")
        return dest
    print(f"[download] {desc}")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with (
        open(dest, "wb") as f,
        tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar,
    ):
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))
    return dest


# ---------------------------------------------------------------------------
# SMS Spam Collection
# ---------------------------------------------------------------------------


def download_sms():
    out_dir = RAW_DIR / "sms"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "SMSSpamCollection"
    if target.exists():
        print("[skip] SMS dataset already extracted.")
        return

    zip_path = _download(
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        out_dir / "sms_spam.zip",
        "SMS Spam Collection",
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"[ok] SMS dataset extracted to {out_dir}")


# ---------------------------------------------------------------------------
# SpamAssassin Email Corpus
# ---------------------------------------------------------------------------

SPAMASSASSIN_FILES = [
    (
        "20030228_easy_ham.tar.bz2",
        "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
    ),
    (
        "20030228_spam.tar.bz2",
        "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2",
    ),
    (
        "20030228_hard_ham.tar.bz2",
        "https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2",
    ),
    (
        "20030228_spam_2.tar.bz2",
        "https://spamassassin.apache.org/old/publiccorpus/20030228_spam_2.tar.bz2",
    ),
]


def download_email():
    out_dir = RAW_DIR / "email"
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in SPAMASSASSIN_FILES:
        extracted_name = filename.replace(".tar.bz2", "")
        if (out_dir / extracted_name).exists():
            print(f"[skip] {extracted_name} already extracted.")
            continue
        archive = _download(url, out_dir / filename, filename)
        with tarfile.open(archive, "r:bz2") as tf:
            tf.extractall(out_dir, filter="data")
        print(f"[ok] {extracted_name} extracted.")

    print(f"[ok] Email dataset ready at {out_dir}")


# ---------------------------------------------------------------------------
# YouTube Spam Collection
# ---------------------------------------------------------------------------


def download_youtube():
    out_dir = RAW_DIR / "youtube"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if any CSV already present
    if list(out_dir.glob("Youtube*.csv")):
        print("[skip] YouTube dataset already extracted.")
        return

    zip_path = _download(
        "https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip",
        out_dir / "youtube_spam.zip",
        "YouTube Spam Collection",
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    print(f"[ok] YouTube dataset extracted to {out_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== NoiseHawk: Downloading datasets ===\n")
    download_sms()
    print()
    download_email()
    print()
    download_youtube()
    print("\n=== All datasets ready ===")
