"""
Load, preprocess, and save all datasets to data/processed/.

Outputs:
    data/processed/all.parquet     [combined dataset (all domains)]
    data/processed/sms.parquet
    data/processed/email.parquet
    data/processed/youtube.parquet

Run:
    uv run scripts/prepare_data.py
"""

from pathlib import Path

from noisehawk.data.loaders import load_all
from noisehawk.data.preprocessor import preprocess

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Loading datasets ===")
    combined = load_all()
    print(
        f"\nTotal: {len(combined)} samples | Spam: {combined['label'].sum()} | Ham: {(combined['label'] == 0).sum()}"
    )

    print("\n=== Preprocessing ===")
    combined = preprocess(combined)

    # Save combined
    out = PROCESSED_DIR / "all.parquet"
    combined.to_parquet(out, index=False)
    print(f"[ok] Saved combined dataset → {out}")

    # Save per-domain splits
    for domain in ("sms", "email", "youtube"):
        sub = combined[combined["domain"] == domain]
        out = PROCESSED_DIR / f"{domain}.parquet"
        sub.to_parquet(out, index=False)
        print(f"[ok] Saved {domain} ({len(sub)} samples) → {out}")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
