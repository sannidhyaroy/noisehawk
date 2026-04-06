"""
Evaluate all trained models and produce:
  - Per-domain metrics (precision, recall, F1, confusion matrix, ROC curve)
  - Cross-domain evaluation table (model trained on A, tested on B)
  - Saved plots to results/plots/

Run:
    uv run scripts/evaluate.py
"""

import pickle
import warnings
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).resolve().parent.parent / "results" / "models"
PLOTS_DIR = Path(__file__).resolve().parent.parent / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DOMAINS = ["sms", "email", "youtube"]


def load_obj(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Per-domain evaluation
# ---------------------------------------------------------------------------


def evaluate_per_domain():
    print("\n=== Per-Domain Evaluation ===\n")
    summary_rows = []

    fig_roc, ax_roc = plt.subplots(1, 2, figsize=(14, 5))
    fig_roc.suptitle("ROC Curves — Classical vs Neural", fontsize=13)

    for domain in DOMAINS:
        test_df = pd.read_parquet(MODELS_DIR / f"test_{domain}.parquet")
        y_test = np.asarray(
            pd.read_parquet(MODELS_DIR / f"test_labels_{domain}.parquet")["label"],
            dtype=int,
        )

        for pipeline in ("classical", "neural"):
            extractor = load_obj(MODELS_DIR / f"{pipeline}_extractor_{domain}.pkl")
            model = load_obj(MODELS_DIR / f"{pipeline}_{domain}.pkl")

            X_test = extractor.transform(test_df)
            preds = model.predict(X_test)
            probas = model.predict_proba(X_test)[:, 1]

            report = cast(
                dict,
                classification_report(
                    y_test, preds, target_names=["ham", "spam"], output_dict=True
                ),
            )
            auc = roc_auc_score(y_test, probas)

            summary_rows.append(
                {
                    "domain": domain,
                    "pipeline": pipeline,
                    "precision": report["spam"]["precision"],
                    "recall": report["spam"]["recall"],
                    "f1": report["spam"]["f1-score"],
                    "accuracy": report["accuracy"],
                    "auc": auc,
                }
            )

            print(
                f"[{pipeline:9s} | {domain:7s}] F1={report['spam']['f1-score']:.4f}  AUC={auc:.4f}  Acc={report['accuracy']:.4f}"
            )

            # Confusion matrix
            cm = confusion_matrix(y_test, preds)
            fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
            ConfusionMatrixDisplay(cm, display_labels=["Ham", "Spam"]).plot(
                ax=ax_cm, colorbar=False
            )
            ax_cm.set_title(f"{pipeline.capitalize()} — {domain.upper()}")
            fig_cm.tight_layout()
            fig_cm.savefig(PLOTS_DIR / f"cm_{pipeline}_{domain}.png", dpi=150)
            plt.close(fig_cm)

        # ROC curves (both pipelines on same axes)
        ax_idx = 0 if domain == "sms" else (1 if domain == "email" else None)
        if ax_idx is not None:
            ax = ax_roc[ax_idx]
            for pipeline, color in [("classical", "steelblue"), ("neural", "tomato")]:
                extractor = load_obj(MODELS_DIR / f"{pipeline}_extractor_{domain}.pkl")
                model = load_obj(MODELS_DIR / f"{pipeline}_{domain}.pkl")
                X_test = extractor.transform(test_df)
                probas = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, probas)
                auc = roc_auc_score(y_test, probas)
                ax.plot(fpr, tpr, color=color, label=f"{pipeline} (AUC={auc:.3f})")
            ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
            ax.set_title(domain.upper())
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            ax.legend()

    fig_roc.tight_layout()
    fig_roc.savefig(PLOTS_DIR / "roc_curves.png", dpi=150)
    plt.close(fig_roc)

    summary_df = pd.DataFrame(summary_rows)
    print("\n--- Summary ---")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(PLOTS_DIR / "per_domain_metrics.csv", index=False)

    _plot_f1_comparison(summary_df)
    return summary_df


def _plot_f1_comparison(summary_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(DOMAINS))
    width = 0.35
    for i, (pipeline, color) in enumerate(
        [("classical", "steelblue"), ("neural", "tomato")]
    ):
        vals = [
            summary_df[(summary_df.domain == d) & (summary_df.pipeline == pipeline)][
                "f1"
            ].values[0]
            for d in DOMAINS
        ]
        ax.bar(
            x + i * width,
            vals,
            width,
            label=pipeline.capitalize(),
            color=color,
            alpha=0.85,
        )
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([d.upper() for d in DOMAINS])
    ax.set_ylabel("Spam F1-Score")
    ax.set_title("Classical vs Neural — Spam F1 by Domain")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "f1_comparison.png", dpi=150)
    plt.close(fig)
    print("[plot] F1 comparison saved.")


# ---------------------------------------------------------------------------
# Cross-domain evaluation
# ---------------------------------------------------------------------------


def evaluate_cross_domain():
    print("\n=== Cross-Domain Evaluation ===\n")

    for pipeline in ("classical", "neural"):
        matrix = pd.DataFrame(index=DOMAINS, columns=DOMAINS, dtype=float)

        for train_domain in DOMAINS:
            extractor = load_obj(
                MODELS_DIR / f"{pipeline}_extractor_{train_domain}.pkl"
            )
            model = load_obj(MODELS_DIR / f"{pipeline}_{train_domain}.pkl")

            for test_domain in DOMAINS:
                test_df = pd.read_parquet(MODELS_DIR / f"test_{test_domain}.parquet")
                y_test = np.asarray(
                    pd.read_parquet(MODELS_DIR / f"test_labels_{test_domain}.parquet")[
                        "label"
                    ],
                    dtype=int,
                )

                # Cross-domain: the test set domain label must match what the extractor was trained on
                # Override domain column so one-hot encoding is consistent
                test_df_override = test_df.copy()
                test_df_override["domain"] = train_domain

                try:
                    X_test = extractor.transform(test_df_override)
                    preds = model.predict(X_test)
                    f1 = cast(
                        dict,
                        classification_report(
                            y_test,
                            preds,
                            target_names=["ham", "spam"],
                            output_dict=True,
                        ),
                    )["spam"]["f1-score"]
                except Exception as e:
                    print(
                        f"[error] {train_domain}→{test_domain}: {type(e).__name__}: {e}"
                    )
                    f1 = float("nan")

                matrix.loc[train_domain, test_domain] = round(f1, 4)

        print(
            f"\n[{pipeline.upper()}] Cross-domain Spam F1 (rows=trained on, cols=tested on):"
        )
        print(matrix.to_string())

        # Heatmap
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            matrix.astype(float),
            annot=True,
            fmt=".3f",
            cmap="YlOrRd",
            xticklabels=[d.upper() for d in DOMAINS],
            yticklabels=[d.upper() for d in DOMAINS],
            ax=ax,
            vmin=0,
            vmax=1,
        )
        ax.set_xlabel("Tested on")
        ax.set_ylabel("Trained on")
        ax.set_title(f"{pipeline.capitalize()} — Cross-Domain F1")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"cross_domain_{pipeline}.png", dpi=150)
        plt.close(fig)
        print(f"[plot] Cross-domain heatmap saved → cross_domain_{pipeline}.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    evaluate_per_domain()
    evaluate_cross_domain()
    print(f"\n=== All plots saved to {PLOTS_DIR} ===")


if __name__ == "__main__":
    main()
