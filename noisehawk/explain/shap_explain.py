"""
SHAP-based explainability for the classical pipeline.

We use a LinearExplainer (exact for linear models like LR) which gives
per-feature SHAP values instantly, no sampling needed.

The explain() function returns the top-N most influential TF-IDF tokens
and metadata features for a single prediction, formatted for display in
the Gradio app.
"""

from __future__ import annotations

import numpy as np
import shap
from shap.maskers import Independent as SHAPIndependent

from noisehawk.features.tfidf import METADATA_COLS, ClassicalFeatureExtractor
from noisehawk.models.classifier import SpamClassifier

DOMAINS = ["sms", "email", "youtube"]


class ClassicalExplainer:
    """
    Wraps a fitted ClassicalFeatureExtractor + SpamClassifier with SHAP.

    Args:
        extractor : fitted ClassicalFeatureExtractor
        model     : fitted SpamClassifier (must be LR for LinearExplainer)
    """

    def __init__(self, extractor: ClassicalFeatureExtractor, model: SpamClassifier):
        self.extractor = extractor
        self.model = model

        # Build feature name list: TF-IDF vocab + metadata + domain one-hot
        tfidf_names = self.extractor.tfidf.get_feature_names_out().tolist()
        domain_names = [f"domain_{d}" for d in DOMAINS]
        self.feature_names = tfidf_names + METADATA_COLS + domain_names

        # LinearExplainer uses the model's coef_ directly (exact, not approximate)
        self.explainer = shap.LinearExplainer(
            self.model.estimator,
            masker=SHAPIndependent(np.zeros((1, len(self.feature_names)))),
        )

    def explain(self, df_row, top_n: int = 10) -> list[dict]:
        """
        Compute SHAP values for a single sample.

        Args:
            df_row : single-row DataFrame (same schema as training data,
                     including clean_text, metadata cols, domain)
            top_n  : number of top features to return

        Returns:
            List of dicts sorted by |shap_value| descending:
                [{"feature": str, "value": float, "shap": float}, ...]
        """
        X = self.extractor.transform(df_row)
        shap_values = self.explainer.shap_values(X)

        # For LR binary: shap_values may be (1, n_features) or list
        if isinstance(shap_values, list):
            sv = shap_values[1][0]  # class 1 (spam)
        else:
            sv = shap_values[0] if shap_values.ndim == 1 else shap_values[0]

        # Pair feature names with their SHAP values
        pairs = sorted(
            zip(self.feature_names, sv),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:top_n]

        results = []
        for name, shap_val in pairs:
            # Actual feature value (for interpretability in the UI)
            feat_idx = self.feature_names.index(name)
            feat_val = float(X[0, feat_idx])
            results.append(
                {
                    "feature": name,
                    "value": round(feat_val, 4),
                    "shap": round(float(shap_val), 4),
                }
            )

        return results


def format_explanation(shap_results: list[dict], prediction: str) -> str:
    """Format SHAP results into a readable string for the Gradio UI."""
    lines = [f"**Prediction: {prediction}**\n", "**Top contributing features:**\n"]
    for r in shap_results:
        direction = "→ spam" if r["shap"] > 0 else "→ ham"
        lines.append(
            f"  `{r['feature']}` (val={r['value']:.3f}, SHAP={r['shap']:+.4f})  {direction}"
        )
    return "\n".join(lines)
