"""
NoiseHawk: Interactive Spam Detection

Run:
    uv run app.py
"""

import pickle
import warnings
from pathlib import Path

import gradio as gr
import pandas as pd
from gradio.themes import Soft

from noisehawk.data.preprocessor import preprocess
from noisehawk.explain.shap_explain import ClassicalExplainer, format_explanation

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).resolve().parent / "results" / "models"
DOMAINS = ["sms", "email", "youtube"]

# ---------------------------------------------------------------------------
# Load all models at startup
# ---------------------------------------------------------------------------


def _load(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


print("Loading models...")
classical_extractors, classical_models, neural_extractors, neural_models, explainers = (
    {},
    {},
    {},
    {},
    {},
)

for domain in DOMAINS:
    try:
        ce = _load(MODELS_DIR / f"classical_extractor_{domain}.pkl")
        cm = _load(MODELS_DIR / f"classical_{domain}.pkl")
        ne = _load(MODELS_DIR / f"neural_extractor_{domain}.pkl")
        nm = _load(MODELS_DIR / f"neural_{domain}.pkl")

        classical_extractors[domain] = ce
        classical_models[domain] = cm
        neural_extractors[domain] = ne
        neural_models[domain] = nm
        explainers[domain] = ClassicalExplainer(ce, cm)
        print(f"  [ok] {domain}")
    except FileNotFoundError:
        print(f"  [warn] Models for '{domain}' not found — run scripts/train.py first.")

print("Models ready.\n")


# ---------------------------------------------------------------------------
# Inference function
# ---------------------------------------------------------------------------


def predict(text: str, domain: str) -> tuple[str, str, str]:
    """
    Run both pipelines on the input text and return:
        classical_result, neural_result, explanation
    """
    if not text.strip():
        return "—", "—", "Enter some text to classify."

    domain = domain.lower()
    if domain not in classical_models:
        return (
            "—",
            "—",
            f"Models for domain '{domain}' are not loaded. Run training first.",
        )

    # Build a single-row DataFrame matching the training schema
    raw_df = pd.DataFrame({"text": [text], "label": [0], "domain": [domain]})
    processed_df = preprocess(raw_df)

    # --- Classical pipeline ---
    X_c = classical_extractors[domain].transform(processed_df)
    pred_c = int(classical_models[domain].predict(X_c)[0])
    prob_c = classical_models[domain].predict_proba(X_c)[0, 1]
    label_c = f"{'SPAM' if pred_c == 1 else 'HAM'}  ({prob_c:.1%} spam confidence)"

    # --- Neural pipeline ---
    X_n = neural_extractors[domain].transform(processed_df)
    pred_n = int(neural_models[domain].predict(X_n)[0])
    prob_n = neural_models[domain].predict_proba(X_n)[0, 1]
    label_n = f"{'SPAM' if pred_n == 1 else 'HAM'}  ({prob_n:.1%} spam confidence)"

    # --- SHAP explanation (classical only) ---
    shap_results = explainers[domain].explain(processed_df, top_n=10)
    explanation = format_explanation(shap_results, "SPAM" if pred_c == 1 else "HAM")

    return label_c, label_n, explanation


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

EXAMPLES = [
    [
        "Congratulations! You've won a FREE iPhone. Click here to claim: http://win.example.com",
        "SMS",
    ],
    ["Hey, are we still on for lunch tomorrow?", "SMS"],
    [
        "Dear user, your account has been suspended. Verify now at http://secure-login.example.net",
        "Email",
    ],
    ["Please find the meeting notes attached for your review.", "Email"],
    [
        "Subscribe now and get 1000 free views on your channel! Visit http://boost.example.com",
        "YouTube",
    ],
    ["This video was really helpful, thanks for explaining it so clearly!", "YouTube"],
]

with gr.Blocks(title="NoiseHawk — Spam Detector", theme=Soft()) as demo:
    gr.Markdown(
        """
        # NoiseHawk
        **Multi-domain spam detection** using classical ML (TF-IDF) and neural (DistilBERT) pipelines.
        Select the content domain, paste your text, and see predictions from both approaches.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Input Text",
                placeholder="Paste an SMS, email body, or social media comment...",
                lines=5,
            )
            domain_input = gr.Radio(
                choices=["SMS", "Email", "YouTube"],
                value="SMS",
                label="Domain",
            )
            submit_btn = gr.Button("Classify", variant="primary")

        with gr.Column(scale=3):
            classical_output = gr.Textbox(
                label="Classical Pipeline (TF-IDF + LR)", interactive=False
            )
            neural_output = gr.Textbox(
                label="Neural Pipeline (DistilBERT + LR)", interactive=False
            )
            explanation_output = gr.Markdown(label="SHAP Explanation (Classical)")

    gr.Examples(
        examples=EXAMPLES,
        inputs=[text_input, domain_input],
        label="Try these examples",
    )

    submit_btn.click(
        fn=predict,
        inputs=[text_input, domain_input],
        outputs=[classical_output, neural_output, explanation_output],
    )
    text_input.submit(
        fn=predict,
        inputs=[text_input, domain_input],
        outputs=[classical_output, neural_output, explanation_output],
    )

    gr.Markdown(
        """
        ---
        **Classical pipeline:** TF-IDF (bigrams, 20k features) + metadata features (URL count, caps ratio, etc.) → Logistic Regression
        **Neural pipeline:** Frozen DistilBERT [CLS] embeddings + metadata features → Logistic Regression
        **SHAP:** Shows which features pushed the classical model toward spam or ham.
        """
    )

if __name__ == "__main__":
    demo.launch(share=False)
