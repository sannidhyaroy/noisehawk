"""
NoiseHawk: Interactive Spam Detection

Run:
    uv run app.py
"""

import pickle
import warnings
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
from gradio.themes import Soft
from matplotlib.figure import Figure

from noisehawk.data.preprocessor import preprocess
from noisehawk.explain.shap_explain import ClassicalExplainer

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
        print(f"  [warn] Models for '{domain}' not found: run scripts/train.py first.")

print("Models ready.\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _prediction_card(pipeline_label: str, verdict: str, spam_prob: float) -> str:
    """Render a styled HTML card for a single pipeline's prediction."""
    is_spam = verdict == "SPAM"
    bg = "#fef2f2" if is_spam else "#f0fdf4"
    border = "#fca5a5" if is_spam else "#86efac"
    color = "#dc2626" if is_spam else "#16a34a"
    bar_bg = "#fecaca" if is_spam else "#bbf7d0"
    pct = spam_prob * 100
    return f"""
<div style="background:{bg};border:1.5px solid {border};border-radius:10px;
            padding:14px 18px;margin-bottom:10px;">
  <div style="font-size:0.75em;color:#6b7280;margin-bottom:4px;">{pipeline_label}</div>
  <div style="font-size:1.7em;font-weight:700;color:{color};letter-spacing:0.05em;">{verdict}</div>
  <div style="font-size:0.85em;color:#4b5563;margin:6px 0;">{pct:.1f}% spam confidence</div>
  <div style="background:{bar_bg};border-radius:6px;height:8px;overflow:hidden;">
    <div style="background:{color};width:{pct:.1f}%;height:100%;border-radius:6px;"></div>
  </div>
</div>"""


def _shap_figure(shap_results: list[dict]) -> Figure:
    """Horizontal bar chart of SHAP feature attributions."""
    results = list(reversed(shap_results))
    features = [r["feature"] for r in results]
    values = [r["shap"] for r in results]
    colors = ["#ef4444" if v > 0 else "#3b82f6" for v in values]

    fig, ax = plt.subplots(figsize=(8, max(4, len(features) * 0.45)))
    ax.barh(features, values, color=colors, alpha=0.85, edgecolor="white", height=0.6)
    ax.axvline(0, color="#374151", linewidth=0.9, linestyle="--")

    # Annotate each bar with its value
    for i, (val, feat) in enumerate(zip(values, features)):
        ax.text(
            val + (0.0005 if val >= 0 else -0.0005),
            i,
            f"{val:+.4f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=7.5,
            color="#374151",
        )

    ax.set_xlabel(
        "SHAP value  ·  positive (red) → SPAM   negative (blue) → HAM", fontsize=8.5
    )
    ax.set_title(
        "Feature Attribution  —  Classical Pipeline (TF-IDF + LR)",
        fontsize=10,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def predict(text: str, domain: str):
    empty_fig, ax = plt.subplots(figsize=(6, 2))
    ax.axis("off")
    plt.tight_layout()

    if not text.strip():
        msg = "<p style='color:#9ca3af;padding:12px;'>Enter some text to classify.</p>"
        return msg, msg, empty_fig

    domain = domain.lower()
    if domain not in classical_models:
        msg = f"<p style='color:#ef4444;'>Models for '{domain}' not loaded. Run scripts/train.py first.</p>"
        return msg, msg, empty_fig

    raw_df = pd.DataFrame({"text": [text], "label": [0], "domain": [domain]})
    processed = preprocess(raw_df)

    # Classical pipeline
    X_c = classical_extractors[domain].transform(processed)
    pred_c = int(classical_models[domain].predict(X_c)[0])
    prob_c = float(classical_models[domain].predict_proba(X_c)[0, 1])
    card_c = _prediction_card(
        "Classical  ·  TF-IDF + Logistic Regression",
        "SPAM" if pred_c else "HAM",
        prob_c,
    )

    # Neural pipeline
    X_n = neural_extractors[domain].transform(processed)
    pred_n = int(neural_models[domain].predict(X_n)[0])
    prob_n = float(neural_models[domain].predict_proba(X_n)[0, 1])
    card_n = _prediction_card(
        "Neural  ·  DistilBERT embeddings + Logistic Regression",
        "SPAM" if pred_n else "HAM",
        prob_n,
    )

    # SHAP (classical)
    shap_results = explainers[domain].explain(processed, top_n=12)
    fig = _shap_figure(shap_results)

    return card_c, card_n, fig


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

EXAMPLES = [
    # SMS — spam
    [
        "WINNER! You've been selected to receive a $500 Walmart Gift Card. Go to http://bit.ly/win500 to claim now!",
        "SMS",
    ],
    [
        "FREE entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question (std txt rate)",
        "SMS",
    ],
    [
        "Urgent! Your mobile number has won £500 prize. Call 09064019788 to claim. Network charges apply.",
        "SMS",
    ],
    [
        "Congrats! U have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010",
        "SMS",
    ],
    # SMS — ham
    ["Hey, are we still meeting at 6? Let me know!", "SMS"],
    ["Can you grab some groceries on the way home? We need milk and bread.", "SMS"],
    [
        "The lecture slides are uploaded on the portal. Check before tomorrow's class.",
        "SMS",
    ],
    # Email — spam
    [
        "Dear Customer, We noticed unusual sign-in activity on your account. Verify your identity at http://secure-verify.net/login immediately or your account will be suspended.",
        "Email",
    ],
    [
        "Congratulations! You have been pre-approved for a $50,000 personal loan with 0% APR. No credit check required. Click here to claim your offer today!",
        "Email",
    ],
    [
        "FINAL NOTICE: Your computer has been infected with a virus. Call our toll-free number 1-800-555-0199 immediately to prevent data loss.",
        "Email",
    ],
    [
        "You have a pending package delivery. Confirm your address and pay a small $1.99 redelivery fee at http://delivery-confirm.net",
        "Email",
    ],
    # Email — ham
    [
        "Hi team, please find the Q3 report attached. Let me know if you have any questions before the Friday review.",
        "Email",
    ],
    [
        "Following up on our call yesterday. I've cc'd Sarah so she can loop in on the timeline.",
        "Email",
    ],
    [
        "Your order #47821 has been confirmed and will ship within 2 business days. Thank you for your purchase.",
        "Email",
    ],
    # YouTube — spam
    [
        "AMAZING VIDEO!! Check out my channel for more content just like this! I sub back INSTANTLY! Free robux at bio link!!",
        "YouTube",
    ],
    [
        "Great content! I just posted a video on the same topic, would love your feedback! Please subscribe and I'll sub back!",
        "YouTube",
    ],
    [
        "👍 Nice video bro! Come check my channel out I post daily! Sub4sub? Drop a comment on my latest vid!",
        "YouTube",
    ],
    # YouTube — ham
    [
        "This is genuinely one of the clearest explanations I've found on this topic. Subscribed!",
        "YouTube",
    ],
    [
        "I've been struggling with this concept for weeks and your video finally made it click. Thank you!",
        "YouTube",
    ],
    [
        "At 4:32 you mention the attention mechanism, could you go deeper on that in a future video?",
        "YouTube",
    ],
]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

DOMAIN_INFO = {
    "SMS": "Short text messages that are typically terse, informal, often with phone numbers or short URLs.",
    "Email": "Email body text that can be formal or informal, may contain links, subject-line style language.",
    "YouTube": "Video comments that are informal, may include emojis, self-promotion, or repetitive phrases.",
}

with gr.Blocks(title="NoiseHawk: Spam Detector", theme=Soft()) as demo:
    gr.Markdown("""
# NoiseHawk
Multi-domain spam detection using **classical ML** (TF-IDF + Logistic Regression) and
**neural** (frozen DistilBERT embeddings + Logistic Regression) pipelines that are trained
separately on SMS, email, and YouTube comment data.
""")

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Input Text",
                placeholder="Paste an SMS message, email body, or YouTube comment…",
                lines=6,
            )
            domain_input = gr.Radio(
                choices=["SMS", "Email", "YouTube"],
                value="SMS",
                label="Domain",
            )
            domain_info = gr.Markdown(f"*{DOMAIN_INFO['SMS']}*")
            submit_btn = gr.Button("Classify", variant="primary", size="lg")

        with gr.Column(scale=3):
            classical_output = gr.HTML(label="Classical Pipeline")
            neural_output = gr.HTML(label="Neural Pipeline")

    shap_output = gr.Plot(
        label="SHAP Feature Attribution — Classical Pipeline (TF-IDF + LR)"
    )

    gr.Examples(
        examples=EXAMPLES,
        inputs=[text_input, domain_input],
        label="Examples (click any row to load it)",
        examples_per_page=10,
    )

    gr.Markdown("""
---
**Classical pipeline:** TF-IDF (unigrams + bigrams, 20k features, sublinear TF) combined with
hand-crafted metadata features (URL count, caps ratio, punctuation density, word count, etc.)
and a domain one-hot vector → Logistic Regression.

**Neural pipeline:** Frozen `distilbert-base-uncased` [CLS] token embeddings combined with the
same metadata and domain features → Logistic Regression. No fine-tuning, the encoder is used
purely as a feature extractor.

**SHAP:** LinearExplainer attribution on the classical model. Red bars push the prediction
toward SPAM, blue bars toward HAM.
""")

    # Update domain hint when domain changes
    domain_input.change(
        fn=lambda d: f"*{DOMAIN_INFO[d]}*",
        inputs=domain_input,
        outputs=domain_info,
    )

    submit_btn.click(
        fn=predict,
        inputs=[text_input, domain_input],
        outputs=[classical_output, neural_output, shap_output],
    )
    text_input.submit(
        fn=predict,
        inputs=[text_input, domain_input],
        outputs=[classical_output, neural_output, shap_output],
    )

if __name__ == "__main__":
    demo.launch(share=False)
