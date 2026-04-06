# NoiseHawk

Multi-domain spam detection system using classical ML and transformer-based embeddings across SMS, email, and social media.

## Overview

NoiseHawk is an academic Artificial Intelligence and Machine Learning project that tackles spam detection across three distinct domains: SMS messages, emails, and social media comments, using a unified framework with domain-specialized models.

Two pipelines are trained and compared for each domain:

- **Classical**: TF-IDF vectors + hand-crafted metadata features fed into a Logistic Regression / SVM classifier
- **Neural**: Contextual embeddings from a frozen `distilbert-base-uncased` encoder + metadata features fed into the same classifier family

Cross-domain evaluation is included to empirically justify why domain-specialized models outperform a single generalized model.

## Domains

| Domain | Dataset | Source |
|---|---|---|
| SMS | SMS Spam Collection | UCI ML Repository |
| Email | SpamAssassin Public Corpus | Apache SpamAssassin |
| Social | YouTube Spam Collection | UCI ML Repository |

## Architecture

```
Raw text + domain label
    │
    ├── Classical Pipeline
    │       TF-IDF vectors
    │     + metadata features (URL count, caps ratio, punctuation density, length)
    │     + domain one-hot
    │       → Logistic Regression / SVM
    │
    └── Neural Pipeline
            DistilBERT embeddings (frozen, distilbert-base-uncased)
          + metadata features
          + domain one-hot
            → Logistic Regression / SVM
```

Each domain has its own trained classifier under both pipelines. The DistilBERT encoder is shared across all domains and specialization happens at the classifier level.

## Features

- Domain-specialized models for SMS, email, and social media
- Side-by-side comparison of classical vs. neural representations
- Cross-domain evaluation to show generalization limits
- SHAP explainability on the classical pipeline
- Interactive Gradio demo (paste text, pick a domain, get a prediction and explanation)

## Project Structure

```
NoiseHawk/
├── data/                   # raw and processed datasets
├── notebooks/              # EDA and experiments
├── noisehawk/
│   ├── data/               # dataset loaders and preprocessors
│   ├── features/           # TF-IDF, metadata, DistilBERT feature extraction
│   ├── models/             # classical and neural pipelines
│   └── explain/            # SHAP wrappers
├── scripts/                # train, evaluate, download data
├── results/                # saved models, metrics, plots
├── app.py                  # Gradio demo
└── pyproject.toml
```

## Setup

Requires the [uv](https://docs.astral.sh/uv/) project manager by [Astral](https://astral.sh/).

```bash
git clone https://github.com/sannidhyaroy/noisehawk
cd noisehawk
uv sync
```

Download datasets:

```bash
uv run scripts/download_data.py
```

Prepare datasets:

```bash
uv run scripts/prepare_data.py
```

Setup Environment Variables:

- Create an read-only access token at [Hugging Face](https://huggingface.co/settings/tokens) and add it to your `.env` file
  ```bash
  echo "HF_TOKEN=<your token here>" >> .env
  ```

## Usage

Train all models:

```bash
uv run scripts/train.py
```

Evaluate (including cross-domain):

```bash
uv run scripts/evaluate.py
```

Launch the Gradio App:

```bash
uv run app.py
```

## Tech Stack

| Purpose | Library |
|---|---|
| Classical ML | `scikit-learn` |
| Transformer embeddings | `transformers`, `torch` |
| Explainability | `shap` |
| Data | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Web App | `gradio` |
| Package management | `uv` |

## License

NoiseHawk is licensed under the [GNU Affero General Public License v3.0](https://github.com/sannidhyaroy/noisehawk/blob/main/LICENSE).
