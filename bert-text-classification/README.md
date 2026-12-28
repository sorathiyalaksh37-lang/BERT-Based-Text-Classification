# BERT-Based Intelligent Text Classification System

An end-to-end AI/ML sentiment classification system that benchmarks traditional machine learning baselines against a fine-tuned pretrained BERT model on the IMDb movie review dataset, with planned API serving (FastAPI) and an interactive web interface (Streamlit).

## Project Overview

This project builds a reproducible, production-oriented NLP pipeline for binary sentiment analysis of movie reviews. It follows a structured comparison methodology: establishing strong classical NLP baselines using TF-IDF feature representations before fine-tuning a transformer-based BERT architecture using PyTorch and Hugging Face.

Once evaluated and selected, the best-performing model is intended to be served via a FastAPI backend and consumed through a Streamlit user interface.

## Problem Statement

Given a raw, unstructured English movie review text, accurately classify its underlying sentiment as either **Negative (`0`)** or **Positive (`1`)**.

Real-world reviews vary widely in length, tone, sarcasm, vocabulary, and contextual nuance. Traditional bag-of-words models often struggle with long-range dependencies and negation, making it valuable to quantitatively evaluate whether contextual transformer representations (BERT) justify their additional compute and latency cost over lightweight linear classifiers.

## Project Objectives

- Build a clean, modular, and reproducible NLP project architecture.
- Perform exploratory data analysis (EDA) and text preprocessing on the IMDb dataset.
- Train and tune traditional ML baseline models using TF-IDF vectorization.
- Fine-tune a pretrained BERT model using PyTorch and Hugging Face Transformers.
- Compare all models rigorously using consistent evaluation metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and inference latency).
- Track experiments, hyperparameters, and evaluation artifacts systematically.
- Package and serve the selected model through a FastAPI REST API and a Streamlit frontend.

## Dataset Information

- **Dataset:** IMDb Movie Review Dataset (Large Movie Review Dataset v1.0)
- **Source:** Hugging Face `datasets` (`imdb`)
- **Task:** Binary Sentiment Classification (`0` = Negative, `1` = Positive)
- **Splits:**
  - Training set: 25,000 labeled reviews (balanced: 12,500 positive, 12,500 negative)
  - Test set: 25,000 labeled reviews (balanced: 12,500 positive, 12,500 negative)
  - Unsupervised split: 50,000 unlabeled reviews (not used for supervised training)
- **Note:** The dataset is **not** stored in version control and will be downloaded programmatically in a later step.

## Technology Stack

| Category | Tools / Libraries |
| --- | --- |
| Language | Python |
| Deep Learning | PyTorch |
| NLP / Transformers | Hugging Face Transformers, Hugging Face Datasets, Accelerate |
| Traditional ML | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Frontend UI | Streamlit |
| Testing & Tooling | Pytest, python-dotenv, PyYAML, Joblib |

## Planned Machine Learning Models

### Traditional Machine Learning Baselines
1. **Logistic Regression** (TF-IDF features)
2. **Naive Bayes** (MultinomialNB with TF-IDF features)
3. **Linear SVM** (LinearSVC with TF-IDF features)

### Transformer-Based Deep Learning Model
4. **Fine-Tuned Pretrained BERT** (`bert-base-uncased` via Hugging Face Transformers and PyTorch)

## Project Structure

```text
bert-text-classification/
├── app/            # FastAPI backend and Streamlit UI application code
├── data/           # Raw, interim, and processed datasets (gitignored)
├── experiments/    # Experiment logs, configs, and temporary runs (gitignored)
├── models/         # Saved model artifacts and checkpoints (gitignored)
├── notebooks/      # EDA, prototyping, and analysis notebooks
├── reports/        # Generated evaluation reports, charts, and summaries
├── src/            # Reusable Python source modules (data, features, models, eval)
├── tests/          # Unit and integration tests
├── .env.example    # Safe environment variable template
├── .gitignore      # Git exclusion rules
├── README.md       # Project documentation
└── requirements.txt # Python dependencies with compatible constraints
```

## High-Level Development Roadmap

1. **Step 1 – Project Setup & Architecture**
   - Initialize directory structure, documentation, dependency constraints, and environment configuration.
2. **Step 2 – Environment Setup & Data Ingestion**
   - Configure virtual environment, install dependencies, and load the IMDb dataset via Hugging Face `datasets`.
3. **Step 3 – Exploratory Data Analysis (EDA) & Preprocessing**
   - Analyze class balance, review length distributions, token counts, and text noise.
4. **Step 4 – Traditional ML Baselines**
   - Implement TF-IDF pipelines and train/evaluate Logistic Regression, Naive Bayes, and Linear SVM models.
5. **Step 5 – BERT Fine-Tuning**
   - Tokenize reviews, configure PyTorch/Hugging Face training pipeline, fine-tune `bert-base-uncased`, and track metrics.
6. **Step 6 – Model Comparison & Error Analysis**
   - Benchmark all models on metrics, confusion matrices, failure modes, and inference speed.
7. **Step 7 – API & Frontend Deployment**
   - Build FastAPI inference endpoints, create a Streamlit interactive UI, and add automated tests.
8. **Step 8 – Final Documentation & Reporting**
   - Consolidate findings, visual reports, and deployment instructions.

## Phase 8: Confidence Calibration, Threshold Optimization & Calibrated Inference

Phase 8 calibrated the fine-tuned `bert-base-uncased` checkpoint (`models/bert/best_checkpoint/`, Epoch 3) on the `4,956`-sample IMDb validation split (`data/processed/phase4/validation.parquet`) without retraining or accessing the official IMDb test set.

### Methodology & Selected Parameters
- **Temperature Scaling**: Learned scalar `T = 2.1930951897198234` via deterministic L-BFGS minimizing validation NLL (`experiments/bert/phase8_calibration/temperature_scaling/temperature_scaler.json`).
- **Threshold Optimization**: Swept `[0.10, 0.90]` (step `0.01`) on calibrated probabilities and selected `0.43` by maximum validation F1 (`experiments/bert/phase8_calibration/threshold_optimization/selected_threshold.json`).

### Validation Results Comparison (`4,956` Samples)

| Metric | Config A (`T=1.0, thr=0.50`) | Config B (`T=2.1931, thr=0.50`) | Config C (`T=2.1931, thr=0.43`) |
| --- | ---: | ---: | ---: |
| Accuracy | `0.914245` | `0.914245` | `0.915658` |
| Precision | `0.906940` | `0.906940` | `0.904650` |
| Recall | `0.924066` | `0.924066` | `0.930092` |
| F1-score | `0.915423` | `0.915423` | `0.917195` |
| ROC-AUC | `0.971531` | `0.971531` | `0.971531` |
| ECE (15 bins) | `0.075429` | `0.052465` | `0.052465` |
| Brier Score | `0.079007` | `0.069166` | `0.069166` |
| Log Loss / NLL | `0.376055` | `0.245389` | `0.245389` |

*(Note: Temperature and threshold were selected on validation data only; independent test-set evaluation remains future work.)*

### Running Inference

```python
from src.models.bert.predictor import predict_bert_sentiment

# Baseline inference (T=1.0, threshold=0.50)
baseline = predict_bert_sentiment("The movie was fantastic!", use_calibration=False)

# Calibrated inference (T=2.193095..., threshold=0.43)
calibrated = predict_bert_sentiment("The movie was fantastic!", use_calibration=True)
```

### Phase 8 Reports & Testing
- [Phase 8 Technical Report](reports/phase8_calibration_and_inference_report.md)
- [Calibration Methodology](reports/phase8_calibration_methodology.md)
- [Inference Usage Guide](reports/phase8_inference_usage.md)
- [Artifact Inventory](reports/phase8_artifact_inventory.md)
- [Phase 8 Completion Summary](reports/PHASE8_COMPLETION_SUMMARY.md)
- Run tests: `.venv/bin/python -m pytest -q` (`153 passed`)
