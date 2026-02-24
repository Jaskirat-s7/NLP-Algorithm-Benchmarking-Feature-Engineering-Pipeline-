# NLP Benchmarking & Feature Engineering Pipeline

This repository contains an end-to-end Machine Learning pipeline for NLP text classification, specifically designed to process 100k+ sample datasets (e.g., AG News). It includes a robust data preparation pipeline and systematic benchmarking for 4 classification algorithms (TF-IDF + Logistic Regression, BERT, DistilBERT, RoBERTa).

## Features
- **Data Preparation Pipeline**: Downloads datasets, performs quality filtering, deduplication, and domain-specific feature engineering.
- **Token-Aware Preprocessing**: Adapts raw text data for ML through lowercasing, space normalization, and special character removal, improving baseline model accuracy.
- **Algorithm Benchmarking**: Benchmarks traditional ML against state-of-the-art Transformers.
- **Performance Trade-offs Analysis**: Tracks accuracy, F1 score, inference latency (ms/sample), training time, and compute cost (memory profiling) to identify optimal model configurations.
- **MLOps Tracking**: Fully integrated with Weights & Biases (W&B) to track 20+ experimental runs and hyperparameters systematically.

## Architecture

```
nlp_pipeline/
├── data/                    # Processed data cache (auto-generated)
├── saved_models/            # Local model checkpoints (auto-generated)
├── requirements.txt         # Project dependencies
├── src/
│   ├── config.py            # Global project configuration
│   ├── data_processing.py   # Data preparation, filtering & feature engineering
│   ├── evaluate.py          # Metrics and profiling utilities
│   ├── train.py             # Main execution script and W&B logging
│   └── models/
│       ├── baseline_model.py     # TF-IDF + Logistic Regression
│       └── transformer_model.py  # PyTorch/HuggingFace Wrapper
```

## Installation

1. Clone this repository.
2. Ensure you have Python 3.8+ installed.
3. Install the dependencies:
```bash
pip install -r requirements.txt
```

4. Set up your Weights & Biases account for experiment tracking:
```bash
wandb login
```

## Usage

The `train.py` script serves as the main entry point to run the data preparation pipeline and initiate a benchmark run.

### Track the Baseline Model
```bash
python -m src.train --model baseline
```

### Track a Transformer Model
```bash
# Available models: bert, distilbert, roberta
python -m src.train --model distilbert
```

### Quick Testing (Dry Run)
You can limit the number of samples to process to quickly verify the pipeline functionality without waiting for full dataset processing.
```bash
python -m src.train --model roberta --samples 1000
```
