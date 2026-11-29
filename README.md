# Beyond Sentiment Accuracy: Measuring Semantic Consistency and Robustness of NLP Models Under Linguistic and Distribution Shifts

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)]()
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab%20%7C%20Mac-green.svg)]()

## 1. Project Overview

Traditional sentiment classification research primarily focuses on predictive accuracy. However, a model with high accuracy may still behave inconsistently when reviews are paraphrased, contain typographical errors, or originate from previously unseen products or different time periods.

This project investigates sentiment classification beyond conventional accuracy by evaluating semantic consistency, counterfactual sensitivity, and robustness under linguistic and distribution shifts.

The research compares traditional machine learning and neural network architectures using multiple evaluation protocols.

### Research Objectives

1. Establish baseline sentiment classification performance.
2. Measure prediction consistency under meaning-preserving paraphrases.
3. Evaluate model sensitivity to sentiment-changing counterfactual transformations.
4. Measure robustness against typographical errors.
5. Evaluate generalization to unseen products.
6. Evaluate temporal generalization using chronological data splits.
7. Compare traditional machine learning and neural network architectures.

## 2. Dataset

**Amazon Fine Food Reviews Dataset**

Source: [Kaggle – Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

The dataset contains customer reviews and associated product ratings.

### Label Construction

| Rating | Sentiment | Label |
|---|---|---|
| 1–2 | Negative | 0 |
| 3 | Excluded | — |
| 4–5 | Positive | 1 |

Neutral reviews with a rating of 3 are excluded from binary sentiment classification.

### Data Preprocessing

The preprocessing pipeline includes:

- Removing duplicate review IDs.
- Removing invalid and neutral ratings.
- Handling missing review text and product information.
- Cleaning and normalizing review text.
- Creating labels from ratings.
- Preparing grouped, product-disjoint, and chronological data splits.

## 3. Experimental Design

The project uses three evaluation protocols to investigate different types of generalization.

| Protocol | Description | Research objective |
|---|---|---|
| `standard_text_grouped` | Stratified splits with normalized review-text grouping | Standard generalization without normalized-text group leakage |
| `product_disjoint` | Train, validation, and test sets separated by product | Generalization to unseen products |
| `chronological` | Time-ordered train, validation, and test sets | Generalization to future reviews |

Each protocol has separate training, validation, and test datasets.

The test set is reserved for final evaluation. Model selection and hyperparameter tuning use validation data.

## 4. Models

The project investigates the following model architectures.

### 4.1 TF-IDF + Logistic Regression

Traditional machine learning baseline.

Configuration includes:

- TF-IDF feature extraction.
- Unigram and bigram features.
- Logistic Regression classifier.
- Validation-based hyperparameter selection.
- Class-weight experimentation.

### 4.2 BiLSTM

A Bidirectional Long Short-Term Memory neural network for sequence-based sentiment classification.

The implementation includes:

- Trainable word embeddings.
- Bidirectional LSTM layers.
- Masked sequence pooling.
- Dropout regularization.
- Classification layer.
- AdamW optimization.
- Validation-based model selection.

### 4.3 DistilBERT

Planned transformer-based sentiment classification experiment.

The objective is to investigate whether contextual language representations improve predictive performance and robustness compared with traditional machine learning and recurrent neural networks.

## 5. Robustness Evaluation

### 5.1 Typographical Robustness

Evaluates model performance under deterministic character-level typo perturbations.

Measurements include:

- Clean Macro-F1.
- Perturbed Macro-F1.
- Performance degradation.
- Prediction consistency.

The perturbation rate represents the proportion of selected reviews that receive a typo, not the proportion of characters modified.

### 5.2 Semantic Consistency

Evaluates whether predictions remain consistent when review wording changes without changing the underlying sentiment.

Paraphrase evaluation measures:

- Original prediction accuracy.
- Transformed prediction accuracy.
- Prediction consistency.
- Conditional consistency given a correct original prediction.

### 5.3 Counterfactual Sensitivity

Evaluates whether models respond appropriately when a review is transformed to express the opposite sentiment.

Measurements include:

- Original prediction accuracy.
- Counterfactual prediction accuracy.
- Prediction flip rate.
- Counterfactual target accuracy.
- Target-directed success.

### Human Validation

Semantic challenge examples require human validation.

The evaluation pipeline excludes pending or unvalidated examples. AI-generated transformation candidates are treated as drafts until the required human review and approval process is completed.

## 6. Project Structure

```text
sentiment-robustness-research/
│
├── src/
│   ├── data/
│   │   ├── preprocessing.py
│   │   ├── splitting.py
│   │   ├── audit_splits.py
│   │   └── prepare_challenge_set.py
│   │
│   ├── models/
│   │   └── bilstm.py
│   │
│   ├── evaluation/
│   │   ├── audit_cross_split_text.py
│   │   ├── evaluate_typo_robustness.py
│   │   └── evaluate_semantic_challenge.py
│   │
│   └── train_bilstm.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── challenge/
│
├── results/
│   ├── baseline/
│   └── robustness/
│
├── notebooks/
│
├── requirements.txt
├── .gitignore
└── README.md
```

Large datasets, model checkpoints, and experiment outputs are maintained outside GitHub, preferably in Google Drive.

## 7. Installation

### Prerequisites

- Python 3.x
- Git
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- PyArrow

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/sentiment-robustness-research.git

cd sentiment-robustness-research
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For an environment-specific installation, refer to the PyTorch installation instructions:

https://pytorch.org/get-started/locally/

## 8. Running Experiments

Run commands from the project root.

### 8.1 Data Preparation

```bash
python src/data/preprocessing.py
```

Generate the experimental splits:

```bash
python src/data/splitting.py
```

Audit the splits:

```bash
python src/data/audit_splits.py
```

Check the actual command-line arguments supported by each script if your local version requires additional parameters.

### 8.2 TF-IDF Baseline

Run the baseline training implementation using its supported configuration and evaluation scripts.

See the source code and experiment configuration for the exact execution commands.

### 8.3 BiLSTM Training

Run one protocol:

```bash
PYTHONPATH=. python src/train_bilstm.py \
  --protocol standard_text_grouped \
  --device auto \
  --epochs 8 \
  --batch-size 128 \
  --max-length 128
```

Run all three protocols:

```bash
PYTHONPATH=. python src/train_bilstm.py \
  --protocol all \
  --device auto \
  --epochs 8 \
  --batch-size 128 \
  --max-length 128
```

### 8.4 Typographical Robustness

```bash
python src/evaluation/evaluate_typo_robustness.py
```

Use the script's supported arguments to select the model, protocol, and perturbation settings.

### 8.5 Semantic Challenge Evaluation

Run the preflight validation:

```bash
python src/data/inspect_semantic_challenge.py \
  --input data/challenge/semantic_challenge_pilot_20_candidates.csv
```

Run evaluation:

```bash
python src/evaluation/evaluate_semantic_challenge.py \
  --input data/challenge/semantic_challenge_pilot_20_candidates.csv \
  --protocol standard_text_grouped
```

Only appropriately human-validated examples are included in the evaluation.

## 9. Running on Google Colab

Google Colab provides access to NVIDIA GPU hardware for neural network training.

### Step 1: Enable GPU

Open Google Colab:

https://colab.research.google.com/

Select:

`Runtime → Change runtime type → T4 GPU`

### Step 2: Clone the repository

```python
!git clone https://github.com/YOUR_USERNAME/sentiment-robustness-research.git

%cd /content/sentiment-robustness-research
```

### Step 3: Install dependencies

```python
!pip install -r requirements.txt
```

### Step 4: Verify GPU

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### Step 5: Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

Keep the datasets in Google Drive and configure the project data paths to reference them.

### Step 6: Run BiLSTM

```python
!PYTHONPATH=. python src/train_bilstm.py \
  --protocol all \
  --device auto \
  --epochs 8 \
  --batch-size 128 \
  --max-length 128
```

Save checkpoints and experiment results to Google Drive to protect against Colab session disconnections.

## 10. Preliminary Experimental Results

### TF-IDF + Logistic Regression

Full-data baseline results:

| Evaluation Protocol | Accuracy | Macro-F1 |
|---|---:|---:|
| Standard text grouped | 94.24% | 89.54% |
| Product disjoint | 96.79% | 93.70% |
| Chronological | 94.54% | 90.68% |

### BiLSTM

Preliminary experiment using 20,000 training samples and five epochs:

| Metric | Result |
|---|---:|
| Test Accuracy | 87.08% |
| Test Macro-F1 | 78.51% |
| Negative F1 | 64.93% |
| Positive F1 | 92.08% |
| Best Validation Macro-F1 | 79.21% |

These BiLSTM results are from a reduced-data experiment and are not directly comparable to the full-data TF-IDF baseline.

### Semantic Challenge Pilot

Initial human-validated pilot evaluation:

| Metric | Paraphrase | Counterfactual |
|---|---:|---:|
| Validated pairs | 9 | 10 |
| Prediction consistency | 88.89% | 10.00% |
| Transformed accuracy | 100% | 100% |
| Prediction flip rate | — | 90.00% |

Counterfactual prediction flips are desirable when the transformation genuinely reverses sentiment. These results are preliminary because the pilot contains only 19 validated pairs.

## 11. Evaluation Metrics

The primary evaluation metrics are:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Macro-F1 | Equal-weighted performance across sentiment classes |
| Negative F1 | Negative sentiment classification performance |
| Positive F1 | Positive sentiment classification performance |
| Prediction consistency | Stability under meaning-preserving transformations |
| Prediction flip rate | Sensitivity to counterfactual transformations |
| Target-directed success | Correct response to intended sentiment reversal |

Macro-F1 is emphasized because the dataset has an imbalanced sentiment distribution.

## 12. Research Reproducibility

To support reproducibility:

- Maintain separate train, validation, and test splits.
- Avoid data leakage between experimental splits.
- Use validation data for hyperparameter selection.
- Keep the final test data untouched during model selection.
- Record model configurations and random seeds.
- Preserve evaluation metrics and prediction files.
- Maintain human annotation decisions for semantic challenge examples.
- Record the dataset version and preprocessing configuration.

## 13. Technology Stack

- Python
- PyTorch
- Scikit-learn
- Pandas
- NumPy
- TF-IDF
- Logistic Regression
- BiLSTM
- DistilBERT
- Google Colab
- Git and GitHub

## 14. Future Work

Planned extensions include:

1. Complete full-data BiLSTM experiments across all three protocols.
2. Implement DistilBERT training and evaluation.
3. Expand the human-validated semantic challenge dataset.
4. Compare robustness across all model architectures.
5. Investigate performance differences across sentiment classes.
6. Analyze failure cases under linguistic and distribution shifts.
7. Develop consolidated model comparison visualizations.

## 15. Citation
