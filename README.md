# Credit Card Fraud Detection

This project builds machine learning models to detect fraudulent credit card transactions using algorithms like Logistic Regression, Decision Trees, and Random Forests.

## Project structure

- `fraud_detection_model.py` — main training & evaluation script
- `data/creditcard.csv` — dataset file (not included; download separately)
- `requirements.txt` — Python dependencies

## Dataset

You can use the popular Kaggle dataset **"Credit Card Fraud Detection"** which contains anonymized transaction features (`V1`-`V28`), `Time`, `Amount`, and the target column `Class` (1 = fraud, 0 = legitimate).

Download it from Kaggle and place the CSV as:

```text
fraud_detection/data/creditcard.csv
```

## Setup

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the script

From the `fraud_detection` folder, run:

```bash
python fraud_detection_model.py --models all
```

This will:

- Load the dataset
- Perform a stratified train/test split
- Train Logistic Regression, Decision Tree, and Random Forest models
- Print confusion matrices, classification reports, and ROC-AUC scores

You can also train a specific model, for example:

```bash
python fraud_detection_model.py --models logistic
python fraud_detection_model.py --models tree
python fraud_detection_model.py --models forest
```

## Next steps / extensions

- Try hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`
- Log metrics to a file (CSV/JSON) for comparison
- Plot ROC curves and precision–recall curves
- Save trained models using `joblib` and create a separate inference script
