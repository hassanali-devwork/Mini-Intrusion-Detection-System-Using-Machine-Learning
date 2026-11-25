import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_FILE = MODEL_DIR / "random_forest_ids.joblib"
PREPROCESSOR_FILE = MODEL_DIR / "preprocessor.joblib"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_FILE}\nRun train_model.py first.")
    if not PREPROCESSOR_FILE.exists():
        raise FileNotFoundError(f"Preprocessor not found: {PREPROCESSOR_FILE}\nRun preprocessing.py first.")
    model = joblib.load(MODEL_FILE)
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    return model, preprocessor

def load_new_data(input_file):
    input_file = Path(input_file)
    if not input_file.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_file}")
    if input_file.suffix.lower() != ".csv":
        raise ValueError("Please provide a CSV file.")
    df = pd.read_csv(input_file, low_memory=False)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    if df.empty:
        raise ValueError("The uploaded CSV contains no records.")
    return df

def prepare_features(df, preprocessor):
    df = df.copy()
    actual_labels = None
    if "label" in df.columns:
        actual_labels = pd.to_numeric(df["label"], errors="coerce")
    expected_features = list(preprocessor.feature_names_in_)
    df = df.drop(columns=["id", "attack_cat", "label"], errors="ignore")
    numerical_features = []
    categorical_features = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "numerical":
            numerical_features = list(columns)
        elif name == "categorical":
            categorical_features = list(columns)
    missing_columns = [col for col in expected_features if col not in df.columns]
    if missing_columns:
        print(f"Warning: Some input features are missing: {missing_columns}")
        print("Missing features will be handled by the imputer.")
    X = df.reindex(columns=expected_features).copy()
    for column in numerical_features:
        X[column] = pd.to_numeric(X[column], errors="coerce")
    X[numerical_features] = X[numerical_features].replace([np.inf, -np.inf], np.nan)
    for column in categorical_features:
        X[column] = X[column].astype("object")
    return X, actual_labels

def transform_features(X, preprocessor):
    X_processed = preprocessor.transform(X)
    X_processed = sparse.csr_matrix(X_processed, dtype=np.float32)
    return X_processed

def predict_traffic(model, X_processed):
    predictions = model.predict(X_processed)
    probabilities = model.predict_proba(X_processed)
    attack_index = list(model.classes_).index(1)
    attack_probabilities = probabilities[:, attack_index]
    confidence = np.max(probabilities, axis=1)
    return predictions, attack_probabilities, confidence

def create_prediction_report(original_df, predictions, attack_probabilities, confidence, actual_labels=None):
    results = original_df.copy()
    results["predicted_label"] = predictions
    results["prediction"] = np.where(predictions == 1, "Attack", "Benign")
    results["attack_probability"] = attack_probabilities
    results["confidence"] = confidence
    if actual_labels is not None:
        results["actual_label"] = actual_labels.to_numpy()
        results["actual_class"] = actual_labels.map({0: "Benign", 1: "Attack"}).to_numpy()
    suspicious_records = results[results["predicted_label"] == 1].copy()
    return results, suspicious_records

def save_predictions(results, suspicious_records, output_file):
    output_file = Path(output_file)
    if not output_file.is_absolute():
        output_file = PROJECT_DIR / output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    suspicious_file = output_file.with_name(output_file.stem + "_suspicious.csv")
    results.to_csv(output_file, index=False)
    suspicious_records.to_csv(suspicious_file, index=False)

def compare_with_actual_labels(actual_labels, predictions):
    if actual_labels is None:
        return
    valid = actual_labels.notna()
    if not valid.any():
        print("No valid actual labels available for comparison.")
        return
    actual = actual_labels[valid].astype(int).to_numpy()
    predicted = predictions[valid.to_numpy()]
    if not set(np.unique(actual)).issubset({0, 1}):
        print("Actual labels are not binary; skipping comparison.")
        return
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    print(f"Accuracy:  {accuracy_score(actual, predicted) * 100:.2f}%")
    print(f"Precision: {precision_score(actual, predicted, zero_division=0) * 100:.2f}%")
    print(f"Recall:    {recall_score(actual, predicted, zero_division=0) * 100:.2f}%")
    print(f"F1-score:  {f1_score(actual, predicted, zero_division=0) * 100:.2f}%")

def main():
    parser = argparse.ArgumentParser(description="Mini IDS Network Traffic Prediction")
    parser.add_argument("--input", required=True, help="Path to the network traffic CSV file.")
    parser.add_argument("--output", default="results/predictions.csv", help="Path to save the prediction CSV.")
    args = parser.parse_args()
    model, preprocessor = load_model()
    original_df = load_new_data(args.input)
    X, actual_labels = prepare_features(original_df, preprocessor)
    X_processed = transform_features(X, preprocessor)
    predictions, attack_probabilities, confidence = predict_traffic(model, X_processed)
    results, suspicious_records = create_prediction_report(original_df, predictions, attack_probabilities, confidence, actual_labels)
    save_predictions(results, suspicious_records, args.output)
    compare_with_actual_labels(actual_labels, predictions)

if __name__ == "__main__":
    main()
