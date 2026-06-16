import json
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(
    model_path="models/model.pkl",
    test_path="data/test_processed.csv",
    output_path="metrics.json",
):
    model = joblib.load(model_path)
    test_df = pd.read_csv(test_path)

    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    predictions = model.predict(X_test)

    report = classification_report(y_test, predictions, output_dict=True)
    matrix = confusion_matrix(y_test, predictions).tolist()

    results = {
        "classification_report": report,
        "confusion_matrix": matrix,
    }

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    evaluate_model()
