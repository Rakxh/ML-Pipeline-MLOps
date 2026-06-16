import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier


def train_model(
    train_path="data/train_processed.csv",
    test_path="data/test_processed.csv",
    model_dir="models",
):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
    }

    mlflow.set_experiment("ml-pipeline-mlops")

    with mlflow.start_run():
        base_model = XGBClassifier(eval_metric="logloss", random_state=42)
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, scoring="accuracy", n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        predictions = best_model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)

        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

        mlflow.sklearn.log_model(
            best_model, "model", registered_model_name="ml_pipeline_mlops_model"
        )

        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(best_model, os.path.join(model_dir, "model.pkl"))

        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1 Score: {f1:.4f}")

    return best_model, accuracy


if __name__ == "__main__":
    train_model()
