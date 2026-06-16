import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


def engineer_features(
    train_path="data/train.csv",
    test_path="data/test.csv",
    output_dir="data",
    scaler_dir="models",
):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(scaler_dir, exist_ok=True)

    pd.DataFrame(X_train_scaled, columns=X_train.columns).assign(
        target=y_train.values
    ).to_csv(os.path.join(output_dir, "train_processed.csv"), index=False)

    pd.DataFrame(X_test_scaled, columns=X_test.columns).assign(
        target=y_test.values
    ).to_csv(os.path.join(output_dir, "test_processed.csv"), index=False)

    joblib.dump(scaler, os.path.join(scaler_dir, "scaler.pkl"))

    return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    engineer_features()
