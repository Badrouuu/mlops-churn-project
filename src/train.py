import yaml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix


def load_params(path="params.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_pipeline(model_params):
    num_cols = ["anciennete_mois", "facture_mensuelle", "appels_sav"]
    cat_cols = ["type_contrat"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first"), cat_cols),
        ]
    )

    if model_params["type"] == "logistic_regression":
        clf = LogisticRegression(C=model_params["C"], random_state=42)
    elif model_params["type"] == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=model_params["n_estimators"],
            max_depth=model_params["max_depth"],
            random_state=42,
        )
    else:
        raise ValueError(f"Modèle non supporté: {model_params['type']}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def main():
    params = load_params()
    df = pd.read_csv(params["data"]["path"])

    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["data"]["test_size"],
        random_state=params["data"]["random_state"],
        stratify=y,
    )

    mlflow.set_experiment("Telco-Churn-Prediction")

    with mlflow.start_run():
        mlflow.log_params(params["data"])
        mlflow.log_params(params["model"])

        pipeline = build_pipeline(params["model"])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", auc)

        print(f"Run terminé -> Accuracy: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")

        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Matrice de Confusion")
        plt.ylabel("Réel")
        plt.xlabel("Prédit")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        plt.close()

        mlflow.log_artifact("confusion_matrix.png")

        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_train.iloc[:3],
        )


if __name__ == "__main__":
    main()