import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


def main():
    # Chargement des jeux de reference et de production (sans la cible)
    reference_data = pd.read_csv("data/raw/churn.csv").drop(columns=["churn"])
    current_data = pd.read_csv("data/raw/churn_production_drifted.csv").drop(columns=["churn"])

    # Calcul des tests statistiques de derive (Kolmogorov-Smirnov, Wasserstein, Chi2)
    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(reference_data=reference_data, current_data=current_data)

    # Export du tableau de bord HTML interactif
    drift_report.save_html("drift_report.html")
    print("Rapport HTML genere : drift_report.html")

    # Extraction programmatique pour decision automatisee (alerte / reentrainement)
    result = drift_report.as_dict()
    drift_metrics = result["metrics"][0]["result"]
    dataset_drift = drift_metrics["dataset_drift"]
    n_drifted = drift_metrics["number_of_drifted_columns"]
    n_cols = drift_metrics["number_of_columns"]

    print(f"Derive globale detectee : {dataset_drift} ({n_drifted}/{n_cols} variables en derive)")
    if dataset_drift:
        print("ALERTE : Data Drift significatif detecte -> Reentrainement recommande !")


if __name__ == "__main__":
    main()