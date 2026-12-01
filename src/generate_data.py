import numpy as np
import pandas as pd
import sys


def generate_churn_data(n_samples=1000, seed=42, drift=False):
    np.random.seed(seed)
    anciennete_mois = np.random.randint(1, 72, size=n_samples)
    facture_mensuelle = np.random.normal(65, 20, size=n_samples).clip(20, 130)
    appels_sav = np.random.poisson(1.5, size=n_samples)

    type_contrat = np.random.choice(
        ['Mensuel', 'Un_an', 'Deux_ans'],
        size=n_samples,
        p=[0.55, 0.25, 0.20]
    )

    if drift:
        facture_mensuelle = (facture_mensuelle * 1.35).clip(20, 180)
        type_contrat = np.random.choice(
            ['Mensuel', 'Un_an', 'Deux_ans'],
            size=n_samples,
            p=[0.80, 0.15, 0.05]
        )

    logit = (
        -1.5
        - 0.03 * anciennete_mois
        + 0.025 * facture_mensuelle
        + 0.45 * appels_sav
        + np.where(type_contrat == 'Mensuel', 1.2, np.where(type_contrat == 'Un_an', 0.2, -0.8))
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(n_samples) < prob).astype(int)

    df = pd.DataFrame({
        'anciennete_mois': anciennete_mois,
        'facture_mensuelle': np.round(facture_mensuelle, 2),
        'appels_sav': appels_sav,
        'type_contrat': type_contrat,
        'churn': churn
    })
    return df


if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"

    if version == "v1":
        df = generate_churn_data(n_samples=1000, seed=42, drift=False)
        df.to_csv("data/raw/churn.csv", index=False)
        print(f"Dataset v1 généré : {len(df)} lignes.")
    elif version == "v2":
        df_v1 = generate_churn_data(n_samples=1000, seed=42, drift=False)
        df_v2_new = generate_churn_data(n_samples=500, seed=99, drift=False)
        df_total = pd.concat([df_v1, df_v2_new], ignore_index=True)
        df_total.to_csv("data/raw/churn.csv", index=False)
        print(f"Dataset v2 généré : {len(df_total)} lignes.")
    elif version == "drifted":
        df_drift = generate_churn_data(n_samples=600, seed=123, drift=True)
        df_drift.to_csv("data/raw/churn_production_drifted.csv", index=False)
        print(f"Dataset drifted généré : {len(df_drift)} lignes.")