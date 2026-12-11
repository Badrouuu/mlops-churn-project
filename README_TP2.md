# TP 2 — Déploiement en Production (FastAPI & Docker), Monitoring de Data Drift et CI/CD

Ce document présente la synthèse technique du TP 2 réalisé dans le cadre du projet `mlops-churn-project` (industrialisation du modèle de prédiction de churn télécom développé au TP 1).

---

## 1. Architecture de serving

### Rôle de la validation Pydantic avant `model.predict()`

Dans `src/app.py`, le schéma `ClientFeatures` (héritant de `pydantic.BaseModel`) agit comme un contrat d'interface strict en amont de l'inférence :

- **Contrôle des types** : vérification automatique que `anciennete_mois` et `appels_sav` sont des entiers (`int`), `facture_mensuelle` un flottant (`float`), et `type_contrat` l'une des modalités connues (`Literal["Mensuel", "Un_an", "Deux_ans"]`).
- **Contrôle des règles métier** : application de bornes explicites via `Field(...)` (`0 <= anciennete_mois <= 120`, `0 < facture_mensuelle <= 500`, `0 <= appels_sav <= 50`).
- **Rejet en amont (HTTP 422)** : toute requête invalide (par exemple `facture_mensuelle = -50.0` ou type de contrat inconnu) est rejetée par FastAPI avec un statut `422 Unprocessable Entity` **avant** tout appel à `model.predict()` (comportement couvert par `test_predict_validation_error` dans `tests/test_api.py`).

Cette couche de validation évite les erreurs d'exécution dans le pipeline Scikit-learn (types incompatibles, catégories inconnues pour le `OneHotEncoder`), prévient les prédictions aberrantes sur des données corrompues (*garbage in, garbage out*) et génère automatiquement la documentation OpenAPI (`/docs`).

### Séparation entre `models/production_model/` et `mlruns/` dans Docker

Lors de la construction de l'image Docker, l'artefact de production (`models/production_model/`) est volontairement découplé du registre local MLflow (`mlruns/`, exclu via `.dockerignore`) pour trois raisons :

1. **Portabilité** : en mode fichier local, les métadonnées de `mlruns/` (`meta.yaml`) stockent des chemins absolus propres au poste de développement (`file:///...`), qui deviennent invalides à l'intérieur d'un conteneur Linux (`/app`). L'export via `mlflow.sklearn.save_model()` produit un répertoire autonome et directement chargeable par `mlflow.pyfunc.load_model()`.
2. **Légèreté de l'image** : `mlruns/` accumule l'ensemble de l'historique d'expérimentation (runs rejetés, graphiques, paramètres, artefacts intermédiaires) inutile en production. Embarquer uniquement `models/production_model/` réduit la taille de l'image et accélère le build et le déploiement.
3. **Séparation des responsabilités** : le suivi d'expériences et la gouvernance des versions relèvent de la phase d'entraînement, tandis que le conteneur de serving ne doit embarquer que l'artefact validé et immuable.

---

## 2. Analyse du Data Drift

L'audit statistique exécuté par `src/monitor.py` avec `DataDriftPreset` d'Evidently AI compare le jeu de référence (`data/raw/churn.csv`) aux données de production simulées (`data/raw/churn_production_drifted.csv`), hors variable cible `churn`.

D'après le rapport `drift_report.html`, une **dérive globale du jeu de données est détectée (`dataset_drift = True`)** : **2 variables sur 4** ont dérivé, soit une proportion de **50 %**, atteignant le seuil par défaut de `0.5` fixé par Evidently AI.

| Variable | Type | Test statistique Evidently AI | p-value observée | Seuil α | Statut |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `facture_mensuelle` | Numérique | Test de Kolmogorov-Smirnov (`K-S p_value`) | `0.0000` (≈ 0) | 0,05 | **Dérive détectée** |
| `type_contrat` | Catégorielle | Test du Chi-2 (`chi-square p_value`) | `0.0000` (≈ 0) | 0,05 | **Dérive détectée** |
| `anciennete_mois` | Numérique | Test de Kolmogorov-Smirnov (`K-S p_value`) | `0.9466` | 0,05 | Stable |
| `appels_sav` | Numérique | Test de Kolmogorov-Smirnov (`K-S p_value`) | `1.0000` (`0.999998`) | 0,05 | Stable |

Ces résultats sont cohérents avec la dérive simulée dans `src/generate_data.py` : hausse de +35 % des factures mensuelles et bascule massive vers les contrats `Mensuel` (80 % contre 55 % en référence), tandis que les distributions de `anciennete_mois` et `appels_sav` restent inchangées.

---

## 3. Boucle de rétroaction (CT — Continuous Training)

Pour automatiser le réentraînement lorsque `dataset_drift == True` dans `src/monitor.py`, on peut mettre en place une boucle de *Continuous Training* articulée autour de GitHub Actions :

1. **Exécution planifiée du monitoring** : un workflow dédié (ex. `.github/workflows/monitoring-ct.yml`) est déclenché périodiquement via `on: schedule` (cron quotidien ou hebdomadaire) pour récupérer le dernier lot de données de production et lancer `python src/monitor.py`.
2. **Exposition du signal de dérive** : `src/monitor.py` renvoie l'indicateur booléen `dataset_drift` de manière exploitable par la CI (écriture dans `$GITHUB_OUTPUT`, code de sortie dédié, ou appel HTTP `POST` à l'API REST GitHub sur l'endpoint `workflow_dispatch` / `repository_dispatch` authentifié par un token).
3. **Déclenchement du réentraînement (`src/train.py`)** : si `dataset_drift == True`, un job conditionnel (`if: steps.monitor.outputs.drift_detected == 'true'`) ou le workflow déclenché récupère les nouvelles données labellisées (versionnées avec DVC) et lance `python src/train.py`.
4. **Validation et promotion du modèle** : les performances du nouveau modèle (F1-score, ROC-AUC) sont comparées à celles du modèle `@production` actuel (*quality gate*). En cas de validation, la nouvelle version est enregistrée et promue sous l'alias `@production` dans MLflow Model Registry, puis réexportée dans `models/production_model/`.
5. **Intégration et redéploiement (CI/CD)** : la mise à jour de `models/production_model/` est poussée sur une branche (ou via une Pull Request automatique), ce qui déclenche `.github/workflows/mlops-ci.yml` pour relancer la suite `pytest -v`, reconstruire l'image Docker, la publier sur un registre (GHCR / Docker Hub) et redéployer l'API en production.

---

## 4. Preuves de validation

### Rapport de Data Drift (`drift_report.html`)

Vue synthétique du rapport Evidently AI confirmant la détection d'une dérive sur 50 % des variables (`facture_mensuelle` et `type_contrat`) :

![Rapport de Data Drift Evidently AI](docs/screenshots/drift_report.png)

### Pipeline CI/CD au vert (GitHub Actions)

Exécution réussie du workflow `MLOps CI Pipeline` sur la branche `master` et détail des étapes validées (`pytest -v` et `docker build`) :

![Exécution MLOps CI Pipeline au vert](docs/screenshots/github_actions_run.png)

![Détail des étapes du job test-and-build](docs/screenshots/github_actions_ci.png)
