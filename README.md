# FastIA — MNIST Feedback Loop

Projet complet pour tester un modèle de classification MNIST en conditions proches de la production : l'utilisateur dessine un chiffre dans Streamlit, FastAPI retourne une prédiction, l'utilisateur corrige si nécessaire, les corrections sont stockées, puis un flow Prefect analyse les erreurs et déclenche un réentraînement optimisé avec Optuna.

## 1. Objectifs pédagogiques

- Proposer une interface utilisateur réactive pour dessiner un chiffre manuscrit.
- Exposer une API FastAPI avec les routes `/predict` et `/correct`.
- Stocker les corrections humaines avec métadonnées dans SQLite.
- Analyser les erreurs par classe pour détecter une dérive ou une baisse de performance.
- Déclencher un réentraînement automatique via Prefect lorsque le seuil d'erreurs est dépassé.
- Optimiser le CNN avec Optuna et journaliser les métriques avec MLflow.
- Fournir un projet modulaire, conteneurisé et exploitable depuis VS Code.

## 2. Architecture fonctionnelle

```text
Streamlit canvas
    ↓ image PNG 28x28
FastAPI /predict
    ↓ prédiction + confiance
Utilisateur corrige si besoin
    ↓
FastAPI /correct
    ↓
SQLite + images PNG
    ↓
Prefect analyse les erreurs par classe
    ↓
Réentraînement TensorFlow/Keras + Optuna
    ↓
Nouveau modèle versionné dans models/
```

## 3. Structure du projet

```text
fastia-m6b2-mnist-feedback/
├── api/
│   ├── main.py              # Routes FastAPI
│   ├── model_loader.py      # Chargement modèle + prédiction
│   ├── preprocessing.py     # Préparation image API
│   ├── schemas.py           # Schémas Pydantic
│   └── storage.py           # SQLite + images feedback
├── streamlit_app/
│   └── app.py               # Interface de dessin
├── training/
│   ├── preprocessing.py     # Chargement MNIST + feedbacks
│   ├── train.py             # Entraînement initial CNN
│   └── retrain_optuna.py    # Réentraînement optimisé
├── flows/
│   └── feedback_flow.py     # Analyse erreurs + déclencheur
├── data/
│   └── raw_feedback/        # Images corrigées
├── models/                  # Modèles Keras sauvegardés
├── monitoring/              # Exemple de datasource Grafana
├── tests/                   # Tests unitaires légers
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.streamlit
├── requirements.txt
└── README.md
```

## 4. Lancement rapide depuis VS Code

### Option A — Docker Compose recommandé

```bash
git clone <votre-repo>
cd fastia-m6b2-mnist-feedback
code .
docker compose up --build
```

Services disponibles :

- Streamlit : http://localhost:8501
- FastAPI : http://localhost:8000
- Documentation API : http://localhost:8000/docs

### Option B — Environnement Python local

```bash
python -m venv .venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scriptsctivate      # Windows PowerShell
pip install -r requirements.txt
```

Terminal 1 :

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Terminal 2 :

```bash
streamlit run streamlit_app/app.py
```

Terminal 3, pour entraîner le modèle initial si `models/mnist_cnn.keras` n'existe pas encore :

```bash
python -m training.train
```

## 5. Routes API

### `GET /health`

Vérifie que le service est disponible.

Réponse :

```json
{"status": "ok"}
```

### `POST /predict`

Reçoit une image et retourne une prédiction.

Arguments multipart :

| Nom | Type | Obligatoire | Description |
|---|---:|---:|---|
| `file` | fichier image | oui | Image PNG/JPG du chiffre dessiné. |

Réponse :

```json
{
  "prediction": 7,
  "confidence": 0.982,
  "top3": [
    {"class": 7, "score": 0.982},
    {"class": 1, "score": 0.011},
    {"class": 9, "score": 0.004}
  ]
}
```

### `POST /correct`

Stocke l'image, la prédiction et la correction humaine.

Arguments multipart/form-data :

| Nom | Type | Obligatoire | Description |
|---|---:|---:|---|
| `file` | fichier image | oui | Image PNG du chiffre. |
| `predicted` | entier | oui | Classe prédite par le modèle. |
| `corrected` | entier | oui | Classe correcte validée par l'utilisateur. |
| `confidence` | flottant | oui | Score de confiance de la prédiction. |

Réponse :

```json
{"status": "saved", "feedback_id": 1}
```

## 6. Fonctions principales : objectifs et arguments

### `api.preprocessing.preprocess_image_bytes(image_bytes)`

Objectif : convertir une image reçue par l'API en tenseur compatible MNIST.

Arguments :

- `image_bytes` : contenu binaire de l'image envoyée.

Retour : tableau NumPy de forme `(1, 28, 28, 1)`, normalisé entre 0 et 1.

### `api.preprocessing.image_bytes_to_png(image_bytes)`

Objectif : standardiser une image reçue en PNG 28x28 niveaux de gris avant stockage.

Arguments :

- `image_bytes` : contenu binaire de l'image source.

Retour : image PNG sous forme de bytes.

### `api.model_loader.build_fallback_model()`

Objectif : construire une architecture CNN de secours si aucun modèle sauvegardé n'est présent.

Arguments : aucun.

Retour : modèle Keras compilé.

### `api.model_loader.load_model()`

Objectif : charger `models/mnist_cnn.keras` une seule fois et le garder en cache mémoire.

Arguments : aucun.

Retour : modèle Keras prêt pour l'inférence.

### `api.model_loader.predict_digit(image_array)`

Objectif : prédire le chiffre d'une image MNIST préparée.

Arguments :

- `image_array` : tenseur NumPy de forme `(1, 28, 28, 1)`.

Retour : tuple `(prediction, confidence, top3)`.

### `api.storage.init_db(db_path=DB_PATH)`

Objectif : créer la base SQLite et la table `feedback` si nécessaire.

Arguments :

- `db_path` : chemin de la base SQLite. Valeur par défaut : `data/feedback.db`.

Retour : aucun.

### `api.storage.save_feedback(image_bytes, predicted, corrected, confidence, source="streamlit", db_path=DB_PATH)`

Objectif : enregistrer une correction utilisateur et l'image associée.

Arguments :

- `image_bytes` : image PNG à archiver.
- `predicted` : classe prédite par le modèle.
- `corrected` : classe validée par l'utilisateur.
- `confidence` : confiance associée à la prédiction.
- `source` : origine du feedback, par défaut `streamlit`.
- `db_path` : chemin de la base SQLite.

Retour : identifiant SQLite du feedback créé.

### `api.storage.fetch_feedback(db_path=DB_PATH, only_unused=False)`

Objectif : récupérer les feedbacks pour analyse ou réentraînement.

Arguments :

- `db_path` : chemin de la base SQLite.
- `only_unused` : filtre les lignes non utilisées pour le réentraînement.

Retour : liste de dictionnaires.

### `streamlit_app.app.canvas_to_png_bytes(image_data)`

Objectif : convertir le canvas Streamlit en image PNG 28x28.

Arguments :

- `image_data` : image RGBA retournée par `streamlit-drawable-canvas`.

Retour : bytes PNG.

### `streamlit_app.app.call_predict_api(image_bytes)`

Objectif : envoyer l'image à FastAPI `/predict`.

Arguments :

- `image_bytes` : image PNG du chiffre dessiné.

Retour : dictionnaire JSON de prédiction.

### `streamlit_app.app.call_correct_api(image_bytes, predicted, corrected, confidence)`

Objectif : envoyer une correction utilisateur à FastAPI `/correct`.

Arguments :

- `image_bytes` : image PNG du chiffre.
- `predicted` : classe prédite.
- `corrected` : classe correcte.
- `confidence` : score de confiance.

Retour : dictionnaire JSON de confirmation.

### `training.preprocessing.load_mnist_dataset()`

Objectif : charger MNIST et normaliser les images.

Arguments : aucun.

Retour : `(x_train, y_train, x_test, y_test)`.

### `training.preprocessing.load_feedback_images(rows)`

Objectif : transformer les feedbacks SQLite en tensors d'entraînement.

Arguments :

- `rows` : lignes de feedback retournées par `fetch_feedback`.

Retour : `(x_feedback, y_feedback)`.

### `training.preprocessing.merge_mnist_with_feedback(x_train, y_train, x_feedback, y_feedback)`

Objectif : concaténer les données MNIST et les corrections collectées.

Arguments :

- `x_train` : images MNIST.
- `y_train` : labels MNIST.
- `x_feedback` : images corrigées.
- `y_feedback` : labels corrigés.

Retour : `(x_merged, y_merged)`.

### `training.train.build_model(lr=1e-3, dropout=0.3)`

Objectif : construire le CNN de classification.

Arguments :

- `lr` : learning rate de l'optimiseur Adam.
- `dropout` : taux de dropout.

Retour : modèle Keras compilé.

### `training.train.train_initial_model(epochs=5, batch_size=128, model_path="models/mnist_cnn.keras")`

Objectif : entraîner et sauvegarder le modèle initial.

Arguments :

- `epochs` : nombre maximal d'époques.
- `batch_size` : taille des batchs.
- `model_path` : chemin de sauvegarde.

Retour : dictionnaire de métriques.

### `training.retrain_optuna.objective(trial, x_train, y_train, x_val, y_val)`

Objectif : définir l'objectif Optuna à maximiser.

Arguments :

- `trial` : essai Optuna.
- `x_train`, `y_train` : données d'entraînement.
- `x_val`, `y_val` : données de validation.

Retour : accuracy de validation maximale.

### `training.retrain_optuna.retrain_with_optuna(n_trials=10, model_path="models/mnist_cnn.keras")`

Objectif : réentraîner le modèle avec Optuna et sauvegarder le meilleur modèle.

Arguments :

- `n_trials` : nombre d'essais Optuna.
- `model_path` : chemin du modèle final.

Retour : meilleurs paramètres, métriques et nombre de feedbacks utilisés.

### `flows.feedback_flow.load_feedback_dataframe()`

Objectif : charger les feedbacks dans un DataFrame pandas.

Arguments : aucun.

Retour : DataFrame de corrections.

### `flows.feedback_flow.detect_drift_candidates(df, threshold=10)`

Objectif : identifier les classes dont le nombre d'erreurs dépasse le seuil.

Arguments :

- `df` : DataFrame des feedbacks.
- `threshold` : nombre minimal d'erreurs par classe.

Retour : liste des classes problématiques.

### `flows.feedback_flow.run_retraining(problem_classes)`

Objectif : exécuter le script de réentraînement si une dérive est détectée.

Arguments :

- `problem_classes` : classes dont le volume d'erreurs dépasse le seuil.

Retour : booléen indiquant si le réentraînement a été lancé.

### `flows.feedback_flow.feedback_monitoring_flow(threshold=10)`

Objectif : orchestrer l'analyse des erreurs et le déclenchement du réentraînement.

Arguments :

- `threshold` : seuil d'erreurs par classe.

Retour : résumé du flow.

## 7. Exécution Prefect

Exécution manuelle :

```bash
python -m flows.feedback_flow
```

Création d'un déploiement horaire :

```bash
prefect deploy flows/feedback_flow.py:feedback_monitoring_flow   --name hourly-feedback-analysis   --cron "0 * * * *"
```

## 8. Monitoring et métriques

MLflow journalise :

- hyperparamètres d'entraînement ;
- accuracy et loss de test ;
- nombre de feedbacks intégrés ;
- paramètres Optuna retenus.

Lancement local de MLflow :

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Métriques recommandées pour le README de rendu :

- accuracy initiale ;
- accuracy après réentraînement ;
- taux d'erreur par classe ;
- classes les plus corrigées ;
- nombre d'images collectées ;
- fréquence de déclenchement du réentraînement.

## 9. Conditions de déclenchement du cycle d'amélioration

Le flow Prefect lance un réentraînement si au moins une classe corrigée dépasse `ERROR_THRESHOLD`, fixé par défaut à 10 erreurs.

Exemple : si la classe réelle `8` est souvent prédite comme `3`, les corrections s'accumulent dans SQLite. Une fois le seuil atteint, Prefect déclenche `training.retrain_optuna`.

## 10. Tests

```bash
pytest -q
```

Le test fourni vérifie que la préparation d'image retourne un tenseur normalisé et compatible MNIST.

## 11. Bonnes pratiques de rendu GitHub

- Ne pas versionner les bases SQLite réelles ni les images de feedback utilisateur.
- Versionner le code, les configurations Docker, le README et les scripts.
- Fournir un modèle léger de démonstration si la taille est acceptable.
- Documenter les métriques avant/après et les choix d'architecture.
- Ajouter des captures d'écran de Streamlit, FastAPI `/docs` et MLflow.

## 12. Limites connues

- MNIST est plus propre que des formulaires manuscrits réels.
- Le modèle de secours non entraîné sert uniquement à éviter un crash si aucun modèle n'est présent.
- Pour une vraie production, il faut ajouter authentification, traçabilité renforcée et validation de schéma plus stricte.
