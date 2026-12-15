# Restauration de Photos Anciennes (Super-Résolution x4)

Projet étudiant pour le module **Deep Learning Avancé & MLOps** (TEK-UP).

---

## 1. Objectif du projet

Restaurer des images basse résolution (anciennes / dégradées) vers une haute résolution avec un facteur d'agrandissement de **x4**, en s'appuyant sur le jeu de données **DIV2K**.

### Périmètre du projet
- Baseline **SRResNet** (Person 1) et candidat **SRGAN** (Person 2), avec facteur x4.
- Pipeline de données existant versionné par **DVC** et stockage distant Google Drive.
- Évaluation existante avec PSNR, SSIM, LPIPS et FID, et exports de résultats stockés.
- Suivi d'expériences et registre de modèles **MLflow**.
- API **FastAPI**, interface **React/Nginx**, **Docker Compose**, orchestration Prefect facultative,
  et métriques opérationnelles Prometheus/Grafana facultatives.

---

## 2. Installation de l'environnement

```bash
# 1. Cloner le dépôt et se placer dans le projet
git clone <URL_DU_DEPOT>
cd restauration-photos-ia

# 2. Créer un environnement virtuel Python
python -m venv .venv

# 3. Activer l'environnement
# Sur Windows (PowerShell) :
.venv\Scripts\Activate.ps1
# Sur Linux / macOS :
# source .venv/bin/activate

# 4. Installer les dépendances
pip install -r requirements.txt
```

---

## 3. Configuration DVC et récupération des données

Le stockage distant des données est hébergé sur Google Drive via DVC. Pour des raisons de sécurité, les identifiants OAuth Google Drive ne sont **jamais** versionnés dans Git et doivent être configurés en local.

### 3.1 Configuration locale des identifiants OAuth

Exécutez les commandes suivantes en remplaçant `<VOTRE_CLIENT_ID>` et `<VOTRE_CLIENT_SECRET>` par vos identifiants Google Cloud Console fournis dans le guide DVC :

```bash
# Configuration locale (enregistrée dans .dvc/config.local, ignorée par Git)
dvc remote modify --local storage gdrive_client_id <VOTRE_CLIENT_ID>
dvc remote modify --local storage gdrive_client_secret <VOTRE_CLIENT_SECRET>
```

> ⚠️ **Important :** Ne committez jamais votre `gdrive_client_secret`. Le flag `--local` garantit que ces paramètres sont stockés dans `.dvc/config.local`, qui figure déjà dans `.dvc/.gitignore`.

### 3.2 Téléchargement des données

Une fois les identifiants configurés, récupérez les données :

```bash
dvc pull
```

*Note : Lors du premier `dvc pull`, une page web s'ouvrira dans votre navigateur pour valider l'autorisation d'accès Google Drive.*

### 3.3 Pipeline DVC (Reproduction et synchronisation)

Pour exécuter ou reproduire le pipeline de dégradation des données :

```bash
# Exécuter les étapes du pipeline définies dans dvc.yaml
dvc repro

# Pousser les nouvelles données ou modifications vers le remote Google Drive
dvc push
```

---

## 4. Structure du projet

L'arborescence respecte la structure demandée :

```text
restauration-photos-ia/
├── data/
│   ├── raw/                    # Données brutes DIV2K HR (suivies par data/raw.dvc)
│   │   ├── DIV2K_train_HR/     # 800 images HR originales
│   │   └── DIV2K_valid_HR/     # 100 images HR validation
│   └── processed/              # Données générées (suivies par dvc.yaml)
│       ├── train_LR/           # 800 images dégradées (facteur x4)
│       └── valid_LR/           # 100 images dégradées (facteur x4)
├── splits/                     # Répartition stricte des données
│   ├── train.txt               # 700 images d'entraînement (issues de train_HR/train_LR)
│   ├── test.txt                # 100 images de test (issues de train_HR/train_LR)
│   └── val.txt                 # 100 images de validation (issues de valid_HR/valid_LR)
├── src/
│   ├── data/
│   │   ├── degrade.py          # Script de dégradation (flou, sous-échantillonnage, bruit, JPEG)
│   │   ├── split.py            # Génération des fichiers de split
│   │   └── dataset.py          # Datasets PyTorch (SRResNetDataset et BicubicUpscaleDataset)
│   ├── models/
│   │   ├── srresnet.py         # Architecture SRResNet x4
│   │   ├── train.py            # Entraînement et suivi MLflow
│   │   └── evaluate.py         # Évaluation des métriques et export ONNX
│   ├── utils/
│   │   └── metrics.py          # Calcul mathématique du PSNR et du SSIM
│   └── predict.py              # Inférence / restauration d'une image
├── dvc.yaml                    # Définition des étapes du pipeline DVC
├── params.yaml                 # Centralisation des hyperparamètres (dégradation, modèle, train)
├── requirements.txt            # Liste des dépendances du projet
└── README.md                   # Documentation du projet
```

---

## 5. Entraînement, Évaluation et Utilisation

### 5.1 Lancer l'entraînement

L'entraînement utilise les hyperparamètres définis dans `params.yaml` et enregistre les runs dans **MLflow** :

```bash
python src/models/train.py --config params.yaml
```

Les meilleurs poids sont automatiquement sauvegardés dans `checkpoints/srresnet_best.pt`.

### 5.2 Suivi des métriques avec MLflow

Pour visualiser les courbes de perte, l'évolution du PSNR/SSIM et les échantillons d'images :

```bash
mlflow ui
```

Accédez à l'interface via votre navigateur sur [http://localhost:5000](http://localhost:5000).

### 5.3 Évaluation sur le jeu de test

Pour calculer les scores finaux (PSNR et SSIM) sur les 100 images du split `test` :

```bash
python src/models/evaluate.py --checkpoint checkpoints/srresnet_best.pt --split test
```

### 5.4 Export ONNX

Pour exporter le modèle entraîné au format ONNX (utilisable pour le déploiement backend et l'inférence optimisée) :

```bash
python src/models/evaluate.py --checkpoint checkpoints/srresnet_best.pt --export-onnx checkpoints/srresnet.onnx
```

### 5.5 Inférence sur une image

Pour restaurer une image dégradée basse résolution :

```bash
python src/predict.py --input chemin/vers/image_lr.png --output chemin/vers/image_restauree.png --checkpoint checkpoints/srresnet_best.pt
# Ou directement avec le meilleur modèle en Production :
python src/predict.py --input chemin/vers/image_lr.png --output chemin/vers/image_restauree.png --use-production
```

---

## 6. Personne 2 : SRGAN, Registre MLflow, Monitoring & API

### 6.1 Résultats finaux (test split, 100 images × 4 patchs = 400 patchs)

| Modèle | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| Bicubique | 22.7118 | 0.5378 | 0.7697 | 236.63 |
| SRResNet (baseline) | **23.6237** | **0.5917** | 0.5829 | 220.49 |
| SRGAN (run 2, epoch 18) | 22.9733 | 0.5396 | **0.4332** | **194.17** |

### 6.2 Standardisation MLflow & Registre (`Staging` / `Production`)

- Le nom officiel du modèle enregistré est `SR_SuperResolution_Generator`, utilisé par l'API et le manifest.
- Le statut par défaut du registre est en lecture seule. Les commandes de staging peuvent enregistrer de nouvelles runs/versions quand elles sont explicitement lancées.
- La promotion réutilise la garde existante : LPIPS et FID doivent s'améliorer, la baisse de PSNR doit rester au plus à 1,5 dB, et un incumbent ainsi que des métriques finies sont requis.
- Le passage à Production demande une approbation explicite en plus de la garde. Aucun changement automatique du pointeur Production n'est effectué.
- La base MLflow, les runs, artifacts et versions existants ne sont ni migrés ni supprimés.

### 6.3 Monitoring (temps d'inférence & dérive des données)

- Module `src/mlops/monitoring.py` :
  - Mesure la latence d'inférence (`mean_ms`, `p50_ms`, `p95_ms`, `p99_ms`, débit et respect du SLA) sur `results/monitoring/inference_metrics.jsonl`.
  - Détecte la dérive des données d'entrée (luminosité, contraste, netteté, bruit haute fréquence, canaux RGB) via PSI, test KS et z-score (`results/monitoring/drift_report.json` et `results/figures/monitoring_summary.png`).

### 6.4 Intégration API : chemin du modèle en Production

```python
from src.mlops.production_model import get_production_model_path, load_production_model

ckpt_path = get_production_model_path()          # résout le modèle Production depuis MLflow / configs/production_model.json
model, device, meta = load_production_model()    # prêt pour l'inférence FastAPI
```

En ligne de commande :
```bash
python -m src.mlops.registry --action status
python -m src.mlops.production_model --verify
pytest -v tests/test_mlops.py
```

## 7. Services et workflow MLOps sûrs

### Installation et lancement local

Installer les dépendances de base et les dépendances API selon le poste de travail :

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-api.txt
```

Lancer l'API :

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

FastAPI publie Swagger UI à `http://localhost:8000/docs` et OpenAPI JSON à
`http://localhost:8000/openapi.json`. La dérive d'entrée est disponible à
`POST /monitoring/drift`; les résumés de distribution des prédictions sont
disponibles à `GET /monitoring/prediction-drift`. Leur profil SR distinct est
absent par défaut, donc le scoring de dérive des prédictions reste `UNAVAILABLE`
jusqu'à ce qu'un baseline de sorties SR approuvé soit fourni.

Lancer l'interface depuis `frontend/` avec `npm ci` puis `npm run dev`. Les URL de développement habituelles sont `http://localhost:8000` pour l'API et `http://localhost:5173` pour React. Vérifier `frontend/package.json` si le port de développement a changé.

Pour les services Compose par défaut :

```bash
docker compose up --build
```

L'interface est publiée sur `http://localhost:3000`, l'API sur `http://localhost:8000` et MLflow sur `http://localhost:5000`. Arrêter avec `docker compose down`, sans `-v`, pour conserver le volume MLflow. Sur ce poste Windows, le contexte frontend OneDrive contient des reparse points; la compilation a été vérifiée avec un contexte temporaire propre hors OneDrive. Voir [DOCKER_GUIDE.md](docs/DOCKER_GUIDE.md).

### Prefect facultatif

Installer Prefect séparément puis exécuter le flux en mode validation :

```bash
pip install -r requirements-orchestration.txt
python -m src.orchestration.prefect_flow --mode validate
```

La validation est le mode par défaut. L'évaluation peut être demandée avec `--mode evaluate` lorsque données et checkpoints locaux sont disponibles. Ses sorties passent par un répertoire temporaire. Le mode `train` est refusé car le script SRGAN existant écrit ses checkpoints dans le répertoire protégé.

Pour démarrer l'interface Prefect facultative, exécuter `docker compose --profile orchestration up -d prefect-server`, puis définir `PREFECT_API_URL=http://127.0.0.1:4200/api` avant de lancer le flux sur l'hôte.

`prefect.yaml` contient un déploiement de validation hebdomadaire en pause et un
flux manuel de validation des mises à jour DVC. Voir `docs/PREFECT_GUIDE.md` pour
créer un worker local; aucun ordonnanceur Prefect n'a été activé pendant l'audit.

### Monitoring facultatif

```bash
docker compose --profile monitoring up -d prometheus grafana
```

Prometheus : `http://localhost:9090`. Grafana : `http://localhost:3001`. Le dashboard présente uniquement readiness, requêtes API, erreurs et résumé de latence, pas la qualité des images.

### CI, CT et tests

- CI : `python -m pytest -v tests backend/tests`, `flake8 src backend`, `black --check src backend`, puis `docker compose config`.
- GHCR : publication uniquement sur push `main` après succès qualité et build. Aucun déploiement serveur n'est configuré.
- CT : un changement du pointeur `data/raw.dvc` ou une demande `workflow_dispatch` déclenche une validation locale du config et de la présence des données. `request_training=true` attend une revue via l'Environment GitHub `ct-training-approval`. Même après revue, aucun entraînement ne s'exécute car le trainer existant ne sait pas isoler ses checkpoints.
- Voir [MLOPS_WORKFLOW.md](docs/MLOPS_WORKFLOW.md), [PREFECT_GUIDE.md](docs/PREFECT_GUIDE.md), [MONITORING_GUIDE.md](docs/MONITORING_GUIDE.md), [CI_CD_GUIDE.md](docs/CI_CD_GUIDE.md) et [CT_GUIDE.md](docs/CT_GUIDE.md).

### Limitations actuelles

DIV2K HR n'est pas présent dans le checkout audité et l'accès au cache DVC a échoué. Le DAG n'a pas été reproduit et les métriques stockées n'ont pas été recalculées. Prefect n'est pas installé dans l'environnement courant, et l'accès au Docker Engine a été refusé. Le dépôt n'a pas de cible de déploiement configurée. Ces limites empêchent de revendiquer une reproduction complète ou une exécution runtime de tous les services.
