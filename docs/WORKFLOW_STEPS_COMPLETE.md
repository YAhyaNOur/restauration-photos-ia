# Parcours Complet du Projet — Super-Résolution SRGAN ×4 & MLOps

Ce document résume **toutes les étapes réalisées** de bout en bout sur la branche `person2-srgan-final` (`restauration-photos-ia`), depuis la préparation des données jusqu'au déploiement Docker de l'API FastAPI et de l'interface React.

---

## Étape 1 — Préparation des données & Baseline SRResNet (Socle Personne 1)

1. **Jeu de données DIV2K & Dégradation réaliste (`src/data/`) :**
   - `800` images HR d'entraînement (`DIV2K_train_HR`) et `100` images HR de validation (`DIV2K_valid_HR`), soit `3.98 Go` suivis via DVC (`data/raw.dvc`, stockage Google Drive).
   - Dégradation déterministe (`src/data/degrade.py`) : flou gaussien ($\sigma = 2.0$), sous-échantillonnage bicubique ×4, bruit gaussien ($\sigma_n = 15$) et compression JPEG ($q = 30$).
   - Découpage strict sans fuite (`src/data/split.py`, `seed = 42`) : `splits/train.txt` (`700`), `splits/test.txt` (`100`), `splits/val.txt` (`100`).
2. **Modèle baseline `SRResNet` (`src/models/srresnet.py`, `train.py`, `evaluate.py`) :**
   - Architecture : `16` blocs résiduels (`64` filtres) + `2` blocs `PixelShuffle` ×2 (facteur global ×4).
   - Entraîné en perte pixel $L_1$ sur `10` époques → checkpoint `checkpoints/srresnet_best.pt` (MD5 `5662911869e63dfa6351234ac761bcbd`, `val_psnr = 21.4824 dB`, `val_ssim = 0.5662`).

---

## Étape 2 — Architecture & Entraînement du SRGAN (Run 2 sur GPU Colab)

1. **Discriminateur (`src/models/discriminator.py`) :**
   - Classifieur CNN global à `8` blocs `Conv(3×3) -> BatchNorm -> LeakyReLU(0.2)` (sans BatchNorm sur la première couche) avec réduction spatiale par pas de `2` et tête dense (`512 -> 1024 -> 1` logit, perte `BCEWithLogitsLoss`).
2. **Générateur & Fonction de coût (`src/models/train_srgan.py`) :**
   - Initialisation stricte à partir du générateur pré-entraîné `checkpoints/srresnet_best.pt` (`225` tenseurs).
   - Perte composite du **Run 2** (`configs/srgan_config.yaml`) :
     $$\mathcal{L}_G = 0.1\,\mathcal{L}_{L_1} + 0.006\,\mathcal{L}_{\text{VGG5,4}} + 0.001\,\mathcal{L}_{\text{adv}}$$
   - Extracteur `VGG19.features[:36]` (`conv5_4` après activation ReLU) figé en mode `.eval()`.
3. **Hyperparamètres & Exécution du Run 2 (`srgan_x4_run2` via `Person2_SRGAN_Training_Colab_noDVC_v4_run2.ipynb`) :**
   - GPU : **Tesla T4** (`torch 2.14.1+cu130`), `20` époques en `6938.32 s` (~`115.6 min`, `346.9 s/époque` en moyenne).
   - `batch_size = 8`, `repeat = 4`, patchs `64×64` LR → `256×256` HR.
   - Optimiseur Adam : `generator_lr = 1e-4`, `discriminator_lr = 5e-5` (réduit pour éviter la domination du discriminateur), `StepLR(step_size=10, gamma=0.1)`.
   - Stabilité du discriminateur : `d_prob_real` maintenu entre `0.57` et `0.70`, `d_prob_fake` entre `0.35` et `0.40`.
   - **Critère de sélection :** `val_lpips` minimal (AlexNet), atteint à l'**époque 18** (`val_lpips = 0.4512`, `val_psnr = 20.3751 dB`, `val_ssim = 0.5027`) → `checkpoints/srgan_generator_best.pt` (SHA-256 `134dd682b1350755f5e5f130800f7b6d1e27b00cb989f5aa2891af3db7cdf307`).
   - État complet de reprise sauvegardé à l'époque 20 → `checkpoints/srgan_last.pt`.

---

## Étape 3 — Évaluation Unifiée & Visualisations (LPIPS + FID)

1. **Protocole équitable (`src/models/evaluate_srgan.py`) :**
   - Évaluation unique finale sur le split `test` (`100` images × `4` recadrages déterministes = `400` patchs) pour **Bicubique**, **SRResNet** et **SRGAN**.
   - Métriques mesurées : PSNR (dB), SSIM, **LPIPS** (AlexNet) et **FID** (Inception-v3 `2048` features).
2. **Résultats officiels (`results/metrics/final_test_metrics.csv`, `comparison_report.json`) :**

| Modèle | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| Bicubique | 22.7118 | 0.5378 | 0.7697 | 236.63 |
| SRResNet (Baseline) | **23.6237** | **0.5917** | 0.5829 | 220.49 |
| **SRGAN (Run 2, Ép. 18)** | 22.9733 | 0.5396 | **0.4332** | **194.17** |

   - **Analyse (compromis perception–distorsion) :** SRGAN cède `0.65 dB` de PSNR face à SRResNet mais réduit le **LPIPS de 25.7 %** et le **FID de 11.9 %**, restaurant des textures beaucoup plus nettes.
3. **Figures générées (`scripts/generate_visualizations.py` → `results/visualizations/fig1`–`fig6`) :**
   - Pertes d'entraînement + évolution du LR, courbes de validation (époque 18), dynamique du discriminateur, comparaison Run 1 vs Run 2, comparaison Bicubique/SRResNet/SRGAN et montages qualitatifs.

---

## Étape 4 — Standardisation MLflow, Registre & Monitoring

1. **Schéma standardisé & Registre MLflow (`src/models/mlflow_registry.py`) :**
   - Uniformisation des tags (`schema_version`, `model_type`, `person`, `session_name`, `git_commit`), paramètres et métriques entre Personne 1 et Personne 2.
   - Scripts `src/models/log_baseline_to_mlflow.py`, `src/models/log_srgan_to_mlflow.py` et `scripts/register_existing_run_to_mlflow.py` (enregistrement rétroactif sans ré-entraîner dans `mlflow.db`).
   - Modèle enregistré **`SR_SuperResolution_Generator`** :
     - **Version 1 (`SRResNet`)** → **`Staging`**
     - **Version 2 (`SRGAN` Run 2, Ép. 18)** → **`Production`**
2. **Résolution du modèle en Production pour l'API :**
   - `src/models/production_model.py` + `backend/app/model_provider.py` (`ProductionModelProvider`) + `configs/production_model.json`.
   - Vérification automatique du SHA-256 du checkpoint avant chargement.
3. **Monitoring (`src/monitoring/`) :**
   - **Latence d'inférence (`latency.py`) :** `InferenceMonitor` mesure `latency_ms`, débit (MPix/s), `p50`/`p95` et dépassements de SLA (journal JSONL).
   - **Dérive des données (`data_drift.py`) :** `build_reference_profile()` construit `results/metrics/reference_drift_profile.json` à partir des images LR de référence ; `check_drift()` et `check_batch_drift()` calculent le **PSI de luminance**, le décalage moyen/écart-type RGB et la variation de netteté (`OK` / `WARNING` / `DRIFT`).

---

## Étape 5 — Pipeline DVC & CI/CD GitHub Actions

1. **Complétion DVC (`dvc.yaml`, `dvc.lock`) :**
   - Ajout de l'étape `split` (`python src/data/split.py` → `splits`) dans `dvc.yaml`.
   - Synchronisation des `7` étapes dans `dvc.lock` (`split`, `degrade_train`, `degrade_valid`, `train`, `evaluate`, `train_srgan`, `evaluate_srgan`) et validation du DAG (`dvc dag`).
2. **Qualité & CI/CD (`.flake8`, `.github/workflows/ci-tests.yml`) :**
   - Mise à jour de `.flake8` (`extend-ignore = E203` et `E402` pour les scripts d'entraînement/logging) et formatage `black` de `evaluate_srgan.py`.
   - Workflow `.github/workflows/ci-tests.yml` :
     - Job `qualite` : `flake8 src backend`, `black --check src backend`, `pytest -v tests backend/tests`.
     - Job `docker-build` : validation des builds Docker Backend et Frontend.

---

## Étape 6 — Backend FastAPI, Tests API, Frontend React & Docker

1. **API FastAPI (`backend/app/main.py`) :**
   - `GET /health` : état du service et du checkpoint Production.
   - `GET /models` & `GET /models/production` : consultation du registre MLflow et des métadonnées Production.
   - `GET /metrics/evaluation` & `GET /results/gallery` : métriques Run 2 et galerie d'images statiques (`/static/results`).
   - `POST /predict` : restauration ×4 d'une image uploadée via `ProductionModelProvider` + monitoring de latence et dérive + gestion d'erreurs (`400` image invalide, `503` modèle absent, `500` erreur d'inférence).
   - `GET / POST /monitoring/latency` & `POST /monitoring/drift` : suivi de latence et détection de dérive d'image.
2. **Tests unitaires & API (`tests/`, `backend/tests/test_api.py`) :**
   - `7 / 7` tests `pytest` passés (`TestClient` avec inférence mockée, sans GPU).
3. **Frontend React + Vite (`frontend/`) :**
   - Interface web à 4 onglets : **Restore Studio** (upload + presets DIV2K + slider avant/après), **Evaluation & Figures** (tableaux + galerie zoomable), **MLflow Registry**, et **Monitoring & Drift**.
   - Build de production vérifié (`npm run build` → `1582` modules).
4. **Conteneurisation Docker (`Dockerfile`, `frontend/Dockerfile`, `frontend/nginx.conf`, `docker-compose.yml`) :**
   - Architecture multi-conteneurs (`backend:8000` + `frontend:3000` avec proxy Nginx `/api/` et `/static/`).
   - Build et démarrage vérifiés via `docker compose up --build` (`200 OK` sur `/health`, `/` et `/api/metrics/evaluation`).

---

## Étape 7 — Gestion Git & Livrables finaux

1. **Branche Git isolée (`person2-srgan-final` dans `git_branch_repo/`) :**
   - Créée à partir de `main` (`d192e13`) sans modifier `main`.
   - Poids `.pt` lourds, caches et fichiers temporaires exclus proprement via `.gitignore`.
2. **Archive académique & Reproductibilité :**
   - Documentation complète (`README.md`, `docs/TECHNICAL_DOCUMENTATION.md`, `docs/RESULTS_ANALYSIS.md`, `docs/REPORT_SECTION.md`, `docs/AUDIT_REPORT.md`, `docs/SUBMISSION_CHECKLIST.md`, `MISSING_FILES.md`).
   - Environnements Python prêts (`requirements.txt`, `requirements-api.txt`, `environment.yml`, `.env.example`, `scripts/setup_env.ps1`) + notebook d'exploration local (`notebooks/00_Results_and_Monitoring_Explorer.ipynb`).
