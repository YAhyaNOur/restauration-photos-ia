# Academic Report Section — Super-Resolution Perceptuelle par SRGAN et Industrialisation MLOps (Personne 2)

*(Ready-to-integrate section for the final project report.)*

## 1. Contexte et Objectifs (Rôle Personne 2)

Dans le cadre du projet de restauration de photos anciennes (super-résolution ×4 sur **DIV2K** dégradé par flou gaussien $\sigma=2.0$, sous-échantillonnage bicubique ×4, bruit gaussien $\sigma_n=15$ et compression JPEG $q=30$), le modèle baseline **SRResNet** optimisé par perte pixel-à-pixel $L_1$ produit des images lissées manquant de textures fines. Le travail de la **Personne 2** vise à :
1. Concevoir et entraîner un réseau antagoniste génératif **SRGAN** exploitant la perte perceptuelle VGG19 et un discriminateur CNN profond.
2. Étendre le protocole d'évaluation aux métriques perceptuelles **LPIPS** (AlexNet) et **FID** (Inception-v3) et comparer équitablement Bicubique, SRResNet et SRGAN.
3. Industrialiser le suivi expérimental via **MLflow** (schéma standardisé et gestion du registre `Staging` / `Production`), mettre en place le **monitoring** (latence d'inférence et dérive des données) et fournir à l'API le chemin vérifié du meilleur modèle en **Production**.

## 2. Architecture et Fonction de Coût

Le générateur conserve exactement l'architecture `SRResNet` (16 blocs résiduels, 64 canaux, 2 blocs `PixelShuffle` ×2) initialisée à partir du checkpoint baseline `srresnet_best.pt` (époque 10). Le discriminateur (`src/models/discriminator.py`) est un classifieur CNN global à 8 blocs `Conv(3×3)-BN-LeakyReLU(0.2)` avec réduction spatiale par pas de 2 et tête dense (`512 → 1024 → 1` logit, entraîné avec `BCEWithLogitsLoss`).

Pour le **Run 2** (`srgan_x4_run2`), la fonction de coût du générateur équilibre fidélité chromatique et réalisme perceptuel :
$$\mathcal{L}_G = 0.1\,\mathcal{L}_{L_1} + 0.006\,\mathcal{L}_{\text{VGG5,4}} + 0.001\,\mathcal{L}_{\text{adv}}$$
avec un taux d'apprentissage réduit pour le discriminateur (`5e-5` contre `1e-4` pour le générateur) et un scheduler `StepLR(step_size=10, gamma=0.1)` sur 20 époques sur GPU Tesla T4 (durée totale : `6938.3 s`). Le meilleur modèle est sélectionné selon le **LPIPS de validation minimal** (`val_lpips = 0.4512` atteint à l'**époque 18**).

## 3. Résultats Expérimentaux et Analyse

L'évaluation finale unique sur les **400 patchs de test** (`100` images × `4` recadrages déterministes) donne :

| Méthode | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|---:|---:|---:|---:|
| Bicubique | 22.7118 | 0.5378 | 0.7697 | 236.63 |
| SRResNet (Baseline) | **23.6237** | **0.5917** | 0.5829 | 220.49 |
| **SRGAN (Run 2, Ép. 18)** | 22.9733 | 0.5396 | **0.4332** | **194.17** |

Conformément au compromis théorique *perception–distorsion*, le SRGAN cède `0.65 dB` de PSNR et `0.0521` de SSIM face au SRResNet, mais améliore nettement la qualité perceptuelle avec une réduction de **25.7 % du LPIPS** (`−0.1497`) et de **11.9 % du FID** (`−26.32`), produisant des textures nettement plus réalistes (maçonnerie, feuillage, textiles).

## 4. Intégration MLOps (Registre MLflow, Monitoring & API)

- **Registre MLflow (`SR_SuperResolution_Generator`) :** Toutes les exécutions respectent un schéma unifié de tags/paramètres/métriques (`src/models/mlflow_registry.py`). La version 1 (`SRResNet`) est enregistrée en **Staging** et la version 2 (`SRGAN` époque 18) est promue en **Production**.
- **Monitoring (`src/monitoring/`) :** `InferenceMonitor` journalise la latence (ms), le débit (MPix/s) et les dépassements de SLA ; `DriftMonitor` calcule l'indice **PSI** de luminance, le décalage moyen RGB et la variation de netteté par rapport au profil de référence DIV2K.
- **Livraison à l'API (`backend/app/model_provider.py`) :** Le module résout dynamiquement le modèle `Production` depuis MLflow (avec repli vérifié par SHA-256 vers `checkpoints/srgan_generator_best.pt`) afin que le backend FastAPI charge systématiquement le meilleur modèle validé.
