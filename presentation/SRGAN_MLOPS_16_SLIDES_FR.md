# Présentation académique en 16 diapositives

**Durée visée :** 10 minutes, environ 30 à 40 secondes par diapositive, avec une démonstration courte intégrée à la diapositive 16.

**Champs à compléter par l'équipe :** `[Noms des étudiants]`, `[Établissement]`, `[Encadrant]`, `[Date]`. Ces champs restent volontairement vides tant que l'équipe ne les a pas fournis.

Les métriques ci-dessous proviennent des fichiers de résultats déjà présents. Elles n'ont pas été recalculées pendant cette implémentation. Les diapositives doivent distinguer les expériences historiques de la nouvelle configuration MLOps.

## 1. Titre et équipe

**À afficher**

- Restauration de photos par super-résolution x4
- SRResNet, SRGAN et workflow MLOps
- `[Noms des étudiants]`, `[Établissement]`, `[Encadrant]`

**Notes orateur :** Présenter le sujet et le périmètre en une phrase. Compléter les champs avec les informations officielles fournies par l'équipe.

## 2. Contexte et problème

**À afficher**

- Les images basse résolution perdent détails et netteté.
- Le projet vise une reconstruction à une résolution quatre fois supérieure.
- La qualité perceptuelle peut différer de la fidélité pixel par pixel.

**Notes orateur :** Expliquer que l'agrandissement bicubique ne reconstruit pas les détails manquants. Le projet compare une baseline et un générateur adversarial pour mesurer ce compromis.

## 3. Objectifs du projet

**À afficher**

- Comparer SRResNet et SRGAN sur une tâche x4.
- Conserver une chaîne de données et de modèles traçable.
- Servir une inférence via API et interface web.
- Séparer validation, évaluation, promotion et déploiement.

**Notes orateur :** Le résultat logiciel comprend les modèles existants et une application de démonstration. L'objectif MLOps est de contrôler leur exécution et leur cycle de vie sans remplacer le travail des équipes.

## 4. DIV2K et préparation des données

**À afficher**

- Données de haute résolution suivies par DVC.
- Pipeline existant : split et dégradation x4.
- Les données DIV2K HR ne sont pas présentes dans le checkout audité.

**Notes orateur :** Montrer `data/raw.dvc` et les étapes dans `dvc.yaml`. Préciser que l'accès au cache DVC a échoué pendant l'audit et qu'aucun téléchargement ou reproduction n'a été lancé.

## 5. Baseline SRResNet

**À afficher**

- Modèle baseline fourni par Person 1.
- Générateur à blocs résiduels et PixelShuffle x4.
- Poids préentraînés conservés.

**Notes orateur :** Décrire son rôle de référence pour la comparaison. L'implémentation, le script d'entraînement et les poids de Person 1 n'ont pas été modifiés dans ce travail.

## 6. Candidat SRGAN

**À afficher**

- Générateur initialisé depuis le modèle SRResNet existant.
- Discriminateur et pertes perceptuelle/adversariale dans le code existant.
- Sélection historique selon LPIPS de validation.

**Notes orateur :** Présenter SRGAN comme le candidat de Person 2. Aucun entraînement ni changement de checkpoint n'a eu lieu pendant l'implémentation MLOps.

## 7. Protocole et métriques

**À afficher**

- PSNR et SSIM : fidélité pixel par pixel.
- LPIPS : distance perceptuelle, plus faible étant préférable.
- FID : comparaison de distributions d'images, plus faible étant préférable.
- Résultats historiques : 400 crops du split test, FID à 2048 features.

**Notes orateur :** Indiquer le nombre de crops et la configuration FID tels qu'ils figurent dans le CSV stocké. Le FID varie fortement avec la taille de l'échantillon, donc le résultat doit rester lié à ce protocole.

## 8. Résultats stockés et compromis

**À afficher**

| Modèle | PSNR | SSIM | LPIPS | FID |
|---|---:|---:|---:|---:|
| SRResNet | 23,6237 | 0,5917 | 0,5829 | 220,49 |
| SRGAN | 22,9733 | 0,5396 | 0,4332 | 194,17 |

**Notes orateur :** Ces nombres proviennent de `results/metrics/final_test_metrics.csv`, un résultat existant. SRGAN présente de meilleures valeurs LPIPS/FID et de moins bonnes valeurs PSNR/SSIM que SRResNet. Ils ne constituent pas une nouvelle évaluation exécutée pendant l'implémentation.

## 9. DVC et reproductibilité

**À afficher**

- `dvc.yaml` décrit sept étapes existantes.
- Le pointeur brut est `data/raw.dvc`.
- L'accès au cache et aux données reste à rétablir.

**Notes orateur :** Le pipeline est défini dans le dépôt, mais cela ne prouve pas sa reproduction dans cet environnement. Pour rétablir la reproductibilité, l'équipe doit fournir l'accès au remote et résoudre les permissions de cache.

## 10. MLflow Tracking

**À afficher**

- Runs, paramètres, métriques et artifacts dans MLflow.
- Expériences historiques préservées.
- Base Compose persistée dans `mlflow_data`.

**Notes orateur :** Montrer les expériences existantes et expliquer le lien entre un run d'évaluation et les artifacts. Ne pas présenter de nouvelles runs comme créées par cette implémentation, car aucun store réel n'a été modifié.

## 11. Model Registry et promotion

**À afficher**

- Nom officiel : `SR_SuperResolution_Generator`.
- Garde : LPIPS et FID s'améliorent, PSNR ne baisse pas de plus de 1,5 dB.
- Incumbent et métriques finies requis.
- Promotion seulement après approbation explicite.

**Notes orateur :** Le mode CLI par défaut est un statut en lecture seule. La garde est un test technique nécessaire, mais ne change pas seule l'alias Production ni le manifest.

## 12. Docker Compose

**À afficher**

- MLflow, FastAPI, React/Nginx dans le profil par défaut.
- Images inference et training séparées; training en profil optionnel à commande sans entraînement.
- Monitoring et Prefect dans des profils optionnels.
- Volumes persistants séparés.

**Notes orateur :** Montrer la configuration de Compose et nommer les URL locales. Dans l'environnement d'implémentation, le moteur Docker a refusé l'accès au pipe, donc les nouveaux services n'ont pas été démarrés ici.

## 13. API et inférence

**À afficher**

- React envoie l'image à FastAPI.
- FastAPI valide l'entrée et résout le modèle Production.
- `/docs` documente les endpoints; `/health` et `/metrics` exposent l'état opérationnel.
- Drift d'entrée et statistiques de sortie restent des signaux de distribution.

**Notes orateur :** Démontrer une image de test non sensible via Swagger UI ou le frontend. L'API fournit l'inférence x4 et l'application vérifie la disponibilité du modèle. Le scoring de dérive des sorties reste indisponible tant qu'un profil séparé de sorties SR approuvées n'a pas été fourni. Les tests API utilisent une prédiction simulée pour éviter une inférence réelle.

## 14. Prefect

**À afficher**

- Prefect coordonne une validation locale.
- Un déploiement hebdomadaire est déclaré mais en pause; une demande DVC est manuelle.
- Évaluation optionnelle réutilise `evaluate_srgan.py`.
- Sorties isolées dans un dossier temporaire.
- Entraînement désactivé.

**Notes orateur :** Prefect est une dépendance facultative et n'était pas installée dans l'environnement courant. Les tests de validation utilisent des fixtures temporaires; l'interface, le worker et le calendrier n'ont pas été lancés.

## 15. CI/CD, CT et monitoring

**À afficher**

- CI : style, tests, configuration Compose et builds Docker.
- GHCR : push `main` après CI et build réussis.
- CT : validation et demande de revue, sans entraînement.
- Grafana : disponibilité, requêtes, erreurs et latence API; dérive d'entrée et de sortie distinguées.
- Environnements staging/production et déploiement ne sont pas configurés ici.
- Rollback : procédure manuelle à valider avant une restauration de version.

**Notes orateur :** Aucun environnement de déploiement n'est configuré. Le workflow CT ne lance pas d'entraînement, et l'Environment GitHub doit recevoir des réviseurs. La dérive des prédictions ne sera scorée qu'après fourniture d'un profil de référence SR approuvé. Les métriques Grafana décrivent l'exploitation de l'API, pas la précision du modèle. Un rollback de registre doit être approuvé et testé; il n'est pas automatisé.

## 16. Démonstration et conclusion

**À afficher**

- DVC : inspecter le pipeline sans le reproduire.
- MLflow : consulter le registre en lecture seule.
- Prefect : lancer la validation.
- API : envoyer une image de test.
- Monitoring : afficher disponibilité, latence et état des deux suivis de dérive.
- Déploiement/rollback : présenter la procédure documentée sans la déclencher.
- Limites : données, cache, runtime Prefect, Docker et déploiement.

**Notes orateur :** Terminer en distinguant ce qui a été exécuté et ce qui reste configuré seulement. Ne pas lancer le mode entraînement, `dvc pull`, `dvc repro` ou un recalcul des métriques pendant la soutenance.
