# Detectini — Analyse cinématique des flux humains

**Sécurisation passive de zones restreintes par analyse du squelette (Python · MediaPipe · réseau MLP)**

Mini-projet Data Science · GLSI3 · ISTIC Borj Cédria · 2026-2027

---

## 1. Présentation

Detectini analyse la vidéo d'une pièce surveillée et détecte automatiquement les comportements à risque :

- **Entrée** : une vidéo (caméra fixe ou téléphone).
- **Sortie** : une vidéo annotée (boîte, zone, état de mouvement, vitesse, alertes), un journal des événements au format CSV et une carte de chaleur des positions.

Seul le **squelette** (33 points MediaPipe) est exploité : **aucune reconnaissance faciale**, aucune identification des personnes.

## 2. Résultats

| Indicateur | Cible | Obtenu |
| --- | --- | --- |
| F1 du MLP (4 classes) | 0,85 | **0,91** |
| Intrusions en zone interdite | toutes | **toutes détectées** |
| Vitesse de traitement | 15 images/s | **24 images/s** (CPU) |

- `reports/rapport_entrainement.html` : courbes loss / accuracy, matrice de confusion, precision / recall / F1.
- `reports/experiments/runs.csv` : comparaison de toutes les expériences.
- `reports/comparaison/` : règles contre MLP, image par image.

## 3. Technologies

Python 3.13 · MediaPipe (Pose Landmarker, API Tasks) · OpenCV · NumPy / Pandas / SciPy · scikit-learn · PyTorch (MLP) · Matplotlib · Streamlit

## 4. Fonctionnalités (lots de travail)

| Lot | Contenu | Fichiers |
| --- | --- | --- |
| WP1 | MediaPipe : squelette 33 points | `src/pose.py` |
| WP2 | Zone dessinée à la souris (JSON), point dans polygone, autorisé / interdit | `src/zones.py`, `src/calibrate.py` |
| WP3 | Trajectoire, vitesse (m/s), accélération, direction, temps de séjour | `src/kinematics.py` |
| WP4 | Règles : intrusion, stationnement, course, chute, entrées / sorties | `src/events.py` |
| WP5 | MLP sur séquences de 30 images + comparaison aux règles | `src/train_mlp.py`, `src/compare_methods.py` |
| WP6 | Vidéo annotée, journal CSV, carte de chaleur, interface web | `src/analyze_scene.py`, `app.py` |

## 5. Architecture du traitement

```text
vidéo ─► MediaPipe (33 points / image) ─► stabilisation caméra (homographie)
      ─► cinématique (vitesse, inclinaison du tronc, séjour en zone)
      ─► règles d'événements  ┐
      ─► MLP (fenêtres 30 img) ┴► fusion ─► vidéo annotée + journal CSV + carte de chaleur
```

## 6. Structure du dépôt

```text
.
├── app.py                 # interface web : import, calibration, analyse, résultats
├── requirements.txt
├── data/
│   ├── raw/               # (non versionné) vidéos d'entraînement et de scénario
│   ├── labels/            # étiquettes (horodatages + classe) + corrections.csv
│   └── processed/         # (non versionné) squelettes extraits, sequences.npz
├── models/                # (non versionné) pose_landmarker_full.task à télécharger
├── reports/
│   ├── experiments/       # un dossier par entraînement (config, courbes, model.pt) + runs.csv
│   ├── scenarios/<video>/ # journal d'événements, cinématique, évaluation
│   ├── comparaison/       # règles vs MLP
│   ├── rapport_entrainement.html
│   └── fps.csv
└── src/
    ├── pose.py            # WP1 détection de pose
    ├── zones.py           # WP2 point dans polygone, dessin de zone
    ├── calibrate.py       # WP2 zone + porte + distance de référence (par vidéo)
    ├── kinematics.py      # WP3 grandeurs cinématiques
    ├── events.py          # WP4 règles d'événements
    ├── stabilize.py       # compensation d'une caméra qui bouge (homographie)
    ├── analyze_scene.py   # WP3 + WP4 + WP5 + WP6 sur une vidéo
    ├── evaluate_scene.py  # score contre la vérité terrain
    ├── compare_methods.py # WP5 règles vs MLP
    ├── benchmark_fps.py   # mesure de la vitesse
    ├── download_data.py   # KTH + URFD
    ├── record.py          # filmer des clips à la webcam
    ├── auto_label.py      # étiquetage de nos vidéos
    ├── cut_clips.py       # découpage en clips train / val / test
    ├── extract.py         # vidéos -> séquences de 30 images
    ├── augment.py         # augmentation (miroir, rotation, échelle, bruit)
    ├── train_mlp.py       # WP5 entraînement du MLP
    ├── report.py          # rapport HTML d'entraînement
    ├── predict.py         # MLP sur une vidéo
    └── run_s1.py          # démo webcam en direct (squelette + zone)
```

## 7. Installation

Prérequis : Windows, Python 3.13, Git.

```powershell
git clone <URL_DU_DEPOT>
cd <nom_du_depot>
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
# Modèle de pose MediaPipe (~9 Mo)
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" -OutFile "models\pose_landmarker_full.task"
```

PyTorch version CPU (plus léger) : `.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`

## 8. Utilisation

### Interface web (recommandé)

```powershell
.venv\Scripts\streamlit run app.py
```

Importer une vidéo (ou la copier dans `data\raw\scenarios\`), cliquer la zone, la porte et 3 m au sol, lancer l'analyse, consulter les résultats.

### Ligne de commande

```powershell
.venv\Scripts\python -m src.calibrate data\raw\scenarios\VIDEO.mov       # zone, porte, 3 m
.venv\Scripts\python -m src.analyze_scene data\raw\scenarios\VIDEO.mov   # --no-stab si caméra fixe
.venv\Scripts\python -m src.evaluate_scene data\raw\scenarios\VIDEO.mov  # si VIDEO_verite.csv existe
.venv\Scripts\python -m src.compare_methods
.venv\Scripts\python -m src.benchmark_fps data\raw\scenarios\VIDEO.mov
.venv\Scripts\python -m src.run_s1                                       # webcam en direct
```

## 9. Données d'apprentissage et entraînement du MLP

```powershell
.venv\Scripts\python -m src.download_data   # KTH (marche, course, immobile) + URFD (chutes)
.venv\Scripts\python -m src.auto_label      # vos vidéos de data\raw\a_etiqueter (classes.csv)
.venv\Scripts\python -m src.cut_clips
.venv\Scripts\python -m src.extract         # -> data\processed\sequences.npz
.venv\Scripts\python -m src.train_mlp --augment --name mlp_augmente
```

- Découpage train / val / test **par personne (KTH) et par vidéo** pour éviter les fuites ; nos vidéos sont découpées dans le temps (70 / 15 / 15).
- Augmentation (miroir, rotation, échelle, bruit) appliquée uniquement sur le train ; normalisation calculée sur le train.

Sources publiques : KTH Actions (Schüldt et al., 2004) · UR Fall Detection Dataset (Kwolek & Kepski, 2014).

## 10. Limites et pistes

- La calibration (zone, porte, échelle en mètres) se fait à la main pour chaque caméra.
- Pistes : suivi multi-personnes, modèle temporel (LSTM / GRU), alertes en temps réel.

## 11. Données personnelles et données critiques

Ce projet traite des vidéos de personnes réelles. Pour respecter la vie privée des figurants et la **loi organique tunisienne n° 2004-63** sur la protection des données à caractère personnel, **aucune donnée personnelle ni donnée critique n'est publiée dans ce dépôt**. Les exclusions sont définies dans `.gitignore`.

### 11.1 Données personnelles exclues

| Donnée | Emplacement local | Pourquoi elle est exclue |
| --- | --- | --- |
| Vidéos brutes des figurants (`.mov`, `.mp4`) | `data/raw/` | visages, silhouettes et lieux reconnaissables |
| Vidéos annotées produites par l'analyse | `reports/scenarios/*/*.mp4` | mêmes images que les vidéos brutes |
| Planches de pré-étiquetage | `reports/etiquetage/` | images extraites des vidéos, visages visibles |
| Cartes de chaleur | `reports/scenarios/*/carte_chaleur.png` | dessinées sur une image réelle de la salle |
| Squelettes extraits (`.npy`, `.npz`) | `data/processed/`, `reports/scenarios/*/landmarks.npy` | données biométriques (posture, démarche) liées à des personnes réelles |
| Scénarios et fichiers nommés d'après une personne | `reports/scenarios/<prénom>_*` | prénom d'un figurant |
| Vidéos de test du téléphone | `reports/*.mp4` | personne filmée reconnaissable |

### 11.2 Données critiques exclues

| Donnée | Pourquoi |
| --- | --- |
| Fichiers de secrets (`.env`, `secrets.toml`, clés `.key` / `.pem`) | mots de passe, jetons d'accès |
| Environnement local (`.venv/`, `.vscode/`, caches) | chemins de la machine, nom d'utilisateur Windows |
| Modèle MediaPipe (`models/*.task`) | fichier tiers, à télécharger depuis la source officielle (section 7) |

Le code ne contient ni mot de passe, ni clé d'API, ni chemin absolu vers une machine personnelle.

### 11.3 Ce qui est publié

- Le code source, l'interface et la configuration.
- Les **résultats anonymes** : métriques, courbes d'apprentissage, matrices de confusion, journaux d'événements (horodatage + type d'événement), graphiques de cinématique.
- Les étiquettes `data/labels/*.csv` : seulement un nom de fichier, des horodatages et une classe de mouvement.

### 11.4 Règles suivies pendant le projet

- Consentement écrit de chaque figurant avant le tournage.
- Seul le squelette est utilisé pour l'analyse : aucune reconnaissance faciale, aucune identification.
- Les vidéos restent sur le poste local et ne sont jamais versionnées.
- Finalité strictement pédagogique.

Pour reproduire les résultats, utilisez les jeux de données publics (section 9) ou filmez vos propres vidéos avec le consentement des personnes filmées.

## Auteurs

Projet réalisé en binôme dans le cadre du module Data Science (GLSI3, ISTIC Borj Cédria).
