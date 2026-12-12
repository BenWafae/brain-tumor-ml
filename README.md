# Classification des tumeurs cérébrales par IRM

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-4B8BBE)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyWavelets](https://img.shields.io/badge/PyWavelets-6A5ACD)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![LightGBM](https://img.shields.io/badge/LightGBM-2E8B57)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)

**Mots-clés :** `IRM cérébrale` `tumeur cérébrale` `machine learning` `HOG` `DWT` `sélection de caractéristiques` `ensemble learning` `Stacking` `fuite de données` `reproductibilité`

**Reproduction critique de Zine-dine et al. (2024) et évaluation sans fuite de données**

Projet du module Machine Learning Appliqué, Master IDIA (S1), ENSIASD Taroudant, 2026-2027.

## Objectif

Décider si une IRM cérébrale contient une tumeur ou non, à partir de caractéristiques HOG et DWT et de classifieurs de machine learning.

Le projet répond à trois questions :

1. Peut-on retrouver les résultats de l'article ?
2. Qu'apportent HOG, DWT et leur association ?
3. Le score est-il fiable sur de nouvelles images ?

## Pipeline

```
IRM → Recadrage → Redimensionnement 128×128 → Augmentation
    → HOG + DWT → Sélection par Random Forest (500) → Classification
```

| Étape | Choix |
|---|---|
| Recadrage | Flou gaussien 5×5, seuil d'Otsu × 0,5, plus grand contour |
| Augmentation | 7 transformations (253 → 2024 images) |
| HOG | Cellules 16×16, 9 orientations, blocs 2×2, norme L2 (1764 valeurs) |
| DWT | Haar, niveau 2, sous-bande LL (1024 valeurs) |
| Sélection | Random Forest Regressor, K = 500 |
| Découpage | 70 / 15 / 15, graine 42 |

L'article ne précise pas la plupart de ces paramètres : ce sont mes choix.

## Modèles

- **Demandés par le sujet :** SVM, KNN, Random Forest, XGBoost, Stacking
- **Ajouts :** régression logistique, LightGBM, Extra Trees

## Deux protocoles d'évaluation

- **Protocole A (comme l'article) :** augmentation, puis découpage aléatoire. Les 189 images d'origine du test ont toutes une version dans l'entraînement.
- **Protocole B (ma contribution) :** découpage par image d'origine. Aucune image d'origine n'est commune à l'entraînement et au test.

## Résultats (accuracy de test, %)

| Modèle | Protocole A | Protocole B | Article |
|---|---|---|---|
| SVM | 89,8 | 78,0 | 89,7 |
| Stacking | 90,1 | 77,0 | 91,7 |
| KNN | 80,9 | 75,3 | 89,8 |
| Extra Trees | 86,8 | 75,0 | – |
| LightGBM | 89,5 | 74,3 | – |
| Random Forest | 86,8 | 74,0 | 82,6 |
| XGBoost | 89,8 | 73,7 | 85,6 |
| Régression logistique | 84,9 | 73,7 | – |

## Principales conclusions

- L'ordre de grandeur de l'article est retrouvé avec le protocole A, mais pas l'avance du Stacking.
- Le HOG apporte l'essentiel de l'information. Le gain apporté par la DWT n'est pas démontré.
- Avec le protocole B, l'accuracy baisse de 12,2 points en moyenne.

## Structure du dépôt

```
.
├── brain_tumor_classification.ipynb   # Code, figures et interprétations
├── README.md
└── Data/                              # À créer (non inclus)
    └── brain_tumor_dataset/
        ├── yes/                       # 155 images avec tumeur
        └── no/                        # 98 images sans tumeur
```

## Installation et exécution

1. Cloner le dépôt :
   ```bash
   git clone https://github.com/BenWafae/brain-tumor-ml.git
   cd brain-tumor-ml
   ```
2. Installer les dépendances :
   ```bash
   pip install numpy pandas matplotlib opencv-python scikit-image scikit-learn PyWavelets xgboost lightgbm jupyter
   ```
3. Télécharger le [dataset Kaggle](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) et placer les dossiers `yes` et `no` dans `Data/brain_tumor_dataset/`.
4. Dans le notebook, vérifier la variable `DATA_DIR` :
   ```python
   DATA_DIR = "Data/brain_tumor_dataset"
   ```
5. Ouvrir le notebook et exécuter toutes les cellules (**Run All**).

## Limites

- Seulement 253 images d'origine, sans identifiant de patient.
- Un seul découpage, avec 38 images d'origine dans le test B.
- La validation croisée à 10 plis de l'article n'est pas reproduite.
- La validation interne du Stacking n'est pas groupée par image.

Ce projet est académique et ne doit pas servir au diagnostic médical.

## Référence principale

Zine-dine, I., Fahfouh, A., Riffi, J., El Fazazy, K., El Batteoui, I., Mahraz, M. A., & Tairi, H. (2024). Brain Tumor Classification Using Feature Extraction and Ensemble Learning. *Machine Graphics & Vision*, 33(3/4), 3–28. https://doi.org/10.22630/MGV.2024.33.3.1

## Auteure

**Wafae Ben Zhir**, sous l'encadrement du Pr. Mbark Iggane.
GitHub : [@BenWafae](https://github.com/BenWafae)