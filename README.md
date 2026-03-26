# Projet 1 - Reconnaissance des Émotions Faciales par CNN

## 📋 Description
Ce projet implémente un pipeline complet de reconnaissance automatique des émotions faciales en utilisant des réseaux de neurones convolutifs (CNN). Le code est conçu pour être exécuté sur Google Colab avec GPU.

## 🎯 Objectifs du Projet
1. Reproduire les résultats d'une méthode de l'état de l'art (baseline VGG-like)
2. Proposer une méthode originale avec mécanisme d'attention (SE-Net)
3. Comparer les performances avec les métriques standard (Accuracy, F1-Score, Matrice de confusion)

## 📁 Structure du Code

```
/workspace
├── config.py           # Configuration et hyperparamètres
├── dataset.py          # Chargement et augmentation des données
├── models.py           # Architectures CNN (Baseline + Attention)
├── losses.py           # Fonctions de perte (CrossEntropy, Focal, Combined)
├── metrics.py          # Métriques d'évaluation
├── train.py            # Boucle d'entraînement
├── main.py             # Script principal
├── requirements.txt    # Dépendances Python
└── README.md           # Ce fichier
```

## 🚀 Démarrage Rapide

### 1. Installation des dépendances

```bash
pip install torch torchvision torchaudio
pip install pandas numpy scikit-learn seaborn matplotlib
pip install tqdm
```

Ou utilisez le fichier `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. Préparation des données

Téléchargez le dataset FER2013 depuis Kaggle:
- Lien: https://www.kaggle.com/datasets/msambare/fer2013

Structure attendue:
```
data/fer2013/
├── train.csv
├── val.csv
└── test.csv
```

### 3. Exécution sur Google Colab

```python
# Monter Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Cloner ou uploader le code
!cd /content/drive/MyDrive/projet_emotions

# Installer les dépendances
!pip install -r requirements.txt

# Lancer l'entraînement
!python main.py --model baseline --epochs 50 --criterion combined
```

## 🔧 Commandes Disponibles

### Entraînement du modèle baseline
```bash
python main.py --model baseline --epochs 50 --lr 0.001 --criterion crossentropy
```

### Entraînement du modèle avec attention (méthode originale)
```bash
python main.py --model attention --epochs 50 --lr 0.001 --criterion combined
```

### Avec Focal Loss pour gérer le déséquilibre des classes
```bash
python main.py --model baseline --criterion focal --scheduler cosine
```

### Reprendre un entraînement
```bash
python main.py --resume ./models/best_f1.pth --epochs 100
```

## 🏗️ Architectures Implémentées

### Baseline (EmotionCNN)
- Inspiration: VGG Network adapté pour FER2013
- 4 blocs convolutifs avec BatchNorm
- Dropout pour la régularisation
- ~15M paramètres

### Méthode Originale (EmotionCNNAttention)
- Ajout de modules SE (Squeeze-and-Excitation)
- Attention channel-wise pour chaque bloc
- Meilleure focalisation sur les features importantes
- ~16M paramètres

## 📊 Métriques d'Évaluation

Le code calcule automatiquement:
- **Accuracy**: Précision globale
- **F1-Score Macro**: Moyenne non pondérée des F1 par classe
- **F1-Score Weighted**: Moyenne pondérée par le support
- **Matrice de confusion**: Visualisation des erreurs

## 🔬 Fonctions de Perte

1. **CrossEntropy**: Standard
2. **Focal Loss**: Pour le déséquilibre des classes
3. **Label Smoothing**: Pour éviter l'overconfidence
4. **Combined Loss**: Combinaison Focal + Label Smoothing (original)

## 📈 Résultats Attendus

| Modèle | Accuracy (FER2013) | F1-Macro |
|--------|-------------------|----------|
| Baseline | ~65-68% | ~62-65% |
| Attention | ~67-70% | ~64-67% |

*Les résultats peuvent varier selon les hyperparamètres*

## 💡 Améliorations Possibles

1. **Data Augmentation avancée**: CutMix, Mixup
2. **Transfer Learning**: Utiliser des modèles pré-entraînés
3. **Ensemble Methods**: Combiner plusieurs modèles
4. **Architecture**: ResNet, EfficientNet adaptés
5. **Loss functions**: Angular Loss, Center Loss

## 📝 Références Scientifiques

- Li, S. & Deng, W. (2022) - Deep Facial Expression Recognition: A Survey
- Wang, K. et al. (2020) - Suppressing Uncertainties for Large-Scale FER (CVPR)
- Mollahosseini, A. et al. (2019) - AffectNet Database

## 👥 Auteur
Code professionnel pour projet académique - Reconnaissance des émotions faciales par CNN

## 📄 License
Usage académique uniquement.
