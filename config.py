"""
Projet 1 - Reconnaissance des Émotions Faciales par CNN
Module: Configuration et constantes du projet
"""

# Émotions du dataset FER2013
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
NUM_CLASSES = len(EMOTIONS)

# Paramètres d'entrée image
IMG_SIZE = 48  # FER2013 utilise des images 48x48
NUM_CHANNELS = 1  # Images en niveaux de gris

# Hyperparamètres d'entraînement
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.5

# Chemins (à adapter selon votre environnement)
DATA_PATH = './data/fer2013'
MODEL_SAVE_PATH = './models'
LOGS_PATH = './logs'

# Device
DEVICE = 'cuda'  # ou 'cpu'
