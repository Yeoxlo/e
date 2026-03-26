"""
Projet 1 - Reconnaissance des Émotions Faciales par CNN
Module: Dataset et chargement des données FER2013
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import config


class FER2013Dataset(Dataset):
    """Dataset personnalisé pour FER2013 avec augmentation de données."""
    
    def __init__(self, csv_file, transform=None, data_column='pixels', label_column='emotion'):
        """
        Args:
            csv_file: Chemin vers le fichier CSV
            transform: Transformations à appliquer aux images
            data_column: Nom de la colonne contenant les pixels
            label_column: Nom de la colonne contenant les labels
        """
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        self.data_column = data_column
        self.label_column = label_column
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Récupérer les pixels et convertir en image
        pixels = self.data[self.data_column][idx].split()
        pixels = [float(p) for p in pixels]
        image_array = np.array(pixels).reshape(config.IMG_SIZE, config.IMG_SIZE)
        
        # Convertir en PIL Image
        image = Image.fromarray(image_array.astype('uint8'))
        image = image.convert('L')  # Niveaux de gris
        
        # Appliquer les transformations
        if self.transform:
            image = self.transform(image)
        
        # Récupérer le label
        label = int(self.data[self.label_column][idx])
        
        return image, label


def get_transforms(augment=False):
    """
    Retourne les transformations pour l'entraînement ou le test.
    
    Args:
        augment: Si True, applique l'augmentation de données
    
    Returns:
        Compose de transformations
    """
    if augment:
        # Augmentation pour l'entraînement
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])  # Stats pour grayscale
        ])
    else:
        # Pas d'augmentation pour le test/validation
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])


def load_data(data_path, batch_size=config.BATCH_SIZE):
    """
    Charge les datasets train, validation et test.
    
    Args:
        data_path: Chemin vers le répertoire des données
        batch_size: Taille des batches
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Datasets
    train_dataset = FER2013Dataset(
        f'{data_path}/train.csv',
        transform=get_transforms(augment=True)
    )
    
    val_dataset = FER2013Dataset(
        f'{data_path}/val.csv',
        transform=get_transforms(augment=False)
    )
    
    test_dataset = FER2013Dataset(
        f'{data_path}/test.csv',
        transform=get_transforms(augment=False)
    )
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test rapide du dataset
    print("Test du dataset FER2013...")
    # Exemple d'utilisation (à adapter avec vos fichiers)
    # train_loader, _, _ = load_data('./data/fer2013')
    # print(f"Taille du train loader: {len(train_loader)} batches")
    print("Module dataset prêt à l'emploi.")
