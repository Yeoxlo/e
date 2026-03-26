"""
Projet 1 - Reconnaissance des Émotions Faciales par CNN
Module: Métriques et évaluation (Accuracy, F1-Score, Matrice de confusion)
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import config


class MetricsCalculator:
    """Calcule et stocke les métriques d'évaluation."""
    
    def __init__(self, num_classes=config.NUM_CLASSES):
        self.num_classes = num_classes
        self.all_preds = []
        self.all_labels = []
        
    def update(self, preds, labels):
        """
        Ajoute des prédictions et labels pour le calcul des métriques.
        
        Args:
            preds: Prédictions du modèle (tensor ou numpy array)
            labels: Labels ground truth (tensor ou numpy array)
        """
        if isinstance(preds, torch.Tensor):
            preds = preds.cpu().numpy()
        elif isinstance(preds, list):
            preds = np.array(preds)
            
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        elif isinstance(labels, list):
            labels = np.array(labels)
        
        # Convertir en liste si c'est un tableau numpy
        if isinstance(preds, np.ndarray):
            preds = preds.flatten().tolist()
        if isinstance(labels, np.ndarray):
            labels = labels.flatten().tolist()
            
        self.all_preds.extend(preds)
        self.all_labels.extend(labels)
        
    def compute_metrics(self):
        """
        Calcule toutes les métriques.
        
        Returns:
            Dictionnaire avec accuracy, F1-score macro/moyen, etc.
        """
        accuracy = accuracy_score(self.all_labels, self.all_preds)
        f1_macro = f1_score(self.all_labels, self.all_preds, average='macro')
        f1_micro = f1_score(self.all_labels, self.all_preds, average='micro')
        f1_weighted = f1_score(self.all_labels, self.all_preds, average='weighted')
        
        # Rapport détaillé par classe
        report = classification_report(
            self.all_labels, 
            self.all_preds, 
            target_names=config.EMOTIONS,
            output_dict=True
        )
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'f1_weighted': f1_weighted,
            'per_class_f1': {emotion: report[emotion]['f1-score'] for emotion in config.EMOTIONS},
            'report': report
        }
    
    def get_confusion_matrix(self, normalize=False):
        """
        Retourne la matrice de confusion.
        
        Args:
            normalize: Si True, normalise la matrice
        
        Returns:
            Matrice de confusion (numpy array)
        """
        cm = confusion_matrix(self.all_labels, self.all_preds)
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        return cm
    
    def reset(self):
        """Réinitialise les métriques."""
        self.all_preds = []
        self.all_labels = []


def plot_confusion_matrix(cm, class_names=config.EMOTIONS, save_path=None):
    """
    Affiche et sauvegarde la matrice de confusion.
    
    Args:
        cm: Matrice de confusion
        class_names: Noms des classes
        save_path: Chemin pour sauvegarder la figure (optionnel)
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='.2f', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Matrice de Confusion')
    plt.ylabel('Vrai Label')
    plt.xlabel('Label Prédit')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Matrice de confusion sauvegardée à {save_path}")
    
    plt.show()


def evaluate_model(model, dataloader, device, criterion=None):
    """
    Évalue un modèle sur un dataloader.
    
    Args:
        model: Modèle PyTorch
        dataloader: DataLoader pour l'évaluation
        device: Device (cuda/cpu)
        criterion: Fonction de perte (optionnel)
    
    Returns:
        metrics: Dictionnaire des métriques
        avg_loss: Perte moyenne (si criterion fourni)
    """
    model.eval()
    metrics_calc = MetricsCalculator()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            
            # Calcul de la perte
            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                num_batches += 1
            
            # Prédictions
            _, preds = torch.max(outputs, 1)
            metrics_calc.update(preds, labels)
    
    # Calcul des métriques
    metrics = metrics_calc.compute_metrics()
    avg_loss = total_loss / num_batches if criterion is not None else None
    
    return metrics, avg_loss


def print_evaluation_results(metrics, avg_loss=None):
    """
    Affiche proprement les résultats d'évaluation.
    
    Args:
        metrics: Dictionnaire des métriques
        avg_loss: Perte moyenne (optionnel)
    """
    print("\n" + "="*60)
    print("RÉSULTATS D'ÉVALUATION")
    print("="*60)
    
    if avg_loss is not None:
        print(f"Perte moyenne: {avg_loss:.4f}")
    
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1-Score (Macro): {metrics['f1_macro']:.4f}")
    print(f"F1-Score (Micro): {metrics['f1_micro']:.4f}")
    print(f"F1-Score (Weighted): {metrics['f1_weighted']:.4f}")
    
    print("\nF1-Score par classe:")
    for emotion, f1 in metrics['per_class_f1'].items():
        print(f"  {emotion:12s}: {f1:.4f}")
    
    print("="*60 + "\n")


if __name__ == '__main__':
    # Test rapide des métriques
    print("Test des métriques...")
    
    # Données simulées
    true_labels = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2]
    pred_labels = [0, 1, 2, 3, 4, 5, 5, 0, 0, 2]
    
    calc = MetricsCalculator()
    calc.update(pred_labels, true_labels)
    
    metrics = calc.compute_metrics()
    print_evaluation_results(metrics)
    
    cm = calc.get_confusion_matrix()
    print("Matrice de confusion:")
    print(cm)
    
    print("Module de métriques prêt à l'emploi.")
