"""
Projet 1 - Reconnaissance des Émotions Faciales par CNN
Module: Entraînement du modèle avec boucle complète
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import time
import os
import json
import config
from models import get_model
from losses import get_criterion
from metrics import evaluate_model, print_evaluation_results, plot_confusion_matrix


class Trainer:
    """Gère l'entraînement complet du modèle."""
    
    def __init__(
        self, 
        model, 
        train_loader, 
        val_loader, 
        device,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        criterion_type='crossentropy',
        scheduler_type='plateau',
        model_save_path=config.MODEL_SAVE_PATH
    ):
        """
        Args:
            model: Modèle PyTorch
            train_loader: DataLoader d'entraînement
            val_loader: DataLoader de validation
            device: Device (cuda/cpu)
            learning_rate: Taux d'apprentissage
            weight_decay: Régularisation L2
            criterion_type: Type de fonction de perte
            scheduler_type: Type de scheduler ('plateau' ou 'cosine')
            model_save_path: Chemin pour sauvegarder les modèles
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Fonction de perte
        self.criterion = get_criterion(criterion_type)
        
        # Optimiseur
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Scheduler
        if scheduler_type == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, 
                mode='min', 
                factor=0.5, 
                patience=5, 
                verbose=True
            )
        elif scheduler_type == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer, 
                T_max=config.NUM_EPOCHS, 
                eta_min=1e-6
            )
        else:
            self.scheduler = None
        
        # Sauvegarde
        self.model_save_path = model_save_path
        os.makedirs(model_save_path, exist_ok=True)
        
        # Historique
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'val_f1_macro': []
        }
        
        self.best_val_acc = 0.0
        self.best_val_f1 = 0.0
        
    def train_epoch(self):
        """Entraîne le modèle pour une époque."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in self.train_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistiques
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def validate(self):
        """Évalue le modèle sur le set de validation."""
        metrics, avg_loss = evaluate_model(
            self.model, 
            self.val_loader, 
            self.device, 
            self.criterion
        )
        
        return avg_loss, metrics['accuracy'], metrics['f1_macro']
    
    def train(self, num_epochs=config.NUM_EPOCHS):
        """
        Lance l'entraînement complet.
        
        Args:
            num_epochs: Nombre d'époques
        """
        print(f"\nDémarrage de l'entraînement pour {num_epochs} époques...")
        print(f"Device: {self.device}")
        print("="*60)
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Entraînement
            train_loss, train_acc = self.train_epoch()
            
            # Validation
            val_loss, val_acc, val_f1 = self.validate()
            
            # Mise à jour du scheduler
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif isinstance(self.scheduler, CosineAnnealingLR):
                self.scheduler.step()
            
            # Sauvegarde du meilleur modèle
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model(epoch, 'best_accuracy.pth')
            
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.save_model(epoch, 'best_f1.pth')
            
            # Historique
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['val_f1_macro'].append(val_f1)
            
            # Affichage
            epoch_time = time.time() - epoch_start
            lr = self.optimizer.param_groups[0]['lr']
            
            print(f"Époque {epoch+1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                  f"Val F1: {val_f1:.4f} | LR: {lr:.6f} | "
                  f"Temps: {epoch_time:.1f}s")
        
        total_time = time.time() - start_time
        print("="*60)
        print(f"Entraînement terminé en {total_time/60:.1f} minutes")
        print(f"Meilleure accuracy validation: {self.best_val_acc:.4f}")
        print(f"Meilleur F1-score validation: {self.best_val_f1:.4f}")
        
        # Sauvegarde de l'historique
        self.save_history()
        
        return self.history
    
    def save_model(self, epoch, filename):
        """Sauvegarde le modèle."""
        filepath = os.path.join(self.model_save_path, filename)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }, filepath)
        print(f"  → Modèle sauvegardé: {filename}")
    
    def save_history(self):
        """Sauvegarde l'historique d'entraînement."""
        filepath = os.path.join(self.model_save_path, 'training_history.json')
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Historique sauvegardé: {filepath}")
    
    def load_model(self, filename):
        """Charge un modèle sauvegardé."""
        filepath = os.path.join(self.model_save_path, filename)
        checkpoint = torch.load(filepath)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        
        print(f"Modèle chargé: {filename}")
        return checkpoint['epoch']


def train_baseline():
    """
    Fonction principale pour entraîner le modèle baseline.
    À adapter avec vos propres dataloaders.
    """
    from dataset import load_data
    
    # Configuration
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Utilisation du device: {device}")
    
    # Chargement des données
    # Note: Assurez-vous que les fichiers CSV existent
    # train_loader, val_loader, test_loader = load_data(config.DATA_PATH)
    
    # Pour le test, créer des dataloaders dummy
    # Remplacez ceci par le vrai chargement de données
    print("⚠️  Créez vos dataloaders avec dataset.load_data()")
    
    # Création du modèle
    model = get_model('baseline')
    print(f"Modèle créé: {type(model).__name__}")
    print(f"Nombre de paramètres: {sum(p.numel() for p in model.parameters()):,}")
    
    # Exemple d'utilisation (décommentez quand vous avez les données)
    """
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        criterion_type='combined',  # Méthode originale
        scheduler_type='cosine'
    )
    
    history = trainer.train(num_epochs=config.NUM_EPOCHS)
    
    # Test final
    print("\nÉvaluation sur le set de test:")
    metrics, _ = evaluate_model(model, test_loader, device)
    print_evaluation_results(metrics)
    
    # Matrice de confusion
    cm = trainer.validate()[1]  # À adapter
    plot_confusion_matrix(cm, save_path='./confusion_matrix.png')
    """
    
    print("\nCode d'entraînement prêt. Décommentez les lignes pour lancer l'entraînement.")


if __name__ == '__main__':
    train_baseline()
