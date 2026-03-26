"""
Projet 1 - Reconnaissance des Émotions Faciales par CNN
Script Principal - Pipeline complet d'entraînement et d'évaluation

Utilisation:
    python main.py --model baseline --epochs 50 --criterion combined
    
Pour Google Colab, montez d'abord Google Drive:
    from google.colab import drive
    drive.mount('/content/drive')
"""

import argparse
import torch
import os
import sys
from datetime import datetime

import config
from dataset import load_data
from models import get_model
from losses import get_criterion
from metrics import evaluate_model, print_evaluation_results, plot_confusion_matrix
from train import Trainer


def parse_args():
    """Parse les arguments en ligne de commande."""
    parser = argparse.ArgumentParser(
        description='Reconnaissance des émotions faciales par CNN'
    )
    
    # Arguments de données
    parser.add_argument('--data_path', type=str, default=config.DATA_PATH,
                        help='Chemin vers les données')
    
    # Arguments de modèle
    parser.add_argument('--model', type=str, default='baseline',
                        choices=['baseline', 'attention'],
                        help='Type de modèle (baseline ou attention)')
    
    # Arguments d'entraînement
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS,
                        help='Nombre d\'époques')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                        help='Taille du batch')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE,
                        help='Taux d\'apprentissage')
    parser.add_argument('--criterion', type=str, default='crossentropy',
                        choices=['crossentropy', 'focal', 'label_smoothing', 'combined'],
                        help='Fonction de perte')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['plateau', 'cosine'],
                        help='Type de scheduler')
    
    # Arguments divers
    parser.add_argument('--device', type=str, default='auto',
                        help='Device (cuda, cpu, auto)')
    parser.add_argument('--save_path', type=str, default=config.MODEL_SAVE_PATH,
                        help='Chemin pour sauvegarder les modèles')
    parser.add_argument('--resume', type=str, default=None,
                        help='Chemin vers un checkpoint à reprendre')
    
    return parser.parse_args()


def main():
    """Fonction principale."""
    args = parse_args()
    
    # Configuration du device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print("\n" + "="*60)
    print("PROJET 1 - RECONNAISSANCE DES ÉMOTIONS FACIALES PAR CNN")
    print("="*60)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Modèle: {args.model}")
    print(f"Fonction de perte: {args.criterion}")
    print(f"Époques: {args.epochs}")
    print(f"Taux d'apprentissage: {args.lr}")
    print("="*60 + "\n")
    
    # Création des répertoires
    os.makedirs(args.save_path, exist_ok=True)
    os.makedirs(config.LOGS_PATH, exist_ok=True)
    
    # Chargement des données
    print("Chargement des données...")
    try:
        train_loader, val_loader, test_loader = load_data(
            args.data_path, 
            batch_size=args.batch_size
        )
        print(f"  Train: {len(train_loader)} batches")
        print(f"  Validation: {len(val_loader)} batches")
        print(f"  Test: {len(test_loader)} batches")
    except FileNotFoundError as e:
        print(f"⚠️  Erreur: Fichiers de données non trouvés.")
        print(f"   Assurez-vous que les fichiers CSV existent dans {args.data_path}")
        print(f"   Détails: {e}")
        print("\nPour préparer les données FER2013:")
        print("  1. Téléchargez FER2013 depuis Kaggle")
        print("  2. Séparez en train.csv, val.csv, test.csv")
        print("  3. Placez-les dans le dossier data/fer2013/")
        sys.exit(1)
    
    # Création du modèle
    print(f"\nCréation du modèle {args.model}...")
    model = get_model(args.model)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Nombre de paramètres: {num_params:,}")
    
    # Initialisation du trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.lr,
        criterion_type=args.criterion,
        scheduler_type=args.scheduler,
        model_save_path=args.save_path
    )
    
    # Reprise d'un checkpoint (optionnel)
    if args.resume:
        print(f"\nReprise depuis le checkpoint: {args.resume}")
        start_epoch = trainer.load_model(args.resume)
        print(f"  Repris à l'époque {start_epoch}")
    else:
        start_epoch = 0
    
    # Entraînement
    if start_epoch < args.epochs:
        print("\n" + "="*60)
        print("DÉMARRAGE DE L'ENTRAÎNEMENT")
        print("="*60)
        
        history = trainer.train(num_epochs=args.epochs)
        
        # Sauvegarde de l'historique des plots
        save_training_plots(history, args.save_path)
    
    # Évaluation finale sur le test set
    print("\n" + "="*60)
    print("ÉVALUATION FINALE SUR LE TEST SET")
    print("="*60)
    
    # Charger le meilleur modèle
    best_model_path = os.path.join(args.save_path, 'best_f1.pth')
    if os.path.exists(best_model_path):
        print(f"Chargement du meilleur modèle: {best_model_path}")
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
    
    # Évaluation
    test_metrics, test_loss = evaluate_model(
        model, 
        test_loader, 
        device, 
        trainer.criterion
    )
    
    print_evaluation_results(test_metrics, test_loss)
    
    # Matrice de confusion
    print("Génération de la matrice de confusion...")
    cm_path = os.path.join(args.save_path, 'confusion_matrix.png')
    
    # Recalculer les prédictions pour la matrice
    from metrics import MetricsCalculator
    metrics_calc = MetricsCalculator()
    model.eval()
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            metrics_calc.update(preds, labels)
    
    cm = metrics_calc.get_confusion_matrix(normalize=False)
    plot_confusion_matrix(cm, save_path=cm_path)
    
    # Résumé final
    print("\n" + "="*60)
    print("RÉSUMÉ FINAL")
    print("="*60)
    print(f"Accuracy Test: {test_metrics['accuracy']:.4f}")
    print(f"F1-Score Macro: {test_metrics['f1_macro']:.4f}")
    print(f"Meilleurs modèles sauvegardés dans: {args.save_path}")
    print(f"Matrice de confusion: {cm_path}")
    print("="*60 + "\n")
    
    print("✅ Projet terminé avec succès!")
    
    return test_metrics


def save_training_plots(history, save_path):
    """Sauvegarde les plots d'entraînement."""
    import matplotlib.pyplot as plt
    import numpy as np
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Plot Loss
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    plt.xlabel('Époques')
    plt.ylabel('Loss')
    plt.title('Perte d\'entraînement et validation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    plt.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    plt.xlabel('Époques')
    plt.ylabel('Accuracy')
    plt.title('Précision d\'entraînement et validation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(save_path, 'training_curves.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Courbes d'entraînement sauvegardées: {plot_path}")


if __name__ == '__main__':
    main()
