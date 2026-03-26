"""
Projet 1 - Reconnaissance des Émotions Faciales par CNN
Module: Fonctions de perte personnalisées (Loss functions)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss pour gérer le déséquilibre des classes.
    Utile quand certaines émotions sont sous-représentées.
    
    Args:
        gamma: Facteur de focalisation (typiquement 2.0)
        alpha: Poids pour chaque classe (optionnel)
    """
    
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits du modèle (batch_size, num_classes)
            targets: Labels (batch_size,)
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            if isinstance(self.alpha, float):
                alpha_t = self.alpha
            else:
                alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label Smoothing pour régulariser le modèle.
    Évite l'overconfidence du modèle.
    
    Args:
        smoothing: Valeur de lissage (typiquement 0.1)
    """
    
    def __init__(self, smoothing=0.1, reduction='mean'):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits du modèle (batch_size, num_classes)
            targets: Labels (batch_size,)
        """
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Créer les labels lissés
        nll_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class CombinedLoss(nn.Module):
    """
    Combinaison de plusieurs pertes (méthode originale).
    Combine Focal Loss et Label Smoothing.
    """
    
    def __init__(self, focal_gamma=2.0, smoothing=0.1, alpha=0.5, reduction='mean'):
        super(CombinedLoss, self).__init__()
        self.focal_loss = FocalLoss(gamma=focal_gamma, reduction=reduction)
        self.smooth_loss = LabelSmoothingCrossEntropy(smoothing=smoothing, reduction=reduction)
        self.alpha = alpha  # Pondération entre les deux pertes
        
    def forward(self, inputs, targets):
        loss_focal = self.focal_loss(inputs, targets)
        loss_smooth = self.smooth_loss(inputs, targets)
        return self.alpha * loss_focal + (1 - self.alpha) * loss_smooth


def get_criterion(criterion_type='crossentropy', class_weights=None):
    """
    Factory function pour créer la fonction de perte.
    
    Args:
        criterion_type: Type de perte ('crossentropy', 'focal', 'label_smoothing', 'combined')
        class_weights: Poids pour chaque classe (optionnel)
    
    Returns:
        Fonction de perte PyTorch
    """
    if criterion_type == 'crossentropy':
        if class_weights is not None:
            weights = torch.FloatTensor(class_weights)
            return nn.CrossEntropyLoss(weight=weights)
        else:
            return nn.CrossEntropyLoss()
    elif criterion_type == 'focal':
        return FocalLoss(gamma=2.0, alpha=class_weights)
    elif criterion_type == 'label_smoothing':
        return LabelSmoothingCrossEntropy(smoothing=0.1)
    elif criterion_type == 'combined':
        return CombinedLoss(focal_gamma=2.0, smoothing=0.1, alpha=0.5)
    else:
        raise ValueError(f"Criterion type '{criterion_type}' non supporté.")


if __name__ == '__main__':
    # Test rapide des fonctions de perte
    print("Test des fonctions de perte...")
    
    batch_size = 8
    num_classes = 7
    
    inputs = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    ce_loss = get_criterion('crossentropy')
    focal_loss = get_criterion('focal')
    smooth_loss = get_criterion('label_smoothing')
    combined_loss = get_criterion('combined')
    
    print(f"CrossEntropy Loss: {ce_loss(inputs, targets):.4f}")
    print(f"Focal Loss: {focal_loss(inputs, targets):.4f}")
    print(f"Label Smoothing Loss: {smooth_loss(inputs, targets):.4f}")
    print(f"Combined Loss: {combined_loss(inputs, targets):.4f}")
    print("Fonctions de perte prêtes à l'emploi.")
