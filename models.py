"""
Projet 1 - Reconnaissance des Émotions Faciales par CNN
Module: Architecture CNN (Baseline inspirée de VGG + améliorations)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import config


class EmotionCNN(nn.Module):
    """
    Architecture CNN pour la reconnaissance des émotions.
    Inspirée de VGG avec des adaptations pour FER2013.
    
    Architecture:
        - 4 blocs convolutifs avec BatchNorm et Dropout
        - Pooling max après chaque bloc
        - 2 couches fully connected
        - Couche de sortie softmax pour les 7 émotions
    """
    
    def __init__(self, num_classes=config.NUM_CLASSES, dropout_rate=config.DROPOUT_RATE):
        super(EmotionCNN, self).__init__()
        
        self.dropout_rate = dropout_rate
        
        # Bloc 1: 64 filtres
        self.conv1_1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64)
        
        # Bloc 2: 128 filtres
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128)
        
        # Bloc 3: 256 filtres
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256)
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_3 = nn.BatchNorm2d(256)
        
        # Bloc 4: 512 filtres
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4_1 = nn.BatchNorm2d(512)
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn4_2 = nn.BatchNorm2d(512)
        self.conv4_3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn4_3 = nn.BatchNorm2d(512)
        
        # Couches fully connected
        self.fc1 = nn.Linear(512 * 3 * 3, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Max pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
    def forward(self, x):
        # Bloc 1
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Bloc 2
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Bloc 3
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = F.relu(self.bn3_2(self.conv3_2(x)))
        x = F.relu(self.bn3_3(self.conv3_3(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Bloc 4
        x = F.relu(self.bn4_1(self.conv4_1(x)))
        x = F.relu(self.bn4_2(self.conv4_2(x)))
        x = F.relu(self.bn4_3(self.conv4_3(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Flatten
        x = x.view(-1, 512 * 3 * 3)
        
        # Fully connected
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class EmotionCNNAttention(nn.Module):
    """
    Variante avec mécanisme d'attention (méthode originale).
    Ajoute un module SE (Squeeze-and-Excitation) après chaque bloc convolutif.
    """
    
    def __init__(self, num_classes=config.NUM_CLASSES, dropout_rate=config.DROPOUT_RATE, reduction=16):
        super(EmotionCNNAttention, self).__init__()
        
        self.dropout_rate = dropout_rate
        self.reduction = reduction
        
        # Bloc 1
        self.conv1_1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64)
        self.se1 = SELayer(64, reduction)
        
        # Bloc 2
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128)
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128)
        self.se2 = SELayer(128, reduction)
        
        # Bloc 3
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256)
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256)
        self.conv3_3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_3 = nn.BatchNorm2d(256)
        self.se3 = SELayer(256, reduction)
        
        # Bloc 4
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4_1 = nn.BatchNorm2d(512)
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn4_2 = nn.BatchNorm2d(512)
        self.conv4_3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn4_3 = nn.BatchNorm2d(512)
        self.se4 = SELayer(512, reduction)
        
        # FC layers
        self.fc1 = nn.Linear(512 * 3 * 3, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, num_classes)
        
        self.dropout = nn.Dropout(dropout_rate)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
    def forward(self, x):
        # Bloc 1
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.se1(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Bloc 2
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.se2(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Bloc 3
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = F.relu(self.bn3_2(self.conv3_2(x)))
        x = F.relu(self.bn3_3(self.conv3_3(x)))
        x = self.se3(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Bloc 4
        x = F.relu(self.bn4_1(self.conv4_1(x)))
        x = F.relu(self.bn4_2(self.conv4_2(x)))
        x = F.relu(self.bn4_3(self.conv4_3(x)))
        x = self.se4(x)
        x = self.pool(x)
        x = self.dropout(x)
        
        # Flatten
        x = x.view(-1, 512 * 3 * 3)
        
        # FC
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class SELayer(nn.Module):
    """
    Squeeze-and-Excitation Layer pour l'attention.
    Permet au réseau de se concentrer sur les features importantes.
    """
    
    def __init__(self, channel, reduction):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


def get_model(model_type='baseline', pretrained=False):
    """
    Factory function pour créer le modèle.
    
    Args:
        model_type: 'baseline' ou 'attention'
        pretrained: Non utilisé pour l'instant (à implémenter si transfer learning)
    
    Returns:
        Modèle PyTorch
    """
    if model_type == 'attention':
        return EmotionCNNAttention()
    else:
        return EmotionCNN()


if __name__ == '__main__':
    # Test rapide des modèles
    print("Test des architectures CNN...")
    
    baseline = get_model('baseline')
    attention = get_model('attention')
    
    x = torch.randn(2, 1, 48, 48)
    
    out_baseline = baseline(x)
    out_attention = attention(x)
    
    print(f"Baseline output shape: {out_baseline.shape}")
    print(f"Attention output shape: {out_attention.shape}")
    print(f"Nombre de paramètres baseline: {sum(p.numel() for p in baseline.parameters()):,}")
    print(f"Nombre de paramètres attention: {sum(p.numel() for p in attention.parameters()):,}")
    print("Modèles prêts à l'emploi.")
