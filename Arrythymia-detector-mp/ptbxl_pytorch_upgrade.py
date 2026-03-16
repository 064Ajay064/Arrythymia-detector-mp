import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score, roc_curve, auc, confusion_matrix, precision_score, recall_score
import matplotlib.pyplot as plt

# ==============================================================================
# 1. MODEL ARCHITECTURE
# ==============================================================================

class SEBlock1D(nn.Module):
    """
    Squeeze-and-Excitation Block for channel attention in 1D signals.
    Emphasizes the most informative leads/feature maps and scales down irrelevant ones.
    """
    def __init__(self, channels, reduction=16):
        super(SEBlock1D, self).__init__()
        # Ensure minimum of 1 channel for reduction
        reduced_channels = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced_channels, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(reduced_channels, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, t = x.size()
        # Squeeze: Global Average Pooling over time dimension
        y = x.mean(dim=2) 
        # Excitation
        y = self.relu(self.fc1(y))
        y = self.sigmoid(self.fc2(y)).view(b, c, 1)
        # Apply attention weights
        return x * y

class ResNetBlock1D(nn.Module):
    """
    1D ResNet Block with Squeeze-and-Excitation.
    Mitigates vanishing gradients and learns deep ECG features effectively.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.se = SEBlock1D(out_channels)
        
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        
        out += identity
        out = self.relu(out)
        return out

class TemporalAttention(nn.Module):
    """
    Temporal Attention layer ensures interpretability by showing which segments 
    of the ECG signal the model focuses on for its diagnosis.
    """
    def __init__(self, hidden_dim):
        super(TemporalAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        # x is (batch, time, hidden_dim)
        attn_weights = self.attention(x) # (batch, time, 1)
        attn_weights = torch.softmax(attn_weights, dim=1) # normalize over time
        context = torch.sum(attn_weights * x, dim=1) # (batch, hidden_dim)
        return context, attn_weights

class PTBXLMultiTaskModel(nn.Module):
    """
    Multi-Task 1D ResNet-BiLSTM Hybrid ECG Classifier
    Task 1: Superclass classification (e.g., NORM, MI, STTC, CD, HYP)
    Task 2: Subdiagnosis mapping (fine-grained PTB-XL labels)
    """
    def __init__(self, in_channels=12, num_superclasses=5, num_subclasses=44):
        super(PTBXLMultiTaskModel, self).__init__()
        
        # 1. Stem (Initial Feature Extraction)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
        
        # 2. ResNet + SE Blocks
        self.layer1 = ResNetBlock1D(64, 64, stride=1)
        self.layer2 = ResNetBlock1D(64, 128, stride=2)
        self.layer3 = ResNetBlock1D(128, 256, stride=2)
        
        # 3. Temporal Processing (BiLSTM)
        # 256 features from CNN -> BiLSTM -> 128 forward, 128 backward = 256 dim
        self.bilstm = nn.LSTM(256, 128, bidirectional=True, batch_first=True)
        
        # 4. Temporal Attention
        self.attention = TemporalAttention(256)
        
        # 5. Dual Heads (Multi-task learning)
        # Shared representations enable knowledge transfer and regularization
        self.head_superclass = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_superclasses) # Output multi-label logits
        )
        
        self.head_subclass = nn.Sequential(
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_subclasses) # Output multi-label logits
        )

    def forward(self, x):
        # Input shape: (batch, channels, time)
        
        # Feature Extraction
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # Swap axes for BiLSTM: (batch, time, channels)
        x = x.permute(0, 2, 1)
        x, _ = self.bilstm(x)
        
        # Interpretability via attention
        context, attn_weights = self.attention(x)
        
        # Heads
        out_sup = self.head_superclass(context)
        out_sub = self.head_subclass(context)
        
        return out_sup, out_sub, attn_weights

# ==============================================================================
# 2. LOSS FUNCTION & TRAINING STRATEGY
# ==============================================================================

class WeightedFocalLoss(nn.Module):
    """
    Class-Balanced Focal Loss.
    Reduces the relative loss for well-classified examples (down-weights NORM),
    and forces the model to learn hard examples (MI, HYP).
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = alpha # Alpha is a tensor of shape (num_classes,) containing class weights
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs are logits. Binary Cross Entropy handles independent multi-label probabilities.
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # get probabilities
        pt = torch.exp(-bce_loss) 
        focal_loss = ((1 - pt) ** self.gamma) * bce_loss
        
        if self.alpha is not None:
            # apply class-specific weights. Target determines which weight is applied.
            alpha_t = self.alpha.to(inputs.device) * targets + (1 - self.alpha.to(inputs.device)) * (1 - targets)
            focal_loss = alpha_t * focal_loss
            
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

# ==============================================================================
# 3. DATA LEVEL FIXES (AUGMENTATION)
# ==============================================================================

def ecg_augment(x, is_minority_class=False):
    """
    Domain-specific ECG augmentation applied per batch or in Dataset __getitem__.
    x shape: (channels, time)
    """
    # 1. Amplitude Scaling (simulating voltage variability)
    if np.random.rand() < 0.5:
        scale = np.random.normal(1.0, 0.1)
        x = x * scale
        
    # 2. Gaussian Noise (simulating artifact/sensor noise)
    if np.random.rand() < 0.5:
        noise = np.random.normal(0, 0.05, x.shape)
        x = x + noise
        
    # 3. Time Shifting (prevent absolute time dependence)
    if np.random.rand() < 0.4:
        shift = np.random.randint(-50, 50)
        x = np.roll(x, shift, axis=1)
        
    # 4. Lead Dropout (force the network NOT to over-rely on a single lead)
    # Applied more aggressively to majority classes, maybe less for minority if needed
    if np.random.rand() < 0.2:
        lead_to_drop = np.random.randint(0, x.shape[0])
        x[lead_to_drop, :] = 0.0
        
    return x

# ==============================================================================
# 4. THRESHOLD TUNING & EVALUATION
# ==============================================================================

def find_optimal_thresholds(y_true, y_pred_probs):
    """
    Instead of using a fixed 0.5 probability threshold, we tune thresholds 
    on the VALIDATION set to explicitly maximize the F1-score per class.
    This guarantees better recall for under-represented classes like MI and HYP.
    """
    num_classes = y_true.shape[1]
    best_thresholds = np.zeros(num_classes)
    
    print("\n--- Tuning Thresholds on Validation Data ---")
    for c in range(num_classes):
        # We calculate ROC curve to get a candidate set of thresholds
        fpr, tpr, thresholds = roc_curve(y_true[:, c], y_pred_probs[:, c])
        
        best_f1 = 0
        best_t = 0.5
        
        # Iterate over thresholds to find the peak F1 score
        for t in thresholds:
            if t > 1 or t < 0: continue
            preds = (y_pred_probs[:, c] >= t).astype(int)
            score = f1_score(y_true[:, c], preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = t
                
        best_thresholds[c] = best_t
        print(f"Class {c}: Optimal Threshold = {best_t:.3f} | Best Vali-F1 = {best_f1:.4f}")
        
    return best_thresholds

def evaluate_with_thresholds(y_true, y_pred_probs, thresholds, class_names):
    """
    Generates an advanced evaluation report with ROC AUC curves, confusion
    matrices, and metrics measured against the optimal tuned thresholds.
    """
    num_classes = len(class_names)
    y_pred = np.zeros_like(y_pred_probs)
    
    plt.figure(figsize=(10, 8))
    
    for c in range(num_classes):
        # Apply class-specific threshold
        y_pred[:, c] = (y_pred_probs[:, c] >= thresholds[c]).astype(int)
        
        cm = confusion_matrix(y_true[:, c], y_pred[:, c])
        print(f"\n--- Confusion Matrix for {class_names[c]} ---")
        print(cm)
        
        fpr, tpr, _ = roc_curve(y_true[:, c], y_pred_probs[:, c])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{class_names[c]} (AUC = {roc_auc:.3f})')
        
    # Aggregate Metrics
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    macro_recall = recall_score(y_true, y_pred, average='macro')
    macro_precision = precision_score(y_true, y_pred, average='macro')
    
    print("\n" + "="*50)
    print("FINAL EVALUATION METRICS (Test Set)")
    print("="*50)
    print(f"Macro F1 Score:  {macro_f1:.4f}")
    print(f"Macro Recall:    {macro_recall:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print("="*50)
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Per-Class ROC Curves (PTB-XL Superclasses)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("\nSaved ROC curves plot to 'roc_curves.png'")
    # plt.show() # Uncomment if interactive

# ==============================================================================
# OPTIMIZER & SCHEDULER EXAMPLE
# ==============================================================================
# model = PTBXLMultiTaskModel()
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
# scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)
# Early stopping should track `val_macro_f1` instead of `val_loss` or accuracy.
