import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import numpy as np
import os
import json

from ptbxl_config import PTBXLConfig
from ptbxl_pytorch_upgrade import PTBXLMultiTaskModel, WeightedFocalLoss, find_optimal_thresholds, evaluate_with_thresholds
from ptbxl_pytorch_data import prepare_ptbxl_multitask_data, PTBXLMultiTaskDataset, calculate_inverse_frequency_weights

def train_pytorch_model():
    print("=== PTB-XL PyTorch Multi-Task Training ===")
    
    # 1. Load Data
    (X_train, y_train_sup, y_train_sub), \
    (X_val, y_val_sup, y_val_sub), \
    (X_test, y_test_sup, y_test_sub), \
    mlb_sup, mlb_sub = prepare_ptbxl_multitask_data()
    
    # 2. Oversampling MI and HYP
    # Find indices for MI (idx 1) and HYP (idx 4)
    print("Applying Minority Oversampling for MI and HYP...")
    mi_indices = np.where(y_train_sup[:, 1] == 1)[0]
    hyp_indices = np.where(y_train_sup[:, 4] == 1)[0]
    
    # Duplicate them once to double their presence
    duplicate_indices = np.concatenate([mi_indices, hyp_indices])
    
    X_train_os = np.concatenate([X_train, X_train[duplicate_indices]])
    y_train_sup_os = np.concatenate([y_train_sup, y_train_sup[duplicate_indices]])
    y_train_sub_os = np.concatenate([y_train_sub, y_train_sub[duplicate_indices]])
    
    print(f"Original Train size: {len(X_train)} | Oversampled size: {len(X_train_os)}")
    
    # 3. Create Datasets and DataLoaders
    # Convert input data to float32
    X_train_os = X_train_os.astype(np.float32)
    X_val = X_val.astype(np.float32)
    X_test = X_test.astype(np.float32)

    # Enable augmentation ONLY for training
    train_dataset = PTBXLMultiTaskDataset(X_train_os, y_train_sup_os, y_train_sub_os, augment=True)
    val_dataset = PTBXLMultiTaskDataset(X_val, y_val_sup, y_val_sub, augment=False)
    test_dataset = PTBXLMultiTaskDataset(X_test, y_test_sup, y_test_sub, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=PTBXLConfig.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=PTBXLConfig.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=PTBXLConfig.BATCH_SIZE, shuffle=False)
    
    # 4. Initialize Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = PTBXLMultiTaskModel(
        in_channels=PTBXLConfig.NUM_LEADS,
        num_superclasses=len(mlb_sup.classes_),
        num_subclasses=len(mlb_sub.classes_)
    ).to(device).float()
    
    # 5. Define Losses and Optimizer
    alpha_weights = calculate_inverse_frequency_weights(y_train_sup)
    print(f"Class Weights (Focal Loss Alpha): {alpha_weights.numpy()}")
    
    criterion_sup = WeightedFocalLoss(alpha=alpha_weights.to(device), gamma=2.0)
    # Standard BCE for subclasses (or could use focal as well)
    criterion_sub = nn.BCEWithLogitsLoss()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PTBXLConfig.EPOCHS, eta_min=1e-6)
    
    # 6. Training Loop with Early Stopping on Macro F1
    best_val_f1 = 0.0
    patience = 10
    epochs_no_improve = 0
    best_model_path = "ptbxl_pytorch_model.pth"
    
    for epoch in range(PTBXLConfig.EPOCHS):
        model.train()
        train_loss = 0.0
        
        for batch_x, batch_y_sup, batch_y_sub in train_loader:
            batch_x = batch_x.to(device)
            batch_y_sup = batch_y_sup.to(device)
            batch_y_sub = batch_y_sub.to(device)
            
            optimizer.zero_grad()
            
            out_sup, out_sub, _ = model(batch_x)
            
            # Multi-Task Loss formulation
            loss_sup = criterion_sup(out_sup, batch_y_sup)
            loss_sub = criterion_sub(out_sub, batch_y_sub)
            loss = loss_sup + 0.5 * loss_sub  # Weighting sub-task lower
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            
        train_loss = train_loss / len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        all_val_preds = []
        all_val_trues = []
        
        with torch.no_grad():
            for batch_x, batch_y_sup, batch_y_sub in val_loader:
                batch_x = batch_x.to(device)
                batch_y_sup = batch_y_sup.to(device)
                batch_y_sub = batch_y_sub.to(device)
                
                out_sup, out_sub, _ = model(batch_x)
                
                loss_sup = criterion_sup(out_sup, batch_y_sup)
                loss_sub = criterion_sub(out_sub, batch_y_sub)
                loss = loss_sup + 0.5 * loss_sub
                
                val_loss += loss.item() * batch_x.size(0)
                
                # Apply sigmoid to get probabilities for superclass evaluation
                probs = torch.sigmoid(out_sup).cpu().numpy()
                all_val_preds.append(probs)
                all_val_trues.append(batch_y_sup.cpu().numpy())
                
        val_loss = val_loss / len(val_loader.dataset)
        all_val_preds = np.vstack(all_val_preds)
        all_val_trues = np.vstack(all_val_trues)
        
        # Evaluate hard predictions at 0.5 threshold quickly for loop monitoring
        val_preds_binary = (all_val_preds > 0.5).astype(int)
        val_macro_f1 = f1_score(all_val_trues, val_preds_binary, average='macro', zero_division=0)
        
        print(f"Epoch {epoch+1}/{PTBXLConfig.EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Macro F1 (0.5 thres): {val_macro_f1:.4f}")
        
        scheduler.step()
        
        # Early Stopping
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_macro_f1,
            }, best_model_path)
            print(f"  -> Saved new best model with Val F1: {best_val_f1:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break
                
    # 7. Final Evaluation and Threshold Tuning on Validation Set
    print("\nLoading Best Model for Final Evaluation...")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # We already have val probs from the loop, but using the *best* model's probs is required:
    all_best_val_preds = []
    with torch.no_grad():
        for batch_x, batch_y_sup, _ in val_loader:
            out_sup, _, _ = model(batch_x.to(device))
            all_best_val_preds.append(torch.sigmoid(out_sup).cpu().numpy())
    all_best_val_preds = np.vstack(all_best_val_preds)
    
    # Find Optimal thresholds on the best model's validation predictions
    optimal_thresholds = find_optimal_thresholds(all_val_trues, all_best_val_preds)
    
    print("\nRunning Inference on Test Set...")
    all_test_preds = []
    all_test_trues = []
    with torch.no_grad():
        for batch_x, batch_y_sup, _ in test_loader:
            out_sup, _, _ = model(batch_x.to(device))
            all_test_preds.append(torch.sigmoid(out_sup).cpu().numpy())
            all_test_trues.append(batch_y_sup.numpy())
            
    all_test_preds = np.vstack(all_test_preds)
    all_test_trues = np.vstack(all_test_trues)
    
    # Evaluate with tuned thresholds
    evaluate_with_thresholds(all_test_trues, all_test_preds, optimal_thresholds, mlb_sup.classes_)

if __name__ == "__main__":
    train_pytorch_model()
