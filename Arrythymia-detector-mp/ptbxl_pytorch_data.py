import os
import ast
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

from ptbxl_config import PTBXLConfig
from ptbxl_data_utils import load_raw_data, get_superclasses
from ptbxl_pytorch_upgrade import ecg_augment

def prepare_ptbxl_multitask_data():
    """
    Loads PTB-XL data and extracts BOTH Superclass (5) and Subclass (all valid) targets 
    for multi-task learning.
    """
    print("Loading PTB-XL Metadata for Multi-task...")
    df = pd.read_csv(PTBXLConfig.CSV_FILE, index_col='ecg_id')
    df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))
    
    agg_df = pd.read_csv(PTBXLConfig.SCP_STATEMENTS_FILE, index_col=0)
    # Focus only on diagnostic statements
    agg_df = agg_df[agg_df.diagnostic == 1]
    valid_subclasses = agg_df.index.tolist()
    
    print("Extracting Superclasses and Subclasses...")
    df['diagnostic_superclass'] = df.scp_codes.apply(lambda x: get_superclasses(x, agg_df))
    # Extract only valid diagnostic sub-codes (keys of the scp_codes diet that are in valid_subclasses)
    df['diagnostic_subclass'] = df.scp_codes.apply(lambda x: [k for k in x.keys() if k in valid_subclasses])
    
    # Remove records that did not map to any superclass
    df = df[df.diagnostic_superclass.apply(lambda x: len(x) > 0)]
    
    print("Split Train/Test sets...")
    train_df = df[df.strat_fold <= 8]
    val_df = df[df.strat_fold == 9]
    test_df = df[df.strat_fold == 10]
    
    print(f"Loading Raw Signals (FS={PTBXLConfig.FS}Hz)...")
    X_train = load_raw_data(train_df, PTBXLConfig.FS, PTBXLConfig.DATA_DIR)
    X_val = load_raw_data(val_df, PTBXLConfig.FS, PTBXLConfig.DATA_DIR)
    X_test = load_raw_data(test_df, PTBXLConfig.FS, PTBXLConfig.DATA_DIR)
    
    print("Binarizing Multi-label Targets...")
    mlb_sup = MultiLabelBinarizer(classes=PTBXLConfig.TARGET_CLASSES)
    mlb_sub = MultiLabelBinarizer(classes=valid_subclasses)
    
    y_train_sup = mlb_sup.fit_transform(train_df['diagnostic_superclass'])
    y_val_sup = mlb_sup.transform(val_df['diagnostic_superclass'])
    y_test_sup = mlb_sup.transform(test_df['diagnostic_superclass'])
    
    y_train_sub = mlb_sub.fit_transform(train_df['diagnostic_subclass'])
    y_val_sub = mlb_sub.transform(val_df['diagnostic_subclass'])
    y_test_sub = mlb_sub.transform(test_df['diagnostic_subclass'])
    
    print(f"Superclasses: {mlb_sup.classes_}")
    print(f"Subclasses count: {len(mlb_sub.classes_)}")
    
    return (X_train, y_train_sup, y_train_sub), (X_val, y_val_sup, y_val_sub), (X_test, y_test_sup, y_test_sub), mlb_sup, mlb_sub

class PTBXLMultiTaskDataset(Dataset):
    def __init__(self, X, y_sup, y_sub, augment=False):
        # PyTorch Conv1d expects (batch, channels, time)
        # Keras data has shape (batch, time, channels)
        # So we transpose it here
        self.X = np.transpose(X, (0, 2, 1)).astype(np.float32)
        self.y_sup = y_sup.astype(np.float32)
        self.y_sub = y_sub.astype(np.float32)
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x_val = self.X[idx]
        y_sup_val = self.y_sup[idx]
        y_sub_val = self.y_sub[idx]

        if self.augment:
            # Check if this sample contains minority classes (MI or HYP)
            # Assuming ordering from PTBXLConfig.TARGET_CLASSES: ['NORM', 'MI', 'STTC', 'CD', 'HYP']
            # MI is index 1, HYP is index 4
            is_minority = (y_sup_val[1] == 1.0) or (y_sup_val[4] == 1.0)
            x_val = ecg_augment(x_val, is_minority_class=is_minority)
            
        return torch.tensor(x_val, dtype=torch.float32), torch.tensor(y_sup_val, dtype=torch.float32), torch.tensor(y_sub_val, dtype=torch.float32)

def calculate_inverse_frequency_weights(y_train_sup):
    """
    Calculate class weights for Focal Loss to balance heavily skewed datasets.
    """
    class_counts = np.sum(y_train_sup, axis=0)
    total_samples = len(y_train_sup)
    
    # Inverse frequency weighting
    weights = total_samples / (len(class_counts) * class_counts + 1e-6)
    
    # Normalize weights so they sum to 1 (or max to 1)
    weights = weights / np.max(weights)
    return torch.tensor(weights, dtype=torch.float32)
