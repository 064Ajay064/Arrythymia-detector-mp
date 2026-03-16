# ptbxl_data_utils.py

import os
import ast
import numpy as np
import pandas as pd
import wfdb
from sklearn.preprocessing import MultiLabelBinarizer
from ptbxl_config import PTBXLConfig

import concurrent.futures

def _load_single_record(filepath):
    # helper for multithreading
    signal, meta = wfdb.rdsamp(filepath)
    return signal

def load_raw_data(df, sampling_rate, path):
    """
    Loads raw 12-lead ECG signals using wfdb.
    df: the pandas dataframe (ptbxl_database.csv)
    sampling_rate: 100 or 500
    path: root directory of ptbxl data
    """
    filenames = df.filename_lr if sampling_rate == 100 else df.filename_hr
    filepaths = [os.path.join(path, f) for f in filenames]
    
    print(f"  -> Reading {len(filepaths)} files...")
    
    try:
        from tqdm import tqdm
        has_tqdm = True
    except ImportError:
        has_tqdm = False

    data = []
    # Using ThreadPoolExecutor speeds up the I/O bottleneck
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        if has_tqdm:
            results = list(tqdm(executor.map(_load_single_record, filepaths), total=len(filepaths), desc="  Loading files"))
        else:
            results = []
            for i, res in enumerate(executor.map(_load_single_record, filepaths)):
                results.append(res)
                if (i + 1) % 1000 == 0:
                    print(f"  -> Loaded {i + 1}/{len(filepaths)} files...")
                    
    data = np.array(results)
    
    # Z-Score Normalization per lead per sample
    # Compute mean and std over the time axis (axis=1) keeping dims to broadcast
    axes_mean = np.mean(data, axis=1, keepdims=True)
    axes_std = np.std(data, axis=1, keepdims=True)
    # Avoid division by zero
    data = (data - axes_mean) / (axes_std + 1e-8)
    
    return data

def get_superclasses(scp_codes, agg_df):
    """
    Aggregates granular SCP codes into superclasses (NORM, MI, STTC, CD, HYP)
    """
    res = []
    for code, _ in scp_codes.items():
        if code in agg_df.index:
            sc_info = agg_df.loc[code].diagnostic_class
            if isinstance(sc_info, str):
                res.append(sc_info)
    return list(set(res))

def prepare_ptbxl_data():
    """
    Full pipeline to load, extract features and targets, and prepare data arrays.
    """
    print("Loading PTB-XL Metadata...")
    df = pd.read_csv(PTBXLConfig.CSV_FILE, index_col='ecg_id')
    
    # Convert string representation of dictionary to an actual dictionary
    df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))
    
    print("Loading SCP Statements (Labels)...")
    # Load scp_statements.csv for diagnostic aggregation
    agg_df = pd.read_csv(PTBXLConfig.SCP_STATEMENTS_FILE, index_col=0)
    agg_df = agg_df[agg_df.diagnostic == 1]
    
    print("Aggregating Diagnostic Superclasses...")
    df['diagnostic_superclass'] = df.scp_codes.apply(lambda x: get_superclasses(x, agg_df))
    
    # Remove records that did not map to any superclass
    df = df[df.diagnostic_superclass.apply(lambda x: len(x) > 0)]
    
    print("Split Train/Test sets...")
    # standard fold (fold 10 is usually test, fold 9 validation, 1-8 train)
    train_df = df[df.strat_fold <= 8]
    val_df = df[df.strat_fold == 9]
    test_df = df[df.strat_fold == 10]
    
    print(f"Loading Raw Signals (FS={PTBXLConfig.FS}Hz)...")
    X_train = load_raw_data(train_df, PTBXLConfig.FS, PTBXLConfig.DATA_DIR)
    X_val = load_raw_data(val_df, PTBXLConfig.FS, PTBXLConfig.DATA_DIR)
    X_test = load_raw_data(test_df, PTBXLConfig.FS, PTBXLConfig.DATA_DIR)
    
    print("Binarizing Multi-label Targets...")
    mlb = MultiLabelBinarizer(classes=PTBXLConfig.TARGET_CLASSES)
    
    y_train = mlb.fit_transform(train_df['diagnostic_superclass'])
    y_val = mlb.transform(val_df['diagnostic_superclass'])
    y_test = mlb.transform(test_df['diagnostic_superclass'])
    
    # Normally we also might want age, sex, height, weight as extra features,
    # but based on the previous MIT-BIH model, we expect signal + RR features.
    # Since PTB-XL doesn't explicitly provide RR out of the box without QRS detection,
    # we'll dummy the RR intervals for architecture compatibility or we can just omit them.
    # For now, to keep the SAME architecture, we provide dummy RR features (or we could run a peak detector).
    # Since we want to just train a separate model, I'll generate placeholder RR interval features.
    
    print("Generating Dummy RR features (for architecture compatibility)...")
    # In a real scenario, you'd run a QRS detector over X_train to extract these 4 features per subject.
    features_train = np.zeros((len(X_train), 4))
    features_val = np.zeros((len(X_val), 4))
    features_test = np.zeros((len(X_test), 4))
    
    print("Data preparation complete!")
    
    return (X_train, features_train, y_train), (X_val, features_val, y_val), (X_test, features_test, y_test), mlb
