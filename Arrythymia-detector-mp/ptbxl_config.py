# ptbxl_config.py

import os

class PTBXLConfig:
    # Dataset Paths
    DATA_DIR = r"C:\Users\ajayk\OneDrive\Documents\MP FINAL REVIEW\ptbxl dataset"
    CSV_FILE = os.path.join(DATA_DIR, "ptbxl_database.csv")
    SCP_STATEMENTS_FILE = os.path.join(DATA_DIR, "scp_statements.csv")
    
    # Model Output and Checkpoints
    MODEL_SAVE_PATH = "ptbxl_model.keras"  # Or ptbxl_model.h5
    HISTORY_PATH = "ptbxl_training_history.json"
    
    # Signal Specification
    FS = 100            # Sampling rate (Hz) (100 or 500 in ptb-xl)
    NUM_LEADS = 12      # Number of ECG leads
    DURATION = 10       # 10 second recordings
    INPUT_LENGTH = FS * DURATION # 1000 for 100Hz
    
    # Training Parameters
    BATCH_SIZE = 64
    EPOCHS = 50
    LEARNING_RATE = 0.001
    RANDOM_STATE = 42
    
    # Classification Setup
    # Commonly predicting the 5 diagnostic superclasses
    # Can be adjusted based on the required specific labels
    TARGET_CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
    NUM_CLASSES = len(TARGET_CLASSES)
