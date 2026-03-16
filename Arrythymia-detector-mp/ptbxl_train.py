# ptbxl_train.py

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from ptbxl_config import PTBXLConfig
from ptbxl_data_utils import prepare_ptbxl_data
from ptbxl_model import PTBXLModelBuilder

def train_ptbxl_model():
    print("=== PTB-XL 12-Lead Multi-Label Training Pipeline ===")
    
    # Check if dataset dir exists, otherwise raise explicit error
    if not os.path.exists(PTBXLConfig.DATA_DIR) or not os.path.exists(PTBXLConfig.CSV_FILE):
        raise FileNotFoundError(
            f"Dataset not found at {PTBXLConfig.DATA_DIR}.\n"
            "Please download PTB-XL from PhysioNet, extract it, and place it in the specified directory "
            f"so that {PTBXLConfig.CSV_FILE} exists."
        )

    # Load real data
    (X_train, f_train, y_train), (X_val, f_val, y_val), (X_test, f_test, y_test), mlb = prepare_ptbxl_data()
    print(f"Classes: {mlb.classes_}")
    print(f"Train shapes: X={X_train.shape}, f={f_train.shape}, y={y_train.shape}")
    print(f"Val shapes:   X={X_val.shape}, f={f_val.shape}, y={y_val.shape}")

    print("\nBuilding model...")
    model = PTBXLModelBuilder.create_model()
    model.summary()

    callbacks = [
        ModelCheckpoint(
            PTBXLConfig.MODEL_SAVE_PATH,
            monitor='val_output_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_output_loss',
            patience=10,
            restore_best_weights=True,
            mode='min',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_output_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            mode='min',
            verbose=1
        )
    ]

    print("\nStarting training...")
    history = model.fit(
        x=[X_train, f_train],
        # Keras 3 / modern TF expects targets matching the model outputs list:
        # We target the first output with y_train, and ignore the second (attention scores)
        y=[y_train, np.zeros((len(X_train), int(PTBXLConfig.INPUT_LENGTH / 16)))], # shape match for pool dims 1000->500->250->125 -> LSTM len
        validation_data=(
            [X_val, f_val],
            [y_val, np.zeros((len(X_val), int(PTBXLConfig.INPUT_LENGTH / 16)))]
        ),
        epochs=PTBXLConfig.EPOCHS,
        batch_size=PTBXLConfig.BATCH_SIZE,
        callbacks=callbacks
    )

    print(f"\nTraining complete. Model saved to {PTBXLConfig.MODEL_SAVE_PATH}")
    
    # Save training history
    with open(PTBXLConfig.HISTORY_PATH, 'w') as f:
        # Convert numpy types to python floats before saving to JSON
        hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        json.dump(hist_dict, f, indent=4)
        print(f"Training history saved to {PTBXLConfig.HISTORY_PATH}")
        
    print("\nEvaluating on Test Set...")
    # NOTE: Keras evaluate with multi-outputs returns [total_loss, loss1, loss2, metric1, metric2...]
    results = model.evaluate(
        [X_test, f_test], 
        [y_test, np.zeros((len(X_test), int(PTBXLConfig.INPUT_LENGTH / 16)))],
        verbose=1
    )
    print(f"Test Results: {results}")

if __name__ == "__main__":
    train_ptbxl_model()
