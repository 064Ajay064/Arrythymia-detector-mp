import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score
from tensorflow.keras import models

from ptbxl_config import PTBXLConfig
from ptbxl_data_utils import prepare_ptbxl_data
from ptbxl_model import AttentionLayer

def evaluate_model():
    print("Loading PTB-XL Data...")
    _, _, (X_test, f_test, y_test), mlb = prepare_ptbxl_data()
    
    print(f"Test Set Size: {len(X_test)} samples")
    print(f"Classes: {mlb.classes_}")
    
    print("Loading Model...")
    model = models.load_model(
        PTBXLConfig.MODEL_SAVE_PATH, 
        custom_objects={'AttentionLayer': AttentionLayer},
        compile=False
    )
    
    print("Evaluating...")
    # model.predict returns [outputs, attention_weights]
    preds = model.predict([X_test, f_test], batch_size=PTBXLConfig.BATCH_SIZE, verbose=0)
    
    if isinstance(preds, list):
        y_pred_probs = preds[0]
    else:
        y_pred_probs = preds
        
    y_pred_classes = (y_pred_probs > 0.5).astype(int)
    
    report = classification_report(
        y_test, 
        y_pred_classes,
        target_names=mlb.classes_,
        digits=4,
        zero_division=0
    )
    
    try:
        auc = roc_auc_score(y_test, y_pred_probs, average='macro', multi_class='ovr')
        auc_str = f"Macro AUC Score: {auc:.4f}"
    except Exception as e:
        auc_str = f"Could not compute AUC: {e}"
        
    with open("final_report.txt", "w", encoding="utf-8") as f:
        f.write("CLASSIFICATION REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(report)
        f.write("\n" + auc_str + "\n")
        
    print("Report saved to final_report.txt")
        
if __name__ == "__main__":
    evaluate_model()
