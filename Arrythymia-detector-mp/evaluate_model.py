import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from config import Config, CLASS_NAMES, INDEX_TO_AAMI
from data_utils import DataLoader
from model import AttentionLayer, CategoricalFocalLoss
from tensorflow.keras import models

print("Loading data...")
data_loader = DataLoader()
X_test, X_test_feats, y_test, meta_test = data_loader.create_dataset(
    Config.RECORDS, 
    downsample_normals=False  # Evaluate on all available
)

print(f"Test Set Size: {len(X_test)} samples")

print("Loading model...")
model = models.load_model(
    Config.MODEL_PATH, 
    custom_objects={'AttentionLayer': AttentionLayer, 'CategoricalFocalLoss': CategoricalFocalLoss},
    compile=False
)

print("Evaluating...")
# Use predict for faster batch evaluation
y_pred, _ = model.predict([X_test, X_test_feats], batch_size=Config.BATCH_SIZE, verbose=1)
y_pred_classes = np.argmax(y_pred, axis=1)

manual_acc = float(np.mean(y_pred_classes == y_test))
print(f"Test Accuracy: {manual_acc*100:.2f}%")

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

# Filter out target names that are not in the test set to avoid warnings
unique_labels = np.unique(y_test)
target_names = [CLASS_NAMES[INDEX_TO_AAMI[i]] for i in unique_labels]

print(classification_report(
    y_test, y_pred_classes,
    labels=unique_labels,
    target_names=target_names,
    digits=4
))
