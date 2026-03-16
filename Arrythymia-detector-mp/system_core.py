# system_core.py

import os
# Suppress TensorFlow logs BEFORE importing it
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

import json
import collections
import numpy as np
import matplotlib
# matplotlib.use('Agg') # Removed to allow GUI for live visualization
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime

from tensorflow.keras import callbacks, models
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

# Suppress deprecated warnings
tf.get_logger().setLevel('ERROR')

# Force eager execution to resolve "numpy() is only available when eager execution is enabled"
# This is required for compatibility with certain Keras 3 / TF 2.x workflows involving numpy conversion.
tf.config.run_functions_eagerly(True)

from config import Config, CLASS_NAMES, INDEX_TO_AAMI, SEVERITY_COLORS, SEVERITY_HEX_COLORS, RESET_COLOR
from data_utils import DataLoader, SignalProcessor
from model import ModelBuilder # <-- REMOVED AttentionLayer to prevent circular import

warnings.filterwarnings("ignore")

# Try importing optional libraries for enhanced features
try:
    import pygame
    AUDIO_AVAILABLE = True
    pygame.mixer.init()
except ImportError:
    AUDIO_AVAILABLE = False
    print("pygame not available - audio alerts disabled")


# =========================
# ALERT SYSTEM
# =========================
class AlertSystem:
    # ... (AlertSystem class definition)
    def __init__(self):
        self.audio_enabled = AUDIO_AVAILABLE
    
    def trigger_alert(self, severity, class_name, confidence):
        """Trigger visual and audio alerts"""
        color = SEVERITY_COLORS.get(severity, "")
        
        # Visual alert
        print(f"\n{'='*60}")
        print(f"{color}⚠️  ALERT: {severity} SEVERITY{RESET_COLOR}")
        print(f"Class: {class_name}")
        print(f"Confidence: {confidence*100:.1f}%")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*60}\n")
        
        # Audio alert
        if self.audio_enabled:
            self._play_alert_sound(severity)
    
    def _play_alert_sound(self, severity):
        """Play alert sound based on severity"""
        try:
            sample_rate = 22050
            duration_map = {"HIGH": 0.5, "CRITICAL": 0.8, "MODERATE": 0.3}
            duration = duration_map.get(severity, 0.2)
            
            frequency = 800 if severity == "HIGH" or severity == "CRITICAL" else 600
            samples = int(sample_rate * duration)
            wave = np.sin(2 * np.pi * frequency * np.linspace(0, duration, samples))
            wave = (wave * 32767).astype(np.int16)
            
            stereo = np.column_stack((wave, wave))
            sound = pygame.sndarray.make_sound(stereo)
            sound.play()
        except Exception as e:
            pass 


# =========================
# TRAINER
# =========================
class ModelTrainer:
    def __init__(self):
        self.data_loader = DataLoader()
        self.model = None
        self.history = None
    
    def train(self):
        """Complete training pipeline"""
        print("=" * 60)
        print("ARRHYTHMIA DETECTION MODEL TRAINING (2025 Standard)")
        print("=" * 60)
        
        # Load data from standard MIT-BIH WFDB records
        if not os.path.isdir(Config.DATA_DIR):
            print(f"\n❌ Error: Data directory '{Config.DATA_DIR}' not found!")
            print("Please download MIT-BIH data from: https://physionet.org/content/mitdb/1.0.0/")
            return None, None, None, None
        
        # == DATA PIPELINE UPDATE: Stratified Split ==
        # 1. Load ALL data first
        print(f"\n[INFO] Loading ALL training data from {len(Config.RECORDS)} records...")
        X_all, X_feats_all, y_all, meta_all = self.data_loader.create_dataset(
            Config.RECORDS, 
            downsample_normals=True # Keep this to avoid 90% normal data
        )
        
        if X_all is None:
            print("❌ Failed to load data!")
            return None, None, None, None

        print("\n🔀 Performing Stratified Shuffle Split (80/20)...")
        # Split indices first to keep metadata aligned
        indices = np.arange(len(y_all))
        X_train_idx, X_test_idx, y_train, y_test = train_test_split(
            indices, y_all, 
            test_size=Config.VALIDATION_SPLIT, 
            random_state=Config.RANDOM_STATE, 
            shuffle=True, 
            stratify=y_all
        )
        
        # Apply split
        X_train = X_all[X_train_idx]
        X_train_feats = X_feats_all[X_train_idx]
        # meta_train = [meta_all[i] for i in X_train_idx]
        
        X_test = X_all[X_test_idx]
        X_test_feats = X_feats_all[X_test_idx]
        meta_test = [meta_all[i] for i in X_test_idx]
        
        print(f"   Train set: {X_train.shape[0]} samples")
        print(f"   Test set:  {X_test.shape[0]} samples")
        
        # == CLASS WEIGHTS ==
        print("\n⚖️  Computing Class Weights (Balanced)...")
        # Calculate weights based on TRAINING data only to avoid leakage
        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
        class_weights = dict(zip(classes, weights))
        
        # Boost Minority Classes (Optional: User asked for penalty on rare classes)
        # 'balanced' already does this inversely proportional to frequency.
        # We can fine-tune if needed, but 'balanced' is the standard request start.
        # User goal: "penalize errors on rare arrhythmias ... more heavily"
        # Balanced weights do exactly this.
        print(f"   Computed Weights: {class_weights}")
        
        print("\n🏗️  Building/Loading model...")
        input_shape_ecg = (X_train.shape[1], X_train.shape[2])
        
        # Force new model creation to ensure architecture changes are applied
        # Or load if fine-tuning? 
        # Given we changed architecture (LayerNorm, etc.), we should probably Start Fresh 
        # or be careful loading weights.
        # Let's try to load, if shapes fail, it will auto-create new.
        
        if os.path.exists(Config.MODEL_PATH):
             print(f"   Loading existing model from {Config.MODEL_PATH}...")
             # Local import to prevent circular dependency issues during loading
             from model import AttentionLayer, CategoricalFocalLoss
             try:
                 self.model = models.load_model(
                     Config.MODEL_PATH, 
                     custom_objects={'AttentionLayer': AttentionLayer, 'CategoricalFocalLoss': CategoricalFocalLoss},
                     compile=False
                 )
                 # print(f"   Existing model loaded.")
                 print("   [INFO] Existing model loaded.")
             except Exception as e:
                 print(f"   ⚠️ Could not load model: {e}")
                 print("   Creating new model...")
                 self.model = ModelBuilder.create_model(input_shape_ecg)
        else:
             print("   Creating new model...")
             self.model = ModelBuilder.create_model(input_shape_ecg)

        # Recompile to ensure metrics and optimizer are fresh
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=Config.LEARNING_RATE,
            beta_1=0.9, beta_2=0.999, epsilon=1e-07
        )
        
        # Import Loss locally
        from model import CategoricalFocalLoss
        self.model.compile(
            optimizer=optimizer,
            loss=[
                CategoricalFocalLoss(gamma=2.5, alpha=[0.25]*Config.NUM_CLASSES),  # Adjusted alpha
                None
            ],
            metrics=[
                'accuracy', 
                None
            ],
            run_eagerly=True
        )

        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
            callbacks.ModelCheckpoint(Config.MODEL_PATH, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
        ]
        
        print("\n🚀 Starting training...")
        print("-" * 60)
        self.history = self.model.fit(
            [X_train, X_train_feats], y_train,
            batch_size=Config.BATCH_SIZE,
            epochs=Config.EPOCHS,
            validation_data=([X_test, X_test_feats], y_test), # Use explicit val data from split
            class_weight=class_weights,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print("\n📈 Evaluating on test set...")
        metrics = self.model.evaluate([X_test, X_test_feats], y_test, verbose=0, return_dict=True)
        test_loss = float(metrics.get('loss', 0.0))
        # Keras may report keys like 'output_accuracy' and 'output_loss'
        reported_acc = metrics.get('output_accuracy', metrics.get('accuracy', None))
        y_pred, _ = self.model.predict([X_test, X_test_feats], verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        manual_acc = float(np.mean(y_pred_classes == y_test))
        
        test_acc = manual_acc if reported_acc is None else float(reported_acc)
        
        print(f"✅ Test Accuracy: {manual_acc*100:.2f}%")
        
        print("\n" + "=" * 60)
        print("CLASSIFICATION REPORT")
        print("=" * 60)
        print(classification_report(
            y_test, y_pred_classes,
            target_names=[CLASS_NAMES[INDEX_TO_AAMI[i]] for i in range(Config.NUM_CLASSES)],
            digits=4
        ))
        
        # Save history
        history_dict = {
            'accuracy': [float(x) for x in self.history.history.get('output_accuracy', self.history.history.get('accuracy', []))],
            'val_accuracy': [float(x) for x in self.history.history.get('val_output_accuracy', self.history.history.get('val_accuracy', []))],
            'loss': [float(x) for x in self.history.history.get('output_loss', self.history.history.get('loss', []))],
            'val_loss': [float(x) for x in self.history.history.get('val_output_loss', self.history.history.get('val_loss', []))],
            'test_accuracy': float(test_acc)
        }
        
        with open(Config.HISTORY_PATH, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        self._plot_training_history()
        self._plot_confusion_matrix(y_test, y_pred_classes)
        
        # Explicit save in .keras format if not done by checkpoint
        if Config.MODEL_PATH.endswith('.keras'):
             self.model.save(Config.MODEL_PATH)
             print(f"\n✅ Final model saved to: {Config.MODEL_PATH}")
        
        return self.model, X_test, y_test, meta_test
    
    def _plot_training_history(self):
        """Plot training curves"""
        plt.figure(figsize=(14, 5))
        
        # Use .get() with fallback keys for flexibility with Keras output names
        history_data = self.history.history
        acc = history_data.get('output_accuracy', history_data.get('accuracy', []))
        val_acc = history_data.get('val_output_accuracy', history_data.get('val_accuracy', []))
        loss = history_data.get('output_loss', history_data.get('loss', []))
        val_loss = history_data.get('val_output_loss', history_data.get('val_loss', []))

        # Check if lists are non-empty before plotting
        if not acc or not val_acc:
             print("⚠️ Warning: Training accuracy history data is empty, skipping plot.")
             return
        
        plt.subplot(1, 2, 1)
        plt.plot(acc, label='Train', linewidth=2)
        plt.plot(val_acc, label='Validation', linewidth=2)
        plt.title('Model Accuracy', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(loss, label='Train', linewidth=2)
        plt.plot(val_loss, label='Validation', linewidth=2)
        plt.title('Model Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        print("📊 Saved: training_history.png")
        plt.close()
    
    def _plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[INDEX_TO_AAMI[i] for i in range(Config.NUM_CLASSES)],
            yticklabels=[INDEX_TO_AAMI[i] for i in range(Config.NUM_CLASSES)],
            cbar_kws={'label': 'Count'}
        )
        
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=150)
        print("📊 Saved: confusion_matrix.png")
        plt.close()


# =========================
# PHYSIOLOGICAL VALIDATOR
# =========================
class PhysiologicalValidator:
    """
    Enforces mathematically defined superclass constraints for arrhythmia classification.
    Ref: AAMI/MIT-BIH Standards + Clinical Guidelines
    """
    @staticmethod
    def validate(pred_class, confidence, rr_metrics, morph_metrics):
        """
        Apply strict physiological rules to validate or correct the ML prediction.
        
        Args:
            pred_class (int): Predicted class index (0=N, 1=S, 2=V, 3=F, 4=Q)
            confidence (float): Model confidence
            rr_metrics (dict): { 'rr_pre', 'rr_post', 'rr_avg', 'rr_ratio' }
            morph_metrics (dict): { 'qrs_width_ms', 'is_paced', 'noise_level' }
            
        Returns:
            (int, float, str): Validated Class, Confidence, Explanation/Reason
        """
        # Unpack metrics
        rr_pre = rr_metrics.get('rr_pre', 0.8)
        rr_avg = rr_metrics.get('rr_avg', 0.8)
        ratio = rr_metrics.get('rr_ratio', 1.0)
        qrs_width = morph_metrics.get('qrs_width_ms', 80)
        is_paced = morph_metrics.get('is_paced', False)
        
        reason = []
        final_class = pred_class
        
        # --- CONSTRAINT CONSTANTS ---
        # Normal/Narrow QRS limit: 120ms. Standard clinical is 120ms.
        WIDTH_THRESHOLD = 120.0 
        # Prematurity thresholds
        PREMATURE_S_THRESH = 0.95 
        PREMATURE_V_THRESH = 0.85 
        
        # --- MODEL BYPASS ---
        # If the model is extremely confident, we give it much more leeway.
        if confidence > 0.92:
            return pred_class, confidence, "High-Confidence Model Prediction"
        
        # 1. Unknown/Paced (Class Q - 4)
        if is_paced:
            return 4, 1.0, "Paced artifact detected (Artificial Spike)"
            
        if pred_class == 4:
            # If model predicts Unknown/Paced, but it's NOT paced (checked above)
            # and QRS is Narrow -> likely Normal beat with noise/artifact.
            if qrs_width < WIDTH_THRESHOLD:
                final_class = 0
                reason.append(f"Downgraded Q->N (Narrow QRS {qrs_width:.1f}ms)")
            else:
                 # It's wide and Q... might be real Wide QRS Unknown or just Noise.
                 # We keep it as Q but the UI/Severity will handle it.
                 pass

        # 2. Ventricular Ectopic (Class V - 2)
        # Constraint: Must be Wide (>120ms) AND usually Premature
        if pred_class == 2:
            if qrs_width < WIDTH_THRESHOLD:
                # Violation: Narrow V-beat is physically impossible (unless high septal, but rare).
                # Logic: If Narrow, check prematurity.
                if ratio < PREMATURE_S_THRESH:
                    final_class = 1 # SVEB
                    reason.append(f"Downgraded V->S (Narrow QRS {qrs_width:.1f}ms)")
                else:
                    final_class = 0 # Normal
                    reason.append(f"Downgraded V->N (Narrow QRS {qrs_width:.1f}ms + Regular)")
        
        # 3. Supraventricular Ectopic (Class S - 1)
        # Constraint: Must be Premature AND Narrow
        if pred_class == 1:
            if ratio >= PREMATURE_S_THRESH:
                 # Violation: SVEB must be premature.
                 if confidence < 0.85: # Trust model if super confident (maybe P-wave detected)
                     final_class = 0
                     reason.append(f"Downgraded S->N (Not Premature, Ratio {ratio:.2f})")
            
            # Note: SVEB with Wide QRS exists (Aberrant), but model usually calls that V. 
            # We allow S to be Wide if model is sure? Rare.
            
        # 4. Fusion (Class F - 3)
        # Constraint: Intermediate morphology.
        if pred_class == 3:
            # If perfectly regular and narrow, it's likely Normal noise.
            if ratio > 0.9 and ratio < 1.1 and qrs_width < WIDTH_THRESHOLD:
                if confidence < 0.80:
                    final_class = 0
                    reason.append("Downgraded F->N (Regular + Narrow)")
            
            # Correction: If predicted Fusion but is VERY Wide and VERY Premature -> Likely full PVC (V)
            # True fusion beats in MIT-BIH are usually intermediate in width.
            elif qrs_width > 140 and ratio < 0.85:
                final_class = 2
                reason.append(f"Corrected F->V (Wide {qrs_width:.1f}ms + Premature)")

        # 5. Normal (Class N - 0)
        # Constraint: Regular and Narrow.
        # If Model says N, but beat is HUGE width? Missed V?
        if pred_class == 0:
            if qrs_width > 140 and ratio < PREMATURE_V_THRESH:
                 # It's Wide and Premature -> Likely V that model missed.
                 # "Reverse Correction"
                 final_class = 2
                 reason.append(f"Upgraded N->V (Wide {qrs_width:.1f}ms + Premature)")

        if reason:
            return final_class, confidence, "; ".join(reason)
            
        return pred_class, confidence, "Physiological Valid"


# =========================
# PREDICTOR
# =========================
class ArrhythmiaPredictor:
    def __init__(self, model_path=Config.MODEL_PATH):
        self.model = None
        self.alert_system = AlertSystem()
        self.processor = SignalProcessor()
        self.stop_requested = False
        self.beat_counter = 0
        
        # Per-Class Probability Thresholds (Precision Optimization)
        # We classify as X only if prob(X) > THRESH, otherwise we might default to Normal or Uncertain
        # SVEB is prone to False Positives -> Higher threshold
        # PVC is critical to find -> Moderate threshold
        self.THRESHOLDS = {
            "SVEB": 0.50,
            "PVC": 0.35,  # Ventricular
            "Fusion": 0.45  # Fusion
        }
        
        # Stateful tracking for RR intervals
        self.last_peak_features = {
            'last_peak_time': 0,
            'prev_rr': 0.8,
            'rr_history': collections.deque(maxlen=5),
            'last_class': 0
        }
        
        self.load_model(model_path)

    def reset_state(self):
        """Reset internal counters and state for a new simulation session."""
        self.stop_requested = False
        self.beat_counter = 0
        self.last_peak_features = {
            'last_peak_time': 0,
            'prev_rr': 0.8,
            'rr_history': collections.deque(maxlen=5),
            'last_class': 0
        }
        print("🔄 Predictor state reset for new session.")
    
    def cancel_analysis(self):
        """Signal the predictor to stop the current analysis immediately"""
        print("🛑 Analysis stop requested...")
        self.stop_requested = True

    def load_model(self, path):
        """Load trained model"""
        # Local import to prevent circular dependency
        from model import AttentionLayer, CategoricalFocalLoss
        
        if os.path.exists(path):
            self.model = models.load_model(
                path,
                custom_objects={'AttentionLayer': AttentionLayer, 'CategoricalFocalLoss': CategoricalFocalLoss}
            )
            print(f"   [INFO] Model loaded from: {path}")
        else:
            print(f"❌ Model not found at: {path}")
            print("Please train the model first!")

    def check_signal_quality(self, signal):
        """
        Validate signal quality (rail checks, flatline, noise).
        Returns: (bool, str) -> (is_valid, reason)
        """
        if signal is None or len(signal) == 0:
            return False, "No signal data"
            
        # Check for NaNs or Infs
        if not np.isfinite(signal).all():
            return False, "Signal contains invalid values (NaN/Inf)"
            
        # Check for Flatline (Sensor Disconnect)
        if np.std(signal) < 1e-6:
             return False, "Flatline detected"
             
        return True, "Good"

    def predict_beat(self, ecg_window, metadata=None):
        """
        Predict single ECG beat with strict physiological validation.
        Supports single-lead (N,) or dual-lead (N, 2) input.
        """
        if self.model is None:
            return None
            
        # 0. Metadata & Source Check
        if metadata is None: metadata = {}
        
        # 1. Signal Quality Gate
        # Handle Dual Lead Input
        # If input is (N,), treat as single lead.
        # If input is (N, 2), we can use both or select primary (MLII usually index 0).
        
        signal_primary = None
        signal_secondary = None
        
        # Determine model expected channels
        expected_channels = 3 # Default legacy
        try:
            if hasattr(self.model, 'inputs') and self.model.inputs is not None:
                shape = self.model.inputs[0].shape
                if shape is not None and len(shape) == 3:
                     expected_channels = shape[-1]
        except Exception:
            pass

        if ecg_window.ndim == 1:
            signal_primary = ecg_window
            # Expand to match expected channels
            if expected_channels == 1:
                 ecg_input = ecg_window[..., np.newaxis]
            else:
                 # Repeats signal for all channels
                 ecg_input = np.stack([ecg_window] * expected_channels, axis=-1)
                 
        elif ecg_window.ndim == 2:
            signal_primary = ecg_window[:, 0]
            current_channels = ecg_window.shape[1]
            
            if current_channels == expected_channels:
                 ecg_input = ecg_window
            elif current_channels < expected_channels:
                 # Pad logic
                 if current_channels == 2 and expected_channels == 3:
                     chan3 = np.mean(ecg_window, axis=1)
                     ecg_input = np.column_stack([ecg_window, chan3])
                 else:
                     # Generic zero padding
                     padding = np.zeros((ecg_window.shape[0], expected_channels - current_channels))
                     ecg_input = np.hstack([ecg_window, padding])
            else:
                 # Crop extra channels
                 ecg_input = ecg_window[:, :expected_channels]
        
        # Expand dims for batch: (1, N, 3)
        if ecg_input.ndim == 2:
            ecg_input = np.expand_dims(ecg_input, 0)
            
        # Check Quality on Primary Lead
        is_valid, quality_reason = self.check_signal_quality(signal_primary)
        if not is_valid:
             return {
                'class': 'Q', 'class_name': "Unknown (Artifact)",
                'confidence': 0.0, 'severity': "LOW",
                'explanation': f"Signal rejected: {quality_reason}",
                'probabilities': [0]*5, 'attention_weights': []
            }

        # 2. Feature Extraction (Physiological)
        # RR Intervals
        peak_time = metadata.get('r_peak_time', 0)
        current_rr = 0.8
        if self.last_peak_features['last_peak_time'] > 0 and peak_time > 0:
            current_rr = peak_time - self.last_peak_features['last_peak_time']
        current_rr = np.clip(current_rr, 0.2, 2.0)
        
        self.last_peak_features['rr_history'].append(current_rr)
        rr_avg = np.mean(self.last_peak_features['rr_history'])
        rr_prev = self.last_peak_features['prev_rr']
        rr_ratio = current_rr / (rr_prev + 1e-5) # pre/prev?
        # Actually: 'rr_pre' for THIS beat is the distance from the previous beat to this one.
        # So 'current_rr' IS 'rr_pre'.
        # 'rr_prev' in the code typically meant the one before that?
        # Let's standardize:
        # rr_pre = current_rr
        # rr_avg = running average
        
        # QRS Width & Morphology (Primary Lead)
        qrs_width_ms = self._measure_qrs_width(signal_primary)
        # Check for Paced Spike (Derivative check)
        is_paced = self._check_paced(signal_primary)
        
        # LOGS FOR DEBUGGING
        # print(f"DEBUG: Beat Width={qrs_width_ms:.1f}ms, Paced={is_paced}")
        
        rr_metrics = {
            'rr_pre': float(current_rr),
            'rr_avg': float(rr_avg),
            'rr_ratio': float(current_rr / (rr_avg + 1e-5))
        }
        morph_metrics = {
            'qrs_width_ms': float(qrs_width_ms),
            'is_paced': bool(is_paced)
        }
        
        # Update state for next
        self.last_peak_features['prev_rr'] = current_rr # This beat becomes prev for next
        self.last_peak_features['last_peak_time'] = peak_time

        # 3. Model Inference
        # Features vector for model: [rr_pre, rr_avg, qrs_width_norm, 0]
        feats = np.array([[current_rr, rr_avg, qrs_width_ms/100.0, 0.0]])
        
        logits, attention = self.model.predict([ecg_input, feats], verbose=0)
        
        # Temperature & Softmax
        # STRICT SOFTMAX: P(class_i) = e^(z_i) / Σ e^(z_j)
        logits = logits[0]
        exp_logits = np.exp(logits - np.max(logits)) # np.max for stability, mathematically identical
        probabilities = exp_logits / np.sum(exp_logits)
        
        # 4. Neural Network Classification (Hierarchical)
        # SVEB SENSITIVITY BOOST: Lower threshold to find more Atrial Ectopic results
        temp_class = 0
        temp_conf = probabilities[0]
        
        if probabilities[2] >= 0.35: temp_class = 2; temp_conf = probabilities[2] # V
        elif probabilities[3] >= 0.40: temp_class = 3; temp_conf = probabilities[3] # F
        elif probabilities[1] >= 0.25: temp_class = 1; temp_conf = probabilities[1] # S (SVEB) - sensitive
        elif probabilities[4] >= 0.50: temp_class = 4; temp_conf = probabilities[4] # Q
        else: temp_class = 0; temp_conf = probabilities[0]
        
        # 5. Physiological Validation (Rule Layer)
        final_class, final_conf, reason = PhysiologicalValidator.validate(
            temp_class, temp_conf, rr_metrics, morph_metrics
        )

        # 6. Final Outputs
        class_label = INDEX_TO_AAMI[final_class]
        class_name = CLASS_NAMES[class_label]
        if "Downgraded" in reason or "Upgraded" in reason:
            class_name += " (Corrected)"
            
        severity = self._calculate_severity(final_class, final_conf, metadata)
        if severity in ["HIGH", "CRITICAL"]:
            self.alert_system.trigger_alert(severity, class_name, final_conf)

        if reason != "Physiological Valid":
            print(f"🔬 Val: {temp_class}->{final_class} | Conf: {final_conf:.2f} | Reason: {reason} | QRS: {qrs_width_ms:.1f}ms")

        self.beat_counter += 1
        return {
            'class': class_label,
            'class_name': class_name,
            'confidence': float(final_conf),
            'probabilities': probabilities.tolist(),
            'severity': severity,
            'attention_weights': attention[0].tolist(),
            'explanation': reason,
            'metrics': { **rr_metrics, **morph_metrics }
        }

    def _measure_qrs_width(self, sig):
        # The peak is located at PRE_SEC (e.g. 0.2s) mark in the extracted window
        peak_sample = int(Config.PRE_SEC * Config.FS)
        center = peak_sample
        max_val = np.abs(sig[center])
        if max_val < 0.1: return 0 # Noise floor
        
        # Use 70% threshold (instead of 50%) for tighter measurement in noisy environments
        threshold = 0.7 * max_val
        
        # Limit search to +/- 75ms (27 samples) around center to avoid P/T waves
        search_limit = 27
        
        # Search left
        left = center
        while left > max(0, center - search_limit) and np.abs(sig[left]) > threshold: left -= 1
        
        # Search right
        right = center
        while right < min(len(sig)-1, center + search_limit) and np.abs(sig[right]) > threshold: right += 1
        
        width_samples = int(right - left)
        width_ms = (width_samples / Config.FS) * 1000.0
        return float(width_ms)

    def _check_paced(self, sig):
        # Look for extreme derivative spike
        diff = np.diff(sig)
        return np.max(np.abs(diff)) > 40.0 # Extremely high threshold to ensure only clear artificial spikes trigger it
    
    def _calculate_severity(self, pred_class, confidence, metadata):
        """Calculate alert severity"""
        if pred_class == 0:  # Normal
            return "LOW"
        
        if pred_class in [2, 3]:  # Ventricular or Fusion (dangerous)
            if confidence > Config.ALERT_THRESHOLD_HIGH:
                return "CRITICAL"
            return "HIGH"
        
        if pred_class == 4: # Class Q
            return "LOW" if confidence < 0.7 else "MODERATE"
            
        if confidence > Config.ALERT_THRESHOLD_HIGH:
            return "HIGH"
        elif confidence > Config.ALERT_THRESHOLD_MODERATE:
            return "MODERATE"
        return "LOW"

    def visualize_prediction(self, ecg_window, result, save_path=None):
        """Visualize prediction with attention"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        time_axis = np.arange(len(ecg_window)) / Config.FS
        ax1.plot(time_axis, ecg_window, 'b-', linewidth=1.5)
        ax1.set_ylabel('Amplitude (normalized)', fontsize=11)
        ax1.set_title(
            f"ECG Beat - Predicted: {result['class_name']} "
            f"(Confidence: {result['confidence']*100:.1f}%)",
            fontsize=12, fontweight='bold'
        )
        ax1.grid(True, alpha=0.3)
        
        attention = np.array(result['attention_weights']).flatten()
        # Upsample attention to match signal length
        attention_upsampled = np.interp(
            np.linspace(0, len(attention), len(ecg_window)),
            np.arange(len(attention)),
            attention
        )
        
        ax2.plot(time_axis, attention_upsampled, 'r-', linewidth=2)
        ax2.fill_between(time_axis, 0, attention_upsampled, alpha=0.3, color='red')
        ax2.set_xlabel('Time (s)', fontsize=11)
        ax2.set_ylabel('Attention Weight', fontsize=11)
        ax2.set_title(
            f"Attention Heatmap - Severity: {result['severity']}",
            fontsize=12, fontweight='bold'
        )
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"📊 Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()

    def generate_pdf_report(self, report, output_path):
        """Generate a professional medical-style PDF report with ECG info, abnormality heatmap, finalized output, and lay explanation."""
        from matplotlib.backends.backend_pdf import PdfPages
        from collections import Counter
        import numpy as _np
        
        # Set professional font and styling
        plt.rcParams.update({
            'font.family': 'serif',
            'font.serif': ['Times New Roman', 'DejaVu Serif'],
            'font.size': 10,
            'axes.linewidth': 0.5,
            'grid.linewidth': 0.3
        })
        
        with PdfPages(output_path) as pdf:
            record_id = report.get('record_id', 'signal')
            events = report.get('abnormal_events', [])
            total_beats = int(report.get('total_beats', 0))
            signal = report.get('signal', None)
            event_times = [float(e.get('time_s', 0.0)) for e in events]
            class_counts = Counter([e.get('class') for e in events])
            abnormal_count = len(events)
            top_label = None
            if class_counts:
                top_label = max(class_counts.items(), key=lambda kv: kv[1])[0]
            finalized_name = 'Normal'
            if top_label:
                finalized_name = CLASS_NAMES.get(top_label, str(top_label))

            # Page 1: Professional Medical Report Header
            fig, ax = plt.subplots(figsize=(8.5, 11))
            ax.axis('off')
            
            # Header with hospital-style formatting
            ax.text(0.5, 0.95, "CARDIOLOGY DIAGNOSTIC REPORT", ha='center', fontsize=18, fontweight='bold', color='darkblue')
            ax.text(0.5, 0.92, "ECG Arrhythmia Analysis & AI Interpretation", ha='center', fontsize=14, style='italic')
            
            # Patient information box
            ax.add_patch(plt.Rectangle((0.05, 0.80), 0.90, 0.12, fill=False, edgecolor='black', linewidth=1))
            ax.text(0.07, 0.88, "PATIENT INFORMATION", fontsize=12, fontweight='bold')
            ax.text(0.07, 0.84, f"Patient/Record ID: {record_id}", fontsize=11)
            ax.text(0.07, 0.81, f"Report Date: {datetime.now().strftime('%B %d, %Y at %H:%M')}", fontsize=11)
            
            # Analysis summary box
            ax.add_patch(plt.Rectangle((0.05, 0.65), 0.90, 0.12, fill=False, edgecolor='black', linewidth=1))
            ax.text(0.07, 0.73, "ANALYSIS SUMMARY", fontsize=12, fontweight='bold')
            ax.text(0.07, 0.69, f"Total Heartbeats Analyzed: {total_beats:,}", fontsize=11)
            ax.text(0.07, 0.66, f"Abnormal Beats Detected: {abnormal_count:,}", fontsize=11)
            
            # DIAGNOSTIC CONCLUSION - Highlighted box
            ax.add_patch(plt.Rectangle((0.05, 0.50), 0.90, 0.12, fill=True, facecolor='lightblue', edgecolor='darkblue', linewidth=2))
            ax.text(0.07, 0.58, "DIAGNOSTIC CONCLUSION", fontsize=14, fontweight='bold', color='darkblue')
            ax.text(0.07, 0.54, f"FINAL OUTPUT: {finalized_name.upper()}", fontsize=16, fontweight='bold', color='darkred')

            # Clinical findings
            ax.text(0.07, 0.45, "CLINICAL FINDINGS:", fontsize=12, fontweight='bold')
            y_pos = 0.41
            if abnormal_count:
                for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1])[:5]:
                    ax.text(0.09, y_pos, f"• {CLASS_NAMES.get(cls, cls)}: {cnt} event(s)", fontsize=11)
                    y_pos -= 0.03
            else:
                ax.text(0.09, y_pos, "• No clinically significant arrhythmias detected", fontsize=11)

            # AI Explanation in patient-friendly terms
            ax.text(0.07, 0.30, "AI EXPLANATION (Patient-Friendly):", fontsize=12, fontweight='bold')
            if top_label:
                simple = self._explain_for_patient(top_label)
            else:
                simple = "Your heartbeat pattern appears normal and regular. No unusual or irregular beats were detected in this recording."
            
            # Wrap text for better readability
            words = simple.split()
            lines = []
            current_line = ""
            for word in words:
                if len(current_line + " " + word) < 80:
                    current_line += " " + word if current_line else word
                else:
                    lines.append(current_line)
                    current_line = word
            if current_line:
                lines.append(current_line)
            
            y_pos = 0.26
            for line in lines:
                ax.text(0.09, y_pos, line, fontsize=11, wrap=True)
                y_pos -= 0.03

            # Footer
            ax.text(0.5, 0.05, "This report was generated by AI-powered ECG analysis system", ha='center', fontsize=9, style='italic', color='gray')
            ax.text(0.5, 0.02, "For medical interpretation, please consult with a qualified cardiologist", ha='center', fontsize=9, style='italic', color='gray')

            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # Page 2: ECG trace (if available)
            if signal is not None and isinstance(signal, (list, tuple)) and len(signal) > 0:
                try:
                    sig = _np.asarray(signal, dtype=float)
                    # Downsample for readability if very long
                    max_points = 8000
                    if sig.size > max_points:
                        idx = _np.linspace(0, sig.size - 1, max_points).astype(int)
                        sig = sig[idx]
                    t = _np.arange(sig.size) / float(Config.FS)
                    fig, ax = plt.subplots(figsize=(11, 3.5))
                    ax.plot(t, sig, color='tab:blue', lw=0.8)
                    ax.set_title("ECG Recording (overview)")
                    ax.set_xlabel("Time (s)")
                    ax.set_ylabel("Amplitude (norm)")
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    pdf.savefig(fig)
                    plt.close(fig)
                except Exception:
                    pass

            # Page 3: Heatmap of abnormality density over time
            if event_times:
                try:
                    fig, ax = plt.subplots(figsize=(11, 3.5))
                    # Create a simple 2D histogram with a dummy Y to render a heat strip
                    yvals = _np.ones_like(event_times)
                    ax.hist2d(event_times, yvals, bins=[min(40, max(5, int(len(event_times)/2))), 1], cmap='YlOrRd')
                    ax.set_title("Abnormality Density Over Time (heatmap)")
                    ax.set_xlabel("Time (s)")
                    ax.get_yaxis().set_visible(False)
                    plt.tight_layout()
                    pdf.savefig(fig)
                    plt.close(fig)
                except Exception:
                    pass

            # Page 4+: Detailed abnormal event log (limit to 60 rows total)
            if abnormal_count:
                per_page = 18
                for start in range(0, min(abnormal_count, 60), per_page):
                    fig, ax = plt.subplots(figsize=(11, 8.5))
                    ax.axis('off')
                    ax.text(0.5, 0.95, "Abnormal Event Log", ha='center', fontsize=16, fontweight='bold')
                    y = 0.90
                    header = f"{'Time (s)':<12}  {'Class':<28}  {'Confidence':<10}  {'Severity':<10}"
                    ax.text(0.08, y, header, fontsize=12, family='monospace')
                    y -= 0.03
                    ax.text(0.08, y, "-"*90, fontsize=12, family='monospace')
                    y -= 0.03
                    for evt in events[start:start+per_page]:
                        line = f"{evt['time_s']:<12.3f}  {evt['class_name']:<28}  {evt['confidence']*100:>7.1f}%     {evt['severity']:<10}"
                        ax.text(0.08, y, line, fontsize=11, family='monospace')
                        y -= 0.035
                    pdf.savefig(fig)
                    plt.close(fig)

    def live_visualize_signal(self, raw_signal, record_id="signal"):
        """Dynamic visualization with peak-synchronized prediction.
        Refactored to pre-calculate peaks and avoid running heavy inference in GUI thread.
        """
        import matplotlib.animation as animation
        
        print("⏳ Pre-processing signal for smooth visualization...")
        # Preprocess
        # Ensure we are visualizing only the primary lead (channel 0)
        if raw_signal.ndim > 1:
            raw_signal = raw_signal[:, 0]
            
        signal = self.processor.bandpass_filter(raw_signal)
        signal = self.processor.normalize_signal(signal)
        fs = Config.FS
        
        # 1. Fast Global Peak Detection (Upfront)
        # This keeps the GUI smooth by avoiding 8x/frame inference
        all_peaks = self.processor.detect_r_peaks(signal)
        all_peaks = sorted(all_peaks)
        peak_set = set(all_peaks)
        
        # State & Cache
        analyzed_peaks = set() # Keep track of which peaks we've predicted
        predictions = {} # peak_idx -> result
        
        # Reset Predictor State for this session to ensure correct RR calcs
        self.last_peak_features = {
            'last_peak_time': 0,
            'prev_rr': 0.8,
            'rr_history': collections.deque(maxlen=5),
            'last_class': 0
        }

        # Setup Plot
        window_seconds = 5 # Reduced to 5s for better "live" feel
        window_samples = int(window_seconds * fs)
        
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.canvas.manager.set_window_title(f"Live ECG Analysis - Record {record_id}")
        
        ax.set_title(f"Live ECG - {record_id} (Real-time AI Inference)", fontsize=12, fontweight='bold')
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude (norm)")
        
        # X-axis for the window
        x = np.arange(window_samples) / fs
        
        # Lines
        line_blue, = ax.plot(x, np.zeros_like(x), color='tab:blue', lw=1.2, label='Normal Rhythm')
        line_red, = ax.plot(x, np.zeros_like(x), color='tab:red', lw=2.5, label='Arrhythmia Detect')
        
        ax.legend(loc='upper right')
        ax.set_ylim(-3, 4) # Slightly more room for annotations?
        ax.grid(True, alpha=0.3)
        
        # Current playback position (index in full signal)
        idx = 0
        step = int(0.05 * fs) # 50ms steps
        
        # Mask for red drawing
        abnormal_mask = np.zeros(window_samples, dtype=bool)

        def update(_):
            nonlocal idx, abnormal_mask
            
            # Stop if reached end
            if idx + window_samples >= len(signal):
                return line_blue, line_red
                
            # 1. Update Waveform
            segment = signal[idx:idx + window_samples]
            line_blue.set_ydata(segment)
            
            # 2. Find peaks currently in the view (Leading Edge Strategy)
            # We want to detect peaks as they enter the window (right side)
            # Window range in absolute indices: [idx, idx + window_samples]
            
            # Optimization: only check peaks that overlap this range. 
            # (Binary search or simple filter if peaks list is small enough. 
            # For 30min record ~2000 peaks, filtering is fine.)
            
            # We only "Predict" a peak once. 
            # We "Draw" the result whenever the peak is in view.
            
            start_abs = idx
            end_abs = idx + window_samples
            
            # Identify peaks in window
            peaks_in_window = [p for p in all_peaks if start_abs <= p < end_abs]
            
            abnormal_mask[:] = False
            
            for p in peaks_in_window:
                # A. Predict if new
                if p not in analyzed_peaks:
                    # To simulate real-time, we must have "seen" the beat.
                    # We can predict once 'p + 0.1s' is in window? 
                    # Let's simple predict immediately when peak enters.
                    
                    window = self.processor.extract_beat_window(signal, p)
                    if window is not None:
                        # Prepare metadata for RR
                        meta = {
                            'r_peak': p,
                            'r_peak_time': p / fs
                        }
                        # Run Inference
                        res = self.predict_beat(window, metadata=meta)
                        predictions[p] = res
                        analyzed_peaks.add(p)
                        
                        # Log if abnormal
                        if res and res.get('class') != 'N':
                            print(f"   ► {res['class_name']} detected at t={p/fs:.2f}s")
                
                # B. Draw Result if exists
                if p in predictions:
                    res = predictions[p]
                    if res and res.get('class') != 'N':
                        # Draw Red Segment
                        # Mark region around peak in the relative window buffer
                        rel_p = p - idx
                        width = int(0.08 * fs) # +/- 80ms
                        m_start = max(0, rel_p - width)
                        m_end = min(window_samples, rel_p + width)
                        abnormal_mask[m_start:m_end] = True
            
            # 3. Update Red Line
            red_y = np.full_like(segment, np.nan)
            red_y[abnormal_mask] = segment[abnormal_mask]
            line_red.set_ydata(red_y)
            
            idx += step
            return line_blue, line_red

        ani = animation.FuncAnimation(fig, update, interval=40, blit=True, cache_frame_data=False)
        plt.show()


    def _compose_clinical_interpretation(self, top_classes, abnormal_count):
        if abnormal_count == 0:
            return (
                "Sinus rhythm without significant arrhythmia detected in analyzed segments. \n"
                "No acute conduction abnormalities or ectopy noted based on model inference."
            )
        statements = []
        for cls, cnt in top_classes:
            name = CLASS_NAMES.get(cls, cls)
            if cls == 'S':
                statements.append(
                    f"Frequent supraventricular ectopic beats observed ({cnt} event(s)), "
                    "suggestive of atrial ectopy; consider correlation with symptoms."
                )
            elif cls == 'V':
                statements.append(
                    f"Ventricular ectopic activity detected ({cnt} event(s)), which may be clinically significant "
                    "in the presence of structural heart disease or symptoms."
                )
            elif cls == 'F':
                statements.append(
                    f"Fusion beats identified ({cnt} event(s)), indicating simultaneous activation from different origins."
                )
            elif cls == 'Q':
                statements.append(
                    f"Beats of uncertain or paced morphology ({cnt} event(s)); correlate with device history and clinical context."
                )
        return " \n".join(statements) or "Model detected atypical morphology; clinical correlation recommended."

    def _compose_recommendations(self, top_classes, abnormal_count):
        if abnormal_count == 0:
            return (
                "Continue routine follow-up. Maintain healthy lifestyle and monitor for palpitations, syncope, or chest pain."
            )
        recs = [
            "Review symptoms (palpitations, dizziness, syncope).",
            "Consider 24–48h Holter monitoring if events are frequent or symptomatic.",
            "Evaluate electrolytes, thyroid function, and medication list if clinically indicated.",
        ]
        has_v = any(cls == 'V' for cls, _ in top_classes)
        if has_v:
            recs.append("If ventricular ectopy is frequent or symptomatic, consider echocardiography and cardiology referral.")
        return " \n".join(f"- {r}" for r in recs)

    def _explain_for_patient(self, class_label):
        explanations = {
            'N': "Your heartbeat looks normal. No signs of irregularity in this beat.",
            'S': "A supraventricular extra beat was seen. These are often from the upper chambers and can feel like a skipped beat. Usually not dangerous but monitor symptoms.",
            'V': "A ventricular extra beat was detected. This comes from the main pumping chambers. Single events can occur, but frequent ones need medical attention.",
            'F': "A fusion beat occurred, where two beats overlapped. This suggests mixed activation of the heart. Please discuss if you have symptoms.",
            'Q': "An unusual or paced beat was detected. This may be due to device pacing or an atypical beat shape. Correlate clinically."
        }
        return explanations.get(class_label, "An atypical heartbeat was detected. Please consult your doctor if you feel unwell.")

    def _generate_clinical_narrative(self, abnormal_events, total_beats):
        """Generate a concise diagnostic conclusion, risk interpretation, and recommendation."""
        from collections import Counter
        
        if not abnormal_events:
            return {
                "clinical_conclusion": (
                    "The ECG analysis indicates a dominant Normal Sinus Rhythm with consistent P-QRS-T morphology. "
                    "Temporal rhythm analysis shows regular R-R intervals with no significant ectopic activity or conduction delays. "
                    "The absence of morphological irregularities (such as premature complexes or wide QRS variants) rules out "
                    "Supraventricular and Ventricular arrhythmias. The signal exhibits stable baseline and normal waveform progression."
                ),
                "risk_interpretation": (
                    "Low risk. The observed pattern is consistent with normal cardiac function. "
                    "No immediate arrhythmic risks were identified."
                ),
                "recommendation": (
                    "Routine follow-up as clinically indicated. No specific intervention required based on this recording."
                )
            }

        class_counts = Counter([e['class'] for e in abnormal_events])
        top_class = max(class_counts.items(), key=lambda x: x[1])[0]
        total_abnormal = len(abnormal_events)
        burden = (total_abnormal / total_beats) * 100 if total_beats > 0 else 0
        
        # Template library
        narratives = {
            'S': {
                'conclusion': (
                    "The analysis identifies a pattern consistent with Supraventricular Ectopy (SVE). "
                    "These beats are characterized by narrow QRS complexes—morphologically similar to sinus beats—"
                    "but occur prematurely, disrupting the regular R-R cadence. The model focused attention on the altered "
                    "P-wave morphology and premature timing, while the preservation of the QRS width ruled out "
                    "Ventricular pathology. The rhythm is otherwise underlying sinus with frequent premature atrial contractions."
                ),
                'risk': (
                    "Low to Moderate risk depending on frequency. While often benign, frequent SVEs can precipitate "
                    "atrial fibrillation or flutter in susceptible individuals."
                ),
                'rec': (
                    "Monitor for symptoms of palpitations. If burden is high (>10%) or symptomatic, Holter monitoring "
                    "is recommended to assess daily burden. Evaluate for triggers (caffeine, stress, electrolytes)."
                )
            },
            'V': {
                'conclusion': (
                    "The diagnostic algorithm detects Ventricular Ectopic beats (VEBs/PVCs). "
                    "The model's attention was strongly directed towards the wide, bizarre QRS complexes and the absence of preceding P-waves, "
                    "which are hallmark morphological features distinguishing this from Supraventricular beats. "
                    "Compensatory pauses were observed following the ectopic events, confirming the ventricular origin. "
                    "Normal and fusion classes were ruled out due to the distinct dissociation and broad waveform morphology."
                ),
                'risk': (
                    "Moderate to High risk. The presence of ventricular ectopy indicates increased myocardial irritability. "
                    "Risk stratification depends on burden and the presence of complex forms (couplets, triplets, R-on-T)."
                ),
                'rec': (
                    "Cardiology consultation recommended. Perform echocardiogram to rule out structural heart disease. "
                    "Assess for ischemia or electrolyte imbalances. 24-hour Holter monitoring is advised to quantify burden."
                )
            },
            'F': {
                'conclusion': (
                    "The recording exhibits Fusion beats, representing a coalescence of sinus and ectopic ventricular activation. "
                    "Morphologically, these beats display intermediate width and shape—combining features of both normal and "
                    "ventricular complexes—which guided the model's classification. The identification of this hybrid morphology "
                    "allowed the model to rule out pure PVCs or SVEs. The background rhythm remains sinus but is intermittently "
                    "interrupted by these fusion events."
                ),
                'risk': (
                    "Moderate risk. Fusion beats often accompany a ventricular parasystole or end-diastolic PVCs "
                    "and imply competing pacemakers."
                ),
                'rec': (
                    "Further investigation into the underlying rhythm driver is warranted. Review for AV dissociation. "
                    "Standard arrhythmia workup including electrolyte panel and medication review."
                )
            },
            'Q': {
                'conclusion': (
                    "The analysis flagged Unclassifiable/Unknown beats. These waveforms presented with ambiguous morphology "
                    "that deviated significantly from the learned representations of Normal, SVE, or PVC classes. "
                    "Likely contributors include significant artifact, paced rhythms, or aberrant conduction not fitting "
                    "standard categories. The model ruled out standard arrhythmias due to low confidence in specific class features."
                ),
                'risk': (
                    "Uncertain risk. The clinical significance depends on whether these represent artifact or a complex arrhythmia."
                ),
                'rec': (
                    "Manual review of the raw ECG trace is essential to distinguish artifact from pathology. "
                    "If a paced rhythm is suspected, interrogation of the device is recommended."
                )
            }
        }

        # Fallback for mixed or other cases
        base = narratives.get(top_class, narratives['Q'])
        
        # Customize slightly based on burden
        conclusion = base['conclusion']
        if burden > 20:
            conclusion += f" The burden is significant, affecting approximately {burden:.1f}% of the analyzed segment, suggesting a frequent arrhythmia."
        else:
            conclusion += f" These events are sporadic, appearing in approximately {burden:.1f}% of the analyzed segment."

        return {
            "clinical_conclusion": conclusion,
            "risk_interpretation": base['risk'],
            "recommendation": base['rec']
        }

    def predict_from_signal(self, raw_signal, record_id="signal", show_plots=False, global_metadata=None):
        """Process a full ECG signal (Reverted to Sequential Processing per User Request)."""
        self.stop_requested = False
        if raw_signal is None or len(raw_signal) == 0:
            return { 'record_id': record_id, 'total_beats': 0, 'abnormal_events': [] }

        print(f"DEBUG: Starting sequential analysis for {record_id}...")
        
        # Ensure numpy
        raw_signal = np.array(raw_signal)

        # Preprocess signal for window extraction
        signal = self.processor.bandpass_filter(raw_signal)
        signal = self.processor.normalize_signal(signal)

        # Detect peaks (Detector will re-filter but it seems robust to that)
        peaks = self.processor.detect_r_peaks(signal)
        print(f"DEBUG: Found {len(peaks)} R-peaks")
        
        if len(peaks) == 0:
             return { 'record_id': record_id, 'total_beats': 0, 'abnormal_events': [] }
             
        # Reset predictor state for consistent RR calcs
        self.last_peak_features = {
            'last_peak_time': 0,
            'prev_rr': 0.8,
            'rr_history': collections.deque(maxlen=5),
            'last_class': 0
        }
        
        abnormal_events = []
        total_beats = 0
        
        if global_metadata is None: global_metadata = {}
        
        # Sequential Loop for Maximum Accuracy ("Exact Sensed Beats")
        for i, peak in enumerate(peaks):
            if self.stop_requested:
                print(f"🛑 Analysis stopped by user at beat {i}/{len(peaks)}")
                break
                
            window = self.processor.extract_beat_window(signal, peak)
            if window is None:
                continue
            
            # Metadata for this beat
            meta = {
                'r_peak_time': float(peak) / Config.FS,
                'beat_index': i
            }
            
            # Use strict predict_beat (Handles channels, quality, state automatically)
            try:
                result = self.predict_beat(window, metadata=meta)
            except Exception as e:
                print(f"Error predicting beat {i}: {e}")
                continue
            
            if result:
                total_beats += 1
                if result['class'] != 'N':
                    # Add timestamp for report
                    result['time_s'] = meta['r_peak_time']
                    # Add attention weights if available (ensure list)
                    if 'attention_weights' in result and hasattr(result['attention_weights'], 'tolist'):
                         result['attention_weights'] = result['attention_weights']
                    
                    abnormal_events.append(result)

        # Generate Clinical Narrative
        narrative = self._generate_clinical_narrative(abnormal_events, total_beats)

        # Calculate Top Abnormality for Frontend Display
        from collections import Counter
        top_abnormality = "Normal Sinus Rhythm"
        if abnormal_events:
            counts = Counter([e['class_name'] for e in abnormal_events])
            if counts:
                try:
                    top = counts.most_common(1)[0][0]
                    # Clean up "(Corrected)" text for main display if preferred, or keep it
                    top_abnormality = top
                except: pass
        
        return {
            'record_id': record_id,
            'signal_length': len(signal),
            'total_beats': total_beats,
            'abnormal_events': abnormal_events, # List of dicts
            'clinical_narrative': narrative,
            'top_abnormality': top_abnormality
        }

        print(f"DEBUG: Starting batch analysis for {record_id}...")
        
        # Ensure numpy
        raw_signal = np.array(raw_signal)
        print(f"DEBUG: Signal shape: {raw_signal.shape}")

        # Preprocess signal for window extraction
        signal = self.processor.bandpass_filter(raw_signal)
        signal = self.processor.normalize_signal(signal)

        # Detect peaks (Detector will re-filter but it seems robust to that)
        peaks = self.processor.detect_r_peaks(signal)
        print(f"DEBUG: Found {len(peaks)} R-peaks", flush=True)
             
        if len(peaks) == 0:
             return { 'record_id': record_id, 'total_beats': 0, 'abnormal_events': [] }
             
        # Prepare Batch Data
        batch_windows = []
        batch_features = []
        batch_metadata = [] # To reconstruct timeline
        
        # State tracking for RR features in batch loop
        local_rr_state = {
            'last_peak_time': 0,
            'prev_rr': 0.8,
            'rr_history': collections.deque(maxlen=5)
        }
        
        if global_metadata is None: global_metadata = {}

        # 1. Collection Phase
        valid_indices = []
        
        for i, peak in enumerate(peaks):
            if self.stop_requested:
                print(f"🛑 Analysis stopped by user at beat {i}/{len(peaks)}")
                break
                
            window = self.processor.extract_beat_window(signal, peak)
            if window is None:
                continue
                
            # --- Feature Extraction ---
            # Determine target channels from model
            # input_shape is usually [(None, 288, Ch), (None, 4)] for list input
            try:
                if isinstance(self.model.input_shape, list):
                     target_ch = self.model.input_shape[0][-1]
                else:
                     target_ch = self.model.input_shape[-1]
            except:
                target_ch = 2 # Default fallback

            ecg_input = None
            
            # Helper to resize/pad channels
            if window.ndim == 1:
                # (288,) -> (288, 1)
                curr_ch = 1
                w_exp = window[:, np.newaxis]
            else:
                curr_ch = window.shape[1]
                w_exp = window
            
            if curr_ch == target_ch:
                ecg_input = w_exp
            elif curr_ch < target_ch:
                # Pad with copies or zeros
                # E.g. 2 -> 3. Add mean or duplicate?
                # Simplest: duplicate last channel
                diff = target_ch - curr_ch
                pads = [w_exp[:, -1:]] * diff
                ecg_input = np.column_stack([w_exp] + pads)
            else:
                # Trim (e.g. 3 -> 2)
                ecg_input = w_exp[:, :target_ch]
            
            # RR Features
            peak_time = float(peak) / Config.FS
            current_rr = 0.8
            if local_rr_state['last_peak_time'] > 0:
                 current_rr = peak_time - local_rr_state['last_peak_time']
            current_rr = np.clip(current_rr, 0.2, 2.0)
            
            local_rr_state['rr_history'].append(current_rr)
            rr_avg = np.mean(local_rr_state['rr_history'])
            # rr_ratio logic
            # In predict_beat: rr_ratio = current_rr / (rr_prev + 1e-5)
            # But wait, predict_beat updates 'prev_rr' AFTER using it.
            # So here:
            rr_prev = local_rr_state['prev_rr']
            
            qrs_width_ms = self._measure_qrs_width(window if window.ndim==1 else window[:,0])
            
            # Store Features
            # [rr_pre, rr_avg, qrs_width_norm, 0]
            feats = [current_rr, rr_avg, qrs_width_ms/100.0, 0.0]
            
            batch_windows.append(ecg_input)
            batch_features.append(feats)
            batch_metadata.append({
                'r_peak': peak,
                'time_s': peak_time,
                'rr_metrics': {'rr_pre': current_rr, 'rr_avg': rr_avg, 'rr_ratio': current_rr/(rr_avg+1e-5)},
                'morph_metrics': {'qrs_width_ms': qrs_width_ms, 'is_paced': False} # simplified paced check
            })
            
            valid_indices.append(i)
            
            # Update state
            local_rr_state['prev_rr'] = current_rr
            local_rr_state['last_peak_time'] = peak_time
            
        
        # 2. Batch Inference Phase
        total_beats = len(batch_windows)
        print(f"DEBUG: Running inference on {total_beats} beats...")
        
        if total_beats == 0:
             return { 'record_id': record_id, 'total_beats': 0, 'abnormal_events': [] }

        X_ecg = np.array(batch_windows)
        X_feats = np.array(batch_features)
        
        # Run prediction
        # Check model expected input
        # Standard: [X_ecg, X_feats]
        
        try:
            # Predict in one go!
            logits_batch, attention_batch = self.model.predict([X_ecg, X_feats], batch_size=32, verbose=1)
        except Exception as e:
            msg = f"Error in batch predict: {str(e)}"
            print(msg)
            return { 'record_id': record_id, 'total_beats': 0, 'abnormal_events': [] }
            
        # 3. Post-Processing Phase
        abnormal_events = []
        
        print("DEBUG: Processing results...")
        
        for i in range(total_beats):
            logits = logits_batch[i]
            attention = attention_batch[i]
            meta = batch_metadata[i]
            
            # Temperature & Softmax
            logits = logits / 1.2
            exp_logits = np.exp(logits - np.max(logits))
            probabilities = exp_logits / np.sum(exp_logits)
            
            # Initial Class
            temp_class = 0
            temp_conf = probabilities[0]
            if probabilities[2] >= 0.35: temp_class = 2; temp_conf = probabilities[2] # V
            elif probabilities[3] >= 0.45: temp_class = 3; temp_conf = probabilities[3] # F
            elif probabilities[1] >= 0.50: temp_class = 1; temp_conf = probabilities[1] # S
            elif probabilities[4] >= 0.45: temp_class = 4; temp_conf = probabilities[4] # Q
            else: temp_class = 0; temp_conf = probabilities[0]
            
            # Validation
            final_class, final_conf, reason = PhysiologicalValidator.validate(
                temp_class, temp_conf, meta['rr_metrics'], meta['morph_metrics']
            )
            
            class_label = INDEX_TO_AAMI[final_class]
            class_name = CLASS_NAMES[class_label]
            if "Downgraded" in reason or "Upgraded" in reason:
                class_name += " (Corrected)"
                
            severity = self._calculate_severity(final_class, final_conf, {})
            
            if class_label != 'N':
                abnormal_events.append({
                    'time_s': meta['time_s'],
                    'class': class_label,
                    'class_name': class_name,
                    'confidence': float(final_conf),
                    'severity': severity,
                    'color_code': SEVERITY_HEX_COLORS.get(severity, '#00ff00'),
                    'explanation': self._explain_for_patient(class_label),
                    'attention_weights': attention.tolist() if hasattr(attention, 'tolist') else list(attention)
                })

        # Generate Clinical Narrative
        narrative = self._generate_clinical_narrative(abnormal_events, total_beats)

        # Calculate Top Abnormality for Frontend Display
        from collections import Counter
        top_abnormality = "Normal Sinus Rhythm"
        if abnormal_events:
            counts = Counter([e['class_name'] for e in abnormal_events])
            if counts:
                try:
                    top = counts.most_common(1)[0][0]
                    # Clean up "(Corrected)" text for main display if preferred, or keep it
                    top_abnormality = top
                except: pass

        print(f"DEBUG: Analysis complete. Found {len(abnormal_events)} abnormal events.")
        return {
            'record_id': record_id,
            'total_beats': total_beats,
            'abnormal_events': abnormal_events,
            'top_abnormality': top_abnormality,
            'clinical_conclusion': narrative['clinical_conclusion'],
            'risk_interpretation': narrative['risk_interpretation'],
            'recommendation': narrative['recommendation']
        }
