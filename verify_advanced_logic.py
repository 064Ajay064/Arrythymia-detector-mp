
import sys
import os
import numpy as np
import tensorflow as tf

# Import real config
if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())

import config
# Patch the MODEL_PATH
config.Config.MODEL_PATH = "dummy_non_existent.h5"

from system_core import ArrhythmiaPredictor

# Mock Model Class for Dual Input
class MockDualInputModel:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict(self, inputs, verbose=0):
        # inputs should be [ecg_window, features]
        ecg = inputs[0]
        feats = inputs[1]
        
        # Verify shapes
        if ecg.shape[1] != 288:
            print(f"⚠️ Warning: Mock received ECG shape {ecg.shape}")
        if feats.shape[1] != 4:
            print(f"⚠️ Warning: Mock received Features shape {feats.shape}")
            
        batch_size = ecg.shape[0]
        time_steps = ecg.shape[1]
        probs = np.tile(self.probabilities, (batch_size, 1))
        att = np.zeros((batch_size, time_steps, 1))
        return [probs, att]

def run_test():
    print("🧪 Starting Verification of Advanced Logic (Dual Input + Thresholds)...")
    
    # Patch internals
    ArrhythmiaPredictor.clinical_integrity_check = lambda self, w, p, c: (p, c, False)
    ArrhythmiaPredictor.check_signal_quality = lambda self, x: (True, "Mock OK")

    # 1. Instantiate 
    predictor = ArrhythmiaPredictor(model_path="dummy_non_existent.h5")
    
    # 2. Test Case 1: Normal beat
    print("\n--- Test Case 1: Clear Normal ---")
    predictor.model = MockDualInputModel(np.array([[0.9, 0.02, 0.03, 0.03, 0.02]]))
    dummy_signal = np.zeros((288, 1))
    # We must provide metadata for RR calculation or it uses defaults
    meta = {'r_peak_time': 1.0}
    
    result = predictor.predict_beat(dummy_signal, metadata=meta)
    
    if result:
        print(f"Prediction: {result['class_name']}")
        if result['class'] == 0:
            print("✅ PASS: Correctly identified as Normal.")
        else:
             print(f"❌ FAIL: Expected Normal, got {result['class_name']}")
    else:
        print("❌ FAIL: Result is None")

    # 3. Test Case 2: Hidden PVC (Threshold 0.35)
    # Prob: N=0.60, V=0.36 -> Should switch to V
    print("\n--- Test Case 2: Hidden PVC (N=0.60, V=0.36) ---")
    predictor.model = MockDualInputModel(np.array([[0.60, 0.01, 0.36, 0.01, 0.02]]))
    
    # Advance time to simulate rhythm
    meta = {'r_peak_time': 1.8} # RR = 0.8
    result = predictor.predict_beat(dummy_signal, metadata=meta)
    
    if result:
        print(f"Prediction: {result['class_name']}")
        if result['class'] == 2:
            print("✅ PASS: Switched N -> PVC (Recall Boost).")
        else:
            print(f"❌ FAIL: Expected PVC, got {result['class_name']}")

    # 4. Test Case 3: Hidden Fusion (Threshold 0.30)
    # Prob: N=0.60, F=0.31 -> Should switch to F
    print("\n--- Test Case 3: Hidden Fusion (N=0.60, F=0.31) ---")
    predictor.model = MockDualInputModel(np.array([[0.60, 0.01, 0.01, 0.31, 0.02]]))
    result = predictor.predict_beat(dummy_signal, metadata=meta)
    
    if result:
        print(f"Prediction: {result['class_name']}")
        if result['class'] == 3:
            print("✅ PASS: Switched N -> Fusion.")
        else:
             print(f"❌ FAIL: Expected Fusion, got {result['class_name']}")

if __name__ == "__main__":
    try:
        run_test()
    except Exception as e:
        print(f"❌ CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
