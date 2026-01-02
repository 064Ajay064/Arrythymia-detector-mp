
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

# Mock Model Class
class MockModel:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def predict(self, x, verbose=0):
        batch_size = x.shape[0]
        time_steps = x.shape[1]
        probs = np.tile(self.probabilities, (batch_size, 1))
        att = np.zeros((batch_size, time_steps, 1))
        return [probs, att]

def run_test():
    print("🧪 Starting Verification of Threshold Logic...")
    
    # PATCH clinical_integrity_check (must patch BEFORE instance usage or on the class)
    def mock_check(self, window, pred_class, confidence):
        return pred_class, confidence, False
    
    # Patch the class method
    ArrhythmiaPredictor.clinical_integrity_check = mock_check
    # Patch quality check too
    ArrhythmiaPredictor.check_signal_quality = lambda self, x: (True, "Mock OK")

    # 1. Instantiate Predictor 
    predictor = ArrhythmiaPredictor(model_path="dummy_non_existent.h5")
    
    # 2. Test Case 1: Normal beat (Clear Normal)
    print("\n--- Test Case 1: Clear Normal ---")
    predictor.model = MockModel(np.array([[0.9, 0.02, 0.03, 0.03, 0.02]]))
    dummy_signal = np.zeros((288, 1)) 
    
    result = predictor.predict_beat(dummy_signal)
    
    if result:
        print(f"Probabilities: {result['probabilities']}")
        print(f"Prediction: {result['class_name']} (Class {result['class']})")
        if result['class'] == 0:
            print("✅ PASS: Correctly identified as Normal.")
        else:
            print(f"❌ FAIL: Should be Normal. Got {result['class']}")
    else:
        print("❌ FAIL: Result is None")

    # 3. Test Case 2: Hidden Ventricular (Recall Boost)
    print("\n--- Test Case 2: Hidden Ventricular (N=0.60, V=0.38) ---")
    predictor.model = MockModel(np.array([[0.60, 0.01, 0.38, 0.01, 0.0]]))
    result = predictor.predict_beat(dummy_signal)
    
    if result:
        print(f"Probabilities: {result['probabilities']}")
        print(f"Prediction: {result['class_name']} (Class {result['class']})")
        if result['class'] == 2:
            print("✅ PASS: Logic correctly switched N -> V (Recall Boost).")
        else:
            print(f"❌ FAIL: Predicted {result['class']}, expected 2 (Ventricular).")

    # 4. Test Case 3: Hidden Fusion (Recall Boost)
    print("\n--- Test Case 3: Hidden Fusion (N=0.60, F=0.36) ---")
    predictor.model = MockModel(np.array([[0.60, 0.01, 0.01, 0.36, 0.02]]))
    result = predictor.predict_beat(dummy_signal)
    
    if result:
        print(f"Probabilities: {result['probabilities']}")
        print(f"Prediction: {result['class_name']} (Class {result['class']})")
        if result['class'] == 3:
            print("✅ PASS: Logic correctly switched N -> F.")
        else:
            print(f"❌ FAIL: Predicted {result['class']}, expected 3 (Fusion).")

if __name__ == "__main__":
    try:
        run_test()
    except Exception as e:
        print(f"❌ CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
