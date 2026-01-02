
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ecg_digitizer import AdvancedECGDigitizer
from config import Config

def create_synthetic_ecg_image(filename="test_ecg_synth.png"):
    """Creates a dummy ECG image: Sine wave on a grid."""
    width, height = 1000, 400
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # helper to draw
    def to_pixel(t, amp):
        x = int(t * 100) # 100 pixels per sec
        # y center = 200. Amp 50.
        y = int(200 - amp * 50) 
        return x, y

    # 1. Draw Grid (Pink)
    grid_color = (200, 200, 255) # Pinkish (BGR)
    for x in range(0, width, 20): # Vertical lines
        cv2.line(img, (x, 0), (x, height), grid_color, 1)
    for y in range(0, height, 20): # Horizontal lines
        cv2.line(img, (0, y), (width, y), grid_color, 1)

    # 2. Draw Sine Wave (Black) - 1 Hz signal
    # Duration = width / 100 = 10 seconds
    points = []
    for t in np.linspace(0, 10, 1000):
        amp = np.sin(2 * np.pi * 1.0 * t) # 1 Hz
        points.append(to_pixel(t, amp))
    
    pts = np.array(points, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(img, [pts], False, (0, 0, 0), 2)
    
    cv2.imwrite(filename, img)
    print(f"Created synthetic image: {filename}")
    return filename

def test_digitizer():
    # 1. Create Image
    img_path = create_synthetic_ecg_image()
    
    # 2. Run Digitizer
    digitizer = AdvancedECGDigitizer(target_fs=360)
    print("Running digitization...")
    signal, meta = digitizer.process_image(img_path)
    
    if signal is None:
        print("❌ FAILED: Processing returned None")
        return

    # 3. Analyze Results
    print(f"Signal Length: {len(signal)}")
    print(f"Metadata: {meta}")
    
    duration = meta['duration']
    
    # Check if we got a valid numpy array out.
    if isinstance(signal, np.ndarray) and len(signal) > 0:
        print("✅ SUCCESS: Signal extracted.")
        print(f"   Mean: {np.mean(signal):.2f}, Std: {np.std(signal):.2f}")
    else:
        print("❌ FAILED: Invalid signal output")

if __name__ == "__main__":
    test_digitizer()
