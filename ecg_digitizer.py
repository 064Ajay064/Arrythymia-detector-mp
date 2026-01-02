
import numpy as np
import warnings
from scipy.signal import resample, butter, filtfilt, find_peaks

# Try importing OpenCV
try:
    import cv2
except ImportError:
    cv2 = None
    print("⚠️ Warning: OpenCV (cv2) not found. ECG digitization will not work.")

from config import Config

class AdvancedECGDigitizer:
    """
    End-to-End ECG Image to Signal Digitizer.
    Implements robust techniques for:
    1. Grid/Background Removal
    2. Trace Extraction
    3. Time/Amplitude Calibration
    4. Signal Normalization for ML compatibility
    """
    
    def __init__(self, target_fs=360):
        self.target_fs = target_fs
        
    def process_image(self, image_path, roi_coords=None):
        """
        Main pipeline execution.
        Args:
            image_path: Path to ECG image
            roi_coords: Optional (x, y, w, h) to crop specific lead
        Returns:
            processed_signal: 1D numpy array (Z-normalized, 360Hz)
            metadata: dict with quality metrics/calibration info
        """
        if cv2 is None:
            return None, {"error": "OpenCV not installed"}

        # 1. Load Image
        img = cv2.imread(image_path)
        if img is None:
            return None, {"error": "Image not found"}
        
        if roi_coords:
            x, y, w, h = roi_coords
            img = img[y:y+h, x:x+w]
            
        # 2. Preprocessing & Grid Removal
        # We assume the signal is the darkest part of the image
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Adaptive Thresholding (Otsu) often fails with grid lines.
        # Strategy: Use HSV to remove colored grids (pink/red/green) if they exist,
        # otherwise use Morphological Opening to estimate background/grid.
        
        # Method A: Color-based Grid Removal (if image is colored)
        # Check saturation
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        
        if np.mean(sat) > 10: # Image has color
            # Create mask for non-colored (black/dark) pixels
            # Lower saturation = gray/black/white
            # Low value = black
            mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 100]))
        else:
            # Method B: Morphological + Adaptive Threshold (Grayscale images)
            # 1. Invert so signal is bright
            gray_inv = cv2.bitwise_not(gray)
            
            # 2. Remove horizontal/vertical lines (grid)
            # Use morphological opening with line kernels? Dangerous if grid thickness ~ trace thickness.
            # Safer: Thresholding. Signal is usually significantly darker (value < 50) than grid (value ~ 150-200)
            
            # Global threshold often works best for scanned paper
            _, mask = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)

        # Clean noise
        kernel = np.ones((2,2), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # 3. Trace Extraction (Column-wise scan)
        raw_signal = self._extract_trace(mask)
        
        if raw_signal is None or len(raw_signal) < 100:
            return None, {"error": "No signal trace detected"}

        # 4. Calibration (Estimate Sampling Rate)
        # Try to detect grid blocks (usually 20px - 50px depending on resolution)
        # Fallback: Assume image width covers 10 seconds (standard 12-lead strip width) or 2.5s (single beat view)
        # We'll use a standard heuristic: 12-lead strip rows are usually 2.5s or 10s.
        # IMPORTANT: For arrhythmia detection, the RELATIVE morphology matters most.
        # We will assume the full width is 10 seconds for a full strip, or calibrate if possible.
        
        # Simple heuristic: Typical ECG image resolution ~ 100-300 dpi
        # Speed: 25mm/s.
        
        # Let's try to infer from typical signal characteristics (Heart Rate)
        # A normal heart rate is 60-100 bpm (0.6 - 1.0 sec per beat).
        # We can find peaks and scale time such that RR interval average is reasonable?
        # No, that erases brady/tachycardia info.
        
        # BEST APPROACH WITHOUT METADATA: 
        # Assume standard paper speed 25mm/s.
        # We need PPI (Pixels Per Inch) or PPmm. 
        # If we can't find grid, we fallback to a safe default width assumption.
        # Let's assume the provided image is a standard 12-lead crop or rhythm strip.
        # Default: Assume image represents 10 seconds of data (very common for full width).
        # If the image is square-ish/short, it might be 2.5s.
        
        aspect_ratio = mask.shape[1] / mask.shape[0]
        if aspect_ratio > 5:
            estimated_duration = 10.0
        else:
            estimated_duration = 2.5 # Likely a single lead crop or 3x4 layout crop
            
        fs_estimated = len(raw_signal) / estimated_duration
        
        # 5. Signal Post-Processing Pipelie
        processed_signal = self.post_process_signal(raw_signal, fs_estimated)

        # 6. Quality Metrics Calculation
        quality_metrics = self.calculate_quality_metrics(processed_signal, mask)
        
        return processed_signal, {
            "fs_estimated": fs_estimated, 
            "duration": estimated_duration,
            "quality": quality_metrics
        }

    def calculate_quality_metrics(self, signal, mask):
        """
        assess reconstruction quality.
        Returns dict with confidence score and flags.
        """
        metrics = {
            'confidence_score': 1.0, 
            'baseline_drift_score': 0.0,
            'scaling_distortion': False,
            'issues': []
        }

        # A. Reconstruction Confidence from Mask Connectivity (Simplified)
        # If the mask has many disconnected components, confidence drops.
        # (This is a proxy; a better way is to check trace continuity in extraction)
        # For now, we'll implement a signal-based check.
        
        # Check 1: Signal Continuity / Noise
        # High variance in first derivative indicates jagged/noisy reconstruction
        diff = np.diff(signal)
        noise_level = np.std(diff)
        if noise_level > 1.5: # Threshold for normalized signal
            metrics['confidence_score'] -= 0.2
            metrics['issues'].append("High frequency noise/jaggedness")

        # Check 2: Baseline Drift
        # Fit a polynomial to detect wandering
        x = np.linspace(0, 1, len(signal))
        p = np.polyfit(x, signal, 1) # Linear trend
        drift_magnitude = abs(p[0])
        metrics['baseline_drift_score'] = drift_magnitude
        if drift_magnitude > 2.0: # Significant drift across window
            metrics['confidence_score'] -= 0.2
            metrics['issues'].append("Significant baseline drift")

        # Check 3: Scaling/Amplitude Physiology
        # After Z-normalization, values typically within [-5, 5]. 
        # If we see extreme spikes > 10, it's likely an artifact.
        max_amp = np.max(np.abs(signal))
        if max_amp > 10.0:
            metrics['scaling_distortion'] = True
            metrics['confidence_score'] -= 0.3
            metrics['issues'].append("Amplitude scaling distortion")

        # Check 4: Beat Completeness (Heuristic)
        # If signal is too short or flat
        if len(signal) < 100 or np.std(signal) < 0.1:
             metrics['confidence_score'] = 0.0
             metrics['issues'].append("Signal too short or flat")

        metrics['confidence_score'] = max(0.0, metrics['confidence_score'])
        return metrics

    def _extract_trace(self, mask):
        """
        Extracts y-values from binary mask.
        Handles multi-pixel width by taking the median or mean.
        Fills gaps using linear interpolation.
        """
        height, width = mask.shape
        trace = []
        
        # Store (x, y) points
        x_points = []
        y_points = []
        
        for x in range(width):
            col = mask[:, x]
            # Find row indices of signal pixels (255)
            idxs = np.where(col > 0)[0]
            
            if len(idxs) > 0:
                # Taking the mean row index
                y = np.mean(idxs)
                # Invert y (image coord top-left vs signal coord bottom-left)
                y_inv = height - y
                
                x_points.append(x)
                y_points.append(y_inv)
                
        if not x_points:
            return None
            
        # Interpolate to fill missing x columns (gaps in trace)
        # We want a value for every x from 0 to width
        all_x = np.arange(width)
        trace_interp = np.interp(all_x, x_points, y_points)
        
        return trace_interp

    def post_process_signal(self, raw_signal, original_fs):
        """
        1. Resample to 360Hz
        2. Bandpass Filter (0.5 - 40 Hz)
        3. Z-Score Normalization
        """
        # A. Resample
        if abs(original_fs - self.target_fs) > 1:
            num = int(len(raw_signal) * self.target_fs / original_fs)
            signal_resampled = resample(raw_signal, num)
        else:
            signal_resampled = raw_signal
            
        # B. Bandpass Filter (0.5-40Hz)
        # Replicates the preprocessing used in training data (MIT-BIH)
        # This removes baseline wander (<0.5Hz) and powerline noise/muscle artifact (>40Hz)
        nyquist = 0.5 * self.target_fs
        low = 0.5 / nyquist
        high = 40.0 / nyquist
        b, a = butter(2, [low, high], btype='band')
        signal_filtered = filtfilt(b, a, signal_resampled)
        
        # C. Z-Score Normalization
        # CRITICAL: Deep Learning models are sensitive to amplitude scale
        mean = np.mean(signal_filtered)
        std = np.std(signal_filtered)
        if std < 1e-6: std = 1e-6
        signal_norm = (signal_filtered - mean) / std
        
        return signal_norm
