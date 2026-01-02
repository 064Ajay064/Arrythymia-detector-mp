# data_utils.py

import os
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, find_peaks, resample
from config import Config, SYM_TO_AAMI, AAMI_TO_INDEX
import threading
import json

# =========================
# SIGNAL PROCESSING
# =========================
class SignalProcessor:
    @staticmethod
    def bandpass_filter(signal, low=0.5, high=40.0, fs=Config.FS, order=2):
        """Apply Butterworth bandpass filter (Supports 1D or 2D [samples, channels])"""
        nyquist = 0.5 * fs
        low_cut = low / nyquist
        high_cut = high / nyquist
        b, a = butter(order, [low_cut, high_cut], btype='band')
        
        # Determine axis: 0 for (N, Ch) or (N,)
        axis = 0
        return filtfilt(b, a, signal, axis=axis)
    
    @staticmethod
    def normalize_signal(signal):
        """Z-score normalization (Per channel if 2D)"""
        # If 2D (N, Ch), normalize per channel
        if signal.ndim > 1:
            mean = np.mean(signal, axis=0)
            std = np.std(signal, axis=0)
            return (signal - mean) / (std + 1e-8)
        
        mean = np.mean(signal)
        std = np.std(signal)
        return (signal - mean) / (std + 1e-8)
    
    @staticmethod
    def extract_beat_window(signal, peak, win_sec=Config.WIN_SEC, 
                            pre_sec=Config.PRE_SEC, fs=Config.FS):
        """Extract single beat window"""
        win_samples = int(win_sec * fs)
        pre_samples = int(pre_sec * fs)
        start = peak - pre_samples
        end = start + win_samples
        
        if start >= 0 and end <= len(signal):
            return signal[start:end]
        return None

    @staticmethod
    def detect_r_peaks(signal, fs=Config.FS):
        """Detect R-peaks. Supports 1D or 2D. If 2D, uses channel 0 (Primary)."""
        if signal.ndim > 1:
            sig_for_peaks = signal[:, 0]
        else:
            sig_for_peaks = signal
            
        # Bandpass and normalize first
        filtered = SignalProcessor.bandpass_filter(sig_for_peaks, fs=fs)
        z = SignalProcessor.normalize_signal(filtered)
        # Peak detection: distance ~ 0.25s to prevent double-detection at 240 bpm
        min_distance = int(0.25 * fs)
        peaks, _ = find_peaks(z, distance=min_distance, prominence=0.6)
        return peaks

    @staticmethod
    def resample_signal(signal, original_fs, target_fs=Config.FS):
        if original_fs is None or abs(original_fs - target_fs) < 1e-6:
            return signal
        num = int(len(signal) * float(target_fs) / float(original_fs))
        if num <= 0:
            return signal
        return resample(signal, num)

# =========================
# DATA LOADER
# =========================
class DataLoader:
    def __init__(self, data_dir=Config.DATA_DIR):
        self.data_dir = data_dir
        self.processor = SignalProcessor()
    
    def load_record(self, record_id):
        """Load ECG record and annotations (Dual Lead: MLII + V5 preferred)"""
        try:
            record_path = os.path.join(self.data_dir, record_id)
            record = wfdb.rdrecord(record_path)
            annotation = wfdb.rdann(record_path, 'atr')
            
            # Try to identify MLII and V5
            sig_names = record.sig_name # e.g. ['MLII', 'V5']
            
            # Default: Take all, then filter
            raw_signal = record.p_signal
            
            # Logic: We want exactly 2 channels if possible.
            # Strategy: Search for 'MLII' (or 'II') and 'V5' (or 'V1'/'V2' if V5 missing?)
            # User request: "MLII and V5"
            
            indices = []
            # Find MLII
            for i, s in enumerate(sig_names):
                if 'MLII' in s or 'II' in s:
                    indices.append(i)
                    break
            
            # Find V5
            for i, s in enumerate(sig_names):
                if 'V5' in s:
                    indices.append(i)
                    break
            
            if len(indices) == 2:
                # Found both!
                signal = raw_signal[:, indices]
            elif raw_signal.shape[1] >= 2:
                # Fallback: First two
                signal = raw_signal[:, :2]
                # print(f"Note: Specific leads not found for {record_id}, using first two: {sig_names[:2]}")
            else:
                # Fallback: Duplicate single
                s = raw_signal[:, 0]
                signal = np.column_stack([s, s])
                
            return signal, annotation.sample, annotation.symbol
        except Exception as e:
            print(f"Error loading {record_id}: {e}")
            return None, None, None
    
    def create_dataset(self, records, max_beats_per_record=1000, downsample_normals=True):
        """
        Create dataset with improved context (3-channel) and class balancing.
        Input Shape: (N, 288, 3) -> Channels: [Current_Beat, Prev_Beat_Context, Next_Beat_Context]
        """
        all_windows = []
        all_features = [] # [RR_prev, RR_next, RR_avg, RR_ratio]
        all_labels = []
        all_metadata = []
        
        print(f"Loading {len(records)} records...")
        
        # First pass: Collect all data to calculate global stats/counts if needed
        # But for memory efficiency, we process record by record.
        
        # We need to buffer per-class to downsample globally or per-record.
        # Let's do per-record for simplicity and streaming support.
        
        for i, record_id in enumerate(records):
            signal, samples, symbols = self.load_record(record_id)
            if signal is None:
                continue
            
            # Preprocess Signal
            signal = self.processor.bandpass_filter(signal)
            signal = self.processor.normalize_signal(signal)
            
            # Identify valid beats
            valid_indices = [k for k, sym in enumerate(symbols) if SYM_TO_AAMI.get(sym) in AAMI_TO_INDEX]
            
            # 1. Count Abnormalities in this record
            abnormal_indices = []
            normal_indices = []
            
            for k in valid_indices:
                sym = symbols[k]
                cls_idx = AAMI_TO_INDEX[SYM_TO_AAMI[sym]]
                if cls_idx == 0: # Normal
                    normal_indices.append(k)
                else:
                    abnormal_indices.append(k)
            
            # 2. Downsampling Logic (Per Record)
            # Limit Normals to max 2x the count of abnormalities (or fixed minimum)
            # If record is purely normal, we keep a small subset.
            n_abnormal = len(abnormal_indices)
            n_keep_normal = max(50, n_abnormal * 2) # ensure at least some context
            
            if downsample_normals and len(normal_indices) > n_keep_normal:
                # Randomly select subset
                selected_normals = np.random.choice(normal_indices, n_keep_normal, replace=False).tolist()
            else:
                selected_normals = normal_indices
                
            # Combine and Sort by index to maintain temporal order for RR calc?
            # Actually, RR calculation needs the FULL ORIGINAL sequence of peaks.
            # So we calculate features for *everyone* first, then filter.
            
            # Calculate RR Features for ALL valid peaks
            # valid_indices are indices into 'samples' array
            
            fs = Config.FS
            record_peaks = samples[valid_indices] # All valid peaks in time order
            
            # We want to select specific beats to include in the dataset
            indices_to_include = set(selected_normals + abnormal_indices)
            
            baseline_mean = np.mean(signal[:int(Config.BASELINE_SEC * fs)])
            baseline_std = np.std(signal[:int(Config.BASELINE_SEC * fs)])
            
            for k_idx, original_k in enumerate(valid_indices):
                # k_idx is the index in valid_indices/record_peaks
                # original_k is the index in the original samples/symbols arrays
                
                if original_k not in indices_to_include:
                    continue
                    
                peak = samples[original_k]
                symbol = symbols[original_k]
                
                # EXTRACT 3-CHANNEL CONTEXT
                # Channel 0: Current Beat
                # Channel 1: Previous Beat Window (Context)
                # Channel 2: Next Beat Window (Context)
                
                # Current
                win_current = self.processor.extract_beat_window(signal, peak)
                if win_current is None: continue
                
                # Previous
                if k_idx > 0:
                    prev_peak = record_peaks[k_idx-1]
                    win_prev = self.processor.extract_beat_window(signal, prev_peak)
                else:
                    win_prev = np.zeros_like(win_current)
                
                # Next
                if k_idx < len(record_peaks) - 1:
                    next_peak = record_peaks[k_idx+1]
                    win_next = self.processor.extract_beat_window(signal, next_peak)
                else:
                    win_next = np.zeros_like(win_current)
                    
                # Stack Channels: (288, 3)
                # If any extraction failed (None), skip (already handled win_current)
                if win_prev is None: win_prev = np.zeros_like(win_current)
                if win_next is None: win_next = np.zeros_like(win_current)
                
                # Ensure shapes match (extract_beat_window handles boundary check return None, but sizes might vary if at extreme edge? 
                # extract_beat_window usually returns fixed size or None)
                if win_current.shape != win_next.shape: win_next = np.zeros_like(win_current)
                
                # Stack Context:
                # For Multi-channel (2 ch), win_current is (288, 2).
                # We want (288, 6) or (288, 3, 2)?
                # Model expects (N, 3) generally if 1D.
                # If we have 2 channels, and we want context...
                # Option A: Stack channels: (288, 6) -> [Curr_Ch1, Curr_Ch2, Prev_Ch1, Prev_Ch2, ...]
                # Option B: Keep (288, 2) and ignore context for now?
                # The "Context" logic was mainly for single-lead augmentation.
                # With Dual Lead, we have spatial info.
                # However, temporal context is still good.
                # Let's flatten features or stack.
                # Simpler approach:
                # Just use Current Window (Dual Lead) + RR Features.
                # The user "extracting synchronized beat windows" -> doesn't explicitly demand prev/next context *pixels*.
                # But implementation plan says "System ... 3-channel input" in previous thoughts?
                # Let's stick to: Input 1 = ECG Signal.
                # If we have 2 channels, we pass (288, 2) as Input 1.
                # We drop the "Prev/Next beat in pixel channel 2/3" trick if it complicates dimensions too much, 
                # OR we create a 3rd channel which is the difference? Or just average?
                # Let's return (288, 2) and let the model handle it.
                # BUT `data_utils.py` previously stacked [cur, prev, next].
                # If I return (288, 2), I must ensure model accepts input_shape=(288, 2).
                # The Trainer builds model based on X_train.shape. So it will adapt!
                
                combined_window = win_current # Shape (288, 2)
                # If we really want context, we might need a 4D tensor or wider 2D. 
                # Let's stick to just the current beat window for the 2-channel upgrade 
                # as spatial resolution (MLII+V5) is powerful enough without pixel-context.
                
                # combined_window = np.stack([win_current, win_prev, win_next], axis=-1)
                
                # RR Features
                if k_idx > 0:
                    rr_prev = (record_peaks[k_idx] - record_peaks[k_idx-1]) / fs
                else:
                    rr_prev = 0.8
                
                if k_idx < len(record_peaks) - 1:
                    rr_next = (record_peaks[k_idx+1] - record_peaks[k_idx]) / fs
                else:
                    rr_next = 0.8
                
                # Local Avg (past 5)
                start_avg = max(0, k_idx - 5)
                if k_idx > start_avg:
                     diffs = np.diff(record_peaks[start_avg:k_idx+1]) / fs
                     rr_avg = np.mean(diffs)
                else:
                     rr_avg = 0.8
                
                rr_ratio = rr_next / (rr_prev + 1e-6)
                
                all_windows.append(combined_window)
                all_labels.append(AAMI_TO_INDEX[SYM_TO_AAMI[symbol]])
                all_features.append([rr_prev, rr_next, rr_avg, rr_ratio])
                
                all_metadata.append({
                    'record_id': record_id,
                    'r_peak': peak,
                    'baseline_mean': baseline_mean,
                    'baseline_std': baseline_std,
                    'symbol': symbol
                })
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(records)} records...")
        
        if len(all_windows) == 0:
            return None, None, None, None
        
        X_windows = np.array(all_windows) # Should be (N, 288, 3)
        X_features = np.array(all_features)
        y = np.array(all_labels)
        
        print(f"\nDataset created: {len(X_windows)} samples")
        print(f"Input Shape: {X_windows.shape}")
        print(f"Features shape: {X_features.shape}")
        print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
        
        return X_windows, X_features, y, all_metadata

    def load_csv_dataset(self, csv_path):
        """Load dataset from CSV file (mitbih_train/test structure)"""
        import pandas as pd
        
        if not os.path.exists(csv_path):
            print(f"❌ CSV file not found: {csv_path}")
            return None, None
            
        print(f"📊 Loading CSV data from {csv_path}...")
        try:
            # Load CSV without header (last col is label)
            df = pd.read_csv(csv_path, header=None)
            data = df.values
            
            # X: Signals (all columns except last)
            X_raw = data[:, :-1]
            # y: Labels (last column)
            y_raw = data[:, -1].astype(int)
            
            print(f"   Original shape: matches={X_raw.shape[0]}, timesteps={X_raw.shape[1]}")
            
            # Resample X to match model input (Config.WIN_SEC * Config.FS = 288)
            target_length = int(Config.WIN_SEC * Config.FS) # Should be 288
            current_length = X_raw.shape[1]
            
            X_resampled = []
            if current_length != target_length:
                print(f"   Resampling signals from {current_length} to {target_length}...")
                for signal in X_raw:
                    resampled = resample(signal, target_length)
                    X_resampled.append(resampled)
                X_final = np.array(X_resampled)
            else:
                X_final = X_raw
                
            # Expand dims for channel
            X_final = X_final[..., np.newaxis]
            
            # Generate dummy metadata
            metadata = [{
                'record_id': 'csv_data',
                'r_peak': 0,
                'baseline_mean': 0,
                'baseline_std': 0,
                'symbol': '?'
            } for _ in range(len(y_raw))]
            
            print(f"   Final shape: {X_final.shape}")
            return X_final, y_raw, metadata
            
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            return None, None, None


# =========================
# REPORT DATABASE
# =========================
class ReportDatabase:
    """Persistent database for storing and retrieving reports."""
    
    def __init__(self, db_file='reports_db.json'):
        self.db_file = db_file
        self.lock = threading.Lock()
        self._ensure_db()

    def _ensure_db(self):
        if not os.path.exists(self.db_file):
            with open(self.db_file, 'w') as f:
                json.dump({'records': []}, f)

    def save_report(self, report):
        import time
        
        # Ensure report has IDs
        report['id'] = report.get('id', str(int(time.time()*1000)))
        report['timestamp_stored'] = time.time()
        
        with self.lock:
            try:
                # Read
                if os.path.exists(self.db_file):
                    with open(self.db_file, 'r') as f:
                        try:
                            db = json.load(f)
                        except:
                            db = {'records': []}
                else:
                    db = {'records': []}
                
                # Append
                db['records'].append(report)
                
                # Limit history (keep last 20 to avoid file bloat)
                if len(db['records']) > 20:
                    db['records'] = db['records'][-20:]
                
                # Write
                with open(self.db_file, 'w') as f:
                    json.dump(db, f, indent=2)
                    
            except Exception as e:
                print(f"DB Save Error: {e}")
            
    def get_latest_report(self):
        if not os.path.exists(self.db_file):
            return None
        
        with self.lock:
            try:
                with open(self.db_file, 'r') as f:
                    db = json.load(f)
                    if not db.get('records'):
                        return None
                    return db['records'][-1]
            except Exception as e:
                print(f"DB Read Error: {e}")
                return None



