# main.py

import os
import time
import json
import threading
import numpy as np
import sys
import io

# Fix for Windows Unicode output
if sys.platform.startswith('win'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from sklearn.model_selection import train_test_split

# Try importing optional libraries for enhanced features
try:
    from flask import Flask, render_template, jsonify, request
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("Flask not available - web interface disabled")

# Import logic from other files
from config import Config, SEVERITY_HEX_COLORS
from data_utils import DataLoader, ReportDatabase
from system_core import ModelTrainer, ArrhythmiaPredictor
from live_ecg_service import LiveECGService
from ecg_digitizer import AdvancedECGDigitizer

# Global instances
report_db = ReportDatabase()
digitizer = AdvancedECGDigitizer()

# =========================
# WEB INTERFACE (OPTIONAL)
# =========================
if FLASK_AVAILABLE:
    # Updated to serve the new frontend directory
    app = Flask(__name__, static_folder='frontend', static_url_path='')
    predictor_instance = None
    live_service = LiveECGService()
    # report_db is now global
    analysis_active = False
    latest_events = []


    # Enable CORS if available
    try:
        from flask_cors import CORS
        CORS(app)
    except Exception:
        pass
    
    @app.route('/')
    def index():
        return app.send_static_file('index.html')

    def _ensure_predictor():
        global predictor_instance
        if predictor_instance is None:
            predictor_instance = ArrhythmiaPredictor()
        return predictor_instance

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({ 'status': 'ok' })
    
    @app.route('/test', methods=['GET'])
    def test_endpoint():
        """Test endpoint that returns sample data for frontend testing"""
        sample_report = {
            'record_id': 'test_100',
            'total_beats': 150,
            'abnormal_events': [
                {
                    'time_s': 2.5,
                    'class': 'V',
                    'class_name': 'Ventricular Ectopic',
                    'confidence': 0.85,
                    'severity': 'HIGH',
                    'explanation': 'A ventricular extra beat was detected. This comes from the main pumping chambers.'
                },
                {
                    'time_s': 5.2,
                    'class': 'S',
                    'class_name': 'Supraventricular Ectopic',
                    'confidence': 0.72,
                    'severity': 'MODERATE',
                    'explanation': 'A supraventricular extra beat was seen. These are often from the upper chambers.'
                }
            ],
            'signal': list(np.random.randn(1000) * 0.5 + np.sin(np.linspace(0, 10, 1000)) * 0.8)
        }
        return jsonify(sample_report)
    
    @app.route('/comprehensive-report')
    def comprehensive_report():
        """Serve the comprehensive report interface"""
        try:
            with open('frontend/comprehensive_report.html', 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            return "Comprehensive report interface not found", 404
    


    def _load_signal_from_request(req):
        """Accepts either uploaded file or JSON body. Returns (signal:list, record_id:str, metadata:dict)."""
        metadata = {'source_type': 'digital'}
        
        # JSON with direct signal or dataset_record_id
        if req.is_json:
            data = req.get_json(silent=True) or {}
            print(f"DEBUG: Received JSON data: {data.keys()}")
            
            # Case 1: Load from MIT-BIH Dataset Record ID
            if 'dataset_record_id' in data:
                rec_id = str(data['dataset_record_id']).strip()
                print(f"DEBUG: Attempting to load record {rec_id} from dataset")
                dl = DataLoader()
                signal, _, _ = dl.load_record(rec_id)
                if signal is not None:
                     print(f"DEBUG: Successfully loaded record {rec_id}, shape: {signal.shape}")
                     arr = signal.tolist() if hasattr(signal, 'tolist') else list(signal)
                     return arr, rec_id, metadata
                else:
                     print(f"DEBUG: Failed to load record {rec_id}")
            
            # Case 2: Direct signal array
            signal = data.get('signal')
            record_id = data.get('record_id', 'signal')
            if isinstance(signal, list) and len(signal) > 0:
                try:
                    arr = np.asarray(signal, dtype=float).tolist()
                    return arr, record_id, metadata
                except Exception:
                    pass

        # File upload
        file = req.files.get('file') if hasattr(req, 'files') else None
        if file and file.filename:
            fname = file.filename.lower()
            # Try CSV
            if fname.endswith('.csv'):
                import io
                content = file.read().decode('utf-8', errors='ignore')
                try:
                    arr = np.loadtxt(io.StringIO(content), delimiter=',').astype(float).flatten().tolist()
                    return arr, file.filename, metadata
                except Exception:
                    pass
            # Try JSON array
            if fname.endswith('.json'):
                import json
                try:
                    arr = json.load(file)
                    arr = np.asarray(arr, dtype=float).flatten().tolist()
                    return arr, file.filename, metadata
                except Exception:
                    pass
            
            # Try Image (PNG, JPG, JPEG)
            if fname.endswith(('.png', '.jpg', '.jpeg')):
                try:
                    # Save to temp file because opencv needs path
                    temp_path = os.path.join("temp_upload_" + fname)
                    file.save(temp_path)
                    
                    # Process
                    signal, meta = digitizer.process_image(temp_path)
                    
                    # Cleanup
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                        
                    if signal is not None:
                        metadata['source_type'] = 'image'
                        metadata['image_meta'] = meta
                        arr = signal.tolist() if hasattr(signal, 'tolist') else list(signal)
                        return arr, file.filename, metadata
                except Exception as e:
                    print(f"Image processing error: {e}")
                    pass
        return None, None, None

    def _report_to_json(report, signal=None):
        out = dict(report)
        if signal is not None:
            out['signal'] = signal
        return out

    @app.route('/predict', methods=['POST'])
    @app.route('/api/predict', methods=['POST'])
    @app.route('/analyze', methods=['POST'])
    @app.route('/api/analyze', methods=['POST'])
    def predict_endpoint():
        predictor = _ensure_predictor()
        signal, record_id, metadata = _load_signal_from_request(request)
        if signal is None:
            return jsonify({ 'error': 'No valid ECG provided. Upload a CSV/JSON array or ECG image.' }), 400
        
        report = predictor.predict_from_signal(
            np.asarray(signal, dtype=float), 
            record_id=record_id or 'signal', 
            show_plots=False,
            global_metadata=metadata
        )
        final_report = _report_to_json(report, signal=signal)
        report_db.save_report(final_report)
        return jsonify(final_report)
    
    @app.route('/api/stop_analysis', methods=['POST'])
    def stop_analysis_endpoint():
        """Stop the currently running analysis"""
        predictor = _ensure_predictor()
        predictor.cancel_analysis()
        return jsonify({ 'status': 'stopped', 'message': 'Analysis stop requested' })

    @app.route('/api/load_record', methods=['POST'])
    def load_record_endpoint():
        """
        Load raw ECG data for a record ID immediately (no full analysis).
        Returns signal and Ground Truth annotations (if available) for simulation.
        """
        data = request.get_json(silent=True) or {}
        record_id = str(data.get('dataset_record_id', ''))
        
        if not record_id:
             return jsonify({'error': 'No record ID provided'}), 400

        dl = DataLoader()
        # dl.load_record returns: signal, samples (indices), symbols (types)
        signal, samples, symbols = dl.load_record(record_id)
        
        if signal is None:
            return jsonify({'error': f'Record {record_id} not found'}), 404

        # Prepare simple events list for the frontend player
        # We use Ground Truth for the "Live Player" simulation to ensure
        # immediate feedback without waiting for the AI model.
        events = []
        if samples is not None and symbols is not None:
             # Zip and filter
             for idx, sym in zip(samples, symbols):
                 # Convert to time (360Hz)
                 t = idx / 360.0 
                 
                 # Map MIT-BIH symbols to Class and Severity for Frontend
                 # Use centralized mapping from config.py
                 from config import SYM_TO_AAMI
                 
                 aami_class = SYM_TO_AAMI.get(sym, 'Q') # Default to Q (Unknown) if not found
                 
                 severity = 'LOW'
                 cls = aami_class
                 
                 if aami_class == 'V':
                     severity = 'HIGH'
                 elif aami_class == 'F':
                     severity = 'MODERATE'
                 elif aami_class == 'S':
                     severity = 'MODERATE'
                 elif aami_class == 'Q':
                     severity = 'MODERATE'
                 else:
                     severity = 'LOW'

                 events.append({
                     'time_s': float(t),
                     'index': int(idx),
                     'type': sym,
                     'class': cls,
                     'severity': severity,
                     'color_code': SEVERITY_HEX_COLORS.get(severity, '#00ff00')
                 })
        
        return jsonify({
            'record_id': record_id,
            'signal': signal.tolist() if hasattr(signal, 'tolist') else list(signal),
            'annotations': events,
            'sampling_rate': 360
        })

    @app.route('/latest_report.json')
    @app.route('/api/latest_report')
    def latest_report():
        report = report_db.get_latest_report()
        if report:
             return jsonify(report)
        return jsonify({'error': 'No report found'}), 404


    @app.route('/api/live/status', methods=['GET'])
    def live_status():
        return jsonify({
            'running': live_service.running, 
            'mode': live_service.mode,
            'buffer_length': len(live_service.buffer)
        })

    @app.route('/api/live/start', methods=['POST'])
    def live_start():
        data = request.get_json() or {}
        mode = data.get('mode', 'simulation')
        
        # Reset events
        global latest_events, analysis_active
        latest_events = []
        analysis_active = True
        
        if mode == 'serial':
            port = data.get('port', 'COM3')
            success = live_service.connect_serial(port)
        else:
            rec_id = str(data.get('record_id', '100'))
            success = live_service.start_simulation(rec_id)
            
        if success:
            # Start background analysis thread if not running
            threading.Thread(target=_background_analysis, daemon=True).start()
            return jsonify({'status': 'started', 'mode': mode})
        return jsonify({'error': 'Failed to start'}), 400

    @app.route('/api/live/stop', methods=['POST'])
    def live_stop():
        global analysis_active, latest_events
        live_service.stop()
        analysis_active = False
        
        # Generate Report for report.html
        report = {
            'record_id': 'Live Session',
            'total_beats': _estimate_total_beats(live_service.total_samples_written),
            'abnormal_events': latest_events, # These already have class_name, severity
            'signal': [x[0] if isinstance(x, (list, tuple, np.ndarray)) else x for x in live_service.get_session_data()], # Flatten to 1D (Lead II)
            'generated_at': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Calculate roughly
        if latest_events:
            # Find top abnormality
            cnts = {}
            for e in latest_events:
                c = e.get('class_name', 'Unknown')
                cnts[c] = cnts.get(c, 0) + 1
            top = max(cnts, key=cnts.get)
            report['top_abnormality'] = top
        
        # Save to Persistent DB only if we have data
        if live_service.total_samples_written > 0:
            report_db.save_report(report)
        else:
            print("⚠️ Live session stopped with no data - skipping report save.")
            
        return jsonify({'status': 'stopped'})


    def _estimate_total_beats(samples):
        # Rough calc: 75 bpm = 1.25 bps. 
        # beats = (samples / 360) * 1.25
        return int((samples / 360) * 1.25)


    @app.route('/api/live/sync', methods=['GET'])
    def live_sync():
        # Get client's last known index
        try:
            last_index = int(request.args.get('last_index', -1))
        except ValueError:
            last_index = -1
            
        current_head = live_service.total_samples_written
        full_buffer = list(live_service.buffer)
        buffer_len = len(full_buffer)
        
        chunk = []
        reset = False
        
        # Calculate delta
        if last_index < 0:
            # First poll or reset
            chunk = full_buffer
            reset = True
        else:
            delta = current_head - last_index
            
            if delta <= 0:
                # Client up to date
                chunk = []
            elif delta >= buffer_len:
                # Client lagged too far behind -> Reset
                chunk = full_buffer
                reset = True
            else:
                # Send only new samples (last 'delta' samples)
                chunk = full_buffer[-delta:]

        predictor = _ensure_predictor()
        total_beats = predictor.beat_counter if predictor else 0
        
        # Return last 20 events
        return jsonify({
            'signal': chunk,
            'head_index': current_head,
            'reset': reset,
            'events': latest_events[-20:] if latest_events else [],
            'fs': Config.FS,
            'total_beats': total_beats,
            'sensor_connected': live_service.serial_port.is_open if live_service.mode == 'SERIAL' else True
        })

    def _background_analysis():
        """Continuous analysis loop"""
        global latest_events, analysis_active
        print("🧠 Background analysis started")
        
        predictor = _ensure_predictor()
        processor = predictor.processor
        
        # Cache of analyzed beats to prevent re-processing
        # Key: Absolute Sample Index, Value: Result
        analyzed_beats = {} 
        
        while analysis_active and live_service.running:
            try:
                # Snapshot current state
                data = list(live_service.buffer)
                current_head = live_service.total_samples_written
                buffer_len = len(data)
                
                if buffer_len < Config.FS * 2:
                    time.sleep(0.5)
                    continue
                
                # Calculate absolute start index of this buffer
                # If buffer is full, start = head - maxlen
                # If buffer not full, start = 0 (but head increments)
                # Actually deque length grows until maxlen.
                # So start = head - buffer_len
                abs_start = current_head - buffer_len
                
                sig = np.array(data)
                
                # Detect peaks
                peaks = processor.detect_r_peaks(sig)
                
                new_events = []
                
                for peak_idx in peaks:
                    abs_idx = abs_start + peak_idx
                    
                    # If we haven't analyzed this beat yet
                    if abs_idx not in analyzed_beats:
                        # Extract window
                        window = processor.extract_beat_window(sig, peak_idx)
                        if window is not None:
                            # Predict
                            res = predictor.predict_beat(window)
                            
                            event = {
                                'absolute_index': int(abs_idx),
                                'time_processed': time.time(),
                                'class': res['class'],
                                'class_name': res['class_name'],
                                'severity': res['severity'],
                                'confidence': res['confidence'],
                                'attention_weights': res.get('attention_weights', [])
                            }
                            
                            analyzed_beats[abs_idx] = event
                            latest_events.append(event)
                            
                            # Log
                            if res['class'] != 'N':
                                print(f"🔴 Abnormal Beat at {abs_idx}: {res['class_name']}")
                
                # Cleanup cache (keep last 1000 beats)
                if len(analyzed_beats) > 1000:
                    keys = sorted(analyzed_beats.keys())
                    for k in keys[:-500]:
                        del analyzed_beats[k]
                        
                # Cleanup global events list (keep last 100)
                if len(latest_events) > 100:
                    latest_events = latest_events[-100:]
                             
                time.sleep(0.1)
            except Exception as e:
                print(f"Analysis error: {e}")
                time.sleep(1)

    
    def start_web_server():
        """Start Flask web server"""
        global predictor_instance
        predictor_instance = ArrhythmiaPredictor()
        app.run(host='0.0.0.0', port=5000, debug=False)


# =========================
# MAIN EXECUTION
# =========================
def generate_comprehensive_report():
    """Dedicated function for choice 6 - Generate comprehensive web report"""
    print("\n" + "="*60)
    print("🌐 COMPREHENSIVE WEB REPORT GENERATOR")
    print("="*60)
    
    if not os.path.exists(Config.MODEL_PATH):
        print(f"\n❌ Model not found. Please train first (Option 1)")
        return
    
    print("\n📊 Select data source for analysis:")
    print("1. MIT-BIH Database Record")
    print("1. MIT-BIH Database Record")

    print("3. Use existing analysis from dashboard")
    print("0. Back to main menu")
    
    mode = input("\nEnter choice: ").strip()
    
    if mode == "0":
        return
    elif mode == "1":
        # MIT-BIH record
        print(f"\n📋 Available records: {', '.join(Config.RECORDS[:10])}...")
        rec = input("Enter record ID (e.g., 100): ").strip()
        
        print(f"\n🔄 Loading and analyzing record {rec}...")
        predictor = ArrhythmiaPredictor()
        dl = DataLoader()
        signal, _, _ = dl.load_record(rec)
        
        if signal is None:
            print("❌ Could not load record")
            return
            
        report = predictor.predict_from_signal(signal, record_id=rec, show_plots=False)
        

    elif mode == "3":
        # Use existing analysis
        print(f"\n📊 Loading existing analysis from dashboard...")
        try:
            import json
            with open('frontend/latest_report.json', 'r') as f:
                report = json.load(f)
            print("✅ Loaded existing analysis")
        except:
            print("❌ No existing analysis found. Please run analysis first.")
            return
    else:
        print("❌ Invalid choice")
        return
    
    # Add signal to report if not already present
    if 'signal' not in report and signal is not None:
        report['signal'] = signal.tolist() if hasattr(signal, 'tolist') else list(signal)
    
    # Save to Database
    try:
        report_db.save_report(report)
        print(f"✅ Report saved to database")
        
    except Exception as e:
        print(f"⚠️ Could not save report file: {e}")
        return
    
    # Display analysis summary
    print(f"\n📈 ANALYSIS SUMMARY:")
    print(f"   Record ID: {report.get('record_id', 'Unknown')}")
    print(f"   Total Beats: {report.get('total_beats', 0)}")
    print(f"   Abnormal Events: {len(report.get('abnormal_events', []))}")
    
    if report.get('abnormal_events'):
        print(f"   Top Abnormality: {report['abnormal_events'][0].get('class_name', 'Unknown')}")
    
    # Open web interface
    print(f"\n🌐 Opening comprehensive web interface...")
    print(f"📊 Your analysis will be displayed with interactive visualizations")
    
    try:
        import webbrowser
        import os
        
        # Get absolute path to the HTML file
        html_path = os.path.abspath('frontend/comprehensive_report.html')
        
        # Open in browser
        webbrowser.open(f'file://{html_path}')
        print(f"🚀 Browser opened with your comprehensive report")
        print(f"📁 File location: {html_path}")
        
    except Exception as e:
        print(f"⚠️ Could not open browser automatically")
        print(f"💡 Please manually open: frontend/comprehensive_report.html")
    
    print(f"\n📋 REPORT FEATURES:")
    print(f"   • Interactive ECG trace with zoom controls")
    print(f"   • Abnormality density heatmap")
    print(f"   • Patient-friendly explanations")
    print(f"   • Clinical recommendations")
    print(f"   • PDF generation and print options")
    
    input(f"\nPress Enter to continue...")


def main():
    while True:
        print("\n" + "="*60)
        print("🫀 ADVANCED ECG ARRHYTHMIA DETECTION SYSTEM")
        print("="*60)
        
        print("\nSelect Mode:")
        print("1. Train New Model")
        print("2. Test Existing Model (all available samples)")
        print("3. Real-time Monitoring (Demo)")
        print("4. Predict entire records and list abnormal-beat timestamps")

        print("6. Generate comprehensive web report from ECG signal/image")
        print("7. Live visualization for a record with alerts")
        if FLASK_AVAILABLE:
            print("8. Start API server (Flask)")
        print("0. Exit")
        
        choice = input("\nEnter choice: ").strip()
        
        if choice == "0":
            print("\nGoodbye!\n")
            break
        
        if choice == "1":
            # Training mode
            trainer = ModelTrainer()
            try:
                model, X_test, y_test, meta_test = trainer.train()
            except Exception as e:
                import traceback
                with open("error_log.txt", "w") as f:
                    f.write(traceback.format_exc())
                print(f"\n❌ CRITICAL ERROR: {e}")
                print("See error_log.txt for details.")
                model = None

            if model is not None:
                print("\n🔍 Testing predictions on sample data...")
                predictor = ArrhythmiaPredictor(Config.MODEL_PATH)
                for i in range(min(5, len(X_test))):
                    result = predictor.predict_beat(X_test[i], meta_test[i])
                    # Save images only for abnormal beats
                    if result and result.get('class') != 'N':
                        predictor.visualize_prediction(
                            X_test[i].squeeze(),
                            result,
                            f"prediction_sample_{i+1}.png"
                        )

        elif choice == "2":
            # Testing mode (use ALL available test records and beats)
            if not os.path.exists(Config.MODEL_PATH):
                print(f"\n❌ Model not found at: {Config.MODEL_PATH}")
                print("Please train the model first (Option 1)")
                return

            predictor = ArrhythmiaPredictor()
            print("\n📊 Loading full test data...")
            data_loader = DataLoader()
            _, test_records = train_test_split(
                Config.RECORDS, test_size=0.2, random_state=Config.RANDOM_STATE
            )
            # No truncation: process all test records and all available beats
            X_test, _, y_test, meta_test = data_loader.create_dataset(test_records, max_beats_per_record=1000000)

            if X_test is not None:
                print(f"\n🔍 Running predictions on {len(X_test)} samples (no truncation)...")
                # Iterate all samples
                for i in range(len(X_test)):
                    result = predictor.predict_beat(X_test[i], meta_test[i])
                    print(f"\nSample {i+1}:")
                    print(f"  Predicted: {result['class_name']}")
                    print(f"  Confidence: {result['confidence']*100:.1f}%")
                    print(f"  Severity: {result['severity']}")
                    # Save only abnormal predictions
                    if result and result.get('class') != 'N' and i < 10:
                        predictor.visualize_prediction(
                            X_test[i].squeeze(),
                            result,
                            f"test_prediction_{i+1}.png"
                        )

        elif choice == "3":
            # Demo mode
            print("\n🎬 Real-time Monitoring Demo")
            if not os.path.exists(Config.MODEL_PATH):
                print(f"\n❌ Model not found. Please train first (Option 1)")
                return

            predictor = ArrhythmiaPredictor()
            data_loader = DataLoader()
            print("\n📊 Loading sample ECG data...")
            signal, samples, symbols = data_loader.load_record(Config.RECORDS[0])
            if signal is not None:
                signal = predictor.processor.bandpass_filter(signal)
                signal = predictor.processor.normalize_signal(signal)
                print("\n🔄 Starting monitoring... (Press Ctrl+C to stop)")
                print("-" * 60)
                try:
                    # No artificial cutoff here; iterate all available beats
                    for i, peak in enumerate(samples):
                        window = predictor.processor.extract_beat_window(signal, peak)
                        if window is not None:
                            window_input = window[..., np.newaxis]
                            _ = predictor.predict_beat(window_input)
                            time.sleep(0.2)
                except KeyboardInterrupt:
                    print("\n\n⏹️  Monitoring stopped by user")

        elif choice == "4":
            # Predict entire records and list abnormal-beat timestamps
            if not os.path.exists(Config.MODEL_PATH):
                print(f"\n❌ Model not found. Please train first (Option 1)")
                return
            predictor = ArrhythmiaPredictor()
            data_loader = DataLoader()
            print("\n📊 Processing ALL records to find abnormal beats and timestamps...")
            for record_id in Config.RECORDS:
                signal, samples, symbols = data_loader.load_record(record_id)
                if signal is None:
                    continue
                print(f"\nRecord {record_id}:")
                report = predictor.predict_from_signal(signal, record_id=record_id, show_plots=False, global_metadata={'source_type': 'digital'})
                print(f"  Total beats: {report['total_beats']}")
                print(f"  Abnormal beats: {len(report['abnormal_events'])}")
                for evt in report['abnormal_events'][:10]:
                    print(f"   - t={evt['time_s']:.3f}s, {evt['class_name']} ({evt['confidence']*100:.1f}%), severity={evt['severity']}")
                if len(report['abnormal_events']) > 10:
                    print("   ... (more) ...")
                # Optionally save a PDF per record
                save_pdf = input("Generate PDF report for this record? (y/N): ").strip().lower() == 'y'
                if save_pdf:
                    out_path = f"report_{record_id}.pdf"
                    predictor.generate_pdf_report(report, out_path)
                    print(f"📄 Saved PDF: {out_path}")



        elif choice == "6":
            # Generate comprehensive web report - Dedicated interface
            generate_comprehensive_report()

        elif choice == "7":
            # Live visualization for a record with synced alerts
            if not os.path.exists(Config.MODEL_PATH):
                print(f"\n❌ Model not found. Please train first (Option 1)")
                continue
            rec = input("Enter record id for live viz (e.g., 100): ").strip()
            dl = DataLoader()
            signal, _, _ = dl.load_record(rec)
            if signal is None:
                print("❌ Could not load record")
                continue
            predictor = ArrhythmiaPredictor()
            try:
                predictor.live_visualize_signal(signal, record_id=rec)
            except KeyboardInterrupt:
                print("\n⏹️  Live visualization stopped")

        elif choice == "8" and FLASK_AVAILABLE:
            print("\n🌐 STARTING FULL STACK SYSTEM...")
            print("   1. Starting Backend API (Flask) on port 5000")
            print("   2. Starting Frontend (Vite) on port 5173")
            
            # Auto-launch frontend in background
            import threading
            import webbrowser
            import subprocess
            import time

            def launch_frontend():
                try:
                    # Run npm run dev in background
                    # shell=True is needed for Windows to find npm
                    # Running in current directory where package.json is located
                    subprocess.Popen(["npm", "run", "dev"], cwd=".", shell=True)
                    print("   ✅ Frontend command sent")
                    
                    # Wait for it to spin up then open browser
                    time.sleep(3)
                    print("   🚀 Opening browser to http://localhost:5173")
                    webbrowser.open("http://localhost:5173")
                except Exception as e:
                    print(f"   ⚠️ Could not auto-launch frontend: {e}")
                    print("   Please run 'npm run dev' manually in 'frontend' folder.")

            threading.Thread(target=launch_frontend, daemon=True).start()
            
            print("   ✅ Backend running. Press Ctrl+C to stop.")
            start_web_server()
        else:
            print("\n❌ Invalid choice.")
        print("\n" + "="*60)
        print("Returning to menu... (Ctrl+C to exit)")
        print("="*60 + "\n")


if __name__ == "__main__":
    main()