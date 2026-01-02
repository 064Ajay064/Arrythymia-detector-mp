
import collections
import threading
import time
import numpy as np
import serial
import serial.tools.list_ports
from config import Config
from data_utils import SignalProcessor, DataLoader

class LiveECGService:
    def __init__(self, buffer_duration=10.0, fs=Config.FS):
        self.fs = fs
        self.buffer_size = int(buffer_duration * fs)
        # Thread-safe buffer for raw ECG values
        self.buffer = collections.deque(maxlen=self.buffer_size)
        self.total_samples_written = 0
        
        # Session Persistence (Full recording)
        self.session_buffer = []
        
        # State
        self.running = False
        self.thread = None
        self.mode = "IDLE"  # IDLE, SERIAL, SIMULATION
        self.serial_port = None
        self.simulation_speed = 1.0
        
        self.processor = SignalProcessor()
        
    def get_available_ports(self):
        """List available serial ports"""
        ports = serial.tools.list_ports.comports()
        return [p.device for p in ports]

    def connect_serial(self, port, baudrate=115200):
        """Connect to AD8232 via ESP32 Serial"""
        try:
            self.stop()
            self.serial_port = serial.Serial(port, baudrate, timeout=1)
            self.mode = "SERIAL"
            print(f"✅ Connected to ECG Sensor on {port}")
            self.start_stream()
            return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False

    def start_simulation(self, record_id):
        """Simulate live stream from a MIT-BIH record"""
        self.stop()
        dl = DataLoader()
        signal, _, _ = dl.load_record(record_id)
        
        if signal is None:
            print(f"❌ Record {record_id} not found for simulation")
            return False
            
        self.sim_signal = signal
        self.mode = "SIMULATION"
        print(f"✅ Starting simulation with record {record_id}")
        self.start_stream()
        return True

    def start_stream(self):
        self.running = True
        self.session_buffer = [] # Reset session
        self.thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
        self.buffer.clear()
        self.mode = "IDLE"

    def _stream_loop(self):
        """Main loop for data acquisition"""
        if self.mode == "SIMULATION":
            self._run_simulation()
        elif self.mode == "SERIAL":
            self._run_serial()

    def _run_simulation(self):
        """Feed data from record at realistic speed"""
        idx = 0
        total_samples = len(self.sim_signal)
        delay = 1.0 / self.fs # ~2.7ms
        
        while self.running:
            start_time = time.time()
            
            # Read next sample
            val = self.sim_signal[idx]
            # Ensure val is list/array of shape (2,)
            if np.isscalar(val):
                frame = [val, val]
            elif len(val) == 1:
                frame = [val[0], val[0]]
            else:
                frame = [val[0], val[1]] # MLII, V5
                
            self.buffer.append(frame)
            self.session_buffer.append(frame) # Persist
            self.total_samples_written += 1
            
            idx = (idx + 1) % total_samples
            
            # Sleep to maintain sampling rate
            elapsed = time.time() - start_time
            sleep_time = delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _run_serial(self):
        """Read lines from Serial (Expected format: '1023' or '1023,512')"""
        while self.running and self.serial_port.is_open:
            try:
                if self.serial_port.in_waiting:
                    line = self.serial_port.readline().decode('utf-8', errors='ignore').strip()
                    if not line: continue
                    
                    parts = line.split(',')
                    vals = []
                    valid = True
                    for p in parts:
                        # Simple float check
                        try:
                            v = float(p)
                            # Normalize (Assume 12-bit 0-4095 centered at 2048)
                            n = (v - 2048) / 1000.0
                            vals.append(n)
                        except ValueError:
                            valid = False
                    
                    if valid and len(vals) > 0:
                        if len(vals) == 1:
                            # Single lead -> Duplicate for Dual Lead system
                            frame = [vals[0], vals[0]]
                        else:
                            # Take first two
                            frame = [vals[0], vals[1]]
                            
                        self.buffer.append(frame)
                        self.session_buffer.append(frame) # Persist
                        self.total_samples_written += 1

            except Exception as e:
                print(f"Serial read error: {e}")
                time.sleep(0.1)

    def get_latest_data(self):
        """Return current buffer as list"""
        return list(self.buffer)
        
    def get_session_data(self):
        """Return all data accumulated in the current session"""
        return list(self.session_buffer)
