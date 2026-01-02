import { useState, useEffect, useRef } from 'react';
import { Button } from './ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle, CardFooter } from './ui/card';
import { Badge } from './ui/badge';
import { Separator } from './ui/separator';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from './ui/dialog';
import { Input } from './ui/input';
import { Label } from './ui/label';
import { Activity, Wifi, WifiOff, Database, StopCircle, AlertCircle, Heart } from 'lucide-react';
import { toast } from 'sonner';

interface LiveMonitorProps {
  onSwitchTab?: (tab: string) => void;
}

export default function LiveMonitor({ onSwitchTab }: LiveMonitorProps) {
  const [isRunning, setIsRunning] = useState(false);
  const [connectionStatus, setConnectionStatus] = useState<'offline' | 'online' | 'simulation'>('offline');
  const [bpmValue, setBpmValue] = useState('--');
  const [beatCount, setBeatCount] = useState(0);
  const [lastEvent, setLastEvent] = useState({ text: 'Normal', isAbnormal: false });
  const [showSimModal, setShowSimModal] = useState(false);
  const [recordId, setRecordId] = useState('100');

  // Buffer state
  const dataBufferRef = useRef<number[]>([]);
  const lastHeadIndexRef = useRef<number>(-1);
  const eventsRef = useRef<any[]>([]);

  // Animation state
  const animationRef = useRef<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    checkStatus();

    // Start animation loop
    animationRef.current = requestAnimationFrame(animate);

    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [isRunning]); // Re-bind if running state changes drastically, though refs handle most

  const checkStatus = async () => {
    try {
      const res = await fetch('/api/live/status');
      const data = await res.json();
      if (data.running) {
        setIsRunning(true);
        setConnectionStatus(data.mode === 'simulation' ? 'simulation' : 'online');
        startPolling();
      }
    } catch (e) {
      console.error('Status check failed:', e);
    }
  };

  const startSession = async (mode: 'serial' | 'simulation', record?: string) => {
    try {
      const payload: any = { mode };
      if (mode === 'serial') payload.port = 'COM3';
      if (mode === 'simulation') payload.record_id = record || '100';

      const res = await fetch('/api/live/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (data.status === 'started') {
        // Reset buffers
        dataBufferRef.current = [];
        lastHeadIndexRef.current = -1;
        eventsRef.current = [];

        setIsRunning(true);
        setConnectionStatus(mode === 'simulation' ? 'simulation' : 'online');
        toast.success(`${mode === 'simulation' ? 'Simulation' : 'Hardware'} started successfully`);
        startPolling();
      } else {
        toast.error(data.error || 'Failed to start session');
      }
    } catch (e) {
      console.error('Start failed:', e);
      toast.error('Failed to start session');
    }
  };

  const stopSession = async () => {
    try {
      await fetch('/api/live/stop', { method: 'POST' });
      setIsRunning(false);
      setConnectionStatus('offline');
      toast.success('Session stopped. Generating report...');

      // Allow toast to show before switching
      setTimeout(() => {
        if (onSwitchTab) {
          onSwitchTab('report');
        } else {
          // Fallback if prop not provided (though it should be)
          window.location.href = '/comprehensive-report';
        }
      }, 1000);
    } catch (e) {
      console.error('Stop failed:', e);
    }
  };

  const startPolling = () => {
    // We'll use a specific interval for data fetching, independent of rendering
    const interval = setInterval(async () => {
      if (connectionStatus === 'offline') {
        clearInterval(interval);
        return;
      }

      try {
        const res = await fetch(`/api/live/sync?last_index=${lastHeadIndexRef.current}`);
        const data = await res.json();

        // 1. Handle Reset
        if (data.reset) {
          dataBufferRef.current = [];
          lastHeadIndexRef.current = data.head_index;
          // If we reset, append the chunk as fresh data
          // but usually reset sends full buffer.
        }

        // 2. Append new data
        if (data.signal && data.signal.length > 0) {
          // Flatten if needed (handle [val, val] or val)
          const newSamples = data.signal.map((s: any) => Array.isArray(s) ? s[0] : s);

          // Append
          dataBufferRef.current.push(...newSamples);

          // Update head pointer
          lastHeadIndexRef.current = data.head_index;

          // Limit buffer size to ~30 seconds (360 * 30 = 10800) to prevent memory leak
          if (dataBufferRef.current.length > 10800) {
            dataBufferRef.current = dataBufferRef.current.slice(dataBufferRef.current.length - 10800);
          }
        }

        // 3. Update Metadata
        eventsRef.current = data.events || [];
        if (data.total_beats !== undefined) setBeatCount(data.total_beats);

        // 4. BPM & Last Event Logic
        // Calculate BPM based on last few seconds of events (if available)
        // Or just trust backend (which we should add, but frontend calc is fine)
        if (eventsRef.current.length > 1) {
          const evts = eventsRef.current;
          const recent = evts.length > 10 ? evts.slice(-10) : evts;
          if (recent.length > 1) {
            const duration = (recent[recent.length - 1].absolute_index - recent[0].absolute_index) / 360;
            if (duration > 0) {
              const bpm = Math.round(((recent.length - 1) / duration) * 60);
              setBpmValue(bpm.toString());
            }
          }
        }

        const lastEvt = eventsRef.current[eventsRef.current.length - 1];
        if (lastEvt) {
          const isAbnormal = lastEvt.class !== 'N';
          // Only update state if changed to avoid renders
          setLastEvent(prev => {
            if (prev.text !== lastEvt.class_name) {
              return {
                text: lastEvt.class_name || lastEvt.class,
                isAbnormal
              };
            }
            return prev;
          });

          // Trigger Sound (Debounce heavily or check raw ID to avoid repeat beep)
          // Simple fix: Beep only if we haven't beeped for this specific event index
          // We'll store lastBeepIndex in a ref
          if (isAbnormal && lastEvt.absolute_index !== lastBeepIndexRef.current) {
            playBeep();
            lastBeepIndexRef.current = lastEvt.absolute_index;
          }
        }

      } catch (e) {
        console.error('Sync error:', e);
      }
    }, 100); // Poll every 100ms

    // Cleanup interval on stop
    // We can't easily return cleanup here because this function is called inside checkStatus
    // Instead, we use a ref to track if we should poll, or useEffect.
    // Given the structure, we'll just check connectionStatus inside.
  };

  const lastBeepIndexRef = useRef<number>(-1);

  // Animation Loop - Higher performance
  const animate = () => {
    renderECG();
    animationRef.current = requestAnimationFrame(animate);
  };

  const renderECG = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;

    // Clear
    ctx.fillStyle = '#000000'; // Pure black for better contrast
    ctx.fillRect(0, 0, width, height);

    // Grid
    drawGrid(ctx, width, height);

    // Data Processing
    const data = dataBufferRef.current;
    if (!data || data.length === 0) return;

    // Viewport: Show last 4 seconds (4 * 360 = 1440 samples)
    const windowSize = 1440;
    const startIndex = Math.max(0, data.length - windowSize);
    const viewData = data.slice(startIndex);

    if (viewData.length < 2) return;

    // Auto-Scaling
    // Calculate Min/Max of CURRENT view to keep signal centered
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < viewData.length; i++) {
      if (viewData[i] < min) min = viewData[i];
      if (viewData[i] > max) max = viewData[i];
    }

    // Add padding (10%)
    const range = max - min;
    // Avoid division by zero
    const renderMin = min - (range * 0.1 || 0.5);
    const renderMax = max + (range * 0.1 || 0.5);
    const renderRange = renderMax - renderMin || 1;

    const stepX = width / (windowSize - 1);

    // Draw Signal
    ctx.beginPath();
    ctx.strokeStyle = '#00ff00'; // Classic medical green
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.shadowBlur = 4;
    ctx.shadowColor = 'rgba(0, 255, 0, 0.5)';

    for (let i = 0; i < viewData.length; i++) {
      const val = viewData[i];
      // Normalize to 0-1 based on current view range
      const normalized = (val - renderMin) / renderRange;

      const x = i * stepX;
      const y = height - (normalized * height); // Invert Y

      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Reset Shadow
    ctx.shadowBlur = 0;

    // Draw Markers
    // We need to map absolute indices of events to our buffer indices
    // Buffer acts as a sliding window ending at 'current_head'
    // Actually simpler:
    // dataBufferRef contains recent history.
    // The last sample in data corresponds to live_service.head_index (approx)
    // viewData is the last N samples of that.
    // So viewData[last] corresponds to lastHeadIndexRef.

    // Let's refine: 
    // events have 'absolute_index'.
    // We know 'lastHeadIndexRef' is the absolute index of data[data.length-1].
    // So absolute index A corresponds to buffer index: data.length - 1 - (lastHeadIndexRef - A)

    const events = eventsRef.current;
    for (const evt of events) {
      if (evt.class === 'N') continue; // Skip normal

      const absIndex = evt.absolute_index;
      const diffFromHead = lastHeadIndexRef.current - absIndex;

      // Where is this in our *entire* local buffer?
      const bufferIdx = data.length - 1 - diffFromHead;

      // Is it in our *visible* view?
      // viewData starts at startIndex (which is data.length - windowSize)
      const viewIdx = bufferIdx - startIndex;

      if (viewIdx >= 0 && viewIdx < viewData.length) {
        const x = viewIdx * stepX;

        // Draw Red Bar
        ctx.fillStyle = 'rgba(255, 0, 0, 0.3)';
        ctx.fillRect(x - 2, 0, 4, height);

        // Draw Label
        ctx.fillStyle = '#ff0000';
        ctx.font = 'bold 12px sans-serif';
        ctx.fillText(evt.class, x + 5, 20);
      }
    }
  };
  const drawGrid = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.1)';
    ctx.lineWidth = 1;

    // Fine grid
    const step = 20;
    ctx.beginPath();
    for (let x = 0; x < width; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (let y = 0; y < height; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();

    // Major grid
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.2)';
    ctx.beginPath();
    const majorStep = 100;
    for (let x = 0; x < width; x += majorStep) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (let y = 0; y < height; y += majorStep) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();
  };

  const playBeep = () => {
    const audioContext = new (window.AudioContext || (window as any).webkitAudioContext)();
    const oscillator = audioContext.createOscillator();
    const gainNode = audioContext.createGain();

    oscillator.connect(gainNode);
    gainNode.connect(audioContext.destination);

    oscillator.frequency.value = 800;
    oscillator.type = 'sine';
    gainNode.gain.value = 0.1;

    oscillator.start();
    oscillator.stop(audioContext.currentTime + 0.15);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      canvas.width = canvas.offsetWidth;
      canvas.height = canvas.offsetHeight;
    }
  }, []);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 h-[calc(100vh-150px)]">
      {/* Controls Sidebar */}
      <aside className="lg:col-span-1 space-y-4">
        {/* Connection Card */}
        <Card className="border-slate-200 shadow-lg bg-white/80 backdrop-blur">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-semibold text-slate-700 flex items-center gap-2">
              {connectionStatus === 'offline' ? (
                <WifiOff className="w-4 h-4 text-slate-400" />
              ) : (
                <Wifi className="w-4 h-4 text-emerald-500" />
              )}
              Connection
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Button
              onClick={() => startSession('serial')}
              disabled={isRunning}
              className="w-full bg-gradient-to-r from-blue-600 to-blue-700 hover:from-blue-700 hover:to-blue-800 shadow-md"
            >
              <Activity className="w-4 h-4 mr-2" />
              Run Hardware
            </Button>
            <Button
              onClick={() => setShowSimModal(true)}
              disabled={isRunning}
              variant="outline"
              className="w-full border-blue-200 hover:bg-blue-50"
            >
              <Database className="w-4 h-4 mr-2" />
              Load Record
            </Button>
            <div className="pt-2">
              <Badge
                variant={connectionStatus === 'offline' ? 'secondary' : 'default'}
                className={`w-full justify-center py-2 ${connectionStatus === 'online'
                  ? 'bg-emerald-100 text-emerald-700 hover:bg-emerald-100'
                  : connectionStatus === 'simulation'
                    ? 'bg-blue-100 text-blue-700 hover:bg-blue-100'
                    : 'bg-slate-100 text-slate-600'
                  }`}
              >
                {connectionStatus === 'offline' && 'Offline'}
                {connectionStatus === 'online' && 'Sensor Connected'}
                {connectionStatus === 'simulation' && 'Simulation Active'}
              </Badge>
            </div>
          </CardContent>
        </Card>

        {/* Session Control */}
        <Card className="border-slate-200 shadow-lg bg-white/80 backdrop-blur">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-semibold text-slate-700">Session</CardTitle>
          </CardHeader>
          <CardContent>
            <Button
              onClick={stopSession}
              disabled={!isRunning}
              className="w-full bg-gradient-to-r from-red-600 to-red-700 hover:from-red-700 hover:to-red-800 shadow-md"
            >
              <StopCircle className="w-4 h-4 mr-2" />
              Stop & Generate Report
            </Button>
          </CardContent>
        </Card>

        {/* Live Stats */}
        <Card className="border-slate-200 shadow-lg bg-gradient-to-br from-white to-slate-50">
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-semibold text-slate-700">Live Stats</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="bg-white rounded-lg p-4 shadow-sm border border-slate-100">
              <Label className="text-xs text-slate-500 font-medium">Heart Rate</Label>
              <div className="flex items-baseline gap-2 mt-1">
                <span className="text-3xl font-bold text-slate-900 font-mono">{bpmValue}</span>
                <span className="text-sm text-slate-500 font-medium">BPM</span>
              </div>
            </div>
            <div className="bg-white rounded-lg p-4 shadow-sm border border-slate-100">
              <Label className="text-xs text-slate-500 font-medium">Beats Analyzed</Label>
              <div className="text-3xl font-bold text-slate-900 font-mono mt-1">{beatCount}</div>
            </div>
          </CardContent>
        </Card>


      </aside>

      {/* ECG Visualization */}
      <section className="lg:col-span-3">
        <Card className="h-full border-slate-200 shadow-xl bg-white/80 backdrop-blur">
          <CardHeader>
            <div className="flex items-center justify-between">
              <div>
                <CardTitle className="text-lg font-bold text-slate-800 flex items-center gap-2">
                  <Heart className="w-5 h-5 text-red-500" />
                  Live ECG Stream (Lead II)
                </CardTitle>
                <CardDescription className="mt-1">Real-time cardiac monitoring</CardDescription>
              </div>
              <div className="flex items-center gap-3 text-xs font-medium">
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full bg-emerald-500"></div>
                  <span className="text-slate-600">Normal</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full bg-red-500"></div>
                  <span className="text-slate-600">Abnormal</span>
                </div>
              </div>
            </div>
          </CardHeader>
          <Separator />
          <CardContent className="p-0">
            <div className="relative w-full h-[calc(100vh-300px)] bg-black rounded-b-lg overflow-hidden">
              <canvas
                ref={canvasRef}
                className="w-full h-full"
                style={{ imageRendering: 'crisp-edges' }}
              />
              {!isRunning && (
                <div className="absolute inset-0 flex items-center justify-center bg-black/50 backdrop-blur-sm">
                  <div className="text-center">
                    <Activity className="w-16 h-16 text-emerald-500/30 mx-auto mb-4" />
                    <p className="text-emerald-500/50 font-mono text-sm">Waiting for signal...</p>
                  </div>
                </div>
              )}
            </div>
          </CardContent>

          <CardFooter className="p-4 flex justify-between items-center border-t border-slate-100">
            <div className="flex items-center gap-2 text-slate-700 font-semibold text-sm">
              <AlertCircle className="w-4 h-4" />
              <span>Last Event</span>
            </div>
            <div className={`px-4 py-1.5 rounded-md text-sm font-bold ${lastEvent.isAbnormal
              ? 'bg-red-100 text-red-700'
              : 'bg-emerald-100 text-emerald-700'
              }`}>
              {lastEvent.text}
            </div>
          </CardFooter>
        </Card>
      </section>

      {/* Simulation Modal */}
      <Dialog open={showSimModal} onOpenChange={setShowSimModal}>
        <DialogContent className="bg-white">
          <DialogHeader>
            <DialogTitle>Select MIT-BIH Record</DialogTitle>
            <DialogDescription>
              Enter a record ID to simulate ECG data from the MIT-BIH Arrhythmia Database
            </DialogDescription>
          </DialogHeader>
          <div className="py-4">
            <Label htmlFor="recordId">Record ID</Label>
            <Input
              id="recordId"
              value={recordId}
              onChange={(e) => setRecordId(e.target.value)}
              placeholder="e.g. 100, 101, 102..."
              className="mt-2"
            />
          </div>
          <DialogFooter>
            <Button variant="outline" onClick={() => setShowSimModal(false)}>
              Cancel
            </Button>
            <Button
              onClick={() => {
                startSession('simulation', recordId);
                setShowSimModal(false);
              }}
              className="bg-gradient-to-r from-blue-600 to-blue-700"
            >
              Start Simulation
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div >
  );
}
