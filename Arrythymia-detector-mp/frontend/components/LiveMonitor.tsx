import { useState, useEffect, useRef } from 'react';
import { Button } from './ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle, CardFooter } from './ui/card';
import { Badge } from './ui/badge';
import { Dialog, DialogContent, DialogDescription, DialogTitle } from './ui/dialog';
import { Input } from './ui/input';
import { Label } from './ui/label';
import { Activity, Wifi, WifiOff, Database, StopCircle, AlertCircle, Heart } from 'lucide-react';
import { toast } from 'sonner';
import { motion, AnimatePresence } from 'motion/react';

interface LiveMonitorProps {
  onSwitchTab?: (tab: string) => void;
}

export default function LiveMonitor({ onSwitchTab }: LiveMonitorProps) {
  const [isRunning, setIsRunning] = useState(false);
  const [connectionStatus, setConnectionStatus] = useState<'offline' | 'online' | 'simulation'>('offline');
  const [bpmValue, setBpmValue] = useState('--');
  const [beatCount, setBeatCount] = useState(0);
  const [lastEvent, setLastEvent] = useState({ text: 'Normal', isAbnormal: false, index: -1 });
  const [showSimModal, setShowSimModal] = useState(false);
  const [recordId, setRecordId] = useState('100');

  // Buffer state
  const dataBufferRef = useRef<number[]>([]);
  const lastHeadIndexRef = useRef<number>(-1);
  const eventsRef = useRef<any[]>([]);
  const pollingIntervalRef = useRef<NodeJS.Timeout | null>(null);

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
  }, [isRunning]);

  const checkStatus = async () => {
    try {
      const res = await fetch('/api/live/status');
      const data = await res.json();
      if (data.running) {
        setIsRunning(true);
        setConnectionStatus('simulation');
        startPolling();
      }
    } catch (e) {
      console.error('Status check failed:', e);
    }
  };

  const startSimulationSession = async (record: string) => {
    try {
      const payload = { record_id: record };

      const res = await fetch('/api/live/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (data.status === 'started') {
        if (pollingIntervalRef.current) {
          clearInterval(pollingIntervalRef.current);
          pollingIntervalRef.current = null;
        }
        dataBufferRef.current = [];
        lastHeadIndexRef.current = -1;
        eventsRef.current = [];
        setBeatCount(0);
        setBpmValue('--');
        setLastEvent({ text: 'Normal', isAbnormal: false, index: -1 });

        setIsRunning(true);
        setConnectionStatus('simulation');
        toast.success(`Simulation started successfully for record ${record}`);
        startPolling();
      } else {
        toast.error(data.error || 'Failed to start simulation');
      }
    } catch (e) {
      console.error('Start failed:', e);
      toast.error('Failed to start simulation');
    }
  };

  const stopSession = async () => {
    try {
      const res = await fetch('/api/live/stop', { method: 'POST' });
      if (res.ok) {
        const data = await res.json();

        if (data.status === 'success') {
          if (pollingIntervalRef.current) {
            clearInterval(pollingIntervalRef.current);
            pollingIntervalRef.current = null;
          }

          setIsRunning(false);
          setConnectionStatus('offline');
          setBpmValue('--');
          setBeatCount(0);
          toast.success('Session stopped. Report saved successfully.');

          if (onSwitchTab) {
            onSwitchTab('report');
          } else {
            window.location.href = '/comprehensive-report';
          }
        } else {
          toast.error('Failed to stop session properly.');
        }
      } else {
        toast.error('Failed to communicate with backend.');
      }
    } catch (e) {
      console.error('Stop failed:', e);
      toast.error('Error stopping session.');
    }
  };

  const startPolling = () => {
    if (pollingIntervalRef.current) {
      clearInterval(pollingIntervalRef.current);
    }

    const interval = setInterval(async () => {
      if (connectionStatus === 'offline') {
        clearInterval(interval);
        return;
      }

      try {
        const res = await fetch(`/api/live/sync?last_index=${lastHeadIndexRef.current}`);
        const data = await res.json();

        if (data.reset) {
          dataBufferRef.current = [];
          lastHeadIndexRef.current = data.head_index;
        }

        if (data.signal && data.signal.length > 0) {
          const newSamples = data.signal.map((s: any) => Array.isArray(s) ? s[0] : s);
          dataBufferRef.current.push(...newSamples);
          lastHeadIndexRef.current = data.head_index;
          if (dataBufferRef.current.length > 10800) {
            dataBufferRef.current = dataBufferRef.current.slice(dataBufferRef.current.length - 10800);
          }
        }

        eventsRef.current = data.events || [];
        if (data.total_beats !== undefined) setBeatCount(data.total_beats);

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
          setLastEvent({
            text: lastEvt.class_name || lastEvt.class,
            isAbnormal,
            index: lastEvt.absolute_index
          });

          if (isAbnormal && lastEvt.absolute_index !== lastBeepIndexRef.current) {
            playBeep();
            lastBeepIndexRef.current = lastEvt.absolute_index;
          }
        }

      } catch (e) {
        console.error('Sync error:', e);
      }
    }, 100);

    pollingIntervalRef.current = interval;
  };

  const lastBeepIndexRef = useRef<number>(-1);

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

    ctx.fillStyle = '#0a0a0f';
    ctx.fillRect(0, 0, width, height);

    drawGrid(ctx, width, height);

    const data = dataBufferRef.current;
    if (!data || data.length === 0) return;

    const windowSize = 1440;
    const startIndex = Math.max(0, data.length - windowSize);
    const viewData = data.slice(startIndex);

    if (viewData.length < 2) return;

    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < viewData.length; i++) {
      if (viewData[i] < min) min = viewData[i];
      if (viewData[i] > max) max = viewData[i];
    }

    const range = max - min;
    const renderMin = min - (range * 0.1 || 0.5);
    const renderMax = max + (range * 0.1 || 0.5);
    const renderRange = renderMax - renderMin || 1;

    const stepX = width / (windowSize - 1);

    ctx.beginPath();
    ctx.strokeStyle = '#22c55e'; // emerald-500
    ctx.lineWidth = 2.5;
    ctx.lineJoin = 'round';
    ctx.shadowBlur = 10;
    ctx.shadowColor = 'rgba(34, 197, 94, 0.4)';

    for (let i = 0; i < viewData.length; i++) {
      const val = viewData[i];
      const normalized = (val - renderMin) / renderRange;
      const x = i * stepX;
      const y = height - (normalized * height);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

    const events = eventsRef.current;
    for (const evt of events) {
      if (evt.class === 'N') continue;

      const absIndex = evt.absolute_index;
      const diffFromHead = lastHeadIndexRef.current - absIndex;
      const bufferIdx = data.length - 1 - diffFromHead;
      const viewIdx = bufferIdx - startIndex;

      if (viewIdx >= 0 && viewIdx < viewData.length) {
        const x = viewIdx * stepX;
        const gradient = ctx.createLinearGradient(x, 0, x, height);
        gradient.addColorStop(0, 'rgba(239, 68, 68, 0)');
        gradient.addColorStop(0.5, 'rgba(239, 68, 68, 0.15)');
        gradient.addColorStop(1, 'rgba(239, 68, 68, 0)');

        ctx.fillStyle = gradient;
        ctx.fillRect(x - 20, 0, 40, height);

        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();

        ctx.fillStyle = '#ef4444';
        ctx.font = 'bold 14px Outfit';
        ctx.fillText(evt.class, x + 5, 25);
      }
    }
  };

  const drawGrid = (ctx: CanvasRenderingContext2D, width: number, height: number) => {
    ctx.strokeStyle = 'rgba(34, 197, 94, 0.05)';
    ctx.lineWidth = 1;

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

    ctx.strokeStyle = 'rgba(34, 197, 94, 0.1)';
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
    // Draw ECG paths
    ctx.beginPath();
    // ... paths logic ...
    // ctx.stroke();

    // 4. Scanning Line Effect (only if running)
    const scanX = (Date.now() / 10) % width;
    const scanGradient = ctx.createLinearGradient(scanX - 50, 0, scanX, 0);
    scanGradient.addColorStop(0, 'rgba(52, 211, 153, 0)');
    scanGradient.addColorStop(1, 'rgba(52, 211, 153, 0.15)');

    ctx.fillStyle = scanGradient;
    ctx.fillRect(scanX - 50, 0, 50, height);

    ctx.strokeStyle = 'rgba(52, 211, 153, 0.5)';
    ctx.beginPath();
    ctx.moveTo(scanX, 0);
    ctx.lineTo(scanX, height);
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
    gainNode.gain.value = 0.05;

    oscillator.start();
    oscillator.stop(audioContext.currentTime + 0.1);
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      canvas.width = canvas.offsetWidth;
      canvas.height = canvas.offsetHeight;
    }
  }, []);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-8 max-w-7xl mx-auto w-full items-start">
      {/* Controls Sidebar */}
      <aside className="lg:col-span-1 space-y-6">
        {/* Connection Tooltip Inspired Card */}
        <motion.div
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          whileHover={{ y: -5, transition: { duration: 0.2 } }}
        >
          <Card className="glass-card overflow-hidden shadow-premium relative">
            <div className={`h-1 w-full relative z-10 ${connectionStatus === 'offline' ? 'bg-slate-300' : 'bg-emerald-500 shadow-[0_0_10px_rgba(16,185,129,0.5)]'}`}></div>
            <CardHeader className="pb-4">
              <CardTitle className="text-xs font-bold uppercase tracking-widest text-slate-500 flex items-center gap-2">
                {connectionStatus === 'offline' ? (
                  <WifiOff className="w-4 h-4" />
                ) : (
                  <Wifi className="w-4 h-4 text-emerald-500" />
                )}
                System Connectivity
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              {!isRunning ? (
                <>
                  <Button
                    onClick={() => setShowSimModal(true)}
                    className="w-full relative group overflow-hidden bg-primary hover:bg-primary/95 text-white shadow-xl transition-all"
                  >
                    <div className="absolute inset-0 bg-gradient-to-r from-blue-600/20 to-indigo-600/20 opacity-0 group-hover:opacity-100 transition-opacity"></div>
                    <Database className="w-4 h-4 mr-2" />
                    Simulation Mode
                  </Button>
                  <Button
                    onClick={() => toast.info("Hardware monitoring mode requires active ECG leads.")}
                    variant="outline"
                    className="w-full border-slate-200 hover:bg-slate-50 hover:border-slate-300 transform transition-all active:scale-[0.98] group/hardware"
                  >
                    <div className="flex items-center justify-center w-full relative">
                      <Activity className="w-4 h-4 mr-2 group-hover/hardware:animate-pulse" />
                      Live Hardware
                      <div className="absolute right-0 w-1.5 h-1.5 rounded-full bg-slate-300 group-hover/hardware:bg-emerald-500 transition-colors"></div>
                    </div>
                  </Button>
                </>
              ) : (
                <Button
                  onClick={stopSession}
                  className="w-full bg-red-600 hover:bg-red-700 text-white shadow-lg shadow-red-200 animate-in fade-in zoom-in duration-300"
                >
                  <StopCircle className="w-4 h-4 mr-2" />
                  Terminate & Analyze
                </Button>
              )}
              <div className="flex justify-center">
                <Badge variant="outline" className={`px-4 py-1.5 rounded-full border-2 transition-all ${connectionStatus === 'simulation' ? 'border-primary/20 bg-primary/5 text-primary' : 'border-slate-200 bg-slate-50 text-slate-500'
                  }`}>
                  {connectionStatus === 'simulation' ? 'SIMULATION ACTIVE' : 'SYSTEM IDLE'}
                </Badge>
              </div>
            </CardContent>
          </Card>
        </motion.div>

        <div className="space-y-4">
          <motion.div whileHover={{ y: -5 }} className="group relative">
            <div className="absolute inset-x-0 bottom-0 h-1 bg-gradient-to-r from-red-500 to-pink-500 opacity-20 group-hover:opacity-60 transition-opacity rounded-full blur-sm"></div>
            <Card className="glass-card bg-gradient-to-br from-white to-slate-50 relative overflow-hidden group-hover:shadow-2xl transition-all duration-500">
              <div className="absolute top-0 right-0 w-20 h-20 bg-red-500/5 rounded-full blur-2xl -mr-10 -mt-10"></div>
              <CardHeader className="pb-2">
                <CardTitle className="text-[10px] font-black uppercase tracking-widest text-slate-400">Heart Rate</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="flex items-baseline justify-between gap-2">
                  <div className="flex items-baseline gap-1">
                    <motion.span
                      key={bpmValue}
                      initial={{ scale: 1.2, color: '#ef4444' }}
                      animate={{ scale: 1, color: 'inherit' }}
                      className="text-5xl font-black font-mono tracking-tighter text-slate-800"
                    >
                      {bpmValue}
                    </motion.span>
                    <span className="text-sm font-bold text-slate-400">BPM</span>
                  </div>
                  <div className="flex flex-col items-end gap-1">
                    <div className={`flex items-center gap-1.5 px-2 py-0.5 rounded-full border text-[9px] font-black uppercase tracking-widest transition-all duration-500 ${!isRunning ? 'border-slate-200 bg-slate-50 text-slate-400' :
                        bpmValue === '--' ? 'border-blue-200 bg-blue-50 text-blue-500 animate-pulse' :
                          'border-emerald-200 bg-emerald-50 text-emerald-600 shadow-[0_0_8px_rgba(16,185,129,0.2)]'
                      }`}>
                      <div className={`w-1 h-1 rounded-full ${isRunning ? 'animate-ping' : ''} ${bpmValue === '--' ? 'bg-blue-500' : 'bg-emerald-500'}`}></div>
                      {!isRunning ? 'OFFLINE' : bpmValue === '--' ? 'SYNCING' : 'STABLE'}
                    </div>
                    {isRunning && bpmValue !== '--' && (
                      <div className="flex gap-0.5 items-center">
                        <span className="text-[8px] font-bold text-slate-400">SIGNAL QUALITY:</span>
                        <div className="flex gap-[1px]">
                          {[1, 2, 3, 4].map(i => (
                            <motion.div
                              key={i}
                              animate={{
                                height: [2, Math.random() * 6 + 4, 2],
                                opacity: [0.3, 1, 0.3]
                              }}
                              transition={{ repeat: Infinity, duration: 1 + Math.random(), delay: i * 0.2 }}
                              className="w-[2px] bg-emerald-400 rounded-full"
                            />
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
                <div className="mt-4 h-1.5 w-full bg-slate-100 rounded-full overflow-hidden p-[1px]">
                  <motion.div
                    animate={{ width: bpmValue === '--' ? 0 : `${Math.min(100, (parseInt(bpmValue) / 200) * 100)}%` }}
                    className={`h-full rounded-full transition-all duration-1000 ${parseInt(bpmValue) > 100 || parseInt(bpmValue) < 60 ? 'bg-red-500 shadow-[0_0_8px_rgba(239,68,68,0.5)]' : 'bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.5)]'}`}
                  />
                </div>
              </CardContent>
            </Card>

          </motion.div>

          <motion.div whileHover={{ y: -5 }} className="group relative">
            <div className="absolute inset-x-0 bottom-0 h-1 bg-gradient-to-r from-blue-500 to-indigo-500 opacity-20 group-hover:opacity-60 transition-opacity rounded-full blur-sm"></div>
            <Card className="glass-card relative overflow-hidden group-hover:shadow-2xl transition-all duration-500 group-hover:border-blue-200">
              <div className="absolute top-0 right-0 w-16 h-16 bg-blue-500/5 rounded-full blur-2xl -mr-8 -mt-8"></div>
              <div className="absolute top-4 right-4 text-blue-500/10">
                <Database className="w-8 h-8" />
              </div>
              <CardHeader className="pb-2">
                <CardTitle className="text-[10px] font-black uppercase tracking-widest text-slate-400">Global Captures</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-4xl font-black font-mono text-slate-800 tracking-tight flex items-center gap-2">
                  <span>{beatCount.toLocaleString()}</span>
                  <div className="h-4 w-1 bg-blue-500/20 rounded-full"></div>
                </div>
                <div className="flex items-center gap-2 mt-2">
                  <div className="flex gap-0.5">
                    {[...Array(5)].map((_, i) => (
                      <div key={i} className={`h-1 w-3 rounded-full ${i < 3 ? 'bg-blue-400' : 'bg-slate-100'}`}></div>
                    ))}
                  </div>
                  <span className="text-[9px] font-black text-slate-400 uppercase tracking-widest">Buffer Integrity</span>
                </div>
              </CardContent>
            </Card>
          </motion.div>
        </div>
      </aside>

      {/* ECG Visualization */}
      <section className="lg:col-span-3 h-[600px]">
        <Card className="h-full glass-card flex flex-col overflow-hidden border-0 shadow-premium relative">
          <div className="absolute inset-0 bg-gradient-to-b from-white/[0.08] to-transparent pointer-events-none"></div>
          <CardHeader className="bg-white/50 backdrop-blur-md border-b border-white/20 relative z-10">
            <div className="flex items-center justify-between">
              <div>
                <CardTitle className="text-xl font-black text-slate-800 flex items-center gap-3">
                  <div className="p-2 bg-red-100 rounded-lg text-red-600">
                    <Heart className="w-5 h-5 fill-current" />
                  </div>
                  Live Monitoring Lead II
                </CardTitle>
                <CardDescription className="font-medium text-slate-500">Real-time cardiac waveform analysis</CardDescription>
              </div>
              <div className="flex items-center gap-4">
                <div className="flex items-center gap-2 px-3 py-1.5 bg-slate-100 rounded-full">
                  <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
                  <span className="text-[10px] font-bold text-slate-600 uppercase tracking-wider">System Live</span>
                </div>
              </div>
            </div>
          </CardHeader>

          <CardContent className="flex-1 p-0 relative bg-[#0a0a0f]">
            <canvas
              ref={canvasRef}
              className="w-full h-full"
              style={{ imageRendering: 'auto' }}
            />
            {!isRunning && (
              <div className="absolute inset-0 flex items-center justify-center bg-[#0a0a0f]/80 backdrop-blur-xl">
                <div className="text-center">
                  <motion.div
                    className="relative w-40 h-40 mx-auto mb-8"
                  >
                    {/* Holographic Heart Effect */}
                    <motion.div
                      animate={{
                        scale: [1, 1.15, 1],
                        opacity: [0.3, 0.6, 0.3],
                        rotate: [0, 5, -5, 0]
                      }}
                      transition={{ repeat: Infinity, duration: 2, ease: "easeInOut" }}
                      className="absolute inset-0 bg-red-500/20 rounded-full blur-3xl"
                    />
                    <motion.div
                      initial={{ pathLength: 0, opacity: 0 }}
                      animate={{ pathLength: 1, opacity: 1 }}
                      transition={{ duration: 2, repeat: Infinity, repeatType: "reverse" }}
                      className="relative z-10 w-full h-full flex items-center justify-center"
                    >
                      <Heart className="w-20 h-20 text-red-500 fill-red-500/20 drop-shadow-[0_0_15px_rgba(239,68,68,0.5)]" strokeWidth={1.5} />
                    </motion.div>

                    {/* Orbital Neural Dots */}
                    {[0, 72, 144, 216, 288].map((angle, i) => (
                      <motion.div
                        key={i}
                        style={{
                          rotate: angle,
                          position: 'absolute',
                          inset: 0,
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center'
                        }}
                        animate={{
                          rotate: angle + 360,
                        }}
                        transition={{
                          rotate: { duration: 12, repeat: Infinity, ease: "linear" },
                        }}
                      >
                        <motion.div
                          animate={{
                            scale: [1, 1.4, 1],
                            opacity: [0.4, 0.8, 0.4]
                          }}
                          transition={{
                            duration: 2,
                            repeat: Infinity,
                            delay: i * 0.4
                          }}
                          className="w-1.5 h-1.5 bg-emerald-400 rounded-full shadow-[0_0_12px_rgba(52,211,153,0.9)]"
                          style={{
                            x: 60 // Closer to the heart
                          }}
                        />
                      </motion.div>
                    ))}
                  </motion.div>

                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.5 }}
                  >
                    <h3 className="text-2xl font-black text-white mb-3 tracking-tight">System Ready</h3>
                    <div className="flex items-center justify-center gap-3 mb-4">
                      <span className="h-[1px] w-8 bg-white/20"></span>
                      <p className="text-emerald-400 text-[10px] font-black uppercase tracking-[0.3em]">Neural Link Established</p>
                      <span className="h-[1px] w-8 bg-white/20"></span>
                    </div>
                    <p className="text-slate-500 text-sm font-medium max-w-[280px] mx-auto leading-relaxed">
                      Awaiting pulse signal synchronization from device or simulation cluster.
                    </p>
                  </motion.div>
                </div>
              </div>
            )}

            {/* Status Overlays */}
            <div className="absolute bottom-6 right-6 flex flex-col gap-3">
              <AnimatePresence>
                {lastEvent.isAbnormal && (
                  <motion.div
                    initial={{ opacity: 0, scale: 0.8, x: 20 }}
                    animate={{ opacity: 1, scale: 1, x: 0 }}
                    exit={{ opacity: 0, scale: 0.8 }}
                    className="bg-red-500 text-white px-4 py-2 rounded-xl shadow-2xl flex items-center gap-2 border border-red-400"
                  >
                    <AlertCircle className="w-4 h-4" />
                    <span className="font-black text-sm uppercase tracking-tighter">Arrhythmia Detected</span>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </CardContent>

          <CardFooter className="bg-white/50 border-t border-white/20 p-6 flex justify-between items-center">
            <div className="flex items-center gap-4">
              <div className="flex flex-col">
                <span className="text-[10px] font-black uppercase text-slate-400 tracking-widest">Latest Classification</span>
                <motion.div
                  key={lastEvent.text}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className={`text-2xl font-black ${lastEvent.isAbnormal ? 'text-red-600' : 'text-emerald-600'}`}
                >
                  {lastEvent.text}
                </motion.div>
              </div>
            </div>

            <div className="flex gap-2">
              {['Normal', 'SVEB', 'Fusion', 'Ventricular', 'Paced'].map((label) => (
                <div key={label} className="flex items-center gap-1.5 px-3 py-1 bg-slate-100 rounded-lg">
                  <div className={`w-1.5 h-1.5 rounded-full ${label === 'Normal' ? 'bg-emerald-500' : 'bg-red-500'}`}></div>
                  <span className="text-[10px] font-bold text-slate-500 uppercase">{label}</span>
                </div>
              ))}
            </div>
          </CardFooter>
        </Card>
      </section>

      {/* Improved Simulation Modal */}
      <Dialog open={showSimModal} onOpenChange={setShowSimModal}>
        <DialogContent className="glass shadow-2xl border-white/30 max-w-md overflow-hidden p-0">
          <div className="bg-primary p-8 text-white relative">
            <div className="absolute top-0 right-0 p-8 opacity-10">
              <Database className="w-24 h-24" />
            </div>
            <DialogTitle className="text-2xl font-black tracking-tight mb-2">Configure Simulation</DialogTitle>
            <DialogDescription className="text-white/70 font-medium">
              Select a dataset record from the MIT-BIH database to simulate real-world cardiac signals.
            </DialogDescription>
          </div>
          <div className="p-8 space-y-6 bg-white dark:bg-slate-900 text-foreground">
            <div className="space-y-3">
              <Label htmlFor="recordId" className="text-xs font-black uppercase tracking-widest text-slate-400">Dataset Record ID</Label>
              <div className="relative group">
                <Input
                  id="recordId"
                  value={recordId}
                  onChange={(e) => setRecordId(e.target.value)}
                  placeholder="Record (e.g., 100, 108, 201)"
                  className="pl-4 h-12 bg-slate-50 border-slate-200 focus:ring-primary/20 transition-all text-lg font-bold font-mono"
                />
              </div>
              <p className="text-[10px] text-slate-500 font-medium">Available records include common cases like 100 (Normal), 108 (PVC), 200 (V-Tach).</p>
            </div>

            <div className="flex gap-3 pt-2">
              <Button variant="ghost" onClick={() => setShowSimModal(false)} className="flex-1 font-bold">
                Cancel
              </Button>
              <Button
                onClick={() => {
                  startSimulationSession(recordId);
                  setShowSimModal(false);
                }}
                className="flex-[2] bg-primary text-white font-bold h-12 shadow-xl hover:scale-[1.02] active:scale-95 transition-all"
              >
                Initialize Session
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </div >
  );
}
