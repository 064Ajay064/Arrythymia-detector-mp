import { useState } from 'react';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './components/ui/tabs';
import LiveMonitor from './components/LiveMonitor';
import ReportAnalysis from './components/ReportAnalysis';
import { Toaster } from './components/ui/sonner';
import { motion, AnimatePresence, useMotionValue, useSpring, useTransform } from 'motion/react';
import { 
  Heart, 
  Activity, 
  ShieldCheck, 
  Stethoscope
} from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('monitor');

  // Mouse tracking for global interactivity
  const mouseX = useMotionValue(0);
  const mouseY = useMotionValue(0);

  const springConfig = { damping: 25, stiffness: 150 };
  const dx = useSpring(mouseX, springConfig);
  const dy = useSpring(mouseY, springConfig);

  const handleMouseMove = (e: React.MouseEvent) => {
    const { clientX, clientY } = e;
    mouseX.set(clientX);
    mouseY.set(clientY);
  };

  const rotateX = useTransform(dy, [0, 1000], [2, -2]);
  const rotateY = useTransform(dx, [0, 1500], [-2, 2]);

  return (
    <motion.div 
      onMouseMove={handleMouseMove}
      className="h-screen flex flex-col bg-background relative overflow-hidden perspective-1000"
    >
      {/* Background Matrix Grid Layer */}
      <div className="absolute inset-0 z-0 pointer-events-none medical-grid"></div>
      {/* Bio-Scanning Ray */}
      <div className="scanning-ray"></div>
      
      {/* Grid Data Nodes - Horizontal */}
      <div className="absolute inset-0 z-0 pointer-events-none overflow-hidden opacity-40">
        <div className="data-node-h" style={{ top: '20%', animationDelay: '0s' }}></div>
        <div className="data-node-h" style={{ top: '40%', animationDelay: '5s' }}></div>
        <div className="data-node-h" style={{ top: '60%', animationDelay: '2s' }}></div>
        <div className="data-node-h" style={{ top: '80%', animationDelay: '8s' }}></div>
      </div>

      {/* Grid Data Nodes - Vertical */}
      <div className="absolute inset-0 z-0 pointer-events-none overflow-hidden opacity-40">
        <div className="data-node-v" style={{ left: '15%', animationDelay: '3s' }}></div>
        <div className="data-node-v" style={{ left: '35%', animationDelay: '10s' }}></div>
        <div className="data-node-v" style={{ left: '55%', animationDelay: '1s' }}></div>
        <div className="data-node-v" style={{ left: '75%', animationDelay: '6s' }}></div>
        <div className="data-node-v" style={{ left: '95%', animationDelay: '12s' }}></div>
      </div>

      {/* Grid Intersection Glows */}
      <div className="absolute inset-0 z-0 pointer-events-none overflow-hidden opacity-50">
        {[...Array(6)].map((_, i) => (
          <div 
            key={i} 
            className="absolute animate-grid-intersection w-1 h-1 bg-blue-400 rounded-full"
            style={{ 
              top: `${(i % 3 + 1) * 25}%`, 
              left: `${(i % 2 + 1) * 33}%`, 
              animationDelay: `${i * 0.7}s` 
            }}
          ></div>
        ))}
      </div>

      {/* Ambient Bio-Signals (Outer Background Waves) */}
      <div className="absolute inset-0 z-0 pointer-events-none overflow-hidden opacity-[0.35]">
        <div className="absolute top-[30%] left-0 w-full h-32 animate-signal-flow" style={{ animationDelay: '0s' }}>
          <svg width="2000" height="100" viewBox="0 0 2000 100" fill="none" xmlns="http://www.w3.org/2000/svg" className="w-[200vw] h-full stroke-blue-700" strokeWidth="2.5">
            <path d="M0 50 L100 50 L110 30 L120 70 L130 50 L200 50 L210 10 L220 90 L230 50 L300 50 L310 40 L320 60 L330 50 L400 50 L410 20 L420 80 L430 50 L500 50 L600 50 L610 30 L620 70 L630 50 L700 50 L710 10 L720 90 L730 50 L800 50 L810 40 L820 60 L830 50 L900 50 L1000 50 L1100 50 L1110 30 L1120 70 L1130 50 L1200 50 L1210 10 L1220 90 L1230 50 L1300 50 L1400 50 L1500 50 L1510 30 L1520 70 L1530 50 L1600 50 L1700 50 L1800 50 L1810 10 L1820 90 L1830 50 L1900 50 L2000 50" />
          </svg>
        </div>
        <div className="absolute top-[58%] left-0 w-full h-32 animate-signal-flow" style={{ animationDelay: '0s' }}>
          <svg width="2000" height="100" viewBox="0 0 2000 100" fill="none" xmlns="http://www.w3.org/2000/svg" className="w-[200vw] h-full stroke-indigo-700" strokeWidth="2.5">
            <path d="M0 50 L50 50 L60 20 L70 80 L80 50 L150 50 L160 5 L170 95 L180 50 L250 50 L350 50 L360 20 L370 80 L380 50 L450 50 L550 50 L560 5 L570 95 L580 50 L650 50 L750 50 L760 20 L770 80 L780 50 L850 50 L950 50 L960 5 L970 95 L980 50 L1050 50 L1150 50 L1160 20 L1170 80 L1180 50 L1250 50 L1350 50 L1360 5 L1370 95 L1380 50 L1450 50 L1550 50 L1560 20 L1570 80 L1580 50 L1650 50 L1750 50 L1760 5 L1770 95 L1780 50 L1850 50 L1950 50 L2000 50" />
          </svg>
        </div>
        <div className="absolute top-[85%] left-0 w-full h-32 animate-signal-flow" style={{ animationDelay: '0s' }}>
          <svg width="2000" height="100" viewBox="0 0 2000 100" fill="none" xmlns="http://www.w3.org/2000/svg" className="w-[200vw] h-full stroke-blue-700" strokeWidth="2.5">
            <path d="M0 50 L120 50 L130 15 L140 85 L150 50 L250 50 L260 35 L270 65 L280 50 L350 50 L360 10 L370 90 L380 50 L450 50 L550 50 L560 40 L570 60 L580 50 L650 50 L750 50 L760 25 L770 75 L780 50 L850 50 L950 50 L960 5 L970 95 L980 50 L1050 50 L1150 50 L1160 30 L1170 70 L1180 50 L1250 50 L1350 50 L1360 15 L1370 85 L1380 50 L1450 50 L1550 50 L1560 10 L1570 90 L1580 50 L1650 50 L1750 50 L1760 40 L1770 60 L1780 50 L1850 50 L1950 50 L2000 50" />
          </svg>
        </div>
      </div>

      {/* Mild Running Waveforms (Background Integration) */}
      <div className="absolute inset-0 z-0 pointer-events-none overflow-hidden h-full flex flex-col justify-around">
        {[1, 2, 3, 4].map((i) => (
          <div 
            key={i} 
            className="w-full h-64 animate-waveform-flow opacity-[0.5]" 
            style={{ animationDelay: `${i * 6}s`, marginTop: `${(i-1) * 8}vh` }}
          >
            <svg width="2000" height="100" viewBox="0 0 2000 100" fill="none" className="w-[400vw] h-full stroke-blue-500/45" strokeWidth="1.2">
              <path d="M0 50 C 100 50, 150 20, 200 50 C 250 80, 300 50, 400 50 C 450 50, 470 20, 500 50 C 530 80, 550 50, 600 50 C 700 50, 750 10, 800 50 C 850 90, 900 50, 1000 50 C 1100 50, 1150 40, 1200 50 C 1250 60, 1300 50, 1400 50 C 1450 50, 1470 10, 1500 50 C 1530 90, 1550 50, 1600 50 C 1700 50, 1800 50, 2000 50" />
            </svg>
          </div>
        ))}
      </div>

      {/* Background Texture Overlay */}
      <div className="absolute inset-0 opacity-[0.015] pointer-events-none z-0 bg-[url('https://www.transparenttextures.com/patterns/carbon-fibre.png')]"></div>

      {/* Medical Watermarks */}
      <div className="absolute top-[10%] left-[5%] text-[300px] medical-watermark rotating-slowly">
        <Stethoscope className="w-full h-full" />
      </div>
      <div className="absolute bottom-[5%] right-[2%] text-[400px] medical-watermark">
        <Activity className="w-full h-full" />
      </div>
      <div className="absolute top-[40%] right-[15%] text-[200px] medical-watermark">
        <ShieldCheck className="w-full h-full" />
      </div>

      {/* Neural Data Pulse Lines */}
      <div className="absolute inset-0 z-0 pointer-events-none overflow-hidden opacity-30">
        <div className="absolute left-[20%] top-0 w-[1px] h-40 bg-gradient-to-b from-transparent via-blue-500 to-transparent animate-neural-pulse" style={{ animationDelay: '1s' }}></div>
        <div className="absolute left-[50%] top-0 w-[1px] h-60 bg-gradient-to-b from-transparent via-indigo-500 to-transparent animate-neural-pulse" style={{ animationDelay: '4s' }}></div>
        <div className="absolute left-[80%] top-0 w-[1px] h-40 bg-gradient-to-b from-transparent via-emerald-500 to-transparent animate-neural-pulse" style={{ animationDelay: '7s' }}></div>
      </div>

      {/* Interactive Mouse Glow with Ambient Pulse */}
      <motion.div
        className="pointer-events-none absolute inset-0 z-0 transition-opacity duration-300"
        animate={{ opacity: [0.4, 0.6, 0.4] }}
        transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}
        style={{
          background: useTransform(
            [dx, dy],
            ([x, y]: number[]) => `radial-gradient(700px circle at ${x}px ${y}px, rgba(37, 99, 235, 0.15), transparent)`
          ),
        }}
      />

      {/* Layered Mesh Gradients with Autonomous Drift */}
      <div className="absolute top-[-10%] left-[-10%] w-[50%] h-[50%] bg-blue-400/15 rounded-full blur-[120px] pointer-events-none animate-ambient-drift"></div>
      <div className="absolute bottom-[-10%] right-[-10%] w-[50%] h-[50%] bg-red-400/15 rounded-full blur-[120px] pointer-events-none animate-ambient-drift" style={{ animationDelay: '-5s' }}></div>
      <div className="absolute top-[20%] right-[10%] w-[30%] h-[30%] bg-indigo-500/10 rounded-full blur-[100px] pointer-events-none animate-ambient-drift" style={{ animationDelay: '-12s' }}></div>
      <div className="absolute bottom-[30%] left-[20%] w-[30%] h-[30%] bg-emerald-500/10 rounded-full blur-[100px] pointer-events-none animate-ambient-drift" style={{ animationDelay: '-18s' }}></div>

      {/* Floating Interactive Particles */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none opacity-[0.14]">
        {[...Array(12)].map((_, i) => (
          <motion.div
            key={i}
            className="absolute text-slate-400"
            initial={{ 
              x: Math.random() * window.innerWidth, 
              y: Math.random() * window.innerHeight,
              opacity: 0 
            }}
            animate={{ 
              x: [null, Math.random() * window.innerWidth],
              y: [null, Math.random() * window.innerHeight],
              opacity: [0, 0.4, 0],
              rotate: [0, 360]
            }}
            transition={{ 
              duration: 25 + Math.random() * 20, 
              repeat: Infinity, 
              ease: "linear",
              delay: Math.random() * 10 
            }}
            style={{
              x: useTransform(dx, (v: number) => (v * (0.01 + Math.random() * 0.02))),
              y: useTransform(dy, (v: number) => (v * (0.01 + Math.random() * 0.02))),
            }}
          >
            {i % 4 === 0 ? <Heart size={14 + i} fill="currentColor" className="opacity-40" /> : 
             i % 4 === 1 ? <Activity size={12 + i} /> :
             i % 4 === 2 ? <ShieldCheck size={16 + i} /> :
             <Stethoscope size={14 + i} />}
          </motion.div>
        ))}
      </div>

      <Toaster position="top-right" expand={false} richColors />
      <Tabs 
        value={activeTab} 
        onValueChange={setActiveTab} 
        style={{ rotateX, rotateY, transformStyle: 'preserve-3d' }}
        className="flex-1 flex flex-col relative z-10 overflow-hidden transition-transform duration-500"
      >
        {/* Enhanced Navbar */}
        <nav className="glass sticky top-0 z-50 border-b border-white/20 shadow-sm flex-shrink-0">
          <div className="max-w-7xl mx-auto px-6 py-4">
            <div className="flex items-center justify-between">
              {/* Brand */}
              <motion.div 
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                className="flex items-center gap-3"
              >
                <div className="relative group">
                  <div className="absolute inset-0 bg-gradient-to-r from-red-500 to-pink-500 rounded-xl blur-md opacity-40 group-hover:opacity-60 transition-opacity"></div>
                  <div className="relative bg-gradient-to-br from-red-500 to-pink-600 p-2.5 rounded-xl shadow-lg transform group-hover:scale-105 transition-transform">
                    <Activity className="w-6 h-6 text-white" strokeWidth={2.5} />
                  </div>
                </div>
                <div>
                  <h1 className="text-2xl font-black bg-gradient-to-r from-slate-950 via-slate-800 to-slate-900 bg-clip-text text-transparent tracking-[-0.03em]">
                    CardioGuard <span className="text-blue-600 font-black">AI</span>
                  </h1>
                  <p className="text-[10px] text-blue-500/80 font-black text-clinical opacity-80">Precision Biosignal Intelligence</p>
                </div>
              </motion.div>

              {/* Navigation Tabs */}
              <TabsList className="bg-slate-200/50 dark:bg-slate-800/50 backdrop-blur-md p-1 rounded-xl">
                  <TabsTrigger
                    value="monitor"
                    className="rounded-lg px-8 py-2.5 text-sm font-black transition-all data-[state=active]:bg-white data-[state=active]:text-blue-600 data-[state=active]:shadow-premium border border-transparent data-[state=active]:border-slate-200/50"
                  >
                    LIVE MONITORING
                  </TabsTrigger>
                  <TabsTrigger
                    value="report"
                    className="rounded-lg px-8 py-2.5 text-sm font-black transition-all data-[state=active]:bg-white data-[state=active]:text-blue-600 data-[state=active]:shadow-premium border border-transparent data-[state=active]:border-slate-200/50"
                  >
                    ANALYTICS & REPORTS
                  </TabsTrigger>
              </TabsList>
            </div>
          </div>
        </nav>

        {/* Main Content with Animated Transitions */}
        <main className="flex-1 overflow-y-auto px-6 py-8 custom-scrollbar">
          <AnimatePresence mode="wait">
            <motion.div
              key={activeTab}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.3, ease: 'easeOut' }}
            >
              <TabsContent value="monitor" className="mt-0 outline-none">
                <LiveMonitor onSwitchTab={setActiveTab} />
              </TabsContent>
              <TabsContent value="report" className="mt-0 outline-none">
                <ReportAnalysis onSwitchTab={setActiveTab} />
              </TabsContent>
            </motion.div>
          </AnimatePresence>
        </main>
      </Tabs>
      
      {/* Glass Floor Reflection */}
      <div className="glass-floor"></div>
    </motion.div>
  );
}