import { useState } from 'react';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './components/ui/tabs';
import LiveMonitor from './components/LiveMonitor';
import ReportAnalysis from './components/ReportAnalysis';
import { Activity } from 'lucide-react';
import { Toaster } from './components/ui/sonner';

export default function App() {
  const [activeTab, setActiveTab] = useState('monitor');

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-blue-50 to-slate-100">
      <Toaster position="top-right" />
      {/* Enhanced Navbar */}
      <nav className="bg-white/80 backdrop-blur-lg border-b border-slate-200 sticky top-0 z-50 shadow-sm">
        <div className="max-w-7xl mx-auto px-6 py-4">
          <div className="flex items-center justify-between">
            {/* Brand */}
            <div className="flex items-center gap-3">
              <div className="relative">
                <div className="absolute inset-0 bg-gradient-to-r from-red-500 to-pink-500 rounded-xl blur-md opacity-50"></div>
                <div className="relative bg-gradient-to-br from-red-500 to-pink-600 p-2.5 rounded-xl shadow-lg">
                  <Activity className="w-6 h-6 text-white" strokeWidth={2.5} />
                </div>
              </div>
              <div>
                <h1 className="text-xl font-bold bg-gradient-to-r from-slate-800 to-slate-600 bg-clip-text text-transparent">
                  CardioGuard AI
                </h1>
                <p className="text-xs text-slate-500 font-medium">Advanced ECG Monitoring</p>
              </div>
            </div>

            {/* Navigation Tabs */}
            <Tabs value={activeTab} onValueChange={setActiveTab} className="w-auto">
              <TabsList className="bg-slate-100/80 backdrop-blur p-1">
                <TabsTrigger
                  value="monitor"
                  className="data-[state=active]:bg-white data-[state=active]:shadow-md"
                >
                  Live Monitor
                </TabsTrigger>
                <TabsTrigger
                  value="report"
                  className="data-[state=active]:bg-white data-[state=active]:shadow-md"
                >
                  Report & Analysis
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <div className="max-w-7xl mx-auto px-6 py-6">
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsContent value="monitor" className="mt-0">
            <LiveMonitor onSwitchTab={setActiveTab} />
          </TabsContent>
          <TabsContent value="report" className="mt-0">
            <ReportAnalysis />
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}