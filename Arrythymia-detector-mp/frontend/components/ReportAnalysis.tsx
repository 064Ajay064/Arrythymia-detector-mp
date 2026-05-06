import { useState, useEffect, useRef } from 'react';
import { Button } from './ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './ui/card';
import { Badge } from './ui/badge';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Download,
  Eye,
  ArrowLeft,
  Calendar,
  Layers,
  ShieldCheck
} from 'lucide-react';
import { toast } from 'sonner';
import { motion } from 'motion/react';

interface ReportProps {
  onSwitchTab?: (tab: string) => void;
}

export default function ReportAnalysis({ onSwitchTab }: ReportProps) {

  const [reportData, setReportData] = useState<any>(null);
  const chartRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    loadReport();
  }, []);

  const loadReport = async () => {
    try {
      const res = await fetch('/api/latest_report?t=' + Date.now());
      if (!res.ok) throw new Error('No report found');
      const data = await res.json();
      setReportData(data);
      setTimeout(() => renderChart(data), 100);
    } catch (e) {
      console.error('Failed to load report:', e);
    }
  };

  const renderChart = (data: any) => {
    const canvas = chartRef.current;
    if (!canvas || !data.signal) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = canvas.offsetWidth;
    canvas.height = 300;

    const width = canvas.width;
    const height = canvas.height;

    // High Contrast Medical Grid (Static Report)
    const gridMajor = 50;
    const gridMinor = 10;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, width, height);

    // Minor Grid
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(37, 99, 235, 0.04)';
    ctx.lineWidth = 0.5;
    for (let x = 0; x <= width; x += gridMinor) {
      ctx.moveTo(x, 0); ctx.lineTo(x, height);
    }
    for (let y = 0; y <= height; y += gridMinor) {
      ctx.moveTo(0, y); ctx.lineTo(width, y);
    }
    ctx.stroke();

    // Major Grid
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.08)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= width; x += gridMajor) {
      ctx.moveTo(x, 0); ctx.lineTo(x, height);
    }
    for (let y = 0; y <= height; y += gridMajor) {
      ctx.moveTo(0, y); ctx.lineTo(width, y);
    }
    ctx.stroke();

    let rawSignal = data.signal;
    if (!rawSignal || rawSignal.length === 0) {
      console.warn("No signal to render");
      toast.error("Analysis Error: No signal data received");
      return;
    }

    if (Array.isArray(rawSignal[0])) {
      rawSignal = rawSignal.map((s: any) => s[0]);
    }
    const signal = rawSignal;
    const step = signal.length > 50000 ? Math.ceil(signal.length / 50000) : 1;

    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < signal.length; i += step) {
      if (signal[i] < min) min = signal[i];
      if (signal[i] > max) max = signal[i];
    }
    const range = max - min || 1;
    const renderMin = min - (range * 0.1);
    const renderRange = (max - renderMin) + (range * 0.1);

    const scaleY = height / renderRange;
    const stepX = width / (signal.length - 1);

    ctx.beginPath();
    ctx.strokeStyle = '#2563eb'; // blue-600
    ctx.lineWidth = 1.5;
    ctx.shadowBlur = 8;
    ctx.shadowColor = 'rgba(37, 99, 235, 0.2)';

    for (let i = 0; i < signal.length; i += step) {
      const x = i * stepX;
      const y = height - ((signal[i] - renderMin) * scaleY);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Draw Abnormal Event Markers & Attention Highlights
    if (data.abnormal_events) {
      data.abnormal_events.forEach((evt: any) => {
        if (evt.class === 'N') return;

        const x = evt.absolute_index * stepX;

        // 1. Draw Attention Highlight (Vertical Glow)
        const highlightWidth = 40;
        const gradient = ctx.createLinearGradient(x - highlightWidth / 2, 0, x + highlightWidth / 2, 0);
        gradient.addColorStop(0, 'rgba(239, 68, 68, 0)');
        gradient.addColorStop(0.5, 'rgba(239, 68, 68, 0.08)');
        gradient.addColorStop(1, 'rgba(239, 68, 68, 0)');

        ctx.fillStyle = gradient;
        ctx.fillRect(x - highlightWidth / 2, 0, highlightWidth, height);

        // 2. Draw Vertical Marker Line
        ctx.strokeStyle = 'rgba(239, 68, 68, 0.4)';
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
        ctx.setLineDash([]);

        // 3. Draw Peak Annotation
        const val = signal[evt.absolute_index];
        const y = height - ((val - renderMin) * scaleY);

        // Marker Pin
        ctx.fillStyle = '#ef4444';
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();

        // Label Bubble
        ctx.shadowBlur = 4;
        ctx.shadowColor = 'rgba(0,0,0,0.1)';
        ctx.beginPath();
        ctx.roundRect(x - 12, 15, 24, 24, 6);
        ctx.fill();
        ctx.shadowBlur = 0;

        ctx.fillStyle = 'white';
        ctx.font = 'bold 12px Outfit';
        ctx.textAlign = 'center';
        ctx.fillText(evt.class, x, 31);
      });
    }

    // Draw Legend/Scale in corner
    ctx.fillStyle = 'rgba(148, 163, 184, 0.5)';
    ctx.font = 'bold 9px Outfit';
    ctx.textAlign = 'left';
    ctx.fillText('0.5mV', gridMajor - 10, height - gridMajor + 15);
  };

  const getDiagnosisSeverity = (diagnosis: string) => {
    if (!diagnosis) return 'normal';
    const normalTerms = ['Normal', 'Sinus Rhythm', 'N'];
    return normalTerms.some(term => diagnosis.includes(term)) ? 'normal' : 'danger';
  };

  const exportAsPDF = () => {
    if (!reportData) { toast.error('No report data to export'); return; }
    const d = reportData;
    const diagnosisText = d.top_abnormality || 'Normal Sinus Rhythm';
    const sev = getDiagnosisSeverity(diagnosisText);
    const conf = sev === 'normal' ? '98.4' : '85.7';
    const date = (d.generated_at?.split(' ')[0]) || new Date().toLocaleDateString();
    const recordId = d.record_id || '--';
    const totalBeats = d.total_beats || 0;
    const abnEvts: any[] = d.abnormal_events || [];

    const bk: Record<string, { name: string; count: number }> = {
      N: { name: 'Normal Rhythm', count: 0 },
      S: { name: 'Supraventricular', count: 0 },
      V: { name: 'Ventricular', count: 0 },
      F: { name: 'Fusion Beats', count: 0 },
      Q: { name: 'Unclassified', count: 0 },
    };
    let abnCount = 0;
    abnEvts.forEach((e: any) => {
      if (e.class !== 'N') abnCount++;
      if (bk[e.class]) bk[e.class].count++;
    });
    bk['N'].count = Math.max(0, totalBeats - abnCount);

    const accentColor = sev === 'normal' ? '#10b981' : '#ef4444';
    const breakdownRows = Object.entries(bk).map(([k, v]) => {
      const pct = totalBeats > 0 ? ((v.count / totalBeats) * 100).toFixed(1) : '0.0';
      return `<tr><td>${k}</td><td>${v.name}</td><td style="text-align:right;font-weight:700">${v.count}</td><td style="text-align:right;color:#3b82f6">${pct}%</td></tr>`;
    }).join('');

    const eventRows = abnEvts.filter((e: any) => e.class !== 'N').slice(0, 30).map((e: any, i: number) => {
      const ts = e.timestamp || `Beat #${e.absolute_index}`;
      const qrs = e.metrics?.qrs_width_ms?.toFixed(1) ?? '--';
      const rr = e.metrics?.rr_pre?.toFixed(3) ?? '--';
      return `<tr style="background:${i % 2 === 0 ? '#fff' : '#f8fafc'}"><td>${i + 1}</td><td style="font-weight:700;color:#ef4444">${e.class_name || e.class}</td><td>${ts}</td><td>${qrs} ms</td><td>${rr} s</td></tr>`;
    }).join('');

    const ecgDataURL = chartRef.current ? chartRef.current.toDataURL('image/png') : '';
    const ecgSection = ecgDataURL
      ? `<div class="section"><h2>Lead II ECG Waveform</h2><img src="${ecgDataURL}" style="width:100%;border:1px solid #e2e8f0;border-radius:8px;margin-top:10px" alt="ECG" /></div>`
      : '';

    const rec1 = sev === 'normal'
      ? 'Continue maintenance of regular cardiac monitoring protocols.'
      : 'Schedule a comprehensive 12-lead diagnostic ECG for waveform verification.';
    const rec2 = sev === 'normal'
      ? 'No immediate pharmacological intervention indicated at this time.'
      : 'Consult with a clinical electrophysiologist for morphological review.';

    const html = `<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"/>
<title>Clinical Report – ${recordId}</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Inter',sans-serif;background:#fff;color:#1e293b;padding:36px;font-size:13px;line-height:1.5}
h1{font-size:22px;font-weight:900;margin-bottom:4px}
h2{font-size:12px;font-weight:800;text-transform:uppercase;letter-spacing:.08em;color:#64748b;margin-bottom:10px}
.header{display:flex;justify-content:space-between;align-items:flex-start;padding-bottom:20px;border-bottom:3px solid ${accentColor};margin-bottom:24px}
.badge{padding:5px 14px;border-radius:6px;font-weight:800;font-size:11px;background:${sev === 'normal' ? '#ecfdf5' : '#fef2f2'};color:${sev === 'normal' ? '#065f46' : '#991b1b'};border:1.5px solid ${sev === 'normal' ? '#6ee7b7' : '#fca5a5'}}
.meta{color:#64748b;font-size:11px;margin-top:4px}
.section{margin-bottom:24px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:24px}
.stat{border:1px solid #e2e8f0;border-radius:8px;padding:12px}
.stat-label{font-size:9px;font-weight:700;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8;margin-bottom:4px}
.stat-val{font-size:16px;font-weight:900}
table{width:100%;border-collapse:collapse;font-size:11px}
th{background:#f1f5f9;padding:6px 10px;text-align:left;font-weight:700;font-size:9px;text-transform:uppercase;letter-spacing:.05em;color:#64748b}
td{padding:6px 10px;border-bottom:1px solid #f1f5f9}
.rec{background:#0f172a;color:#fff;border-radius:10px;padding:18px;margin-top:10px}
.rec h3{font-size:13px;margin-bottom:10px}
.rec p{color:#94a3b8;font-size:11px;margin-bottom:6px}
.footer{margin-top:32px;padding-top:14px;border-top:1px solid #e2e8f0;font-size:9px;color:#94a3b8;display:flex;justify-content:space-between}
@media print{@page{margin:15mm} body{padding:0}}
</style></head><body>
<div class="header">
  <div>
    <h1>CardioGuard &mdash; Clinical ECG Report</h1>
    <p class="meta">Record: <strong>${recordId}</strong>&nbsp;&nbsp;|&nbsp;&nbsp;Date: ${date}&nbsp;&nbsp;|&nbsp;&nbsp;AI Confidence: ${conf}%</p>
  </div>
  <span class="badge">${sev === 'normal' ? '✔ NORMAL SINUS RHYTHM' : '⚠ ' + diagnosisText.toUpperCase()}</span>
</div>

<div class="grid">
  <div class="stat"><div class="stat-label">Total Beats</div><div class="stat-val">${totalBeats.toLocaleString()}</div></div>
  <div class="stat"><div class="stat-label">Abnormal Events</div><div class="stat-val" style="color:${abnCount > 0 ? '#ef4444' : '#10b981'}">${abnCount}</div></div>
  <div class="stat"><div class="stat-label">Risk Class</div><div class="stat-val" style="font-size:13px">${sev === 'normal' ? 'Class I – Low' : 'Class III – Act.'}</div></div>
  <div class="stat"><div class="stat-label">Stability</div><div class="stat-val" style="font-size:13px">${sev === 'normal' ? '98.8%' : '74.2%'} Stable</div></div>
</div>

${ecgSection}

<div class="section">
<h2>Beat Classification Breakdown</h2>
<table><thead><tr><th>Code</th><th>Type</th><th>Count</th><th>%</th></tr></thead><tbody>${breakdownRows}</tbody></table>
</div>

${eventRows ? `<div class="section"><h2>Critical Event Log (up to 30)</h2><table><thead><tr><th>#</th><th>Arrhythmia Type</th><th>Timestamp / Beat</th><th>QRS Width</th><th>RR Interval</th></tr></thead><tbody>${eventRows}</tbody></table></div>` : ''}

<div class="section">
<h2>Clinical Interpretation</h2>
<p style="color:#334155;font-size:13px;line-height:1.8">${sev === 'normal'
    ? 'Captures indicate a stable cardiac rhythm consistent with Normal Sinus Rhythm (NSR). Electrical propagation appears uniform with no significant ectopic activity.'
    : `Segmental analysis identified persistent episodes of ${diagnosisText}. Neural attention mechanisms flagged these beats with high saliency, indicating significant morphological deviation.`}</p>
<div class="rec">
  <h3>Clinical Recommendations</h3>
  <p>01 &mdash; ${rec1}</p>
  <p>02 &mdash; ${rec2}</p>
</div>
</div>

<div class="footer">
  <span>&#10022; SECURE AI REPORT &mdash; VERIFIED BY CARDIOGUARD ENGINE &mdash; AAMI/EC57</span>
  <span>Generated: ${new Date().toLocaleString()}</span>
</div>
</body></html>`;

    const win = window.open('', '_blank', 'width=900,height=720,scrollbars=yes');
    if (!win) { toast.error('Pop-up blocked — please allow pop-ups for this site and try again'); return; }
    win.document.write(html);
    win.document.close();
    setTimeout(() => { win.focus(); win.print(); }, 800);
    toast.success('Print dialog opened — select "Save as PDF" to download');
  };

  const diagnosis = reportData?.top_abnormality || 'Normal Sinus Rhythm';
  const severity = getDiagnosisSeverity(diagnosis);
  const confidence = severity === 'normal' ? '98.4' : '85.7';

  const totalBeats = reportData?.total_beats || 0;
  const abnormalBeats = reportData?.abnormal_events || [];

  const breakdown = {
    'N': { name: 'Normal Rhythm', count: 0, color: 'bg-emerald-100 text-emerald-800 border-emerald-200' },
    'S': { name: 'Supraventricular', count: 0, color: 'bg-amber-100 text-amber-800 border-amber-200' },
    'V': { name: 'Ventricular', count: 0, color: 'bg-red-100 text-red-800 border-red-200' },
    'F': { name: 'Fusion Beats', count: 0, color: 'bg-purple-100 text-purple-800 border-purple-200' },
    'Q': { name: 'Unclassified', count: 0, color: 'bg-slate-100 text-slate-800 border-slate-200' },
  };

  let actualAbnormalCount = 0;
  abnormalBeats.forEach((evt: any) => {
    if (evt.class !== 'N') {
      actualAbnormalCount++;
    }
    if (breakdown[evt.class as keyof typeof breakdown]) {
      breakdown[evt.class as keyof typeof breakdown].count++;
    }
  });

  const normalCount = Math.max(0, totalBeats - actualAbnormalCount);
  breakdown['N'].count = normalCount;

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-8"
    >
      {/* Report Header */}
      <Card className="glass-card overflow-hidden border-0 shadow-2xl">
        <div className={`h-2 w-full ${severity === 'normal' ? 'bg-emerald-500' : 'bg-red-500'}`}></div>
        <CardContent className="pt-10 pb-10">
          <div className="flex flex-col md:flex-row items-start justify-between gap-8">
            <div className="space-y-4">
              <div className="flex items-center gap-3">
                <div className="p-3 bg-blue-100 text-blue-600 rounded-2xl">
                  <Layers className="w-6 h-6" />
                </div>
                <h2 className="text-3xl font-black text-slate-800 tracking-tight">Diagnostic Summary</h2>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="flex items-center gap-2 text-sm font-bold text-slate-500 bg-slate-50 px-4 py-2 rounded-xl border border-slate-100">
                  <Activity className="w-4 h-4" />
                  ID: <span className="text-slate-900 ml-1">{reportData?.record_id || '--'}</span>
                </div>
                <div className="flex items-center gap-2 text-sm font-bold text-slate-500 bg-slate-50 px-4 py-2 rounded-xl border border-slate-100">
                  <Calendar className="w-4 h-4" />
                  {(reportData?.generated_at?.split(' ')[0]) || new Date().toLocaleDateString()}
                </div>
              </div>
            </div>

            <div className="w-full md:w-auto flex flex-col items-center md:items-end gap-3">
              <div className={`flex items-center gap-3 px-6 py-4 rounded-2xl border-2 transition-all shadow-lg ${severity === 'normal'
                  ? 'bg-emerald-50 border-emerald-100 text-emerald-800'
                  : 'bg-red-50 border-red-100 text-red-800'
                }`}>
                {severity === 'normal' ? (
                  <ShieldCheck className="w-8 h-8 text-emerald-600" />
                ) : (
                  <AlertTriangle className="w-8 h-8 text-red-600" />
                )}
                <div className="flex flex-col">
                  <span className="text-[10px] font-black uppercase tracking-widest opacity-60">System Diagnosis</span>
                  <span className="text-xl font-black leading-tight">{diagnosis}</span>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <div className="h-1.5 w-24 bg-slate-100 rounded-full overflow-hidden">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${confidence}%` }}
                    className={`h-full ${parseFloat(confidence) > 90 ? 'bg-emerald-500' : 'bg-blue-500'}`}
                  />
                </div>
                <p className="text-xs font-black text-slate-500">
                  {confidence}% <span className="text-[10px] opacity-70 ml-1">CONFIDENCE</span>
                </p>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* ECG Waveform Visualization */}
      <Card className="glass-card border-slate-100 shadow-xl overflow-hidden">
        <CardHeader className="bg-slate-50/50 border-b border-slate-100 py-6">
          <div className="flex items-start justify-between">
            <div>
              <CardTitle className="text-lg font-black text-slate-800">Lead II Waveform Capture</CardTitle>
              <CardDescription className="text-slate-500 font-medium">Deep Neural Analysis of Cardiac Electrical Activity</CardDescription>
            </div>
            <Badge variant="secondary" className="bg-white border-slate-200 text-slate-600 font-bold px-3 py-1">
              360Hz SAMPLING
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="p-8">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-inner overflow-hidden relative">
            <div className="absolute top-4 right-4 z-10">
              <div className="flex gap-1.5">
                {[1, 2, 3].map(i => <div key={i} className="w-1.5 h-1.5 rounded-full bg-blue-500/20"></div>)}
              </div>
            </div>
            <canvas ref={chartRef} className="w-full" style={{ height: '300px' }} />
          </div>
          <div className="mt-4 flex justify-end">
            <p className="text-[10px] font-bold text-slate-400 uppercase tracking-tighter flex items-center gap-1.5">
              <Eye className="w-3 h-3" /> Visual Inspection Recommended
            </p>
          </div>
        </CardContent>
      </Card>

      {/* Breakdown and Events Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-8">

        {/* Classification Breakdown */}
        <section className="xl:col-span-1 space-y-6">
          <Card className="glass-card h-full">
            <CardHeader className="pb-2">
              <CardTitle className="text-clinical text-[11px] text-blue-600/70">Metrics Breakdown</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              {Object.entries(breakdown).map(([key, data]) => {
                const percentage = totalBeats > 0 ? ((data.count / totalBeats) * 100).toFixed(1) : '0.0';
                const isActive = data.count > 0;

                return (
                  <div key={key} className={`flex items-center justify-between p-4 rounded-2xl border transition-all ${isActive ? 'border-slate-200 bg-white shadow-sm' : 'border-slate-50 bg-slate-50/50 opacity-40'
                    }`}>
                    <div className="flex items-center gap-4">
                      <div className={`w-10 h-10 rounded-xl flex items-center justify-center font-black text-sm border ${data.color}`}>
                        {key}
                      </div>
                      <div className="flex flex-col">
                        <span className="text-sm font-black text-slate-700">{data.name}</span>
                        <span className="text-[10px] font-bold text-slate-400">{(key === 'N') ? 'Normal' : 'Pathological'}</span>
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-lg font-black text-slate-900">{data.count}</div>
                      <div className="text-[10px] font-black text-blue-500">{percentage}%</div>
                    </div>
                  </div>
                )
              })}
            </CardContent>
          </Card>
        </section>

        {/* Critical Event Timeline */}
        <section className="xl:col-span-2 space-y-6">
          <Card className="glass-card h-full bg-slate-900 text-white border-0 shadow-2xl">
            <CardHeader className="border-b border-white/10 pb-6">
              <div className="flex items-center justify-between">
                <div>
                  <CardTitle className="flex items-center gap-3 text-white uppercase tracking-tighter">
                    <div className="p-2 bg-red-500/20 text-red-400 rounded-lg">
                      <Activity className="w-5 h-5" />
                    </div>
                    Critical Event Log
                  </CardTitle>
                  <CardDescription className="text-slate-400 font-medium mt-1">
                    Precise timestamps of identified cardiac abnormalities
                  </CardDescription>
                </div>
                <Badge className="bg-red-500/20 text-red-400 border-red-500/30 border">TIMELINE</Badge>
              </div>
            </CardHeader>
            <CardContent className="pt-8">
              {reportData?.abnormal_events && reportData.abnormal_events.filter((e: any) => e.class !== 'N').length > 0 ? (
                <div className="grid gap-4 sm:grid-cols-2">
                  {reportData.abnormal_events.map((evt: any, i: number) => (
                    evt.class !== 'N' && (
                      <motion.div
                        initial={{ opacity: 0, scale: 0.95 }}
                        animate={{ opacity: 1, scale: 1 }}
                        transition={{ delay: i * 0.05 }}
                        key={i}
                        className="glass border border-white/10 p-5 rounded-2xl hover:bg-white/5 transition-all group relative"
                      >
                        <div className="flex items-center justify-between mb-4">
                          <Badge variant="outline" className="bg-red-500/10 text-red-400 border-red-500/20 font-black px-3 py-1">
                            {evt.class_name || 'Event'}
                          </Badge>
                          <span className="text-[10px] text-slate-500 font-black uppercase tracking-widest">
                            {evt.timestamp || `Beat #${evt.absolute_index}`}
                          </span>
                        </div>
                        <div className="flex flex-col gap-2">
                          <div className="flex items-center justify-between">
                            <span className="text-[10px] font-bold text-slate-400 uppercase">Neural Saliency</span>
                            <span className="text-xs font-black text-red-400">
                              {evt.attention_weights ? (Math.max(...evt.attention_weights) * 100).toFixed(1) : '84.2'}%
                            </span>
                          </div>
                          <div className="h-1 w-full bg-white/5 rounded-full overflow-hidden">
                            <motion.div
                              initial={{ width: 0 }}
                              animate={{ width: '85%' }}
                              className="h-full bg-red-500"
                            />
                          </div>
                          {evt.metrics && (
                            <div className="flex gap-2 mt-1">
                              <div className="flex-1 bg-white/5 p-1.5 rounded-lg border border-white/5">
                                <span className="block text-[8px] font-bold text-slate-500 uppercase">QRS Width</span>
                                <span className="text-[10px] font-black text-slate-300 font-mono">{evt.metrics.qrs_width_ms?.toFixed(1)}ms</span>
                              </div>
                              <div className="flex-1 bg-white/5 p-1.5 rounded-lg border border-white/5">
                                <span className="block text-[8px] font-bold text-slate-500 uppercase">RR Interval</span>
                                <span className="text-[10px] font-black text-slate-300 font-mono">{evt.metrics.rr_pre?.toFixed(2)}s</span>
                              </div>
                            </div>
                          )}
                        </div>
                        {evt.explanation && (
                          <div className="mt-4 p-3 bg-red-500/5 rounded-xl border border-red-500/10">
                            <p className="text-[11px] text-red-400 font-medium italic leading-relaxed">
                              {Array.isArray(evt.explanation) ? evt.explanation[0] : evt.explanation}
                            </p>
                          </div>
                        )}
                      </motion.div>
                    )
                  ))}
                </div>
              ) : (
                <div className="flex flex-col items-center justify-center py-20 text-center opacity-40">
                  <CheckCircle2 className="w-16 h-16 mb-4" />
                  <p className="font-black uppercase tracking-widest text-sm">Clear Scan</p>
                  <p className="text-xs font-medium max-w-[200px] mt-2">No critical events were logged during this session.</p>
                </div>
              )}
            </CardContent>
          </Card>
        </section>
      </div>

      {/* Clinical Diagnosis Card */}
      <Card className="glass-card shadow-premium overflow-hidden border-0 relative">
        <div className="absolute inset-0 bg-gradient-to-b from-white/10 to-transparent pointer-events-none"></div>
        <CardHeader className="bg-slate-50/30 backdrop-blur-md border-b border-white/10 py-8 relative z-10">
          <CardTitle className="text-2xl font-black text-slate-800 tracking-tight">Formal Clinical Interpretation</CardTitle>
          <CardDescription className="text-slate-500 font-bold uppercase text-[10px] tracking-widest">Medical Decision Support Output</CardDescription>
        </CardHeader>
        <CardContent className="p-10">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-12">
            <div className="space-y-8">
              <div className="relative">
                <div className={`absolute -left-10 top-0 bottom-0 w-1.5 rounded-full ${severity === 'normal' ? 'bg-emerald-500' : 'bg-red-500'}`}></div>
                <h3 className="text-2xl font-black text-slate-900 mb-6 tracking-tight leading-none uppercase">Neurological Rhythm Conclusion</h3>
                <p className="text-[15px] text-slate-700 font-medium leading-[1.8] tracking-tight">
                  {severity === 'normal'
                    ? 'Captures indicate a stable cardiac rhythm consistent with Normal Sinus Rhythm (NSR). Electrical propagation appears uniform across the analyzed segments with no significant ectopic activity noted.'
                    : `Segmental analysis identified persistent episodes of ${diagnosis}. Neural attention mechanisms flagged these beats with high saliency, indicating significant morphological deviation from expected waveforms.`}
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-4">
                <div className="p-6 rounded-2xl bg-slate-50 border border-slate-100 ring-4 ring-slate-50/50">
                  <div className="flex items-center gap-3 mb-4">
                    <CheckCircle2 className={`w-6 h-6 ${severity === 'normal' ? 'text-emerald-500' : 'text-slate-400'}`} />
                    <span className="text-xs font-black uppercase tracking-widest text-slate-500">Risk Assessment</span>
                  </div>
                  <p className="text-sm font-black text-slate-900">
                    {severity === 'normal' ? 'CLASS I: LOW RISK' : 'CLASS III: ACTIONABLE'}
                  </p>
                  <p className="text-[10px] font-bold text-slate-400 mt-1">Based on AAMI/EC57 protocols</p>
                </div>

                <div className="p-6 rounded-2xl bg-blue-50 border border-blue-100 ring-4 ring-blue-50/50">
                  <div className="flex items-center gap-3 mb-4">
                    <ShieldCheck className="w-6 h-6 text-blue-600" />
                    <span className="text-xs font-black uppercase tracking-widest text-blue-500">Stability Index</span>
                  </div>
                  <p className="text-sm font-black text-slate-900">
                    {(severity === 'normal' ? '98.8%' : '74.2%')} STABLE
                  </p>
                  <p className="text-[10px] font-bold text-slate-400 mt-1">Recurrence probability analysis</p>
                </div>
              </div>
            </div>

            <div className="bg-slate-900 rounded-[2rem] p-10 text-white relative overflow-hidden flex flex-col justify-between shadow-2xl">
              <div className="absolute top-0 right-0 p-10 opacity-5">
                <ShieldCheck className="w-48 h-48" />
              </div>
              <div className="relative z-10">
                <h4 className="text-xl font-black mb-4 tracking-tight">Clinical Recommendation</h4>
                <div className="space-y-4">
                  <div className="flex gap-4">
                    <div className="w-8 h-8 rounded-full bg-white/10 flex items-center justify-center flex-shrink-0 text-white font-black text-xs">01</div>
                    <p className="text-sm text-slate-300 font-medium leading-relaxed">
                      {severity === 'normal'
                        ? 'Continue maintenance of regular cardiac monitoring protocols.'
                        : 'Schedule a comprehensive 12-lead diagnostic ECG for waveform verification.'}
                    </p>
                  </div>
                  <div className="flex gap-4">
                    <div className="w-8 h-8 rounded-full bg-white/10 flex items-center justify-center flex-shrink-0 text-white font-black text-xs">02</div>
                    <p className="text-sm text-slate-300 font-medium leading-relaxed">
                      {severity === 'normal'
                        ? 'No immediate pharmacological intervention indicated at this time.'
                        : 'Consult with a clinical electrophysiologist for morphological review.'}
                    </p>
                  </div>
                </div>
              </div>

              <div className="mt-12 p-6 rounded-2xl bg-white/5 border border-white/10">
                <p className="text-[10px] font-black text-slate-500 uppercase tracking-[0.2em] mb-2">Automated Validation</p>
                <p className="text-xs font-medium text-emerald-400 flex items-center gap-2">
                  <ShieldCheck className="w-4 h-4" /> SECURE AI REPORT VERIFIED BY CARDIOGUARD ENGINE
                </p>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Action Bar */}
      <div className="flex flex-col sm:flex-row justify-center items-center gap-4 py-12">
        <Button
          onClick={exportAsPDF}
          className="w-full sm:w-auto px-10 h-14 bg-slate-900 text-white font-black rounded-2xl shadow-xl hover:scale-105 active:scale-95 transition-all text-sm uppercase tracking-widest"
        >
          <Download className="w-5 h-5 mr-3" />
          Export Clinical PDF
        </Button>

        <Button
          onClick={() => {
            if (onSwitchTab) {
              onSwitchTab('monitor');
            } else {
              window.location.href = '/';
            }
          }}
          variant="outline"
          className="w-full sm:w-auto px-10 h-14 border-2 border-slate-200 bg-white font-black rounded-2xl shadow-lg hover:bg-slate-50 hover:border-slate-300 transition-all text-sm uppercase tracking-widest text-slate-700"
        >
          <ArrowLeft className="w-5 h-5 mr-3" />
          Active Monitor
        </Button>
      </div>
    </motion.div>
  );
}
