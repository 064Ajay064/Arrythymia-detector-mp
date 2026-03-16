# Removed Components Report

## Date: 2026-03-01
## Revision: Strict Architecture Enforcement

The following components, scripts, and endpoints have been strictly removed from the active pipeline and copied to the `backup_refactor_20260301_155023` directory to enforce the defined ultra-strict dataset-only medical AI workflow.

### File Removals
| File | Original Location | Reason for Removal |
|---|---|---|
| `ecg_digitizer.py` | `./` | Image upload and manual waveform parsing violates mandatory dataset-record-only rule. |
| `test_digitizer.py` | `./` | Dependent testing script for digitizer. |
| `test_recall_logic.py` | `./` | Experimental test pipeline out of scope for strict enforcement. |
| `verify_advanced_logic.py` | `./` | Experimental testing script outside the strict execution pipeline. |

### API Endpoint & Route Removals (in `main.py`)
- `/predict` & `/analyze` (POST) — Removed completely. Relied on JSON arrays, CSV uploads, or images.
- `/test` (GET) — Removed dead mock endpoint. 
- `/api/load_record` (POST) — Removed as distinct endpoint; simulation starts now tightly couple loading + beat extraction in `/api/live/start`.

### Frontend Component Removals
- `LiveMonitor.tsx` - Removed Serial Port connection mode, CSV upload, and JSON signal forms.
- `ReportAnalysis.tsx` - Removed "Analyze Another ECG" option.

**Status:** All items backed up successfully.
