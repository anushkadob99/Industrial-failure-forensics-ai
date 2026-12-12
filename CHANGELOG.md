# Changelog & Release Notes

## v0.1.0 (Initial Portfolio Release)

First complete end-to-end release of **Industrial Failure Forensics AI**, an educational prototype for post-event industrial machine failure investigation.

### Live Application
- **Streamlit Community Cloud:** https://industrial-failure-forensics-ai-2jz7pntdzjcaugtsd8gqlm.streamlit.app/
- **Settings & Help:** https://industrial-failure-forensics-ai-2jz7pntdzjcaugtsd8gqlm.streamlit.app/render_settings_page

### Implemented Highlights
- **SQLAlchemy 2.x + SQLite Persistence (`src/database/`):** Normalized 9-table schema (`machines`, `data_imports`, `sensor_readings`, `model_runs`, `anomalies`, `investigations`, `investigation_evidence`, `maintenance_records`, `generated_reports`) with `PRAGMA foreign_keys=ON`, delete restrictions, and unique `(machine_id, device_channel, timestamp)` keys.
- **CSV Validation, Quality & Deduplication (`src/utils/`, `src/services/csv_import_service.py`):** Non-destructive preview, column mapping, SHA-256 duplicate file rejection, missingness/time-gap/flatline assessment, and honest `LIVE`/`RECENT`/`STALE`/`NO DATA` freshness classification.
- **Time-Aware ML Pipeline (`src/ml/`):** Past-only rolling/lag feature engineering, baseline-only `StandardScaler`/median imputation (`BaselinePreprocessor`), chronological Isolation Forest anomaly detection, time-aware Random Forest classifier evaluated against an always-`normal` baseline, confusion matrix, and `0.60` `uncertain` confidence gate.
- **Forensic Analysis Workbench (`src/forensics/`):** Investigation case CRUD, evidence extraction & audit trail, transparent rule-based root-cause hypothesis scoring (`0–100`), chronological event reconstruction timeline with explicit gap surfacing, Pearson/Spearman & lagged cross-correlation analysis, non-destructive What-If simulator, and MDI/permutation explainability + rule traceability.
- **Reporting & Settings (`src/services/report_service.py`, `dashboard/pages/`):** ReportLab PDF investigation package with vector bar chart and prototype limitations, matching CSV evidence log, per-machine illustrative threshold editor, and guarded demo reset.
- **Bug Fix (`#53`):** Replaced Plotly `add_vline(x=pd.Timestamp, ...)` with ISO-8601 `add_shape` + `add_annotation` in `dashboard/pages/monitoring.py` to prevent a Pandas 2.2 `Timestamp` arithmetic `TypeError` when maintenance markers exist.

### Known Limitations & Future Improvements
- Ships with synthetic demo telemetry (`synthetic_demo`) unless real CSV telemetry is supplied; evaluation scores on synthetic patterns do not establish real-world industrial performance.
- Rule hypotheses, anomaly flags, and lagged correlations indicate investigative leads only — never certified diagnostics or physical causal proof.
- Hosted SQLite on free Streamlit Community Cloud resets when containers sleep or restart; future work includes a pluggable PostgreSQL/Supabase adapter (`DATABASE_URL`), industrial protocol connectors (OPC-UA / MQTT), and automated drift monitoring.
