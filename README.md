# Industrial Failure Forensics AI

> **Prototype & Educational Notice:** This application is an educational engineering prototype for **post-event industrial machine failure investigation**. It ships with reproducible **synthetic demo telemetry** (`synthetic_demo`) unless permissioned industrial logs are uploaded, and it is **not certified for safety-critical or automated maintenance decisions**.

**Live Demo (Streamlit Community Cloud):**
- Main App: https://industrial-failure-forensics-ai-2jz7pntdzjcaugtsd8gqlm.streamlit.app/
- Settings & Help: https://industrial-failure-forensics-ai-2jz7pntdzjcaugtsd8gqlm.streamlit.app/render_settings_page

---

## 1. Problem Statement & Proposed Solution

### Problem
In industrial maintenance and instrumentation systems, isolated threshold alarms indicate *that* a limit was crossed, but leave critical forensic questions unanswered:
- Which physical signal deviated first before the alarm?
- Did missing timestamps, duplicate CSV uploads, or flatlined sensors distort the trend?
- Is an ML alert a genuine fault pattern, an out-of-distribution regime, or a low-confidence guess?
- How can engineers combine statistical models, domain rules, manual observations, and report exports into one traceable case record?

### Proposed Solution
**Industrial Failure Forensics AI** is a modular 11-page forensic investigation workbench built with Python 3.11, Streamlit, SQLite/SQLAlchemy, Scikit-learn, Plotly, and ReportLab. It guides engineers end-to-end from validated CSV telemetry ingestion through leakage-guarded ML anomaly detection/classification, deterministic root-cause hypothesis scoring, chronological timeline reconstruction, exploratory sensor relationship analysis, non-destructive What-If simulation, explainability auditing, and downloadable PDF/CSV case packages.

---

## 2. Electronics, Telecommunication & Instrumentation (ETC) Relevance

Modern rotating machines (coolant pumps, induction motors, compressors, gearmotors) couple **electrical**, **thermal**, and **mechanical** subsystems monitored by mixed instrumentation channels:

| Telemetry Channel | Engineering Unit | Physical Diagnostic Signal |
|---|---|---|
| `temperature` | `°C` | Winding/bearing thermal dissipation, coolant starvation, friction escalation |
| `vibration` | `mm/s RMS` | Mechanical unbalance, shaft misalignment, bearing wear |
| `voltage` | `V` | Supply sag, regulator instability, grid transients |
| `current` | `A` | Motor torque demand, overload draw, phase imbalance |
| `rpm` | `rev/min` | Speed droop under load, VFD drive tracking slip |
| `load` | `%` | Mechanical duty cycle confounding signal levels |

Separating load/mode confounders (`relationships.py`) from electrical supply transients vs. mechanical degradation allows ETC and instrumentation engineers to systematically audit multi-sensor failure chains instead of relying on single-channel threshold alarms.

---

## 3. Application Screenshots

All screenshots below were captured from the live running Streamlit application using seeded synthetic demo telemetry (`M-101`..`M-104`).

| Fleet Overview | Sensor Monitoring & Maintenance Markers |
|---|---|
| ![Fleet Overview](docs/screenshots/01_fleet_overview.png) | ![Sensor Monitoring](docs/screenshots/02_sensor_monitoring.png) |

| Anomaly Detection & Random Forest Evaluation | Failure Investigations & Case Review |
|---|---|
| ![Anomaly Detection & Classifier](docs/screenshots/03_anomaly_classifier.png) | ![Failure Investigations](docs/screenshots/04_investigations_hypotheses.png) |

| Event Reconstruction Timeline | Non-Destructive What-If Simulator |
|---|---|
| ![Event Timeline](docs/screenshots/05_event_timeline.png) | ![What-If Simulator](docs/screenshots/06_what_if_simulator.png) |

| Explainability & Rule Traceability | Reports & Exports |
|---|---|
| ![Explainability](docs/screenshots/07_explainability.png) | ![Reports & Exports](docs/screenshots/08_reports_exports.png) |

---

## 4. Key Implemented Features

1. **Fleet Overview & Machine Registry (`dashboard/pages/overview.py`, `machines.py`):** Track registered machines, reading counts, active investigation cases, maintenance records, and honest data freshness (`LIVE <= 15 min`, `RECENT <= 24 hr`, `STALE`, `NO DATA`).
2. **CSV Schema Validation, Quality & Deduplication (`dashboard/pages/data_upload.py`):** Non-destructive preview before DB writes, column alias mapping, plausibility flagging, SHA-256 duplicate file blocking, `(machine_id, device_channel, timestamp)` key deduplication, and missingness/time-gap/flatline inspection.
3. **Interactive Multi-Sensor Monitoring (`dashboard/pages/monitoring.py`):** Per-machine Plotly waveforms with date filters, illustrative warning thresholds, Isolation Forest anomaly overlays, and maintenance markers.
4. **Chronological Anomaly Detection & Fault Classification (`dashboard/pages/anomaly_analysis.py`):**
   - **Isolation Forest:** Fit strictly on earlier baseline rows using past-only rolling/lag features (`src/ml/preprocessing.py`); *"Statistical Anomaly != Confirmed Fault"* triage workflow (`unreviewed`, `confirmed`, `false_positive`).
   - **Random Forest Classifier:** Chronological train/test split with baseline-only imputation/scaling (`BaselinePreprocessor`), comparison against an always-`normal` majority baseline, confusion matrix, and automatic `uncertain` gating below `0.60` max class probability.
5. **Forensic Investigation Cases & Root-Cause Scoring (`dashboard/pages/investigations.py`):** Case CRUD (`open -> in_review -> closed`), window anomaly/threshold evidence extraction, additive deterministic hypothesis scoring (`0–100`) with contradiction & data-quality penalties, and Pearson/Spearman + lagged cross-correlation matrices with minimum-sample and causation warnings.
6. **Event Reconstruction Timeline (`dashboard/pages/event_timeline.py`):** Chronological fusion of `baseline -> first_deviation -> escalation -> alarm_anomaly -> stoppage_incident -> recovery_maintenance`, explicit `data_gap` surfacing, and audited manual observations (`edited_by`, timestamp).
7. **What-If Simulator (`dashboard/pages/what_if.py`):** In-memory sensor delta/multiplier exploration recalculating rules and saved ML models side-by-side against baseline without mutating SQLite (`Hypothetical scenario — not a prediction of plant behaviour`).
8. **Explainability Panel (`dashboard/pages/explainability.py`):** Random Forest global MDI & permutation feature importance (`5` repeats), per-case z-score deltas vs. earlier baseline reference, and rule-by-rule threshold/evidence ID audit tables.
9. **ReportLab PDF, CSV Exports & Settings (`dashboard/pages/reports.py`, `settings.py`):** Generate downloadable PDF investigation packages (including charts, data quality, model provenance, hypotheses, evidence, and prototype limitations) and CSV evidence exports logged in `generated_reports`, configure per-machine illustrative bounds, and safely reset demo data.

---

## 5. Architecture & Technology Stack

```
dashboard/ (Streamlit UI) -> src/services/ (Orchestration & Transactions)
   ├── src/ml/            (Isolation Forest, Random Forest, Past-Only Features, Evaluation)
   ├── src/forensics/     (Evidence, Rule Hypotheses, Timeline, Correlations, What-If, XAI)
   ├── src/data/          (Deterministic Seeded Synthetic Data Generator & Seeder)
   ├── src/utils/         (CSV Validation, Data Quality, Freshness Classification)
   └── src/database/      (SQLAlchemy 2.x 9-Table Schema + Parameterized Repository)
```

| Layer | Technologies |
|---|---|
| Frontend / UI | Streamlit `1.38+`, Plotly `5.22+` |
| Data & ML | Python `3.11`, Pandas `2.2`, NumPy, Scikit-learn (`IsolationForest`, `RandomForestClassifier`, `permutation_importance`), Joblib |
| Database | SQLAlchemy `2.0+`, SQLite (`PRAGMA foreign_keys=ON`) |
| Reporting | ReportLab (`SimpleDocTemplate` + native charts) |
| QA & CI | Pytest (`78` automated tests), `streamlit.testing.v1.AppTest`, Ruff, GitHub Actions |

See [Architecture & Safeguards](docs/architecture.md) and [Data Dictionary & Schema Reference](docs/data_dictionary.md) for the full 9-table ERD and CSV schema.

---

## 6. Installation & Local Execution

### Windows PowerShell (Python 3.11)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run dashboard/app.py
```
If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first or activate via `.venv\Scripts\activate.bat`.

### Linux / macOS
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

### Verification & Automated Test Suite
```powershell
python -m compileall -q src dashboard tests
python -m ruff check .
python -m pytest -v
```
Current verified status on `main`: **78 passed**, **0 Ruff lint errors**, **0 compilation errors**, plus `AppTest` smoke/regression coverage across all 12 dashboard entrypoints and an end-to-end `CSV -> SQLite -> ML -> Forensics -> What-If -> PDF/CSV` integration test.

---

## 7. Recruiter & Viva Demo Workflow

Follow the 2–3 minute guided walkthrough in [Demo Script](docs/demo_script.md):
1. Start on **Fleet Overview** (`AUTO_SEED_DEMO=true` seeds `M-101`..`M-104`, or click **Load Synthetic Demo Dataset**).
2. Preview [docs/sample_sensor_data.csv](docs/sample_sensor_data.csv) on **CSV Upload & Preview** (shows SHA-256 deduplication and row quality checks).
3. Inspect trends and maintenance markers on **Sensor Monitoring** (`M-101`).
4. Run **Isolation Forest** and **Time-Aware Random Forest** on **Anomaly Detection** (`0.60` `uncertain` threshold & majority baseline comparison).
5. Create/open an **Investigation Case**, extract evidence, score deterministic hypotheses, explore sensor correlations/lags, audit the **Event Timeline**, test overrides on **What-If Simulator**, review **Explainability**, and export a **PDF Report** + **CSV Evidence Log**.

---

## 8. Known Limitations & Future Scope

- **Synthetic Data Caveat:** Default readings (`M-101`..`M-104`) and [docs/sample_sensor_data.csv](docs/sample_sensor_data.csv) are deterministic synthetic datasets. High precision/F1 on synthetic scenarios validates software correctness only and **does not** prove real industrial fault accuracy.
- **Decision Support Only:** Statistical anomalies, rule hypotheses (`"Possible hypothesis — needs engineer review"`), and lagged correlations never prove physical causality or replace certified plant safety engineering.
- **Ephemeral Cloud SQLite Persistence:** Local SQLite (`data/industrial_forensics.db`) persists locally across runs, but free Streamlit Community Cloud containers reset local files (`data/`, `models/`, `reports/`) when containers sleep or restart.
- **Future Scope:** Pluggable PostgreSQL/Supabase persistence via `DATABASE_URL`, live OPC-UA / MQTT streaming adapters, calibration curve diagnostics, and multi-asset drift tracking.

---

## 9. Documentation Index

- [Recruiter & Viva Demo Script (2–3 min)](docs/demo_script.md)
- [Architecture & Leakage/Causation Safeguards](docs/architecture.md)
- [Data Dictionary & 9-Table Schema Reference](docs/data_dictionary.md)
- [Streamlit Community Cloud Deployment Guide](docs/deployment.md)
- [Approved Implementation Plan](docs/implementation_plan.md)
- [Changelog & Release Notes (`v0.1.0`)](CHANGELOG.md)
- [Contribution & Git Workflow Guide](CONTRIBUTING.md)
- [License (MIT)](LICENSE)
