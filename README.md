# Industrial Failure Forensics AI

> **Prototype & Decision-Support Notice:** This application is an engineering prototype for **industrial machine monitoring, post-event failure forensics, benchmark validation, and predictive maintenance decision support**. It defaults to reproducible synthetic telemetry (`synthetic_demo`) and software-simulated live streams (`simulated_live`) unless permissioned industrial logs or an external MQTT broker are configured, and it is **not certified for safety-critical or automated maintenance decisions**.

**Live Application (Streamlit Community Cloud):**
- Main App: https://industrial-failure-forensics-ai-2jz7pntdzjcaugtsd8gqlm.streamlit.app/

---

## 1. Problem Statement & Solution Overview

In real plant maintenance teams, simple threshold alarms report *that* a limit was crossed, leaving critical engineering questions unanswered:
- Which electrical, thermal, or mechanical parameter deviated first prior to failure?
- What do supervised vs. unsupervised ML models actually score when leakage is prevented and evaluated on **public industrial benchmarks** (AI4I 2020 and NASA C-MAPSS FD001) rather than synthetic data alone?
- How should abnormal telemetry translate safely into evidence-grounded inspection steps, corrective work orders, technician sign-off, and auditable maintenance history?

**Industrial Failure Forensics AI** addresses these gaps across **17 modular Streamlit views** backed by Python 3.11, SQLAlchemy (SQLite & PostgreSQL), Scikit-learn, Plotly, optional `paho-mqtt`, and ReportLab.

---

## 2. System Architecture

```
dashboard/ (17 Streamlit Pages + Shared Industrial Design System + RBAC Sidebar)
   │
   ▼
src/services/ (Business Orchestration, Transactions, RBAC & Audit Scrubbing)
   ├── evaluation_service.py       (AI4I 2020, synthetic_demo & uploaded_csv isolation)
   ├── recommendation_service.py   (Rule-based corrective actions + technician confirmation)
   ├── live_monitoring_service.py  (Simulated live/MQTT ingestion, deduplicated alerts)
   ├── rul_service.py              (NASA C-MAPSS FD001 RUL regression pipeline)
   ├── work_order_service.py       (Work order state machine + unified maintenance history)
   ├── auth_service.py             (PBKDF2-HMAC-SHA256 hashing & 4-role RBAC)
   ├── audit_service.py            (Secret-scrubbed operational audit log)
   └── monitoring_service / anomaly_service / investigation_service / csv_import / report_service
   │
   ├── src/ml/        (Preprocessing, Isolation Forest, Random Forest, Evaluation, RUL Regressor)
   ├── src/forensics/ (Evidence, Hypotheses, Timeline, Correlations, What-If, XAI, Recommendations)
   ├── src/data/      (AI4I 2020 Adapter, NASA C-MAPSS Adapter, Live Simulator, MQTT Bridge, Demo Seeder)
   └── src/database/  (SQLAlchemy 2.x 13-Table Schema: SQLite local & PostgreSQL deployment)
```

---

## 3. Complete 17-Page Platform Capabilities

Every capability explicitly tags whether it uses **real uploaded/persisted data**, **public academic benchmarks**, **software simulation**, or **optional external services**:

| # | Dashboard Route | Core Functionality & Provenance |
|---|---|---|
| 1 | **Fleet Overview** | Fleet health KPIs, status distribution chart, event log, quick demo seeding `[Persisted / Synthetic Demo]` |
| 2 | **Machine Registry** | Register/archive machines, configure sensor bounds, inspect health details `[Persisted CRUD]` |
| 3 | **CSV Upload & Preview** | Non-destructive schema validation, alias mapping, SHA-256 duplicate prevention `[User CSV]` |
| 4 | **Sensor Monitoring** | Multi-channel interactive Plotly waveforms, threshold overlays, maintenance markers `[Persisted]` |
| 5 | **Live Monitoring** | Start/stop/step simulated IoT telemetry (`simulated_live`), alert deduplication, optional MQTT `[Simulated / Optional MQTT]` |
| 6 | **Anomaly Detection** | Chronological Isolation Forest + Random Forest triage, uncertainty gating (`0.60`), review workflow `[Local ML]` |
| 7 | **Investigations** | Case CRUD (`open -> in_review -> closed`), evidence explorer, rule hypothesis scoring, correlations `[Forensics]` |
| 8 | **Event Timeline** | Causal stage reconstruction (`baseline` -> `first_deviation` -> `recovery_maintenance`) `[Forensics]` |
| 9 | **What-If Simulator** | Non-destructive scenario deltas recalculating rules & ML scores in memory `[Experimental Simulation]` |
| 10 | **Explainability** | Random Forest MDI & permutation feature importances, baseline z-scores, rule IDs `[XAI]` |
| 11 | **Maintenance History** | Unified chronological view across Maintenance Actions, Work Orders, Cases, Anomalies + CSV export `[Persisted]` |
| 12 | **Maintenance Recommendations** | Evidence-grounded corrective recommendations separated into Facts, Causes, Advisory LOTO Actions & Technician Sign-Off `[Rule Engine + Persisted]` |
| 13 | **Remaining Useful Life Prediction** | Engine-separated NASA C-MAPSS FD001 RUL regression, PHM08 asymmetric scoring, unit trajectories `[Public Benchmark]` |
| 14 | **Model Evaluation** | Leakage-free preprocessing audit, precision/recall/F1/FPR/FNR & confusion matrices on AI4I 2020 vs. demo vs. uploaded CSVs `[Public Benchmark / Persisted]` |
| 15 | **Maintenance Work Orders** | RBAC-protected task lifecycle (`Open -> Assigned -> In Progress -> Completed -> Verified`) `[RBAC Workflow]` |
| 16 | **Reports & Exports** | ReportLab PDF case packages + CSV evidence exports `[Persisted Artifacts]` |
| 17 | **Settings & Help** | Machine thresholds, demo reset, Admin User Management, and Admin Audit Log Explorer `[Admin RBAC]` |

---

## 4. Datasets, Provenance & Observed Benchmark Results

All three data sources (`public_benchmark_ai4i`, `synthetic_demo`, and `uploaded_csv`) are strictly isolated in preprocessing, evaluation, and `ModelRun` history.

### 4.1 AI4I 2020 Predictive Maintenance Dataset (`data/benchmarks/ai4i2020.csv`)
- **Author & Year:** Stephan Matzka (HTW Berlin, 2020) | **UCI ID:** 601 | **DOI:** `https://doi.org/10.24432/C5HS5C`
- **License:** **CC BY 4.0**
- **Cross-Platform Canonical LF SHA-256:** `59db4f1d9c34c58136d89e5a006ec190dcea19e9dbea74f6b3b0c6f22a44d183`
- **Size:** `10,000` rows × `14` columns (`339` machine failures, `3.39%` positive rate) evaluated chronologically (`7,500` train -> `2,500` test, `train_end < test_start`).
- **Observed Results (Binary `normal` vs `failure`, `55` failures / `2,445` normal in test):**
  - **Supervised `RandomForestClassifier`:** Accuracy **`98.72%`** (Always-Normal Baseline: `97.80%`), Macro Precision **`0.9737`**, Macro Recall **`0.7180`**, Macro F1 **`0.7967`**, Failure Precision **`0.9600`**, Failure Recall **`0.4364`**, Binary **FPR `0.0004` (`0.04%`)**, Binary **FNR `0.5636` (`56.36%`)**.
  - **Unsupervised `IsolationForest` (`contamination=0.035`, baseline fit without labels):** Accuracy **`95.08%`**, Precision **`0.1047`**, Recall **`0.1636`**, F1 **`0.1277`**, **FPR `0.0315` (`3.15%`)**, **FNR `0.8364` (`83.64%`)**, ROC-AUC **`0.7638`**, Normal-vs-Fault score separation **`0.0323`**.

### 4.2 NASA C-MAPSS Turbofan Degradation Dataset (`data/benchmarks/cmapss/`)
- **Source:** NASA Ames Prognostics Center of Excellence (PCoE) — Subset `FD001` (`train_FD001.txt`: `20,631` cycles across `100` run-to-failure engines; `test_FD001.txt`: `13,096` truncated pre-failure cycles across `100` units; `RUL_FD001.txt`: `100` true remaining life labels).
- **Citation:** Saxena et al. (PHM08, 2008). Kept completely isolated from the 6-channel telemetry schema (`sensor_1..sensor_21` + `op_setting_1..3`).
- **Methodology & Leakage Guards:** Engine-unit holdout splitting (`80` train units / `20` validation units; zero row shuffling across engines), automatic variance filtering of constant sensors (`6` dropped on train only), causal per-engine rolling features, piecewise RUL cap `125` cycles, and empirical comparison between `HistGradientBoostingRegressor` (`Val MAE 9.87, RMSE 15.08`) and `RandomForestRegressor` (`Val MAE 10.38, RMSE 15.46`).
- **Observed Official Held-Out `FD001` Test Results (`HistGradientBoostingRegressor`, 100 test units):**
  - **Test MAE:** **`13.77 cycles`**
  - **Test RMSE:** **`18.68 cycles`**
  - **Mean Prediction Error (Bias):** **`-0.36 cycles`**
  - **NASA PHM08 Asymmetric Score:** **`610.5`** (`6.11` mean/unit; `48.0%` early/conservative predictions)

---

## 5. Corrective Action Recommendations & Safety Controls

The recommendation engine (`src/forensics/recommendations.py`) evaluates directional threshold exceedances, sustained rolling shifts (`>= 2.8 sigma`), active ML anomalies, and investigation evidence across all 6 channels (`temperature`, `vibration`, `voltage`, `current`, `rpm`, `load`). Every persisted card separates:
1. **Observed Evidence** (measured values, timestamps, configured limits, anomaly IDs)
2. **Possible Root Causes** (explicitly labeled as unverified hypotheses)
3. **Advisory Inspection Steps & Actions** (carrying explicit **Lockout/Tagout (LOTO)** and **non-energized electrical work** notices)
4. **Technician Confirmation Status** (`pending_review`, `technician_confirmed`, `modified`, `dismissed_false_positive`)

---

## 6. Live Monitoring & Optional MQTT Architecture

- **Default Hardware-Free Simulation (`src/data/live_simulator.py`):** Uses safe `st.fragment(run_every=...)` intervals to emit 6-channel readings tagged `source_label='simulated_live'` under `device_channel='live_sim'`.
- **Deduplicated Alert Triage (`src/services/live_monitoring_service.py`):** Suppresses repeated anomaly alerts inside a configurable cooldown window, updates recommendations automatically, and lets engineers escalate alerts directly into Investigation cases.
- **Optional MQTT (`src/data/mqtt_client.py`):** Powered by `paho-mqtt>=2.1` configured solely via environment variables (`MQTT_BROKER_HOST`, `MQTT_BROKER_PORT`, `MQTT_TOPIC`, `MQTT_USERNAME`, `MQTT_PASSWORD`, `MQTT_USE_TLS`) or `st.secrets["mqtt"]`. Falls back cleanly offline whenever unconfigured.

---

## 7. Database Architecture, PostgreSQL Deployment & RBAC

- **13-Table Relational Schema:** `machines`, `data_imports`, `sensor_readings`, `model_runs`, `anomalies`, `investigations`, `investigation_evidence`, `maintenance_records`, `generated_reports`, `maintenance_recommendations`, `work_orders`, `app_users`, and `audit_logs`.
- **SQLite vs. PostgreSQL Persistence:**
  - Local development defaults to portable SQLite (`PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=5000`, `BEGIN IMMEDIATE` migration locking).
  - For durable cloud persistence (since **Streamlit Community Cloud local SQLite files reset on container sleep/restarts**), set `DATABASE_URL="postgresql+psycopg://user:password@host:5432/dbname?sslmode=require"` (or `postgres://...`, auto-normalized to `psycopg` v3 with `pool_pre_ping=True`) in Streamlit Cloud Secrets under `[database] url = "..."`.
- **RBAC & Audit Logging (`src/services/auth_service.py`, `audit_service.py`):**
  - 4 roles: `admin`, `engineer`, `technician`, `viewer`.
  - Passwords hashed with salted **PBKDF2-HMAC-SHA256** (`200,000` iterations, `secrets.token_bytes(16)` salt, `hmac.compare_digest`). No hardcoded credentials exist in source code.
  - Default mode (`REQUIRE_AUTH=false`) allows read-only anonymous browsing (`Demo Viewer`) across all 17 pages while blocking unauthorized Work Order / Admin mutations. Set `REQUIRE_AUTH=true` and provision accounts via `IFF_ADMIN_USER`/`IFF_ADMIN_PASSWORD`, `IFF_USERS_JSON`, or `st.secrets["auth"]` to enforce full authentication.
  - `audit_logs` records actor, role, action, entity type/ID, and scrubbed metadata (automatically stripping keys containing `password`, `token`, `secret`, `hash`, `api_key`, `credential`).

---

## 8. Application Screenshots

| Fleet Overview | Model Evaluation (AI4I 2020) |
|---|---|
| ![Fleet Overview](docs/screenshots/01_fleet_overview.png) | ![Model Evaluation](docs/screenshots/09_model_evaluation.png) |

| Maintenance Recommendations | Live Monitoring & IoT Simulation |
|---|---|
| ![Recommendations](docs/screenshots/10_recommendations.png) | ![Live Monitoring](docs/screenshots/11_live_monitoring.png) |

| Remaining Useful Life (NASA C-MAPSS FD001) | Explainability & Rule Traceability |
|---|---|
| ![RUL Prediction](docs/screenshots/12_rul_prediction.png) | ![Explainability](docs/screenshots/07_explainability.png) |

---

## 9. Installation, Local Execution & Verification

### Local Setup (Python 3.11)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run dashboard/app.py
```
*(Optional environment variables: `AUTO_SEED_DEMO=true`, `REQUIRE_AUTH=true`, `IFF_ADMIN_USER`, `IFF_ADMIN_PASSWORD`, `DATABASE_URL`, `MQTT_BROKER_HOST`.)*

### Automated Verification
```powershell
python -m compileall -q .
python -m ruff check .
python -m pytest -v
```

---

## 10. Known Limitations & Future Scope

- **Benchmark Scope:** AI4I 2020 and NASA C-MAPSS `FD001` are simulated academic benchmarks (`FD001` covers 1 operating condition and HPC degradation only). Benchmark metrics never guarantee performance on unseen industrial machines without site-specific validation.
- **No Unverified Safety Claims:** Recommendations and root-cause scores provide structured decision support under human Lockout/Tagout supervision; they do not replace certified PLC interlocks or reliability engineering sign-off.
- **Future Scope:** Multi-condition C-MAPSS subsets (`FD002`–`FD004`), OPC-UA ingestion adapters, live email/Slack work-order notifications, and calibrated probabilistic failure-horizon curves.

---

## 11. Documentation Index
- [Architecture & Safeguards](docs/architecture.md) | [Data Dictionary](docs/data_dictionary.md) | [Cloud Deployment](docs/deployment.md) | [AI4I Attribution](data/benchmarks/ATTRIBUTION.md) | [C-MAPSS Attribution](data/benchmarks/cmapss/ATTRIBUTION.md) | [License (MIT)](LICENSE)
