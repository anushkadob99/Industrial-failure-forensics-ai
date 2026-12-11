# Industrial Failure Forensics AI — Implementation Plan

> **Document Status:** Approved Single Source of Truth (Baseline Plan)  
> **Repository:** `https://github.com/anushkadob99/Industrial-failure-forensics-ai`  
> **Scope Notice:** This is an educational and portfolio prototype for post-event industrial machine failure investigation. It uses synthetic data unless permissioned industrial sensor logs are supplied and must **not** be used for safety-critical maintenance decisions.

---

## 1. Project Architecture

The application follows a **strict layered modular monolith** designed for a beginner Python developer using local SQLite and Streamlit, with zero SQL queries or ML training logic inside UI pages.

```text
+-------------------------------------------------------------------------+
|                    STREAMLIT DASHBOARD (dashboard/)                     |
|  app.py | ui.py | pages/ (overview, machines, upload, monitoring,       |
|  anomaly_analysis, investigations, event_timeline, what_if, reports,    |
|  settings)                                                              |
+------------------------------------+------------------------------------+
                                     | Calls service functions only
                                     v
+-------------------------------------------------------------------------+
|                      SERVICE LAYER (src/services/)                      |
|  csv_import_service | monitoring_service | anomaly_service |            |
|  investigation_service | report_service                                 |
+----+-----------------------+-----------------------+--------------------+
     |                       |                       |
     v                       v                       v
+-----------------+   +-------------------+   +---------------------------+
| DATA & QUALITY  |   |   AI / ML LAYER   |   |  FORENSICS ENGINE         |
| (src/data/,     |   |   (src/ml/)       |   |  (src/forensics/)         |
|  src/utils/)    |   |                   |   |                           |
| - synthetic gen |   | - preprocessing   |   | - evidence extraction     |
| - CSV validator |   |   (past-only lags)|   | - event reconstruction    |
| - freshness     |   | - IsolationForest |   | - relationship analysis   |
|   (LIVE/RECENT/ |   | - RandomForest    |   | - hypothesis scoring      |
|    STALE)       |   | - evaluation      |   | - what-if scenarios       |
|                 |   | - model_registry  |   |                           |
+--------+--------+   +---------+---------+   +-------------+-------------+
         |                      |                           |
         +----------------------+---------------------------+
                                |
                                v
+-------------------------------------------------------------------------+
|              PERSISTENCE LAYER (src/database/ -> SQLite)                |
|  connection.py | models.py (9 SQLAlchemy tables) | repository.py (CRUD) |
+-------------------------------------------------------------------------+
                                |
                                v
+-------------------------------------------------------------------------+
|                   EXPORT LAYER (ReportLab / CSV)                        |
|  PDF Investigation Report + CSV Evidence Export (reports/)              |
+-------------------------------------------------------------------------+
```

### Core Architectural Rules
1. **Strict Separation of Concerns:** Streamlit pages (`dashboard/pages/`) call only functions in `src/services/`. Never put SQL queries or ML training logic inside UI pages.
2. **Database Access Isolation:** All ORM queries and CRUD operations live in `src/database/`.
3. **ML & Preprocessing Isolation:** Data transformations live in `src/ml/preprocessing.py`; detectors/classifiers/evaluation live in `src/ml/`.
4. **Structured Forensic Evidence:** `src/forensics/` returns structured evidence objects/dictionaries (supporting evidence, contradicting evidence, missing data, confidence band), not just free-form text.
5. **Traceable Predictions:** Every anomaly score and fault classification records `model_name`, `model_version`, `timestamp`, `feature_window`, and input data reference.
6. **No Future Data Leakage:** Historical ML evaluation and anomaly detection use strictly chronological splits (`baseline/train` first, `score/test` later) and past-only rolling/lag features.
7. **Honest Data Provenance:** Synthetic/demo datasets are explicitly tagged (`source_label`) and never silently mixed with uploaded industrial logs. Stale data is never labeled `LIVE`.

---

## 2. Complete Feature Breakdown

| Module | Name | Functional Scope (Planned) |
| :--- | :--- | :--- |
| **A** | **Fleet Overview** | Machine count, active investigations, recorded incidents, latest import, data freshness badge, recent anomaly count, machine summary table, sensor trend summaries. |
| **B** | **Machine Registry** | Create/edit/archive machines (`machine_id`, `name`, `machine_type`, `location`, `installation_date`, sensor channels, units, illustrative thresholds, notes, `enabled` flag). |
| **C** | **CSV Ingestion** | Upload CSV, column mapping, preview before commit, type checks, timezone-consistent timestamp parsing, missing-value handling, physically implausible-value flagging (flagged, not silently deleted), duplicate detection, import confirmation & summary. |
| **D** | **Data Quality** | Missingness %, duplicate counts, time gaps, out-of-order timestamps, sensor flatlines, out-of-range flags, sampling interval stats, coverage chart. |
| **E** | **Sensor Monitoring** | Machine selector, date-range filter, interactive Plotly trends for `temperature`, `vibration`, `voltage`, `current`, `rpm`, `load`; latest timestamp + `LIVE` / `RECENT` / `STALE` freshness indicator; anomaly overlays & event markers. |
| **F** | **Anomaly Detection** | Unsupervised `IsolationForest` fitted only on a selected historical baseline window; scores later readings; configurable contamination/threshold; anomaly list with sensor context, stored metadata, engineering threshold comparison, and investigator false-positive review. |
| **G** | **Fault Classification** | Supervised `RandomForestClassifier` (`normal`, `overheating`, `abnormal_vibration`, `voltage_instability`) trained only when provenance-known labels exist; chronological split + optional time gap; `class_weight` handling; accuracy, macro P/R/F1, per-class metrics, confusion matrix; confidence `< 0.60` labeled `uncertain`. |
| **H** | **Investigation Case** | Create/manage incident cases (`title`, `machine_id`, incident window, observed symptoms, investigator notes, workflow status, linked anomaly IDs, evidence items, reviewer audit history). |
| **I** | **Root-Cause Hypotheses** | Transparent deterministic rule/score engine combining threshold exceedances, change points/trends, temporal order, model outputs, contradictory evidence, and data-quality penalties; ranked hypotheses labeled `possible hypothesis` / `needs engineer review` (never claiming absolute proof). |
| **J** | **Event Reconstruction** | Chronological incident timeline (`baseline -> first deviation -> escalation -> alarm/anomaly -> stoppage/incident -> recovery/maintenance`), explicit missing-data intervals, and audited manual investigator event edits. |
| **K** | **Sensor Relationship Analysis** | Pearson/Spearman correlation matrix and lagged cross-correlation exploration for selected pairs, minimum sample guardrails, and explicit warning that correlation does not prove causation. |
| **L** | **What-If Simulator** | Interactive scenario editor where users adjust sensor values/trends and rerun threshold/rule/model evaluation side-by-side against baseline, permanently labeled `"Hypothetical scenario — not a prediction of plant behaviour"`. |
| **M** | **Explainability** | Random Forest global/permutation feature importance + per-case feature comparisons; exact rule/threshold/evidence ID breakdowns; optional SHAP deferred until core app stability and runtime/size verification. |
| **N** | **Reports & Exports** | ReportLab PDF investigation report (machine info, time window, charts, data quality, anomalies, ranked hypotheses, confidence, model versions, reviewer notes, limitations) + CSV evidence export. |
| **O** | **Administration / Settings** | Threshold configuration, model parameters, import settings, machine management, app metadata/disclaimers, and demo-data reset. |

---

## 3. Folder and File Structure

*Create files incrementally when their Sprint/Issue begins rather than creating empty placeholder modules upfront.*

```text
Industrial-failure-forensics-ai/
|-- dashboard/
|   |-- app.py                        # Streamlit entrypoint & navigation
|   |-- ui.py                         # Shared UI helpers, freshness badges, disclaimers
|   `-- pages/
|       |-- overview.py               # Module A: Fleet overview
|       |-- machines.py               # Module B: Machine registry
|       |-- data_upload.py            # Module C & D: CSV upload, preview, data quality
|       |-- monitoring.py             # Module E: Sensor trend monitoring
|       |-- anomaly_analysis.py       # Module F & G: Isolation Forest & Random Forest
|       |-- investigations.py         # Module H, I & K: Cases, hypotheses, relationships
|       |-- event_timeline.py         # Module J: Event reconstruction timeline
|       |-- what_if.py                # Module L: Hypothetical scenario simulator
|       |-- reports.py                # Module M & N: Explainability & PDF/CSV export
|       `-- settings.py               # Module O: Thresholds, model settings, demo reset
|-- src/
|   |-- __init__.py
|   |-- config.py                     # App paths, DB URL, thresholds, constants
|   |-- database/
|   |   |-- models.py                 # SQLAlchemy ORM models (9 tables)
|   |   |-- connection.py             # Engine, SessionLocal, init_db()
|   |   `-- repository.py             # CRUD & query functions
|   |-- data/
|   |   |-- synthetic_generator.py    # Reproducible labelled demo dataset generator
|   |   `-- sample_data.py            # Demo seeding helpers (tagged as synthetic)
|   |-- services/
|   |   |-- csv_import_service.py     # Validate, preview, deduplicate, persist CSVs
|   |   |-- monitoring_service.py     # Aggregations, freshness, trend payloads
|   |   |-- anomaly_service.py        # Orchestrate IsolationForest & RandomForest runs
|   |   |-- investigation_service.py  # Cases, evidence, timeline, hypotheses, what-if
|   |   `-- report_service.py         # ReportLab PDF & CSV evidence generation
|   |-- ml/
|   |   |-- preprocessing.py          # Chronological sorting, past-only lags, scalers
|   |   |-- anomaly_detector.py       # IsolationForest wrapper & scoring
|   |   |-- fault_classifier.py       # RandomForestClassifier wrapper & uncertainty
|   |   |-- evaluation.py             # Time-aware splits, P/R/F1, confusion matrix
|   |   `-- model_registry.py         # Save/load artifacts & model_runs metadata
|   |-- forensics/
|   |   |-- evidence.py               # Structured evidence extraction
|   |   |-- root_cause.py             # Rule-based hypothesis scorer
|   |   |-- event_reconstruction.py   # Ordered timeline & gap detection
|   |   |-- relationships.py          # Correlation & lagged cross-correlation
|   |   `-- what_if.py                # Hypothetical scenario recalculation
|   `-- utils/
|       |-- freshness.py              # LIVE / RECENT / STALE classification
|       `-- validators.py             # Schema, timestamp, range & flatline checks
|-- data/
|   |-- raw/                          # Local raw CSVs (gitignored)
|   |-- processed/                    # Local processed data (gitignored)
|   `-- .gitkeep
|-- models/                           # Saved .joblib models (gitignored)
|-- reports/                          # Generated PDFs/CSVs (gitignored)
|-- docs/
|   |-- implementation_plan.md        # Single source of truth roadmap
|   |-- architecture.md               # System diagram & architectural boundaries
|   |-- data_dictionary.md            # CSV contract & SQLite schema documentation
|   `-- sample_sensor_data.csv        # Small safe synthetic sample CSV for quick demos
|-- tests/
|   |-- conftest.py                   # In-memory/temp SQLite fixtures & sample DataFrames
|   `-- test_*.py                   # Unit, DB, ML, service integration & UI smoke tests
|-- .github/
|   |-- ISSUE_TEMPLATE/
|   |   |-- feature_task.md
|   |   |-- bug_report.md
|   |   `-- config.yml
|   |-- PULL_REQUEST_TEMPLATE.md
|   `-- workflows/
|       `-- ci.yml                    # Automated PR compile, lint & pytest checks
|-- .gitignore
|-- requirements.txt                  # Concise compatible dependency ranges
|-- CONTRIBUTING.md                   # Branching, PR, and beginner workflow guide
|-- README.md
`-- LICENSE
```

---

## 4. Technology Stack and Compatible Versions

Target Python runtime: **Python 3.11** (or **Python 3.12**). Python 3.11 is recommended for widest Windows wheel availability and Streamlit Community Cloud compatibility.

| Layer | Technology | Recommended `requirements.txt` Range | Purpose |
| :--- | :--- | :--- | :--- |
| **Language** | Python | `3.11.x` (or `3.12.x`) | Core runtime |
| **Dashboard UI** | Streamlit | `streamlit>=1.38,<2.0` | Multi-page interactive web dashboard |
| **Data Handling** | Pandas, NumPy | `pandas>=2.2,<2.3`, `numpy>=1.26,<2.2` | CSV parsing, validation, time-series transforms |
| **Visualization** | Plotly | `plotly>=5.22,<6.0` | Interactive trends, anomaly overlays, confusion matrix, correlations |
| **Machine Learning** | scikit-learn, Joblib | `scikit-learn>=1.5,<1.7`, `joblib>=1.4,<2.0` | Isolation Forest, Random Forest, preprocessing, metrics, persistence |
| **Persistence** | SQLAlchemy + SQLite | `sqlalchemy>=2.0,<2.1` | ORM + local relational DB (`sqlite3` built-in) |
| **PDF Export** | ReportLab | `reportlab>=4.2,<5.0` | Programmatic PDF investigation report generation |
| **Testing** | pytest | `pytest>=8.2,<9.0` | Unit, database, ML, integration & UI smoke tests |
| **Code Quality** | ruff *(optional/CI)* | `ruff>=0.6,<1.0` | Linting and style checks |
| **Explainability (Extra)** | SHAP *(deferred)* | *(Optional in Sprint 3 only if size/runtime allow)* | Built-in RF permutation/feature importance comes first |
| **Cloud DB (Optional)** | Supabase PostgreSQL | *(Deferred unless persistent cloud DB is needed)* | Free-tier hosted DB alternative to ephemeral container SQLite |

---

## 5. Database Design & CSV Data Contract

### A. Minimum CSV Contract

| Column | Type / Example | Contract Rule |
| :--- | :--- | :--- |
| `timestamp` | `2026-12-01 08:00:00` | **Required.** Parsed to consistent timezone policy. |
| `machine_id` | `M-100` | **Required.** Maps to registered machine or explicit register prompt. |
| `temperature` | `61.2` | Optional sensor (°C only if declared by source). |
| `vibration` | `2.1` | Optional sensor (unit declared, e.g., mm/s RMS). |
| `voltage` | `229.5` | Optional sensor (volts). |
| `current` | `9.8` | Optional sensor (amps). |
| `rpm` | `1448` | Optional sensor (revolutions/minute). |
| `load` | `62.0` | Optional sensor (% only if defined by source). |
| `failure_label` | `normal` | Optional training label; never assumed ground truth without provenance. |

**Validation Rules:** Require `timestamp`, `machine_id`, and **at least one** valid numeric sensor field. Values outside machine-configured illustrative ranges are **flagged with row-level reasons for review**, not silently deleted.

### B. SQLite / SQLAlchemy Schema (9 Tables)

| # | Table | Key Columns & Purpose |
| :--- | :--- | :--- |
| 1 | `machines` | `id`, `machine_id` (unique), `name`, `machine_type`, `location`, `installation_date`, `sensor_config_json` (units/thresholds), `notes`, `enabled`, `created_at` |
| 2 | `data_imports` | `id`, `filename`, `imported_at`, `total_rows`, `accepted_rows`, `flagged_rows`, `rejected_rows`, `source_label` (`synthetic_demo` / `uploaded_csv`), `checksum` (SHA-256) |
| 3 | `sensor_readings` | `id`, `machine_id` (FK), `import_id` (FK), `device_channel` (nullable/default), `timestamp`, `temperature`, `vibration`, `voltage`, `current`, `rpm`, `load`, `failure_label`, `is_imputed`, `quality_flag`, `quality_reason` *(uniqueness contract includes `device_channel` if multi-device logs share timestamps)* |
| 4 | `anomalies` | `id`, `machine_id` (FK), `reading_id` (FK), `model_run_id` (FK), `timestamp`, `anomaly_score`, `is_anomaly`, `threshold_used`, `detector_version`, `detected_at`, `review_status` (`unreviewed` / `confirmed` / `false_positive`), `reviewer_notes` |
| 5 | `investigations` | `id`, `machine_id` (FK), `title`, `incident_start`, `incident_end`, `status` (`open` / `in_review` / `closed`), `observed_symptoms`, `notes`, `created_at`, `updated_at`, `reviewed_by`, `reviewed_at` |
| 6 | `investigation_evidence` | `id`, `investigation_id` (FK), `evidence_type` (`sensor_threshold` / `anomaly` / `classifier` / `manual_note` / `timeline_event`), `reading_id` (nullable FK), `anomaly_id` (nullable FK), `stance` (`supporting` / `contradicting` / `missing` / `context`), `description`, `created_by`, `created_at` |
| 7 | `maintenance_records` | `id`, `machine_id` (FK), `event_date`, `action`, `notes`, `downtime_minutes`, `created_at` |
| 8 | `model_runs` | `id`, `machine_id` (nullable FK), `model_name` (`isolation_forest` / `random_forest`), `model_version`, `random_seed`, `train_start`, `train_end`, `feature_schema_json`, `metrics_json`, `artifact_path`, `created_at` |
| 9 | `generated_reports` | `id`, `investigation_id` (FK), `report_type` (`pdf` / `csv`), `file_path`, `report_version`, `generated_at` |

---

## 6. AI/ML & Forensic Implementation Strategy

1. **Preprocessing (`src/ml/preprocessing.py`):**
   - Sort strictly by `(machine_id, timestamp)`.
   - Detect duplicates, time gaps, missing values, flatlines, and outliers.
   - Mark any imputed row (`is_imputed = True`); never silently interpolate across large gaps or failure boundaries.
   - Fit scalers/imputers on training/baseline data only; apply `.transform()` to later data.
   - Create lag/rolling features using **past rows only** (e.g., previous 6 readings).
2. **Isolation Forest (`src/ml/anomaly_detector.py`):**
   - Unsupervised detector for unusual sensor combinations vs. historical baseline (not a fault diagnosis engine).
   - Fit only on selected earlier baseline window; score later unseen readings.
   - Record `random_state`, feature list, baseline window, threshold/contamination, and compare side-by-side with engineering threshold rules.
3. **Random Forest (`src/ml/fault_classifier.py`):**
   - Classes: `normal`, `overheating`, `abnormal_vibration`, `voltage_instability`.
   - Train only on provenance-known labelled data; label synthetic metrics as simulator-only.
   - Time-aware train/test split (earlier train, later test, optional time gap); use `class_weight` where justified and compare against an `always-normal` baseline.
   - Report accuracy, macro precision/recall/F1, per-class metrics, and confusion matrix. Confidence `< 0.60` outputs **`uncertain`**.
4. **Forensic Reasoning (`src/forensics/`):**
   - **Root-Cause Hypotheses:** Deterministic rules weighting threshold exceedance, change-point/trend order, temporal precedence before stoppage, ML outputs, contradictory evidence, and data-quality gaps. Ranked as `"possible hypothesis"` / `"needs engineer review"`.
   - **Event Reconstruction:** Ordered sequence (`baseline -> first deviation -> escalation -> alarm/anomaly -> stoppage/incident -> recovery/maintenance`), explicit missing-time intervals, and audited manual edits.
   - **Sensor Relationships:** Pearson/Spearman correlation + lagged cross-correlation with minimum-observation guardrail and `"Correlation does not prove causation"` warning.
   - **What-If Simulator:** Adjust selected sensor values/trends and rerun rules/models vs. baseline with permanent `"Hypothetical scenario — not a prediction of plant behaviour"` banner.
   - **Explainability:** Random Forest permutation/feature importance + per-case feature delta + rule evidence IDs (optional SHAP deferred until core stability).

---

## 7. Sprint-Wise Implementation Sequence & Backlog

### Product Backlog (MoSCoW)
- **Must Have (`priority:critical`):** `#1–#4`, `#7–#9`, `#12`, `#15–#18`, `#22–#25`
- **Should Have (`priority:high`):** `#5–#6`, `#10–#11`, `#13–#14`, `#19–#21`, `#26`
- **Could Have (`priority:medium`):** Optional `ruff` pre-commit polish, extra threshold presets, optional SHAP (only if lightweight/stable)
- **Future Enhancements (`priority:low`):** Supabase PostgreSQL production adapter, user auth, live PLC/SCADA connectors, real-plant calibrated probabilities

### Milestones, Sprints & Issues (#1–#26)

| Milestone / Sprint | Sprint Goal | Issues | Dependencies | Deliverables & Exit Condition |
| :--- | :--- | :--- | :--- | :--- |
| **M0 — Foundation**<br>*(Sprint 0)* | Clean runnable repo, DB schema, demo data, basic UI, CI | **#1** Repo structure, `.gitignore`, docs baseline<br>**#2** `.venv` & `requirements.txt`<br>**#3** SQLAlchemy 9-table models & `init_db()`<br>**#4** Repository CRUD & DB tests<br>**#5** Reproducible synthetic sensor dataset<br>**#6** Streamlit navigation & Overview page | `#1 -> #2 -> #3 -> #4`; `#5` & `#6` depend on `#3/#4` | Local Streamlit app boots, seeds demo data cleanly, `pytest` & CI pass; M0 closed. |
| **M1 — Data + ML**<br>*(Sprint 1)* | End-to-end CSV import, quality, monitoring & ML scoring | **#7** CSV column, type, timestamp & range validation<br>**#8** Import preview, confirm & summary<br>**#9** Prevent duplicate sensor ingestion<br>**#10** Data quality metrics & `LIVE/RECENT/STALE` freshness<br>**#11** Monitoring charts & filters<br>**#12** Chronological Isolation Forest detector<br>**#13** Time-aware Random Forest classifier<br>**#14** Metrics, confusion matrix & `<0.60` uncertain state | Depends on M0; `#8–#11` depend on `#7`; `#12–#14` depend on `#4/#5/#7` | Upload sample CSV -> validate -> import -> inspect trends -> run Isolation Forest & Random Forest end-to-end; M1 closed. |
| **M2 — Forensic Core**<br>*(Sprint 2)* | Traceable incident cases, evidence, timeline & hypotheses | **#15** Investigation case CRUD & status workflow<br>**#16** Attach evidence & investigator notes<br>**#17** Transparent root-cause hypothesis rules<br>**#18** Event reconstruction timeline & gaps<br>**#19** Sensor correlation & lagged relationship analysis | Depends on M1 (`#10–#14`); `#16–#19` depend on `#15` | Reviewer creates an incident case, inspects timeline & correlations, and traces ranked hypotheses; M2 closed. |
| **M3 — Product Finish**<br>*(Sprint 3)* | What-if simulation, explainability, PDF/CSV reports & UX | **#20** What-if scenario editor & comparison<br>**#21** Explainability panel (RF importance + rule evidence)<br>**#22** ReportLab PDF & CSV investigation reports (+ UX polish) | Depends on M2 (`#15–#19`) | One complete investigation PDF & CSV exported with charts, quality, evidence, model version & caveats; M3 closed. |
| **M4 — Release & QA**<br>*(Sprint 4)* | Regression tests, docs, free deployment & `v1.0.0` | **#23** Full integration & regression test suite<br>**#24** `architecture.md`, `data_dictionary.md`, README & limitations<br>**#25** Deploy & verify Streamlit Community Cloud app<br>**#26** Screenshots, 2–3 min demo walkthrough & `v1.0.0` release | Depends on M3 (`#20–#22`) | Clean install tested, CI green, public Streamlit URL verified with persistence caveats, `v1.0.0` released; M4 closed. |

---

## 8. Testing Strategy

1. **Unit Tests:** CSV validators, timestamp parsing, freshness labels, past-only rolling/lag features, anomaly scoring, hypothesis scoring.
2. **Database Tests:** SQLite CRUD, foreign keys, checksum duplicate prevention, transaction rollback, reading uniqueness contract.
3. **ML Verification Tests:** Chronological split checks (zero future timestamps in training), deterministic seed reproducibility, small/empty baseline errors, `uncertain` `< 0.60` threshold, macro F1 & imbalance checks.
4. **Service Integration Tests:** Full flow `CSV -> validation -> repository -> SQLite -> preprocessing -> ML -> investigation evidence -> report export`.
5. **UI Smoke Tests:** Streamlit page imports/renders, empty DB states, invalid CSV warnings, chart rendering, report download bytes.
6. **Deployment Verification:** Clean `.venv` install from `requirements.txt`, public app boot, demo seeding, upload limits.

**Local Verification Commands (Windows PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
python -m compileall -q src dashboard tests
python -m pytest -v
```

---

## 9. Deployment Strategy

- **Primary Free Platform:** **Streamlit Community Cloud** (`main` branch, `dashboard/app.py`, `requirements.txt`).
- **Ephemeral SQLite Notice:** Local SQLite in Streamlit Community Cloud's container is **ephemeral** and can reset across restarts/redeploys.
  - The deployed demo auto-seeds clearly tagged **synthetic demo data** on empty startup and discloses non-permanent hosted storage in the UI and README.
  - Optional future upgrade: Supabase PostgreSQL via Streamlit Secrets (`DATABASE_URL`) using the same SQLAlchemy models.
- **Release Hygiene:** Never commit secrets, `.db` files, raw private CSVs, or `.joblib`/`.pdf` binaries. State clearly that this is a learning prototype, not certified industrial safety software.

---

## 10. Definition of Done (DoD)

### Global DoD (Every Issue & PR)
- Acceptance criteria satisfied and manually verified.
- Tests added/updated and passing locally + in GitHub Actions CI.
- `python -m compileall -q src dashboard tests` passes with zero errors.
- No secrets, `.db` files, private CSVs, or generated model/PDF binaries committed.
- Docs (`README.md` / `docs/`) updated if user workflow or setup changed.
- Dedicated branch (`feature/issue-<N>-<slug>` / `fix/...` / `docs/...` / `test/...`), PR linked with `Closes #<N>`, approved before merging to `main`.

### Feature-Group DoD
- **Foundation & DB (M0):** `streamlit run dashboard/app.py` starts cleanly; 9 tables initialize on fresh SQLite; demo seed is idempotent and tagged synthetic.
- **CSV & Data Quality (M1):** Invalid timestamps/ranges show row-level reasons; preview blocks commit until confirmed; duplicate imports are prevented; freshness accurately shows `LIVE`/`RECENT`/`STALE`.
- **ML Models (M1):** Tests verify zero future leakage; classifier reports macro P/R/F1 + confusion matrix; `< 0.60` shows `uncertain`; synthetic scores are clearly labeled simulator-only.
- **Forensic Engine (M2):** Cases persist linked evidence & audited manual edits; hypotheses show supporting, contradicting, and missing evidence; timeline shows gaps; relationship views warn that correlation != causation.
- **What-If, Explainability & Reports (M3):** What-if displays the permanent hypothetical label; PDF downloads cleanly with charts, quality metrics, evidence, model versions, reviewer notes, and limitations.
- **QA & Release (M4):** Fresh install passes; CI is green; `architecture.md`, `data_dictionary.md`, and screenshots exist; public Streamlit URL verified; `v1.0.0` release notes document limitations.

---

## GitHub Workflow & Branching Quick Reference

- **Labels:** `priority:critical/high/medium/low`, `type:feature/bug/documentation/testing/refactor/research`, `area:frontend/backend/database/machine-learning/explainable-ai/deployment`, `status:backlog/ready/in-progress/review/blocked`.
- **Project Board Columns:** `Backlog` → `Ready` → `In Progress` → `In Review` → `Done` (+ `Blocked`).
- **Branch Naming:** `feature/issue-<N>-<slug>`, `fix/issue-<N>-<slug>`, `docs/issue-<N>-<slug>`, `test/issue-<N>-<slug>`.
- **PR Title Convention:** `feat: <summary> (#<N>)` (or `fix:`, `docs:`, `test:`), with `Closes #<N>` in the PR body.
