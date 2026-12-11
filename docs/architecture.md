# System Architecture — Industrial Failure Forensics AI

Industrial Failure Forensics AI is an educational, post-event forensic investigation workbench built with a strict separation between the Streamlit presentation layer, service orchestration, domain ML/forensics engines, and SQLAlchemy persistence.

## 1. Layered Architecture

```
dashboard/                  # Streamlit UI pages & navigation only (no SQL or ML fitting)
  app.py                    # Multi-page router (11 pages) + startup DB initialization
  ui.py                     # Shared header & prototype limitation banner
  pages/
    overview.py             # Fleet Overview & KPIs
    machines.py             # Machine Registry & Maintenance Markers
    data_upload.py          # CSV Schema Validation, Preview, Deduplication & Data Quality
    monitoring.py           # Interactive Plotly Multi-Sensor Monitoring
    anomaly_analysis.py     # Chronological Isolation Forest & Random Forest Evaluation
    investigations.py       # Investigation Case CRUD, Evidence, Hypotheses & Relationships
    event_timeline.py       # Chronological Event Reconstruction Timeline & Manual Audit
    what_if.py              # Non-Destructive Hypothetical What-If Simulator
    explainability.py       # Random Forest Importance, Baseline Deltas & Rule Traceability
    reports.py              # ReportLab PDF & CSV Evidence Exports
    settings.py             # Per-Machine Threshold Bounds, Demo Reset & Limitations

src/
  config.py                 # Central portable paths, sensor units, and illustrative bounds
  services/                 # Transaction-safe workflow orchestration & typed exceptions
    monitoring_service.py   # Fleet summary, seeding, machine CRUD, monitoring payloads, reset
    csv_import_service.py   # Preview (read-only), confirm import, SHA-256 deduplication
    anomaly_service.py      # Runs Isolation Forest & Random Forest, logs ModelRun/Anomaly rows
    investigation_service.py# Cases, evidence, hypotheses, timeline, relationships, what-if, XAI
    report_service.py       # ReportLab PDF & UTF-8 CSV generation + generated_reports log
  database/                 # SQLAlchemy 2.x ORM & isolated repository functions
    connection.py           # Engine factory with SQLite PRAGMA foreign_keys=ON & session lifecycle
    models.py               # 9 relational tables
    repository.py           # Parameterized ORM CRUD & delete restrictions
  data/                     # Synthetic telemetry generation & seeding (tagged synthetic_demo)
    synthetic_generator.py  # Seeded deterministic 4-machine scenarios
    sample_data.py          # Idempotent DB seeder using SHA-256 checksum
  ml/                       # Time-series ML pipeline with anti-leakage controls
    preprocessing.py        # Past-only rolling/lag features & BaselinePreprocessor
    anomaly_detector.py     # Chronological Isolation Forest + illustrative threshold checks
    fault_classifier.py     # Time-aware Random Forest classifier & uncertainty threshold gating
    evaluation.py           # Confusion matrix, macro-F1, and always-normal baseline comparison
    model_registry.py       # joblib bundle serialization under models/
  forensics/                # Deterministic rules & exploratory forensic tools
    evidence.py             # Anomaly & threshold evidence extraction helpers
    root_cause.py           # Transparent additive rule scoring + contradiction/quality penalties
    event_reconstruction.py # Baseline -> deviation -> escalation -> alarm -> recovery + data gaps
    relationships.py        # Pearson/Spearman matrices & lagged cross-correlation with guardrails
    what_if.py              # Read-only in-memory baseline vs. override sensitivity simulation
    explainability.py       # MDI/permutation feature importance, z-score deltas, rule ID audit
  utils/
    validators.py           # CSV schema, timestamp parsing, NaN, and plausibility validation
    freshness.py            # LIVE / RECENT / HISTORICAL / NO DATA & missingness/gap checks
```

## 2. Core Data Flow

1. **Ingestion (`csv_import_service` + `validators`):** Uploaded CSV bytes are decoded, checked for schema columns (`timestamp`, `machine_id`), parsed to UTC, checked against machine-specific or illustrative plausibility ranges (`src/config.py`), deduplicated by SHA-256 file checksum and `(machine_id, device_channel, timestamp)`, and persisted into `data_imports` + `sensor_readings`.
2. **Monitoring & Quality (`monitoring_service` + `freshness`):** Telemetry is queried chronologically per machine. Freshness status compares the newest reading against current UTC time (`LIVE <= 15 min`, `RECENT <= 24 h`, otherwise `HISTORICAL / STALE`) so historical synthetic logs are never mislabeled as live telemetry.
3. **Anomaly Detection & Classification (`src/ml/`):**
   - Telemetry is split **strictly chronologically** (earlier timestamps for fitting, strictly later timestamps for scoring/testing; optional temporal gap supported).
   - Engineered features (`roll_mean`, `roll_std`, `diff`, `lag_1`) use only past and current rows (`.rolling()`, `.diff()`, `.shift(1)`).
   - `BaselinePreprocessor` (median imputer + `StandardScaler`) is fit **exclusively** on the training/baseline split.
   - Classifier predictions with `max(predict_proba) < 0.60` are automatically gated to `"uncertain"`.
4. **Forensic Investigation & Reporting (`src/forensics/` + `report_service`):**
   - Investigators open time-bounded cases (`investigations`), link anomaly/reading evidence (`investigation_evidence`), reconstruct chronological sequences with explicit telemetry gaps (`event_reconstruction.py`), rank deterministic hypotheses (`root_cause.py`) separately from ML scores, inspect correlations/lags (`relationships.py`), explore in-memory overrides (`what_if.py`), audit driver traceability (`explainability.py`), and export ReportLab PDF + CSV bundles logged in `generated_reports`.

## 3. Epistemic, Leakage, and Causation Safeguards

- **Statistical Anomaly != Confirmed Fault:** High Isolation Forest anomaly scores only flag unusual operating points; human review status (`unreviewed`, `confirmed`, `false_positive`) is tracked per anomaly.
- **Possibility vs. Proof:** Deterministic hypothesis scores (`0–100`) are explicitly labeled *"Possible hypothesis — needs engineer review"* and penalized for missing telemetry gaps or contradicting investigator notes.
- **Correlation != Causation:** Relationship heatmaps and lag plots require a minimum sample count (`DEFAULT_MIN_SAMPLES = 15`) and permanently display warnings that shared load or operating modes can explain correlations.
- **Non-Destructive What-If:** `what_if.py` operates strictly on deep-copied in-memory DataFrames and never modifies SQLite `sensor_readings`.
- **SQLite Ephemeral Cloud Caveat:** Local file SQLite (`data/industrial_forensics.db`) persists across local restarts, whereas free ephemeral cloud containers (such as Streamlit Community Cloud) reset local disk storage on sleep or redeploy unless an external database (`DATABASE_URL`) is attached.
