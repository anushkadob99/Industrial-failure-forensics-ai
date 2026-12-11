# Data Dictionary & Schema Reference

All relational tables are defined using SQLAlchemy 2.x declarative models in `src/database/models.py` with SQLite foreign-key enforcement (`PRAGMA foreign_keys=ON` in `src/database/connection.py`).

## 1. SQLite Relational Tables (9 Tables)

### `machines`
Registry of monitored industrial equipment and per-machine illustrative bounds.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Internal surrogate key |
| `machine_id` | String(64) | Unique, Indexed, Not Null | Business identifier (e.g., `M-101`) |
| `name` | String(120) | Not Null | Human-readable asset name |
| `machine_type` | String(80) | Not Null | Asset category (e.g., `Coolant Pump`) |
| `location` | String(120) | Nullable | Plant zone or bay |
| `installation_date` | Date | Nullable | Commissioning date |
| `sensor_config_json` | JSON | Nullable | Optional per-sensor unit and warning bounds |
| `notes` | Text | Nullable | Engineering/maintenance notes |
| `enabled` | Boolean | Default `True`, Not Null | Active vs. archived status |
| `created_at` | DateTime(TZ) | Default UTC now, Not Null | Creation timestamp (UTC) |

### `data_imports`
Audit log of every synthetic seed and uploaded CSV ingestion batch.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Batch ID |
| `filename` | String(255) | Not Null | Uploaded filename or synthetic batch name |
| `imported_at` | DateTime(TZ) | Default UTC now, Not Null | Ingestion timestamp (UTC) |
| `total_rows` | Integer | Default `0`, Not Null | Total rows inspected |
| `accepted_rows` | Integer | Default `0`, Not Null | Rows passing validation |
| `flagged_rows` | Integer | Default `0`, Not Null | Accepted rows with plausibility warnings |
| `rejected_rows` | Integer | Default `0`, Not Null | Malformed rows excluded |
| `source_label` | String(50) | Not Null | Provenance (`synthetic_demo`, `uploaded_csv`, etc.) |
| `checksum` | String(64) | Unique, Indexed, Not Null | SHA-256 digest preventing duplicate file import |

### `sensor_readings`
Time-series industrial telemetry observations. Unique composite key prevents duplicate ingestion across retries.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Observation ID |
| `machine_id` | String | FK -> `machines.machine_id` (`ON UPDATE CASCADE`, `ON DELETE RESTRICT`), Indexed, Not Null | Target asset |
| `import_id` | Integer | FK -> `data_imports.id` (`ON DELETE CASCADE`), Indexed, Not Null | Source ingestion batch |
| `device_channel` | String(64) | Default `"default"`, Not Null | Channel identifier (part of unique key) |
| `timestamp` | DateTime(TZ) | Indexed, Not Null | Observation timestamp normalized to UTC |
| `temperature` | Float | Nullable | Temperature (`°C`) |
| `vibration` | Float | Nullable | RMS vibration (`mm/s RMS`) |
| `voltage` | Float | Nullable | Supply voltage (`V`) |
| `current` | Float | Nullable | Motor current (`A`) |
| `rpm` | Float | Nullable | Rotational speed (`rev/min`) |
| `load` | Float | Nullable | Mechanical load (`%`) |
| `failure_label` | String(64) | Nullable | Optional fault class (`normal`, `overheating`, `abnormal_vibration`, `voltage_instability`) |
| `is_imputed` | Boolean | Default `False`, Not Null | Reserved flag for explicit imputation tracking |
| `quality_flag` | String(32) | Default `"ok"`, Not Null | Row-level validation status (`ok`, `flagged`) |
| `quality_reason` | Text | Nullable | Human-readable warning explanation |

- **Unique Constraint:** `uq_reading_machine_channel_ts` on `(machine_id, device_channel, timestamp)`
- **Composite Index:** `ix_sensor_readings_machine_ts` on `(machine_id, timestamp)`

### `model_runs`
Metadata, parameters, evaluation metrics, and artifact links for trained ML runs.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Model run ID |
| `machine_id` | String | FK -> `machines.machine_id` (`ON UPDATE CASCADE`, `ON DELETE SET NULL`), Nullable | Optional scoped machine (`NULL` for fleet-wide classifier) |
| `model_name` | String(64) | Not Null | `isolation_forest` or `random_forest` |
| `model_version` | String(64) | Not Null | Version identifier (`iforest-1.0`, `rf-1.0`) |
| `random_seed` | Integer | Nullable | Seed for deterministic training |
| `train_start` / `train_end` | DateTime(TZ) | Nullable | Chronological training window bounds |
| `feature_schema_json` | JSON | Nullable | Ordered engineered feature names and classes |
| `metrics_json` | JSON | Nullable | Evaluation accuracy, macro F1, baseline accuracy, confusion matrix |
| `artifact_path` | String(255) | Nullable | Local `.joblib` file path under `models/` |
| `created_at` | DateTime(TZ) | Default UTC now, Not Null | Run timestamp (UTC) |

### `anomalies`
Persisted Isolation Forest anomaly flags with human triage workflow.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Anomaly ID |
| `machine_id` | String | FK -> `machines.machine_id` (`ON UPDATE CASCADE`, `ON DELETE RESTRICT`), Indexed, Not Null | Asset ID |
| `reading_id` | Integer | FK -> `sensor_readings.id` (`ON DELETE CASCADE`), Indexed, Not Null | Triggering observation |
| `model_run_id` | Integer | FK -> `model_runs.id` (`ON DELETE SET NULL`), Indexed, Nullable | Producing detector run |
| `timestamp` | DateTime(TZ) | Indexed, Not Null | Timestamp of anomalous row |
| `anomaly_score` | Float | Not Null | Isolation Forest `decision_function` score |
| `is_anomaly` | Boolean | Default `True`, Not Null | Whether score crossed threshold |
| `threshold_used` | Float | Nullable | Decision score cutoff (`0.0` default) |
| `detector_version` | String(64) | Not Null | Model version string |
| `detected_at` | DateTime(TZ) | Default UTC now, Not Null | Detection run UTC timestamp |
| `review_status` | String(32) | Default `"unreviewed"`, Not Null | `unreviewed`, `confirmed`, or `false_positive` |
| `reviewer_notes` | Text | Nullable | Human review comments |

### `investigations`
Post-event failure investigation case metadata.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Case ID |
| `machine_id` | String | FK -> `machines.machine_id` (`ON UPDATE CASCADE`, `ON DELETE RESTRICT`), Indexed, Not Null | Target asset |
| `title` | String(200) | Not Null | Concise case title |
| `incident_start` / `incident_end` | DateTime(TZ) | Not Null | Forensic analysis UTC bounds |
| `status` | String(32) | Default `"open"`, Not Null | `open`, `in_review`, or `closed` |
| `observed_symptoms` | Text | Nullable | Operator/alarm symptoms |
| `notes` | Text | Nullable | Investigator working notes |
| `created_at` / `updated_at` | DateTime(TZ) | Not Null | Creation and last-update UTC timestamps |
| `reviewed_by` / `reviewed_at` | String(100) / DateTime(TZ) | Nullable | Sign-off audit metadata |

### `investigation_evidence`
Linked evidence rows supporting, contradicting, or auditing an investigation case (including manual timeline entries).

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Evidence ID |
| `investigation_id` | Integer | FK -> `investigations.id` (`ON DELETE CASCADE`), Indexed, Not Null | Parent case |
| `evidence_type` | String(40) | Not Null | `anomaly`, `threshold`, `note`, `timeline_event`, `data_gap` |
| `reading_id` | Integer | FK -> `sensor_readings.id` (`ON DELETE SET NULL`), Nullable | Optional telemetry link |
| `anomaly_id` | Integer | FK -> `anomalies.id` (`ON DELETE SET NULL`), Nullable | Optional anomaly link |
| `stance` | String(32) | Default `"supporting"`, Not Null | `supporting`, `contradicting`, `missing`, `neutral` |
| `description` | Text | Not Null | Evidence summary or JSON-encoded manual timeline audit payload |
| `created_by` | String(100) | Default `"system"`, Not Null | Extractor or investigator username |
| `created_at` | DateTime(TZ) | Default UTC now, Not Null | Attachment UTC timestamp |

### `maintenance_records`
Recorded maintenance and recovery actions rendered on monitoring plots and event timelines.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Record ID |
| `machine_id` | String | FK -> `machines.machine_id` (`ON UPDATE CASCADE`, `ON DELETE RESTRICT`), Indexed, Not Null | Target machine |
| `event_date` | DateTime(TZ) | Indexed, Not Null | Maintenance UTC timestamp |
| `action` | String(150) | Not Null | Corrective/inspection action |
| `notes` | Text | Nullable | Additional details |
| `downtime_minutes` | Float | Default `0.0`, Not Null | Logged downtime duration |
| `created_at` | DateTime(TZ) | Default UTC now, Not Null | Entry UTC timestamp |

### `generated_reports`
Audit trail of generated PDF investigation packages and CSV evidence exports.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | Integer | Primary Key, Autoincrement | Report ID |
| `investigation_id` | Integer | FK -> `investigations.id` (`ON DELETE CASCADE`), Indexed, Not Null | Parent case |
| `report_type` | String(20) | Not Null | `pdf` or `csv` |
| `file_path` | String(255) | Not Null | Output path under `reports/` |
| `report_version` | String(32) | Default `"1.0"`, Not Null | App/template version (`0.1.0`) |
| `generated_at` | DateTime(TZ) | Default UTC now, Not Null | Generation UTC timestamp |

---

## 2. CSV Sensor Telemetry Contract & Illustrative Ranges

Uploaded CSV files require at minimum `timestamp` and `machine_id` (or mapped aliases) and support optional `device_channel` and `failure_label`. Sensor channels and their **illustrative prototype ranges** (`src/config.py`) are listed below — these defaults are educational and **not** universal OEM/ISO standards:

| Column | Unit | Plausible Bounds | Illustrative Warning Bounds |
|---|---|---|---|
| `temperature` | `°C` | `-40.0` to `250.0` | `> 85.0` |
| `vibration` | `mm/s RMS` | `0.0` to `50.0` | `> 4.5` |
| `voltage` | `V` | `0.0` to `1000.0` | `< 207.0` or `> 253.0` |
| `current` | `A` | `0.0` to `500.0` | `> 18.0` |
| `rpm` | `rev/min` | `0.0` to `10000.0` | `< 1200.0` or `> 1650.0` |
| `load` | `%` | `0.0` to `150.0` | `> 95.0` |
