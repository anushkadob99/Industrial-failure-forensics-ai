# Recruiter & Viva Demo Script (2–3 Minutes)

Use this concise walkthrough when demonstrating **Industrial Failure Forensics AI** live on [Streamlit Community Cloud](https://industrial-failure-forensics-ai-2jz7pntdzjcaugtsd8gqlm.streamlit.app/) or locally (`streamlit run dashboard/app.py`).

---

## Opening (20 Seconds)

- **Problem:** In plant maintenance and Electronics & Telecommunication / Industrial Instrumentation workflows, anomalies from isolated threshold alarms rarely tell engineers *what shifted first*, whether data quality corrupted a reading, or how confident an ML model actually is.
- **Solution:** Industrial Failure Forensics AI acts as a post-event forensic workbench — pairing time-aware ML detection with deterministic domain rules, timeline gap reconstruction, exploratory correlation checks, non-destructive What-If simulation, and downloadable PDF/CSV audit packages.
- **Integrity Note:** Point out the prototype banner (`SYNTHETIC DEMO DATA ACTIVE`) and sidebar storage disclaimer immediately — honest engineering telemetry never hides synthetic provenance or ephemeral cloud SQLite behavior.

---

## 10-Step Live Walkthrough (~2 Minutes)

1. **Fleet Overview:** Show the 4 registered machines (`M-101`..`M-104`), reading counts (`180` each), and honest `STALE (> 24 hr old / historical)` freshness badge (historical data is never falsely labeled `LIVE`).
2. **Machine Registry & CSV Upload:** Open **CSV Upload & Preview**, upload `docs/sample_sensor_data.csv`, and show schema validation, plausibility flags, SHA-256 checksum deduplication, and zero DB writes during preview.
3. **Sensor Monitoring:** Open `M-101` on **Sensor Monitoring** to display interactive Plotly multi-sensor waveforms (`temperature`, `vibration`, `voltage`, `current`, `rpm`, `load`), illustrative warning bounds, and maintenance event annotations.
4. **Anomaly Detection (Isolation Forest):** Switch to **Anomaly Detection**, explain that Isolation Forest fits strictly on earlier baseline rows using past-only rolling/lag features (preventing future leakage), and run detection (`M-101`). Emphasize *"Statistical Anomaly != Confirmed Fault"*.
5. **Fault Classification (Random Forest):** Switch to the **Fault Classification** tab, run the chronological train/test split, compare against the always-`normal` majority baseline (`0.250`), inspect the confusion matrix, and highlight the `0.60` `uncertain` confidence gate.
6. **Investigations & Root-Cause Hypotheses:** On **Failure Investigations**, open or select Case `#1` (`M-101`), auto-extract window anomalies/exceedances, and review the ranked hypothesis table (supporting rules, contradicting evidence, and missing-data quality penalties) plus exploratory Pearson/Spearman & lagged cross-correlation heatmaps (*with the causation disclaimer*).
7. **Event Reconstruction Timeline:** On **Event Timeline**, show how telemetry (`baseline -> first_deviation -> escalation -> alarm_anomaly -> stoppage_incident -> recovery_maintenance`), data gaps, and audited manual notes (`edited_by`, timestamp) merge chronologically.
8. **What-If Simulator:** Open **What-If Simulator**, apply an in-memory `-20 °C` temperature offset, and demonstrate baseline vs. hypothetical rule scores and saved ML model sensitivity without modifying SQLite (`Hypothetical scenario — not a prediction of plant behaviour`).
9. **Explainability & Rule Traceability:** Open **Explainability** to inspect Random Forest MDI & permutation importance side-by-side with z-score baseline deltas and exact rule thresholds/evidence IDs.
10. **Reports & Settings:** On **Reports & Exports**, generate and download the ReportLab PDF investigation package and UTF-8 CSV evidence log (recorded in `generated_reports`). Briefly show **Settings & Help** for per-machine illustrative bounds and documented prototype limits.
