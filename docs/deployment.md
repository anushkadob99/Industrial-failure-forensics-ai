# Deployment Guide — Streamlit Community Cloud

## 1. Free Hosting Architecture & Constraints

- **Platform:** [Streamlit Community Cloud](https://share.streamlit.io/) (free tier)
- **Repository:** `anushkadob99/Industrial-failure-forensics-ai`
- **Branch:** `main`
- **Main file path:** `dashboard/app.py`
- **Python version:** `3.11` (configured in Advanced Settings during app creation)
- **Dependencies:** `requirements.txt`

> **Hosted Persistence Warning:** Free Streamlit Community Cloud containers use ephemeral local filesystem storage. Local SQLite (`data/industrial_forensics.db`), saved `.joblib` artifacts (`models/`), and exported PDFs/CSVs (`reports/`) reset whenever the container sleeps or redeploys. Set `DATABASE_URL` in Streamlit Secrets to an external PostgreSQL database if durable cloud persistence is needed.

---

## 2. Deployment Steps (`share.streamlit.io`)

1. Sign in to `https://share.streamlit.io/` with the GitHub account that owns the repository (`anushkadob99`).
2. Click **Create app** -> **Yup, I have an app**.
3. Select:
   - **Repository:** `anushkadob99/Industrial-failure-forensics-ai`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
4. Open **Advanced settings**:
   - Choose **Python 3.11**.
   - *(Optional)* Add Streamlit Secrets if desired:
     ```toml
     AUTO_SEED_DEMO = "true"
     ```
     When `AUTO_SEED_DEMO = "true"` is present and the ephemeral SQLite DB starts empty, the app seeds the 4 synthetic demo machines automatically on first page load. Otherwise, click **Load Synthetic Demo Dataset** on the Fleet Overview page.
5. Click **Deploy** and wait for dependency installation (`requirements.txt`) to complete cleanly in the container logs.

---

## 3. Post-Deploy Verification Checklist (Incognito Browser)

Verify the live public URL in an incognito/private browser window:

- [ ] App loads **Fleet Overview** without stack traces or missing-module errors
- [ ] Synthetic demo warning (`SYNTHETIC DEMO DATA ACTIVE`) and sidebar hosted SQLite storage notice are visible
- [ ] Sample CSV (`docs/sample_sensor_data.csv`) previews and imports cleanly on **CSV Upload & Preview**
- [ ] Time-series charts render on **Sensor Monitoring**
- [ ] **Anomaly Detection** fits Isolation Forest & Random Forest without leakage errors
- [ ] **Investigations**, **Event Timeline**, **What-If Simulator**, and **Explainability** load cleanly
- [ ] **Reports & Exports** generates and downloads a valid PDF case report & CSV evidence file
- [ ] Streamlit Community Cloud **Manage app -> Logs** show no secrets or unhandled tracebacks
