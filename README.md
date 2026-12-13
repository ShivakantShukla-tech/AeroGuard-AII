<div align="center">

<img src="assets/banner.jpg" alt="AeroGuard AI Turbofan Engine Telemetry Banner" width="100%" />

# ✈️ AeroGuard AI

**Predictive Aircraft Engine Health Monitoring · Explainable AI (SHAP) · GenAI Maintenance Copilot**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-EB5B2B?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-00A896?style=for-the-badge)](https://shap.readthedocs.io/)
[![Plotly](https://img.shields.io/badge/Plotly-7.2.0-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-3.5%20Flash%20Lite-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev/)

[Capabilities](#-core-capabilities) •
[Architecture](#-system-architecture) •
[Datasets & Sensors](#-datasets--monitored-signals) •
[Run Locally](#-run-locally-beginner-guide) •
[Deploy Free](#-deploy-on-streamlit-community-cloud)

</div>

---

## 🎯 Core Capabilities

| Capability | What It Does |
| --- | --- |
| **🧠 Multi-Condition RUL Engine** | Predicts **Remaining Useful Life (RUL)** in flight cycles using an `XGBRegressor` trained across all 4 NASA C-MAPSS subsets (`FD001`–`FD004`). |
| **🔍 Explainable AI (SHAP)** | Uses `shap.TreeExplainer` to quantify each sensor's exact positive/negative impact on the RUL estimate via an interactive Plotly bar chart and ranked table. |
| **📋 Fleet-Wide Risk Triage** | Scores the latest cycle of every engine in the fleet (`100`–`259` units) and sorts the most critical units to the top (`🚨 Critical`, `⚠️ Warning`, `✅ Healthy`). |
| **📤 Live Custom Flight CSV** | Upload `.csv` or `.txt` telemetry logs in the sidebar with automatic delimiter/header detection for instant diagnostics outside the NASA datasets. |
| **🤖 GenAI Maintenance Copilot** | Sends the predicted RUL and top 3 negative-impact sensors to `gemini-3.5-flash-lite` to generate a concise 3-bullet inspection checklist in Hinglish. |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Inputs["1. Telemetry Input"]
        D1["NASA C-MAPSS\nFD001 – FD004"]
        D2["Custom Upload\nCSV / TXT Flight Log"]
    end

    subgraph Core["2. ML & XAI Engine"]
        F["17 Features\n3 Flight Settings + 14 Sensors"]
        M["XGBoost Regressor\nengine_model.pkl"]
        S["SHAP TreeExplainer\nSensor Impact Scores"]
    end

    subgraph UI["3. Interactive Dashboard"]
        U1["Engine RUL KPI\n& Selected Unit"]
        U2["Top 7 Sensor Impacts\nTable + Plotly Chart"]
        U3["Fleet Overview Table\nSorted Worst-First"]
    end

    subgraph AI["4. Maintenance Copilot"]
        G["Gemini 3.5 Flash Lite\nSession API Key"]
        C["3-Bullet Hinglish\nInspection Checklist"]
    end

    D1 --> F
    D2 --> F
    F --> M
    M --> U1
    M --> S --> U2
    M --> U3
    U1 --> G
    U2 --> G
    G --> C
```

### Fleet Triage & Custom Upload Pipeline

```mermaid
flowchart TD
    Start(["Sidebar Selection"]) --> Choice{"Custom File Uploaded?"}
    Choice -- "No" --> NASA["Load test_FD001..FD004.txt\nCached via @st.cache_data"]
    Choice -- "Yes" --> Parse["Auto-Detect Delimiter & Headers\nComma / Tab / Whitespace"]
    Parse --> Validate["Validate unit_nr, time_cycles,\nand 17 Model Features"]
    NASA --> Latest["Take Latest Flight Cycle\nper Engine Unit"]
    Validate --> Latest
    Latest --> Predict["Predict & Clip RUL\n0 to 125 Cycles"]
    Predict --> Triage{"Predicted RUL?"}
    Triage -- "< 25 cycles" --> Crit["🚨 Critical (तुरंत जांच)"]
    Triage -- "25 – 59 cycles" --> Warn["⚠️ Warning"]
    Triage -- ">= 60 cycles" --> Good["✅ Healthy"]
```

---

## 📡 Datasets & Monitored Signals

### NASA C-MAPSS Test Fleets

| Dataset | Test Engines | Scope in Dashboard |
| :---: | :---: | --- |
| **FD001** | `100` | Single operating condition & fault mode baseline |
| **FD002** | `259` | Multi-altitude / multi-operating-condition fleet |
| **FD003** | `100` | Multi-fault mode turbofan degradation |
| **FD004** | `248` | Complex multi-condition + multi-fault fleet |

<details>
<summary><strong>🔬 View all 17 monitored model features (3 Flight Settings + 14 Engine Sensors)</strong></summary>

| Feature | Subsystem / Physical Meaning | Feature | Subsystem / Physical Meaning |
| --- | --- | --- | --- |
| `setting_1` | Flight condition parameter 1 | `s_9` | Physical Core Speed |
| `setting_2` | Flight condition parameter 2 | `s_11` | HPC Static Pressure |
| `setting_3` | Flight condition parameter 3 | `s_12` | Fuel Flow Ratio |
| `s_2` | LPC Outlet Temperature | `s_13` | Corrected Fan Speed |
| `s_3` | HPC Outlet Temperature | `s_14` | Corrected Core Speed |
| `s_4` | LPT Outlet Temperature | `s_15` | Bypass Ratio |
| `s_7` | HPC Outlet Pressure | `s_17` | Bleed Enthalpy |
| `s_8` | Physical Fan Speed | `s_20` | HPT Coolant Bleed |
| — | — | `s_21` | LPT Coolant Bleed |

</details>

---

## 📁 Project Structure

| File | Role |
| --- | --- |
| `app.py` | Main Streamlit dashboard (sidebar selector, CSV upload, RUL, SHAP, Fleet Overview, Gemini Copilot) |
| `train_all_models.py` | Trains master `XGBRegressor` (`250` trees, `lr=0.05`, `max_depth=6`) on `train_FD001`–`FD004` |
| `train_model.py` | Baseline `FD001`-only training script (`14` sensors) |
| `evaluate_model.py` | Prints test RMSE and critical/healthy engine IDs across `FD001`–`FD004` |
| `analyzer.py` | Terminal CLI version of RUL + SHAP + Gemini checklist for Engine `#34` |
| `engine_model.pkl` | Pre-trained XGBoost model artifact |
| `useful_sensors.pkl` | Saved feature list (`17` features) required by `engine_model.pkl` |
| `requirements.txt` | Pinned Python dependencies (`streamlit==1.68.0`, `xgboost==3.4.1`, `shap==0.54.1`, etc.) |
| `assets/banner.jpg` | Project hero banner graphic |
| `*_FD001..4.txt` | NASA C-MAPSS train, test, and ground-truth RUL files |

---

## 🚀 Run Locally (Beginner Guide)

### Prerequisites
- **Python 3.11+** ([Download Python](https://www.python.org/downloads/))
- *(Optional)* A **Gemini API Key** from [Google AI Studio](https://aistudio.google.com/) for the Maintenance Copilot button

### Step-by-Step Setup

1. **Open your terminal inside the project folder:**
   ```bash
   cd "AeroGuard AI"
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

<details>
<summary><strong>🛠️ Optional: CLI Training, Evaluation & Custom CSV Format</strong></summary>

- **Retrain master model on all 4 datasets:** `python train_all_models.py`
- **Evaluate RMSE across FD001–FD004:** `python evaluate_model.py`
- **Run terminal diagnosis on Engine #34:** `python analyzer.py`

**Custom CSV / TXT Upload Format:**
- **Headered CSV:** Include `unit_nr`, `time_cycles`, and the `17` feature columns (`setting_1..3`, `s_2`, `s_3`, `s_4`, `s_7`, `s_8`, `s_9`, `s_11`, `s_12`, `s_13`, `s_14`, `s_15`, `s_17`, `s_20`, `s_21`).
- **Headerless CSV / TXT:** Standard 26-column NASA C-MAPSS format (`unit_nr`, `time_cycles`, `setting_1..3`, `s_1..21`).

</details>

---

## ☁️ Deploy on Streamlit Community Cloud

1. **Push your repository to GitHub:**
   - Include `app.py`, `requirements.txt`, `engine_model.pkl`, `useful_sensors.pkl`, `assets/banner.jpg`, and `test_FD001.txt`–`test_FD004.txt`.
2. **Connect on [share.streamlit.io](https://share.streamlit.io/):**
   - Click **New app** → choose your GitHub repo & branch → set **Main file path** to `app.py`.
3. **Click Deploy:**
   - Streamlit Cloud installs `requirements.txt` automatically and hosts your live app URL.

> [!IMPORTANT]
> **Security & Repo Hygiene:** Never commit `.env`, `.venv/`, `__pycache__/`, or `.streamlit/secrets.toml` to GitHub. In `app.py`, users enter their Gemini API key at runtime inside a password-masked field—it is never written to disk.

---

> [!CAUTION]
> **Aviation Safety Disclaimer:** AeroGuard AI provides ML predictions and GenAI-generated maintenance checklists for **decision support and demonstration purposes only**. It does not issue flight clearance; certified aircraft maintenance engineers must perform physical inspections and make all airworthiness decisions.

---

## 👥 Team Members

- **Aditya**
- **Shivakant Shukla**
