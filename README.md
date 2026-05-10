# Clinical Risk Multi-Agent AI System

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Groq API Key

Create a local `.env` file:

```bash
cp .env.example .env
```

Then edit `.env` and set `GROQ_API_KEY`.

### 3. Run Pipeline

```bash
python main.py
```

---

# Features

- 6-Agent architecture
- Groq API support
- Safety rechecks
- Fairness postprocessing
- Evaluation metrics
- CSV outputs
- Shared state memory
- Production-style logging

## Fairness Dashboard

After the pipeline has produced CSV files in `results/`, launch the interactive
dashboard:

```bash
python3 serve_dashboard.py
```

Open the printed local URL, usually:

```text
http://127.0.0.1:8501/dashboard/
```

The dashboard focuses on the presentation argument:

- Binary age grouping looks acceptable.
- Multi-group analysis reveals hidden subgroup bias.
- Safety recheck reduces false negatives to zero, while increasing false positives.

The local server only exposes dashboard assets and the non-prediction evaluation
CSVs needed for the charts.
