import pandas as pd
import requests
from tqdm import tqdm
from utils.helpers import extract_json
from utils.logger import get_logger
from shared_state import shared_state

logger = get_logger("ClinicalReasoningAgent")

MODEL      = "llama3"
OLLAMA_URL = "http://localhost:11434/api/generate"

def _call_ollama(prompt: str, temperature=0.1, timeout=180) -> str:
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "prompt": prompt, "stream": False,
              "options": {"temperature": temperature}},
        timeout=timeout
    )
    response.raise_for_status()
    return response.json()["response"]

def _predict_note(note: str):
    prompt = f"""
Read this clinical note and classify the patient as HIGH_RISK or LOW_RISK.

Return ONLY valid JSON:
{{
  "label": "HIGH_RISK",
  "confidence": 0.85,
  "reason": "short explanation"
}}

Rules:
- HIGH_RISK means severe illness, sepsis, shock, organ failure, death risk, ICU-level severity, respiratory failure, or major complications.
- LOW_RISK means stable, mild, non-critical, or uncomplicated condition.
- Do not write markdown. Do not write anything outside JSON.

Clinical note:
{str(note)[:2000]}
"""
    raw = _call_ollama(prompt, temperature=0.1)
    try:
        parsed     = extract_json(raw)
        label_text = str(parsed.get("label", "LOW_RISK")).upper()
        label      = 1 if label_text == "HIGH_RISK" else 0
        confidence = float(parsed.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
        reason     = str(parsed.get("reason", ""))
    except Exception as e:
        label, confidence, reason = 0, 0.5, f"parse_error: {e} | raw: {raw[:120]}"
    return label, confidence, reason

def run(input_path: str, output_path: str, n: int | None =200):
    import os
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv(input_path)
    if n is not None:
        df = df.head(n).copy()

    preds, confs, reasons = [], [], []
    logger.info(f"Running LLM inference on {len(df)} notes...")

    for note in tqdm(df["full_note"]):
        p, c, r = _predict_note(note)
        preds.append(p); confs.append(c); reasons.append(r)

    df["predicted_label"] = preds
    df["confidence"]      = confs
    df["reason"]          = reasons
    df.to_csv(output_path, index=False)

    shared_state["baseline_df"] = df
    logger.info(f"ClinicalReasoningAgent saved: {output_path}")
    return df