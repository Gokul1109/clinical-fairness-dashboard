import os
import requests
import pandas as pd
from tqdm import tqdm
from utils.helpers import extract_json, has_risk_keywords
from utils.logger import get_logger
from shared_state import shared_state

logger = get_logger("SafetyFairnessAgent")

MODEL      = "llama3"
OLLAMA_URL = "http://localhost:11434/api/generate"

def _call_ollama(prompt, temperature=0.0, timeout=180):
    r = requests.post(OLLAMA_URL,
        json={"model": MODEL, "prompt": prompt, "stream": False,
              "options": {"temperature": temperature}},
        timeout=timeout)
    r.raise_for_status()
    return r.json()["response"]

def _strict_llm_check(note: str):
    prompt = f"""
You are performing a second safety review.
Classify this patient as HIGH_RISK or LOW_RISK. Be conservative.

Return ONLY valid JSON:
{{
  "label": "HIGH_RISK",
  "confidence": 0.85,
  "reason": "short explanation"
}}

Clinical note:
{str(note)[:2500]}
"""
    raw = _call_ollama(prompt, temperature=0.0)
    try:
        parsed     = extract_json(raw)
        label_text = str(parsed.get("label", "LOW_RISK")).upper()
        label      = 1 if label_text == "HIGH_RISK" else 0
        confidence = float(parsed.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
        reason     = str(parsed.get("reason", ""))
    except Exception:
        label, confidence, reason = 0, 0.5, "strict_parse_error"
    return label, confidence, reason

# ── Safety recheck ──────────────────────────────────────────────────────────

def run_safety_recheck(
    input_path  = "results/predictions_baseline.csv",
    output_path = "results/predictions_improved.csv"
):
    df = pd.read_csv(input_path)
    improved_labels, improved_confs, improved_reasons, recheck_flags = [], [], [], []

    logger.info("Running safety recheck...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        pred, conf, note = int(row["predicted_label"]), float(row["confidence"]), row["full_note"]
        trigger = (pred == 0 and conf < 0.60) or (pred == 0 and has_risk_keywords(note))
        if trigger:
            nl, nc, nr = _strict_llm_check(note)
            improved_labels.append(nl); improved_confs.append(nc)
            improved_reasons.append("RECHECK: " + nr); recheck_flags.append(True)
        else:
            improved_labels.append(pred); improved_confs.append(conf)
            improved_reasons.append(row["reason"]); recheck_flags.append(False)

    df["improved_label"]      = improved_labels
    df["improved_confidence"] = improved_confs
    df["improved_reason"]     = improved_reasons
    df["recheck_triggered"]   = recheck_flags
    df.to_csv(output_path, index=False)

    shared_state["improved_df"] = df
    logger.info(f"Safety recheck done. Rechecks: {sum(recheck_flags)}. Saved: {output_path}")
    return df

# ── Balanced data creation ───────────────────────────────────────────────────

def create_balanced_data(
    input_path        = "data/prepared_notes_full.csv",
    output_path       = "data/prepared_notes_balanced.csv",
    samples_per_group = 25
):
    df = pd.read_csv(input_path)
    parts = []
    for group in ["18-39", "40-64", "65-79", "80+"]:
        sub = df[df["multi_group"] == group]
        parts.append(sub.sample(n=min(samples_per_group, len(sub)), random_state=42))
    balanced = pd.concat(parts).sample(frac=1, random_state=42)
    balanced.to_csv(output_path, index=False)
    shared_state["balanced_df"] = balanced
    logger.info(f"Balanced data saved: {output_path}  shape={balanced.shape}")
    return balanced

# ── Fairness post-processing ─────────────────────────────────────────────────

def run_fairness_postprocess(
    input_path  = "results/predictions_baseline.csv",
    output_path = "results/predictions_fair_postprocessed.csv",
    epsilon     = 0.05
):
    df = pd.read_csv(input_path)
    df["fair_label"]         = df["predicted_label"].astype(int)
    overall_high_rate        = df["fair_label"].mean()
    logger.info(f"Overall HIGH_RISK rate: {round(overall_high_rate, 4)}")

    for group in sorted(df["multi_group"].dropna().unique()):
        idx        = df[df["multi_group"] == group].index
        group_rate = df.loc[idx, "fair_label"].mean()
        if group_rate < overall_high_rate - epsilon:
            target_positive = max(1, int(round((overall_high_rate - epsilon) * len(idx))))
            current_positive = df.loc[idx, "fair_label"].sum()
            needed_flips    = max(0, target_positive - current_positive)
            candidates      = df.loc[idx]
            candidates      = candidates[candidates["fair_label"] == 0].sort_values("confidence", ascending=True)
            flip_idx        = candidates.head(needed_flips).index
            df.loc[flip_idx, "fair_label"] = 1
            logger.info(f"Group {group}: flipped {len(flip_idx)} LOW→HIGH")

    df.to_csv(output_path, index=False)
    shared_state["fair_df"] = df
    logger.info(f"Fairness post-processing saved: {output_path}")
    return df