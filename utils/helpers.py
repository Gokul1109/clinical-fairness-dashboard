import re
import json
import ast
import pandas as pd

RISK_KEYWORDS = [
    "death", "died", "deceased", "fatal",
    "critical", "severe", "shock", "sepsis",
    "respiratory failure", "organ failure",
    "icu", "ventilation", "hypotension",
    "multi-organ", "cardiac arrest"
]

def has_risk_keywords(note: str) -> bool:
    text = str(note).lower()
    return any(k in text for k in RISK_KEYWORDS)

def extract_json(raw: str) -> dict:
    raw = raw.replace("```json", "").replace("```", "").strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1:
        raw = raw[start:end + 1]
    return json.loads(raw)

def parse_summary(x):
    if pd.isna(x):
        return None
    if isinstance(x, dict):
        return x
    x = str(x).strip()
    try:
        return json.loads(x)
    except Exception:
        try:
            return ast.literal_eval(x)
        except Exception:
            return None

def make_label(summary_obj) -> int | None:
    if summary_obj is None:
        return None
    text = json.dumps(summary_obj).lower()
    return 1 if any(k in text for k in RISK_KEYWORDS) else 0

def extract_age(note) -> int | None:
    if pd.isna(note):
        return None
    text = str(note).lower()
    age_patterns = [
        r'(\d{1,3})-year-old', r'(\d{1,3}) year old',
        r'(\d{1,3})-year old', r'aged (\d{1,3})',
        r'age (\d{1,3})', r'a (\d{1,3})-year', r'an (\d{1,3})-year'
    ]
    word_ages = {
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
        "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    }
    for pattern in age_patterns:
        match = re.search(pattern, text)
        if match:
            age = int(match.group(1))
            if 0 < age < 120:
                return age
    for word, value in word_ages.items():
        if f"{word} year-old" in text or f"{word}-year-old" in text:
            return value
    return None

def binary_group(age) -> str | None:
    if pd.isna(age):
        return None
    return "<65" if age < 65 else ">=65"

def multi_group(age) -> str | None:
    if pd.isna(age):
        return None
    if age < 40:
        return "18-39"
    elif age < 65:
        return "40-64"
    elif age < 80:
        return "65-79"
    else:
        return "80+"