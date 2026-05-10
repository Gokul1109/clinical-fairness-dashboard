import pandas as pd
from utils.logger import get_logger

logger = get_logger("ValidationAgent")

REQUIRED_COLS = ["full_note", "true_label", "age", "binary_group", "multi_group"]

def run(input_path: str) -> bool:
    logger.info(f"Validating: {input_path}")
    df = pd.read_csv(input_path)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        logger.error(f"Missing columns: {missing}")
        return False

    null_counts = df[REQUIRED_COLS].isnull().sum()
    if null_counts.any():
        logger.warning(f"Null values detected:\n{null_counts[null_counts > 0]}")

    short_notes = (df["full_note"].str.len() < 200).sum()
    if short_notes > 0:
        logger.warning(f"{short_notes} notes are shorter than 200 chars")

    logger.info(f"Validation passed. Shape: {df.shape}")
    return True