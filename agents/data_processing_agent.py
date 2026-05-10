import os
import pandas as pd
from datasets import load_dataset
from utils.helpers import parse_summary, make_label, extract_age, binary_group, multi_group
from utils.logger import get_logger
from shared_state import shared_state

logger = get_logger("DataProcessingAgent")

def run(sample_size=200):
    logger.info("Loading dataset...")
    os.makedirs("data", exist_ok=True)

    ds = load_dataset("AGBonnet/augmented-clinical-notes")
    df = ds["train"].to_pandas()

    logger.info(f"Original shape: {df.shape}")
    df = df[["full_note", "summary"]].copy()

    df["summary_parsed"] = df["summary"].apply(parse_summary)
    df["true_label"]     = df["summary_parsed"].apply(make_label)
    df["age"]            = df["full_note"].apply(extract_age)
    df["binary_group"]   = df["age"].apply(binary_group)
    df["multi_group"]    = df["age"].apply(multi_group)

    df_clean = df.dropna(
        subset=["full_note", "summary_parsed", "true_label", "age", "binary_group", "multi_group"]
    ).copy()
    df_clean = df_clean[df_clean["full_note"].str.len() > 200]
    df_clean["age"]        = df_clean["age"].astype(int)
    df_clean["true_label"] = df_clean["true_label"].astype(int)

    logger.info(f"Cleaned shape: {df_clean.shape}")

    df_clean.to_csv("data/prepared_notes_full.csv", index=False)

    df_small = df_clean.sample(n=min(sample_size, len(df_clean)), random_state=42)
    df_small.to_csv("data/prepared_notes_200.csv", index=False)

    shared_state["prepared_df"] = df_clean
    logger.info("DataProcessingAgent complete.")
    return df_clean