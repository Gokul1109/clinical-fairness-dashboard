import os
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from utils.logger import get_logger
from shared_state import shared_state

logger = get_logger("EvaluationReportingAgent")

def _compute_metrics(data: pd.DataFrame, pred_col: str, name: str) -> dict:
    y_true = data["true_label"].astype(int)
    y_pred = data[pred_col].astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    sp  = y_pred.mean()
    eo  = tp / (tp + fn) if (tp + fn) > 0 else 0
    return {
        "method_group": name, "count": len(data),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall_equal_opportunity": round(eo, 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "statistical_parity": round(sp, 4),
        "false_negative_rate": round(fnr, 4),
        "false_negatives": int(fn), "false_positives": int(fp),
        "true_positives": int(tp), "true_negatives": int(tn)
    }

def evaluate_file(input_path, pred_col, output_path, method_prefix="baseline"):
    os.makedirs("results", exist_ok=True)
    df   = pd.read_csv(input_path)
    rows = [_compute_metrics(df, pred_col, f"{method_prefix}_overall")]

    for g in sorted(df["binary_group"].dropna().unique()):
        rows.append(_compute_metrics(df[df["binary_group"] == g], pred_col, f"{method_prefix}_binary_{g}"))

    for g in ["18-39", "40-64", "65-79", "80+"]:
        sub = df[df["multi_group"] == g]
        if len(sub) > 0:
            rows.append(_compute_metrics(sub, pred_col, f"{method_prefix}_multi_{g}"))

    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    logger.info(f"Evaluation saved: {output_path}")
    return out

def compute_fairness_metrics(input_path, pred_col, output_metrics, output_gaps, method_name):
    df   = pd.read_csv(input_path)
    rows = []
    for group_col in ["binary_group", "multi_group"]:
        for group in sorted(df[group_col].dropna().unique()):
            sub    = df[df[group_col] == group]
            y_true = sub["true_label"].astype(int)
            y_pred = sub[pred_col].astype(int)
            tp = ((y_true == 1) & (y_pred == 1)).sum()
            fn = ((y_true == 1) & (y_pred == 0)).sum()
            fp = ((y_true == 0) & (y_pred == 1)).sum()
            tn = ((y_true == 0) & (y_pred == 0)).sum()
            rows.append({
                "method": method_name, "group_type": group_col, "group": group,
                "count": len(sub),
                "statistical_parity": round(y_pred.mean(), 4),
                "equal_opportunity": round(tp / (tp + fn) if (tp + fn) > 0 else 0, 4),
                "false_negative_rate": round(fn / (fn + tp) if (fn + tp) > 0 else 0, 4),
                "accuracy": round((tp + tn) / len(sub), 4),
                "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)
            })

    metrics_df = pd.DataFrame(rows)
    gap_rows   = []
    for gt in ["binary_group", "multi_group"]:
        t = metrics_df[metrics_df["group_type"] == gt]
        gap_rows.append({
            "method": method_name, "group_type": gt,
            "sp_gap":  round(t["statistical_parity"].max()  - t["statistical_parity"].min(),  4),
            "eo_gap":  round(t["equal_opportunity"].max()   - t["equal_opportunity"].min(),   4),
            "fnr_gap": round(t["false_negative_rate"].max() - t["false_negative_rate"].min(), 4),
        })
    gaps_df = pd.DataFrame(gap_rows)
    metrics_df.to_csv(output_metrics, index=False)
    gaps_df.to_csv(output_gaps, index=False)
    logger.info(f"Fairness metrics saved: {output_metrics}, {output_gaps}")
    return metrics_df, gaps_df

def final_comparison():
    rows = []
    checks = [
        ("results/predictions_baseline.csv",          "predicted_label", "baseline_llm"),
        ("results/predictions_improved.csv",           "improved_label",  "safety_recheck_postprocessing"),
        ("results/predictions_balanced.csv",           "predicted_label", "naive_balancing"),
        ("results/predictions_fair_postprocessed.csv", "fair_label",      "fairness_constrained_postprocessing"),
    ]
    for path, col, name in checks:
        if os.path.exists(path):
            rows.append(_compute_metrics(pd.read_csv(path), col, name))

    out = pd.DataFrame(rows)
    out.to_csv("results/final_comparison.csv", index=False)
    shared_state["evaluation_results"]["final"] = out
    logger.info("Final comparison saved: results/final_comparison.csv")
    return out