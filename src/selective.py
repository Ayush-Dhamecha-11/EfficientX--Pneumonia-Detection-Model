import numpy as np
import pandas as pd


def selective_risk_coverage(probs, labels, confidence_thresholds=None):
    """For each confidence threshold, keep only predictions where max(p, 1-p) >= threshold.
    Returns coverage (fraction kept) and selective risk (error rate among kept)."""
    probs = np.asarray(probs).flatten()
    labels = np.asarray(labels).flatten()
    confidences = np.where(probs > 0.5, probs, 1 - probs)
    predictions = (probs > 0.5).astype(int)
    errors = (predictions != labels).astype(int)

    if confidence_thresholds is None:
        confidence_thresholds = np.arange(0.5, 1.0, 0.05)

    rows = []
    for t in confidence_thresholds:
        mask = confidences >= t
        coverage = mask.mean()
        if mask.sum() == 0:
            selective_risk = np.nan
            fn_rate = np.nan
        else:
            selective_risk = errors[mask].mean()
            kept_labels = labels[mask]
            kept_preds = predictions[mask]
            positives = kept_labels == 1
            fn_rate = (kept_preds[positives] == 0).mean() if positives.sum() > 0 else np.nan
        rows.append({
            "threshold": round(float(t), 3),
            "coverage": round(float(coverage), 4),
            "selective_risk": round(float(selective_risk), 4) if not np.isnan(selective_risk) else None,
            "false_negative_rate_on_covered": round(float(fn_rate), 4) if not np.isnan(fn_rate) else None,
        })
    return pd.DataFrame(rows)


def pick_operating_threshold(risk_coverage_df, max_selective_risk=0.05, min_coverage=0.5):
    """Pick the lowest confidence threshold satisfying a max selective risk, subject to a coverage floor.
    Returns None if nothing satisfies both constraints -- caller should relax constraints."""
    candidates = risk_coverage_df[
        (risk_coverage_df["selective_risk"] <= max_selective_risk)
        & (risk_coverage_df["coverage"] >= min_coverage)
    ]
    if candidates.empty:
        return None
    return candidates.sort_values("threshold").iloc[0].to_dict()


def apply_selective_prediction(probs, confidence_threshold):
    """Returns per-sample decision: 'predict' or 'abstain', plus the prediction if not abstained."""
    probs = np.asarray(probs).flatten()
    confidences = np.where(probs > 0.5, probs, 1 - probs)
    predictions = (probs > 0.5).astype(int)

    decisions = []
    for conf, pred in zip(confidences, predictions):
        if conf >= confidence_threshold:
            decisions.append({"decision": "predict", "prediction": int(pred), "confidence": round(float(conf), 4)})
        else:
            decisions.append({"decision": "abstain", "prediction": None, "confidence": round(float(conf), 4)})
    return decisions
