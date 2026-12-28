import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, roc_auc_score,
    precision_recall_curve,
)
from torch.amp import autocast

import config
from model import build_model
from dataset import build_loaders
from calibration import load_temperature, expected_calibration_error
from selective import selective_risk_coverage, pick_operating_threshold


@torch.no_grad()
def get_probs_and_labels(model, loader, temp_scaler=None):
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(config.DEVICE)
        with autocast('cuda', enabled=config.USE_AMP):
            logits = model(images)
        logits = logits.float().cpu()
        if temp_scaler is not None:
            logits = temp_scaler(logits)
        probs = torch.sigmoid(logits)
        all_probs.append(probs)
        all_labels.append(labels.float().unsqueeze(1))
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def plot_confusion_matrix(labels, preds, path="../outputs/confusion_matrix.png"):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=config.CLASSES, yticklabels=config.CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_roc(labels, probs, path="../outputs/roc_curve.png"):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return auc


def plot_calibration_curve(probs, labels, n_bins=10, path="../outputs/calibration_curve.png"):
    probs = probs.flatten()
    labels = labels.flatten()
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers, bin_accs = [], []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs > lo) & (probs <= hi)
        if mask.sum() > 0:
            bin_centers.append(probs[mask].mean())
            bin_accs.append(labels[mask].mean())
    plt.figure(figsize=(5, 4))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    plt.plot(bin_centers, bin_accs, marker="o", label="Model")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency of PNEUMONIA")
    plt.title("Calibration Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_risk_coverage(rc_df, path="../outputs/risk_coverage.png"):
    plt.figure(figsize=(5, 4))
    plt.plot(rc_df["coverage"], rc_df["selective_risk"], marker="o")
    plt.xlabel("Coverage")
    plt.ylabel("Selective risk (error rate on covered)")
    plt.title("Risk-Coverage Curve")
    plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_evaluation():
    _, val_loader, test_loader = build_loaders()

    model = build_model(freeze_backbone=False).to(config.DEVICE)
    model.load_state_dict(torch.load(f"../{config.MODEL_PATH}", map_location=config.DEVICE))

    # Raw (uncalibrated) probabilities
    raw_probs, labels = get_probs_and_labels(model, test_loader)
    raw_preds = (raw_probs > 0.5).astype(int)

    print("=== Raw (uncalibrated) metrics ===")
    print(classification_report(labels, raw_preds, target_names=config.CLASSES))
    raw_auc = plot_roc(labels, raw_probs)
    raw_ece = expected_calibration_error(torch.tensor(raw_probs), torch.tensor(labels))
    print(f"AUC: {raw_auc:.4f}  ECE: {raw_ece:.4f}")

    # Calibrated probabilities (temperature scaling fit on val set)
    temp_scaler = load_temperature()
    cal_probs, _ = get_probs_and_labels(model, test_loader, temp_scaler=temp_scaler)
    cal_preds = (cal_probs > 0.5).astype(int)

    print("\n=== Calibrated metrics ===")
    print(classification_report(labels, cal_preds, target_names=config.CLASSES))
    cal_ece = expected_calibration_error(torch.tensor(cal_probs), torch.tensor(labels))
    print(f"ECE after calibration: {cal_ece:.4f} (lower is better; raw was {raw_ece:.4f})")

    plot_confusion_matrix(labels, cal_preds)
    plot_roc(labels, cal_probs)
    plot_calibration_curve(cal_probs, labels)

    # Selective prediction: risk-coverage tradeoff on calibrated probs
    rc_df = selective_risk_coverage(cal_probs, labels)
    rc_df.to_csv("../outputs/risk_coverage_table.csv", index=False)
    plot_risk_coverage(rc_df)
    print("\n=== Risk-Coverage table (calibrated probs) ===")
    print(rc_df.to_string(index=False))

    chosen = pick_operating_threshold(rc_df, max_selective_risk=0.05, min_coverage=0.5)
    if chosen:
        print(f"\nSuggested operating threshold: {chosen['threshold']} "
              f"(coverage={chosen['coverage']}, selective_risk={chosen['selective_risk']})")
    else:
        print("\nNo threshold met the target risk/coverage constraints; relax constraints or improve model.")

    return {
        "raw_auc": raw_auc, "raw_ece": raw_ece, "cal_ece": cal_ece,
        "risk_coverage": rc_df, "chosen_threshold": chosen,
    }


if __name__ == "__main__":
    run_evaluation()
