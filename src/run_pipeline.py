import torch
import json

import config
from model import build_model
from dataset import build_loaders
from calibration import fit_temperature, load_temperature
from evaluate import get_probs_and_labels, run_evaluation
from selective import selective_risk_coverage, pick_operating_threshold, apply_selective_prediction
from db_logger import init_db, log_prediction, summary_stats
from gradcam import generate_gradcam_grid


def main():
    train_loader, val_loader, test_loader = build_loaders()
    test_ds = test_loader.dataset

    model = build_model(freeze_backbone=False).to(config.DEVICE)
    model.load_state_dict(torch.load(f"../{config.MODEL_PATH}", map_location=config.DEVICE))

    # 1. Fit calibration on validation set
    fit_temperature(model, val_loader)
    temp_scaler = load_temperature()

    # 2. Full evaluation (metrics, calibration plots, risk-coverage table)
    results = run_evaluation()

    # 3. Pick operating threshold from risk-coverage table
    rc_df = results["risk_coverage"]
    chosen = results["chosen_threshold"] or {"threshold": 0.7}
    threshold = chosen["threshold"]

    # 4. Apply selective prediction on test set + log to SQLite
    cal_probs, labels = get_probs_and_labels(model, test_loader, temp_scaler=temp_scaler)
    decisions = apply_selective_prediction(cal_probs, threshold)

    init_db()
    image_paths = [s[0] for s in test_ds.samples]
    for path, true_idx, prob, dec in zip(image_paths, labels.flatten(), cal_probs.flatten(), decisions):
        true_label = config.CLASSES[int(true_idx)]
        pred_label = config.CLASSES[dec["prediction"]] if dec["prediction"] is not None else None
        log_prediction(
            image_path=path, true_label=true_label, predicted_label=pred_label,
            raw_prob=None, cal_prob=float(prob),
            confidence=dec["confidence"], decision=dec["decision"],
        )

    stats = summary_stats()
    print(f"\n=== Selective prediction summary (threshold={threshold}) ===")
    print(json.dumps(stats, indent=2))

    # 5. Grad-CAM examples
    generate_gradcam_grid()


if __name__ == "__main__":
    main()
