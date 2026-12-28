import torch
import torch.nn as nn
from torch.amp import autocast

import config


class TemperatureScaler(nn.Module):
    """Learns a single scalar T that divides logits before sigmoid.
    T > 1 softens overconfident predictions; fit on held-out validation logits."""

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature


@torch.no_grad()
def collect_logits(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    for images, labels in loader:
        images = images.to(config.DEVICE)
        with autocast('cuda', enabled=config.USE_AMP):
            logits = model(images)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels.float().unsqueeze(1))
    return torch.cat(all_logits), torch.cat(all_labels)


def fit_temperature(model, cal_loader):
    """Fits T on the calibration split, then only accepts it if it actually
    lowers ECE on that same split -- otherwise falls back to T=1 (no-op), since a
    bad temperature is worse than none. Checked on the fitting split itself (not
    test) so test data is never used to make this decision."""
    logits, labels = collect_logits(model, cal_loader)
    raw_probs = torch.sigmoid(logits)
    raw_ece = expected_calibration_error(raw_probs, labels)

    scaler = TemperatureScaler()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=0.01, max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = criterion(scaler(logits), labels)
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        cal_probs = torch.sigmoid(scaler(logits))
    cal_ece = expected_calibration_error(cal_probs, labels)

    final_t = scaler.temperature.item()
    print(f"Fitted temperature: {final_t:.4f}  |  ECE on cal split: raw={raw_ece:.4f} scaled={cal_ece:.4f}")

    if cal_ece >= raw_ece:
        print("Temperature scaling did not improve ECE on the calibration split -- keeping T=1 (no-op).")
        final_t = 1.0

    torch.save({"temperature": final_t}, f"../{config.CALIBRATOR_PATH}")
    scaler.temperature.data.fill_(final_t)
    return scaler


def load_temperature():
    ckpt = torch.load(f"../{config.CALIBRATOR_PATH}")
    scaler = TemperatureScaler()
    scaler.temperature.data.fill_(ckpt["temperature"])
    return scaler


def expected_calibration_error(probs, labels, n_bins=10):
    """ECE: weighted avg gap between confidence and actual accuracy across bins."""
    probs = probs.flatten()
    labels = labels.flatten()
    confidences = torch.where(probs > 0.5, probs, 1 - probs)
    predictions = (probs > 0.5).float()
    correct = (predictions == labels).float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(1)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            acc_in_bin = correct[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            ece += torch.abs(conf_in_bin - acc_in_bin) * prop_in_bin
    return ece.item()
