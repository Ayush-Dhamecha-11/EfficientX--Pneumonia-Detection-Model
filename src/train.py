import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

import config
from model import build_model, unfreeze_last_block
from dataset import build_loaders


def compute_pos_weight(train_loader):
    # weight for the positive (PNEUMONIA) class in BCEWithLogitsLoss
    # higher pos_weight -> model penalized more for missing pneumonia (false negatives)
    targets = train_loader.dataset.targets
    n_pos = sum(targets)
    n_neg = len(targets) - n_pos
    base_ratio = n_neg / max(n_pos, 1)
    # extra multiplier: false negatives are clinically costlier than the class imbalance alone implies
    fn_cost_multiplier = 1.5
    return torch.tensor(base_ratio * fn_cost_multiplier, dtype=torch.float32)


def run_epoch(model, loader, criterion, optimizer, scaler, train=True):
    model.train() if train else model.eval()
    total_loss = 0.0
    device = config.DEVICE

    for images, labels in tqdm(loader, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=config.USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.no_grad(), autocast(enabled=config.USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def train_model():
    torch.manual_seed(config.SEED)
    train_loader, val_loader, _ = build_loaders()

    model = build_model(freeze_backbone=True).to(config.DEVICE)
    pos_weight = compute_pos_weight(train_loader).to(config.DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = GradScaler(enabled=config.USE_AMP)

    # Phase 1: train classifier head only
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LR, weight_decay=config.WEIGHT_DECAY,
    )
    best_val_loss = float("inf")
    phase1_epochs = max(1, config.EPOCHS // 3)

    for epoch in range(phase1_epochs):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, scaler, train=True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, scaler, train=False)
        print(f"[Phase1 {epoch+1}/{phase1_epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"../{config.MODEL_PATH}")

    # Phase 2: unfreeze last block, fine-tune with lower LR
    model = unfreeze_last_block(model, n_blocks=2)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LR / 10, weight_decay=config.WEIGHT_DECAY,
    )
    phase2_epochs = config.EPOCHS - phase1_epochs

    for epoch in range(phase2_epochs):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, scaler, train=True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, scaler, train=False)
        print(f"[Phase2 {epoch+1}/{phase2_epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"../{config.MODEL_PATH}")

    print(f"Best val_loss={best_val_loss:.4f}, model saved to ../{config.MODEL_PATH}")


if __name__ == "__main__":
    train_model()
