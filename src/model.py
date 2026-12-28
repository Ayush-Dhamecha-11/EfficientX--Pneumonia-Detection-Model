import torch.nn as nn
from torchvision import models


def build_model(freeze_backbone=True):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 1),  # single logit, BCEWithLogitsLoss
    )
    return model


def unfreeze_last_block(model, n_blocks=2):
    # fine-tune last n_blocks of the feature extractor, keep early layers frozen
    blocks = list(model.features.children())
    for block in blocks[-n_blocks:]:
        for param in block.parameters():
            param.requires_grad = True
    return model
