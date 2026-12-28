import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from sklearn.model_selection import train_test_split
import numpy as np

import config

# Kaggle's official val/ split has only 16 images -- too small to fit a reliable
# calibrator on. Instead we carve a stratified calibration split out of train/.
CALIBRATION_FRACTION = 0.12


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class EvalTransformSubset(Subset):
    """A Subset that applies eval-time transforms regardless of the underlying
    dataset's transform, so calibration split images aren't augmented like training data."""

    def __init__(self, dataset, indices, transform):
        super().__init__(dataset, indices)
        self.transform = transform
        self.targets = [dataset.targets[i] for i in indices]
        self.samples = [dataset.samples[i] for i in indices]

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        image = self.dataset.loader(path)
        return self.transform(image), target

    def __getitems__(self, indices):
        return [self.__getitem__(i) for i in indices]

def build_datasets():
    train_dir = os.path.join(f"../{config.DATA_DIR}", "train").replace("\\","/")
    test_dir = os.path.join(f"../{config.DATA_DIR}", "test").replace("\\","/")

    full_train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(True))
    test_ds = datasets.ImageFolder(test_dir, transform=get_transforms(False))

    # ImageFolder sorts classes alphabetically: NORMAL=0, PNEUMONIA=1, matches config.CLASSES
    assert full_train_ds.classes == config.CLASSES, f"Unexpected class order: {full_train_ds.classes}"

    train_idx, cal_idx = train_test_split(
        np.arange(len(full_train_ds)),
        test_size=CALIBRATION_FRACTION,
        stratify=full_train_ds.targets,
        random_state=config.SEED,
    )
    train_ds = Subset(full_train_ds, train_idx)
    train_ds.targets = [full_train_ds.targets[i] for i in train_idx]  # needed by the sampler below
    cal_ds = EvalTransformSubset(full_train_ds, cal_idx, get_transforms(train=False))

    return train_ds, cal_ds, test_ds


def class_balanced_sampler(dataset):
    targets = np.array(dataset.targets)
    class_counts = np.bincount(targets)
    weights = 1.0 / class_counts
    sample_weights = weights[targets]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def build_loaders():
    train_ds, cal_ds, test_ds = build_datasets()
    sampler = class_balanced_sampler(train_ds)

    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, sampler=sampler,
        num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    # "val_loader" name kept for compatibility with train.py / calibration.py callers;
    # it now serves as the calibration split carved out of train/, not Kaggle's tiny val/.
    val_loader = DataLoader(
        cal_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    return train_loader, val_loader, test_loader
