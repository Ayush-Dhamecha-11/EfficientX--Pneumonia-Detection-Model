import torch

DATA_DIR = "data/chest_xray"
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
EPOCHS = 15
LR = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()

CLASSES = ["NORMAL", "PNEUMONIA"]
# PNEUMONIA = positive class (index 1). Missing it (false negative) is the costly error.
POS_CLASS_IDX = 1

MODEL_PATH = "outputs/model.pth"
CALIBRATOR_PATH = "outputs/calibrator.pth"
DB_PATH = "outputs/predictions.db"
