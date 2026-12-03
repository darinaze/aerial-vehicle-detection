"""Train a small vehicle detector (under 500,000 parameters)."""

import os
import yaml
import ultralytics
from ultralytics import YOLO

# ===== SETTINGS =====
FRAMES_FOLDER = "data/frames"
DATASET_FILE = "data/dataset.yaml"
MODEL_FILE = "models/vehicle_small.yaml"
START_WEIGHTS = "yolo11n.pt"
MODEL_SCALE = [0.50, 0.25, 192]
MAX_PARAMS = 500_000

IMAGE_SIZE = 1280
EPOCHS = 60
PATIENCE = 20
BATCH = 8
DEVICE = "mps"


def make_dataset_file():
    """Create the file that tells YOLO where the train and val images are."""
    dataset = {
        "path": os.path.abspath(FRAMES_FOLDER),
        "train": "train/images",
        "val": "val/images",
        "names": {0: "vehicle"},
    }
    file = open(DATASET_FILE, "w")
    yaml.dump(dataset, file, allow_unicode=True)
    file.close()
    print("Created", DATASET_FILE)


def make_model_file():
    """Take the standard YOLO11 config and turn it into a small 1-class model."""
    standard_file = os.path.join(os.path.dirname(ultralytics.__file__), "cfg/models/11/yolo11.yaml")
    file = open(standard_file)
    model_config = yaml.safe_load(file)
    file.close()

    model_config["nc"] = 1
    model_config["scales"] = {"s": MODEL_SCALE}

    os.makedirs("models", exist_ok=True)
    file = open(MODEL_FILE, "w")
    yaml.dump(model_config, file)
    file.close()
    print("Created", MODEL_FILE)


def count_params(model):
    """Count the model parameters (the numbers the model learns)."""
    total = 0
    for param in model.model.parameters():
        total = total + param.numel()
    return total


def create_model():
    """Create the small model and load pretrained weights where they fit."""
    model = YOLO(MODEL_FILE)
    model.load(START_WEIGHTS)

    params = count_params(model)
    print("Model parameters:", params)
    if params >= MAX_PARAMS:
        raise ValueError("Model is too large! Must be under " + str(MAX_PARAMS))
    return model


def train(model):
    """Train the model. The best version (by val) is saved to runs/detect/vehicle/weights/best.pt"""
    model.train(
        data=DATASET_FILE,
        imgsz=IMAGE_SIZE,
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH,
        device=DEVICE,
        single_cls=True,
        name="vehicle",
        exist_ok=True,
    )


make_dataset_file()
make_model_file()
model = create_model()
train(model)
print("Done! Best model: runs/detect/vehicle/weights/best.pt")