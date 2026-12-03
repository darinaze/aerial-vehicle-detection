"""Draw ground-truth (GT) boxes and model boxes on eval frames.

Blue dashed box = ground truth (our manual labels).
Solid box = model (color by distance band, same as in the demo video).
"""

import os
import cv2
from ultralytics import YOLO

# ===== SETTINGS =====
MODEL = "runs/detect/vehicle/weights/best.pt"
FRAMES_FOLDER = "data/frames/"
EVAL_FOLDERS = ["eval", "eval_2"]
OUTPUT_FOLDER = "eval_overlays/"

SAMPLES_PER_VIDEO = 5   # frames to save per video (evenly spaced); None = all
THRESHOLD = 0.15        # threshold chosen on val
IMAGE_SIZE = 1280
DEVICE = "mps"           # if it fails, use "cpu"
NEAR_PX = 37
FAR_PX = 19

BLUE = (255, 80, 0)       # ground truth (OpenCV uses B, G, R color order)
GREEN = (0, 255, 0)       # model, 0-200 m
YELLOW = (0, 255, 255)    # model, 200-400 m
GREY = (160, 160, 160)    # model, beyond 400 m (not counted in metrics)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def read_boxes(path, width, height):
    """Read boxes from a YOLO file and convert to pixels: [left, top, right, bottom]."""
    boxes = []
    if not os.path.exists(path):
        return boxes
    file = open(path)
    for line in file:
        parts = line.split()
        if len(parts) >= 5:
            x = float(parts[1]) * width
            y = float(parts[2]) * height
            w = float(parts[3]) * width
            h = float(parts[4]) * height
            boxes.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    file.close()
    return boxes


def choose_color(box):
    """Model box color by distance band."""
    size = max(box[2] - box[0], box[3] - box[1])
    if size > NEAR_PX:
        return GREEN
    if size >= FAR_PX:
        return YELLOW
    return GREY


def draw_dashed_box(frame, box, color, offset=4):
    """Draw a dashed box, pushed outward by offset pixels."""
    left, top, right, bottom = int(box[0]) - offset, int(box[1]) - offset, int(box[2]) + offset, int(box[3]) + offset
    step = 6
    for x in range(left, right, step * 2):
        end = min(x + step, right)
        cv2.line(frame, (x, top), (end, top), color, 2)
        cv2.line(frame, (x, bottom), (end, bottom), color, 2)
    for y in range(top, bottom, step * 2):
        end = min(y + step, bottom)
        cv2.line(frame, (left, y), (left, end), color, 2)
        cv2.line(frame, (right, y), (right, end), color, 2)


def draw_ground_truth(frame, boxes):
    """Draw all ground-truth boxes as blue dashed lines."""
    for box in boxes:
        draw_dashed_box(frame, box, BLUE)


def draw_predictions(frame, result):
    """Draw model boxes as solid lines with their confidence."""
    for i in range(len(result.boxes)):
        box = result.boxes.xyxy[i].tolist()
        conf = float(result.boxes.conf[i])
        color = choose_color(box)
        left, top, right, bottom = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, str(round(conf, 2)), (left, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_legend(frame, file_name, gt_count, model_count):
    """Top caption: what the colors mean and how many boxes are in the frame."""
    lines = [
        (file_name + "   GT: " + str(gt_count) + "   model: " + str(model_count), WHITE),
        ("blue dashed = ground truth", BLUE),
        ("model (conf >= " + str(THRESHOLD) + "): green 0-200 m, yellow 200-400 m, grey >400 m", GREEN),
    ]
    cv2.rectangle(frame, (10, 10), (900, 20 + 32 * len(lines)), BLACK, -1)
    for i in range(len(lines)):
        text, color = lines[i]
        cv2.putText(frame, text, (20, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def choose_frames(file_names):
    """Pick frames evenly across the whole video (not just from the start)."""
    file_names = sorted(file_names)
    if SAMPLES_PER_VIDEO is None or len(file_names) <= SAMPLES_PER_VIDEO:
        return file_names
    step = len(file_names) / SAMPLES_PER_VIDEO
    return [file_names[int(i * step)] for i in range(SAMPLES_PER_VIDEO)]


def make_overlays(model, folder):
    """Save frames with GT and model boxes for one eval folder."""
    images_folder = FRAMES_FOLDER + folder + "/images/"
    labels_folder = FRAMES_FOLDER + folder + "/labels/"
    file_names = [name for name in os.listdir(images_folder) if name.endswith(".jpg")]

    for file_name in choose_frames(file_names):
        frame = cv2.imread(images_folder + file_name)
        height, width = frame.shape[:2]
        gt_boxes = read_boxes(labels_folder + file_name.replace(".jpg", ".txt"), width, height)
        result = model.predict(frame, imgsz=IMAGE_SIZE, conf=THRESHOLD, device=DEVICE, verbose=False)[0]

        draw_ground_truth(frame, gt_boxes)
        draw_predictions(frame, result)
        draw_legend(frame, file_name, len(gt_boxes), len(result.boxes))

        cv2.imwrite(OUTPUT_FOLDER + file_name, frame)
        print("Saved:", OUTPUT_FOLDER + file_name, "| GT:", len(gt_boxes), "| model:", len(result.boxes))


# ===== RUN =====
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
model = YOLO(MODEL)
for folder in EVAL_FOLDERS:
    make_overlays(model, folder)