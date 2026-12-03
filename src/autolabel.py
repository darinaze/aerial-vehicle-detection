import os
from ultralytics import YOLO

# ---------- SETTINGS---------
FRAMES_FOLDER = "data/frames/"
FOLDERS = ["train", "val", "eval", "eval_2"]
CLASSES = ["car", "truck", "bus", "van"]
MIN_CONFIDENCE = 0.2   # low, so small distant cars are not lost
IMAGE_SIZE = 1280      # larger than the default 640, because distant cars are small
NEAR_PX = 37           # car length in the image at 200 m
FAR_PX = 19            # car length in the image at 400 m


def load_model():
    """Load YOLO-World and tell it which objects to look for."""
    model = YOLO("yolov8x-worldv2.pt")
    model.set_classes(CLASSES)
    return model


def get_distance_band(box_length):
    """Pick the distance band from the box length in pixels."""
    if box_length > NEAR_PX:
        return "0-200m"
    if box_length >= FAR_PX:
        return "200-400m"
    return ">400m"


def get_video_name(photo_path):
    """Get the video name from the image path: .../train_A_0007.jpg -> train_A"""
    file_name = os.path.basename(photo_path).replace(".jpg", "")
    return file_name.rsplit("_", 1)[0]


def save_labels(result, labels_folder):
    """Save the boxes of one image to a .txt file (YOLO format + confidence)."""
    file_name = os.path.basename(result.path).replace(".jpg", ".txt")
    lines = []
    for box, confidence in zip(result.boxes.xywhn.tolist(), result.boxes.conf.tolist()):
        x, y, w, h = box
        lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f} {confidence:.3f}")
    with open(labels_folder + file_name, "w") as file:
        file.write("\n".join(lines))


def count_bands(result, counts):
    """Add the cars from one image to the distance-band counter."""
    video_name = get_video_name(result.path)
    if video_name not in counts:
        counts[video_name] = {"0-200m": 0, "200-400m": 0, ">400m": 0}
    for w_px, h_px in result.boxes.xywh[:, 2:].tolist():
        band = get_distance_band(max(w_px, h_px))
        counts[video_name][band] = counts[video_name][band] + 1


def label_folder(model, folder, counts):
    """Label all images in one folder (train, val or eval)."""
    images_folder = FRAMES_FOLDER + folder + "/images/"
    labels_folder = FRAMES_FOLDER + folder + "/labels_auto/"
    os.makedirs(labels_folder, exist_ok=True)

    results = model.predict(source=images_folder, imgsz=IMAGE_SIZE, conf=MIN_CONFIDENCE,
                            device="mps", stream=True, verbose=False)
    for result in results:
        save_labels(result, labels_folder)
        count_bands(result, counts)
    print(folder, "| done")


def print_table(counts):
    """Print a table: how many cars are in each band for each video."""
    print("\nvideo      0-200m  200-400m  >400m")
    for video_name in sorted(counts):
        c = counts[video_name]
        print(f"{video_name:10} {c['0-200m']:6} {c['200-400m']:9} {c['>400m']:6}")


# ---------- RUN----------
model = load_model()
counts = {}
for folder in FOLDERS:
    label_folder(model, folder, counts)
print_table(counts)