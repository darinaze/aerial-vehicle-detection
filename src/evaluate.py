"""model evaluation.

1) Choose the confidence threshold on val (eval is not used for this).
2) With that threshold, compute metrics on eval and eval_2, separately for the 0-200 m and 200-400 m bands:
   detection rate, precision, false alarms per minute, time-to-first-detection.
"""


import os
import cv2
from ultralytics import YOLO

# ===== SETTINGS =====
MODEL = "runs/detect/vehicle/weights/best.pt"
FRAMES_FOLDER = "data/frames/"
VAL_FOLDER = "val"
EVAL_FOLDERS = ["eval", "eval_2"]

IMAGE_SIZE = 1280
DEVICE = "mps"            # if it fails, use "cpu"
LOWEST_CONF = 0.05        # model returns all boxes from 0.05; the threshold is chosen later
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

NEAR_PX = 37              # long side > 37 px       -> 0-200 m
FAR_PX = 19               # 19 to 37 px             -> 200-400 m, under 19 -> ignored
MATCH_IOU = 0.3           # a model box "finds" a car if the overlap is >= 30%
SECONDS_PER_FRAME = 0.5   # frames were taken every 0.5 s
TRACK_DISTANCE = 2.0      # same car in the next frame: center moved less than 2 box lengths
BANDS = ["0-200 m", "200-400 m"]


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


def get_band(box):
    """Get the distance band from the long side of the box."""
    size = max(box[2] - box[0], box[3] - box[1])
    if size > NEAR_PX:
        return "0-200 m"
    if size >= FAR_PX:
        return "200-400 m"
    return "ignore"


def overlap_score(a, b):
    """IoU of two boxes in pixels."""
    cross_w = min(a[2], b[2]) - max(a[0], b[0])
    cross_h = min(a[3], b[3]) - max(a[1], b[1])
    if cross_w <= 0 or cross_h <= 0:
        return 0
    cross = cross_w * cross_h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return cross / (area_a + area_b - cross)


def get_video_name(file_name):
    """eval_2_0007.jpg -> eval_2"""
    return file_name.rsplit("_", 1)[0]


def predict_folder(model, folder):
    """Run the model on all images in a folder. Returns the frames in order."""
    images_folder = FRAMES_FOLDER + folder + "/images/"
    labels_folder = FRAMES_FOLDER + folder + "/labels/"
    frames = []
    for file_name in sorted(os.listdir(images_folder)):
        if not file_name.endswith(".jpg"):
            continue
        image = cv2.imread(images_folder + file_name)
        height, width = image.shape[:2]

        result = model.predict(image, imgsz=IMAGE_SIZE, conf=LOWEST_CONF, device=DEVICE, verbose=False)[0]
        predictions = []
        for i in range(len(result.boxes)):
            box = result.boxes.xyxy[i].tolist()
            conf = float(result.boxes.conf[i])
            predictions.append([box, conf])

        label_path = labels_folder + file_name.replace(".jpg", ".txt")
        frame = {
            "name": file_name,
            "video": get_video_name(file_name),
            "truth": read_boxes(label_path, width, height),
            "predictions": predictions,
        }
        frames.append(frame)
    print(folder, "- frames processed:", len(frames))
    return frames


def match_frame(frame, threshold):
    """For one frame: which real cars were found and which model boxes are false.
        Returns (found, false_bands): found[i] = True if car i was found;
        false_bands = list of bands of the false boxes."""
    truth = frame["truth"]
    found = []
    for i in range(len(truth)):
        found.append(False)

    false_bands = []
    for prediction in frame["predictions"]:
        box, conf = prediction
        if conf < threshold:
            continue
        best_index = -1
        best_score = 0
        for i in range(len(truth)):
            if found[i]:
                continue
            score = overlap_score(box, truth[i])
            if score > best_score:
                best_score = score
                best_index = i
        if best_score >= MATCH_IOU:
            found[best_index] = True
        else:
            band = get_band(box)
            if band != "ignore":
                false_bands.append(band)
    return found, false_bands


def count_results(frames, threshold):
    """Over all frames, count cars per band, how many were found, and how many false boxes."""
    counts = {}
    for band in BANDS:
        counts[band] = {"cars": 0, "found": 0, "false": 0}

    for frame in frames:
        found, false_bands = match_frame(frame, threshold)
        for i in range(len(frame["truth"])):
            band = get_band(frame["truth"][i])
            if band == "ignore":
                continue
            counts[band]["cars"] = counts[band]["cars"] + 1
            if found[i]:
                counts[band]["found"] = counts[band]["found"] + 1
        for band in false_bands:
            counts[band]["false"] = counts[band]["false"] + 1
    return counts


def safe_divide(a, b):
    """Division that returns 0 instead of failing on division by zero."""
    if b == 0:
        return 0
    return a / b


def choose_threshold(val_frames):
    """Try thresholds on val and pick the one with the best F1 (balance of found and false)."""
    print("\nChoosing threshold on val:")
    print("threshold | detection rate | precision | F1")
    best_threshold = THRESHOLDS[0]
    best_f1 = -1
    for threshold in THRESHOLDS:
        counts = count_results(val_frames, threshold)
        cars = 0
        found = 0
        false = 0
        for band in BANDS:
            cars = cars + counts[band]["cars"]
            found = found + counts[band]["found"]
            false = false + counts[band]["false"]
        recall = safe_divide(found, cars)
        precision = safe_divide(found, found + false)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        print(threshold, "|", round(recall, 3), "|", round(precision, 3), "|", round(f1, 3))
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    print("Chosen threshold:", best_threshold)
    return best_threshold


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def build_tracks(frames):
    """Link the same car across neighboring frames (nearest center).
        Returns, for each frame, a list of car ids (one per ground-truth box)."""
    all_ids = []
    next_id = 0
    previous = []
    previous_video = None

    for frame in frames:
        if frame["video"] != previous_video:
            previous = []
            previous_video = frame["video"]

        ids = []
        current = []
        used = []
        for box in frame["truth"]:
            cx, cy = center(box)
            size = max(box[2] - box[0], box[3] - box[1])
            best_id = -1
            best_distance = TRACK_DISTANCE * size
            for old_id, old_box in previous:
                if old_id in used:
                    continue
                ox, oy = center(old_box)
                distance = ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5
                if distance < best_distance:
                    best_distance = distance
                    best_id = old_id
            if best_id == -1:
                best_id = next_id
                next_id = next_id + 1
            used.append(best_id)
            ids.append(best_id)
            current.append([best_id, box])
        all_ids.append(ids)
        previous = current
    return all_ids


def time_to_first_detection(frames, threshold):
    """For each car: seconds from entering a band to its first detection in that band."""
    all_ids = build_tracks(frames)

    # history of each car: list of [time, band, found?]
    history = {}
    frame_number = {}
    for f in range(len(frames)):
        frame = frames[f]
        video = frame["video"]
        if video not in frame_number:
            frame_number[video] = 0
        time = frame_number[video] * SECONDS_PER_FRAME
        frame_number[video] = frame_number[video] + 1

        found, false_bands = match_frame(frame, threshold)
        for i in range(len(frame["truth"])):
            car_id = all_ids[f][i]
            if car_id not in history:
                history[car_id] = []
            history[car_id].append([time, get_band(frame["truth"][i]), found[i]])

    results = {}
    for band in BANDS:
        results[band] = {"cars": 0, "detected": 0, "times": []}

    for car_id in history:
        for band in BANDS:
            entered = None
            first_detection = None
            for time, car_band, was_found in history[car_id]:
                if car_band != band:
                    continue
                if entered is None:
                    entered = time
                if was_found and first_detection is None:
                    first_detection = time
            if entered is None:
                continue
            results[band]["cars"] = results[band]["cars"] + 1
            if first_detection is not None:
                results[band]["detected"] = results[band]["detected"] + 1
                results[band]["times"].append(first_detection - entered)
    return results


def median(values):
    if len(values) == 0:
        return None
    values = sorted(values)
    middle = len(values) // 2
    if len(values) % 2 == 1:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


def report(folder, frames, threshold):
    """Print all metrics for one eval folder."""
    counts = count_results(frames, threshold)
    ttfd = time_to_first_detection(frames, threshold)
    minutes = len(frames) * SECONDS_PER_FRAME / 60

    print("\n=====", folder, "| frames:", len(frames), "| video minutes:", round(minutes, 2), "| threshold:", threshold)
    for band in BANDS:
        c = counts[band]
        t = ttfd[band]
        print("--", band)
        print("   cars in frames:", c["cars"], "| found:", c["found"])
        print("   detection rate:", round(safe_divide(c["found"], c["cars"]), 3))
        print("   precision:", round(safe_divide(c["found"], c["found"] + c["false"]), 3))
        print("   false alarms per minute:", round(safe_divide(c["false"], minutes), 1))
        print("   unique cars:", t["cars"], "| detected at least once:", t["detected"],
              "| median time-to-first-detection, s:", median(t["times"]))


# ===== RUN =====
model = YOLO(MODEL)
val_frames = predict_folder(model, VAL_FOLDER)
threshold = choose_threshold(val_frames)
for folder in EVAL_FOLDERS:
    frames = predict_folder(model, folder)
    report(folder, frames, threshold)