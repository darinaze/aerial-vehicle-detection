""""Demo video. The model draws boxes on every frame of the eval videos."""

import os
import cv2
from ultralytics import YOLO

# ===== SETTINGS =====
MODEL = "runs/detect/vehicle/weights/best.pt"
VIDEO_FOLDER = "data/videos/"
VIDEOS = ["eval.mp4", "eval_2.mp4"]
OUTPUT_FOLDER = "demo/"

THRESHOLD = 0.15
IMAGE_SIZE = 1280
DEVICE = "mps"
LONG_SIDE = 1920
NEAR_PX = 37
FAR_PX = 19

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
GREY = (160, 160, 160)


def resize_frame(frame):
    """Downscale the frame so the long side is 1920 (same as step 1)."""
    height, width = frame.shape[:2]
    scale = LONG_SIDE / max(height, width)
    if scale < 1:
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return frame


def choose_color(box):
    """Box color by distance band."""
    size = max(box[2] - box[0], box[3] - box[1])
    if size > NEAR_PX:
        return GREEN
    if size >= FAR_PX:
        return YELLOW
    return GREY


def draw_boxes(frame, result):
    """Draw the model boxes with their confidence."""
    for i in range(len(result.boxes)):
        box = result.boxes.xyxy[i].tolist()
        conf = float(result.boxes.conf[i])
        color = choose_color(box)
        left, top, right, bottom = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, str(round(conf, 2)), (left, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_legend(frame):
    """Corner caption explaining the colors."""
    cv2.putText(frame, "green: 0-200 m   yellow: 200-400 m   grey: >400 m   conf >= " + str(THRESHOLD),
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def open_writer(path, fps, width, height):
    """Open the output video file (tries a QuickTime-compatible codec first)."""
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height))
    if not writer.isOpened():
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    return writer


def make_demo(model, video_name):
    """Run the model over the whole video and save a new video with boxes."""
    video = cv2.VideoCapture(VIDEO_FOLDER + video_name)
    fps = video.get(cv2.CAP_PROP_FPS)
    output_path = OUTPUT_FOLDER + video_name.replace(".mp4", "_demo.mp4")
    writer = None
    frames_done = 0

    while True:
        ok, frame = video.read()
        if not ok:
            break
        frame = resize_frame(frame)
        if writer is None:
            height, width = frame.shape[:2]
            writer = open_writer(output_path, fps, width, height)

        result = model.predict(frame, imgsz=IMAGE_SIZE, conf=THRESHOLD, device=DEVICE, verbose=False)[0]
        draw_boxes(frame, result)
        draw_legend(frame)
        writer.write(frame)

        frames_done = frames_done + 1
        if frames_done % 100 == 0:
            print(video_name, "- frames:", frames_done)

    video.release()
    writer.release()
    print("Saved:", output_path, "| frames:", frames_done)


# ===== RUN =====
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
model = YOLO(MODEL)
for video_name in VIDEOS:
    make_demo(model, video_name)