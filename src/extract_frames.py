import os
import cv2

# ---------- SETTINGS ----------
VIDEO_FOLDER = "data/videos/"
FRAMES_FOLDER = "data/frames/"

# (video name, take a frame every N seconds)
VIDEOS = [
    ("train_A.mp4", 0.5),
    ("train_B.mp4", 0.5),
    ("train_C.mp4", 0.5),
    ("train_D.mp4", 0.5),
    ("eval.mp4", 0.5),
    ("eval_2.mp4", 0.5),  # second eval clip with distant cars
]

TRAIN_PART = 0.8   # first 80% of each video -> train, the rest -> val
LONG_SIDE = 1920   # resize all frames so the long side is 1920



def create_folders():
    """Create the train, val and eval image folders."""
    for folder in ["train", "val", "eval","eval_2"]:
        os.makedirs(FRAMES_FOLDER + folder + "/images", exist_ok=True)


def choose_folder(video_name, frame_number, total_frames):
    """Decide where a frame goes: eval, train or val."""
    if video_name == "eval_2.mp4":
        return "eval_2"
    if video_name == "eval.mp4":
        return "eval"
    if frame_number < total_frames * TRAIN_PART:
        return "train"
    return "val"


def make_file_path(folder, video_name, photo_number):
    """Build the file path, e.g. data/frames/train/images/train_A_0007.jpg"""
    short_name = video_name.replace(".mp4", "")
    file_name = short_name + "_" + str(photo_number).zfill(4) + ".jpg"
    return FRAMES_FOLDER + folder + "/images/" + file_name


def resize_frame(frame):
    """Downscale the frame so the long side is 1920 (4K -> Full HD)."""
    height, width = frame.shape[:2]
    scale = LONG_SIDE / max(height, width)
    if scale < 1:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return frame


def process_video(video_name, seconds):
    """Open one video and save a frame every `seconds` seconds."""
    video = cv2.VideoCapture(VIDEO_FOLDER + video_name)
    fps = video.get(cv2.CAP_PROP_FPS)                  # frames per second
    total_frames = video.get(cv2.CAP_PROP_FRAME_COUNT) # total frames
    step = round(fps * seconds)                        # keep every step-th frame

    frame_number = 0
    photos_saved = 0

    while True:
        got_frame, frame = video.read()
        if got_frame == False:          # end of video
            break

        if frame_number % step == 0:    # we need this frame
            photo = resize_frame(frame)
            folder = choose_folder(video_name, frame_number, total_frames)
            path = make_file_path(folder, video_name, photos_saved)
            cv2.imwrite(path, photo)
            photos_saved = photos_saved + 1

        frame_number = frame_number + 1

    video.release()
    height, width = photo.shape[:2]
    print(video_name, "| fps:", round(fps), "| frame size:", width, "x", height, "| frames saved:", photos_saved)


# ---------- RUN ----------
create_folders()
for video_name, seconds in VIDEOS:
    process_video(video_name, seconds)