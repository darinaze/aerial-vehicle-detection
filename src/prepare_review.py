import os
import cv2

# ---------- SETTINGS ----------
FRAMES_FOLDER = "data/frames/"
REVIEW_FOLDER = "data/review/"
FOLDERS = ["train", "val", "eval", "eval_2"]

GREEN = (0, 200, 0)      # model is confident (0.5 and above)
YELLOW = (0, 200, 255)   # uncertain (0.3 - 0.5)
RED = (0, 0, 255)        # probably wrong (below 0.3)




def read_auto_boxes(path):
    """Read model boxes from a file. Each box: [x, y, w, h, confidence]."""
    boxes = []
    file = open(path)
    for line in file:
        parts = line.split()
        if len(parts) == 6:
            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
            confidence = float(parts[5])
            boxes.append([x, y, w, h, confidence])
    file.close()
    return boxes


def save_clean_labels(boxes, path):
    """Save boxes without confidence (the format YOLO and makesense.ai expect).
        If the file already exists, do nothing, so manual fixes are not overwritten."""
    if os.path.exists(path):
        return
    file = open(path, "w")
    for box in boxes:
        x, y, w, h, confidence = box
        file.write("0 " + str(x) + " " + str(y) + " " + str(w) + " " + str(h) + "\n")
    file.close()


def choose_color(confidence):
    """Choose the box color from the model confidence."""
    if confidence >= 0.5:
        return GREEN
    if confidence >= 0.3:
        return YELLOW
    return RED


def draw_box(image, box):
    """Draw one box on the image. x, y, w, h in the file are fractions (0 to 1), so multiply by the image size."""
    x, y, w, h, confidence = box
    image_height = image.shape[0]
    image_width = image.shape[1]

    left = int((x - w / 2) * image_width)
    top = int((y - h / 2) * image_height)
    right = int((x + w / 2) * image_width)
    bottom = int((y + h / 2) * image_height)

    cv2.rectangle(image, (left, top), (right, bottom), choose_color(confidence), 2)


def process_folder(folder):
    """For one folder: write clean boxes to labels/ and images with drawn boxes to data/review/."""
    images_folder = FRAMES_FOLDER + folder + "/images/"
    auto_folder = FRAMES_FOLDER + folder + "/labels_auto/"
    labels_folder = FRAMES_FOLDER + folder + "/labels/"
    review_folder = REVIEW_FOLDER + folder + "/"
    os.makedirs(labels_folder, exist_ok=True)
    os.makedirs(review_folder, exist_ok=True)

    photos_count = 0
    boxes_count = 0

    for photo_name in sorted(os.listdir(images_folder)):
        label_name = photo_name.replace(".jpg", ".txt")
        boxes = read_auto_boxes(auto_folder + label_name)

        save_clean_labels(boxes, labels_folder + label_name)

        image = cv2.imread(images_folder + photo_name)
        for box in boxes:
            draw_box(image, box)
        cv2.imwrite(review_folder + photo_name, image)

        photos_count = photos_count + 1
        boxes_count = boxes_count + len(boxes)

    print(folder, "| images:", photos_count, "| boxes:", boxes_count)


def create_classes_file():
    """Create labels.txt with the class list for makesense.ai (we have one class)."""
    file = open(FRAMES_FOLDER + "labels.txt", "w")
    file.write("vehicle")
    file.close()


# ---------- RUN ----------
for folder in FOLDERS:
    process_folder(folder)
create_classes_file()