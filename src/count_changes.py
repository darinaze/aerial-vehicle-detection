import os

# ---------- SETTINGS ----------
FRAMES_FOLDER = "data/frames/"
FOLDERS = ["train", "val", "eval", "eval_2"]
SAME_CAR = 0.5     # boxes overlapping by 50% or more are the same car
UNCHANGED = 0.9    # boxes overlapping by 90% or more were left unchanged


def read_boxes(path):
    """Read boxes from a file. Each box: [x, y, w, h]. Returns an empty list if the file is missing."""
    boxes = []
    if not os.path.exists(path):
        return boxes
    file = open(path)
    for line in file:
        parts = line.split()
        if len(parts) >= 5:
            x = float(parts[1])
            y = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
            boxes.append([x, y, w, h])
    file.close()
    return boxes


def get_corners(box):
    """Convert a box (center, width, height) to corners: left, top, right, bottom."""
    x, y, w, h = box
    left = x - w / 2
    top = y - h / 2
    right = x + w / 2
    bottom = y + h / 2
    return left, top, right, bottom


def overlap_score(box_a, box_b):
    """IoU: how much two boxes overlap. 0 = not at all, 1 = identical.
    IoU = intersection area / union area."""
    a_left, a_top, a_right, a_bottom = get_corners(box_a)
    b_left, b_top, b_right, b_bottom = get_corners(box_b)

    cross_width = min(a_right, b_right) - max(a_left, b_left)
    cross_height = min(a_bottom, b_bottom) - max(a_top, b_top)
    if cross_width <= 0 or cross_height <= 0:
        return 0
    cross_area = cross_width * cross_height

    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union_area = area_a + area_b - cross_area
    return cross_area / union_area


def find_best_match(box, candidates):
    """Find the box in candidates that overlaps the most with box."""
    best_box = None
    best_score = 0
    for candidate in candidates:
        score = overlap_score(box, candidate)
        if score > best_score:
            best_score = score
            best_box = candidate
    return best_box, best_score


def compare_photo(auto_boxes, fixed_boxes):
    """For one image, count how many boxes were added, removed and corrected."""
    not_matched = list(fixed_boxes)
    removed = 0
    fixed = 0

    for auto_box in auto_boxes:
        best_box, best_score = find_best_match(auto_box, not_matched)
        if best_score < SAME_CAR:
            removed = removed + 1
        else:
            not_matched.remove(best_box)
            if best_score < UNCHANGED:
                fixed = fixed + 1

    added = len(not_matched)
    return added, removed, fixed


def count_folder(folder):
    """Count changes for all images in one folder and print one table row."""
    auto_folder = FRAMES_FOLDER + folder + "/labels_auto/"
    labels_folder = FRAMES_FOLDER + folder + "/labels/"

    total_before = 0
    total_after = 0
    total_added = 0
    total_removed = 0
    total_fixed = 0

    for file_name in os.listdir(auto_folder):
        auto_boxes = read_boxes(auto_folder + file_name)
        fixed_boxes = read_boxes(labels_folder + file_name)
        added, removed, fixed = compare_photo(auto_boxes, fixed_boxes)

        total_before = total_before + len(auto_boxes)
        total_after = total_after + len(fixed_boxes)
        total_added = total_added + added
        total_removed = total_removed + removed
        total_fixed = total_fixed + fixed

    print(folder, "| before:", total_before, "| added:", total_added,
          "| removed:", total_removed, "| corrected:", total_fixed, "| after:", total_after)


# ---------- RUN ----------
for folder in FOLDERS:
    count_folder(folder)