
# Finding cars from a drone with a tiny model

I trained a small model that draws boxes around vehicles in drone video. The task limit was 500,000 parameters (the numbers a model learns during training); mine has 434,971. I measured how well it does on cars up to 200 m away and on cars 200–400 m away.

In short, it finds most nearby cars, but it raises too many false alarms. On distant cars it finds a bit more than half. The main reason is not the model size but the training labels, which I explain below. I tried to be honest about what works and what doesn't.

## Results

For every box, the model also says how sure it is, from 0 to 1. I keep only boxes above a cut-off, the *threshold*. I chose the threshold, 0.15, on the validation set (frames I set aside for tuning) and never touched it after seeing the eval clips.

How to read the table:
- **Found** is the share of real cars the model boxed.
- **Precision** is the share of the model's boxes that really were cars, so 0.35 means 35 of every 100 boxes were correct.
- **False alarms** are boxes on things that aren't cars.

| Clip | Distance | Cars (over all frames) | Found | Precision | False alarms / min | Cars found at least once | Median time to first detection |
|---|---|---|---|---|---|---|---|
| eval | 0–200 m | 174 | 89% | 0.35 | 550 (≈4.6 per frame) | 23 of 25 | 0 s |
| eval | 200–400 m | 2 | 0% | – | 256 (≈2.1 per frame) | 0 of 2 | – |
| eval_2 | 0–200 m | 142 | 52% | 0.66 | 207 (≈1.7 per frame) | 44 of 71 | 0 s |
| eval_2 | 200–400 m | 300 | 58% | 0.78 | 262 (≈2.2 per frame) | 106 of 136 | 0 s |

The demo videos are `demo/eval_demo.mp4` and `demo/eval_2_demo.mp4`. The overlay images in `eval_overlays/` show both the model's predictions and the ground-truth labels on the same frame, so you can see at a glance where the model got it right and where it didn't. The colour code:

- **Blue dashed box** = ground truth (the labels I reviewed by hand — where cars actually are)
- **Green solid box** = model prediction, car within 0–200 m
- **Yellow solid box** = model prediction, car at 200–400 m
- **Grey solid box** = model prediction, car beyond 400 m (not counted in metrics)
- The number above each solid box is the model's confidence (0 to 1)

### What the numbers say

- **Close cars on eval:** the model finds 89% of them, but for every correct box it also draws about two false ones (precision 0.35). In the demo you can see most false alarms land on **lampposts and other small objects beside the road**, which from above look like small elongated shapes.
- **Distant cars on eval_2:** a bit more than half are found, and when the model detects the car, it's right about 78%.
- **The original eval clip's 200–400 m band:** with only 2 cars, it says nothing, that's why I added eval_2.

I could have lowered the false alarm count by raising the threshold, but only by deciding after looking at eval, which the task rules out. On validation, 0.15 gave the best balance between finding cars and avoiding false alarms.

## Data

### From videos to frames

The clips came in different sizes: one Full HD, three 4K and a vertical 4K eval clip. I resized every frame so its long side is 1920 px. That keeps distant cars visible while keeping the images manageable, and one common scale means one rule for converting box size to distance.

I took a frame every 0.5 s. With 20–30 s clips, one frame per second gave too few images. For validation I used the **last 20% of each training clip** rather than a random sample. Neighbouring frames are almost identical, so a random split would let the model "see" the validation images during training and make the scores look better than they are.

This gave 129 training frames, 56 validation frames, 62 eval frames and 22 eval_2 frames.

### How far away is a car?

The task gives no camera details, so I made the assumptions explicit. I assumed a 60° field of view across the long side of the frame and a 4.5 m car. The rule behind it is simple: the further away something is, the smaller it looks, in direct proportion (the "pinhole camera" model). That says a car 200 m away is about **37 px** long in a 1920 px frame, and one 400 m away is about **19 px**. So:

- the box's longer side above 37 px means **0–200 m**;
- 19–37 px means **200–400 m**;
- below 19 px is beyond 400 m and is left out of all metrics.

These limits are rough. A car seen at an angle looks shorter and a truck looks longer, but the method is simple and the same for every clip.

### Why there are two eval clips

When I auto-labelled the provided eval clip, it turned out to have almost no distant cars: 160 boxes within 200 m and only **2** at 200–400 m. You can't measure the far band on two cars. So, as the task allows, I added a second eval clip from Pexels: [Drone footage of a highway with traffic](https://www.pexels.com/video/drone-footage-of-a-highway-with-traffic-12525572/), which I call **eval_2**. It has plenty of distant traffic. I used it only for final metrics, never for training or tuning.

## Labels

I didn't label from scratch. I ran a large ready-made model, YOLO-World (`yolov8x-worldv2`). It can look for any object you name in words. I asked it for "car, truck, bus, van", and merged everything into one class, *vehicle*. The 500k limit applies to the model I deliver, not to this helper.

To check its work quickly, I drew its boxes on copies of the frames, coloured by its confidence (green, yellow, red), and fixed mistakes in makesense.ai. A small script, `count_changes.py`, compared the boxes before and after my fixes:

| Set | Auto boxes | Added by me | Removed | Corrected | Final |
|---|---|---|---|---|---|
| eval | 162 | 14 | 0 | 1 | 176 |
| eval_2 | 404 | 283 | 0 | 2 | 687 |
| val | 530 | 294 | 69 | 14 | 755 |
| train | 1574 | not reviewed | | | 1574 |

The table shows the most important finding of the project: **the auto-labeller mostly misses cars**, especially small, distant ones. On eval_2 and val I had to add nearly as many boxes as it drew. False boxes were rare.

In the time I had, I reviewed both eval clips fully, gave val a quick pass, and did not review train. That means the model was trained on labels that miss many cars, which effectively teaches it to ignore some of them. I'm fairly confident this is the single biggest reason the model doesn't find more cars.

A labelling rule I kept to:
- a partly visible car at the frame edge counts if you can tell it's a car;

One practical trap: in makesense, a new box whose class is left at "Select label" quietly disappears on export.

## Training

It's Ultralytics YOLO11, shrunk to depth 0.50, width 0.25 and at most 192 channels, with a single class. That comes to **434,971 parameters**. Instead of starting from zero, I copied in knowledge from a model already trained on COCO, a big public set of everyday photos (not aerial), wherever the layer sizes matched (`yolo11n.pt`). I fed images to the model at 1280 px so that 19–37 px cars aren't shrunk into nothing. Training ran for up to 60 *epochs* (an epoch is one pass over all training images), stopping early if validation stopped improving, on a MacBook Air M2. On validation, about half of its boxes were real cars (precision 0.51), and it found about half of the cars (recall 0.48). mAP50, a standard overall score from 0 to 1, was 0.51.

## Eval setup

- **Did the model find the car?** If the model's box and the true box overlap by at least 30% of their combined area (a score called IoU), I count it as found. I set this bar low because small boxes are hard to place exactly.
- **Detection rate and precision** are counted separately for near cars (0–200 m) and far cars (200–400 m).
- **False alarms per minute:** I sampled 2 frames per second, so one minute of video is 120 frames. If the model draws 2–5 wrong boxes per frame, that adds up to hundreds per minute. I include both the per-minute and per-frame numbers for clarity.
- **Time to first detection:** for each car, I measured how many seconds passed before the model first drew a box on it. Most cars were already on screen from the start, so the model found them on the very first frame, giving a median of 0 seconds. This makes the number look better than it would be on a video where cars drive into view.
## What next

1. **Review the training labels.** This is the cheapest and probably biggest win.
2. Take more frames from the videos (for example, 4 per second instead of 2) and find a few more drone clips to train on. More training images help the model learn.
3. Add a simple tracker, so a box that appears in only one frame doesn't count as a detection. That would cut lamppost-type false alarms.
4. Choose a separate confidence cut-off for near and far cars, on validation.

## Running it

```
pip install ultralytics opencv-python
python src/extract_frames.py     # videos -> frames, train/val/eval split
python src/autolabel.py          # YOLO-World auto-labels
python src/prepare_review.py     # clean labels + colour-coded review images
#   ... fix labels in makesense.ai, export YOLO into <set>/labels/
python src/count_changes.py      # how many boxes were added / removed / corrected
python src/train.py              # train the small detector
python src/evaluate.py           # pick threshold on val, report metrics on eval and eval_2
python src/make_demo.py          # demo videos in demo/
python src/overlay_eval.py       # eval frames with GT + model predictions in eval_overlays/
```

What's in the repo:
- code in `src/`;
- weights in `weights/best.pt`;
- eval frames with labels in `data/frames/eval*`;
- eval overlay images in `eval_overlays/`;
- demo videos in `demo/`.

## About AI use

I used an AI assistant throughout: for code drafts and for explaining concepts that were new to me. The decisions were mine, and so were the runs, the label review and the checking of the results.
