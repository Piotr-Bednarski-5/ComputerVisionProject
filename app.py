"""Live facial emotion recognition from a webcam, using the models trained in train.py.
"""
import os
os.environ["KERAS_BACKEND"] = "torch"  # same backend as in train.py

import argparse
import csv
import functools
import glob
import warnings

import cv2 as cv
import keras
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# same order as image_dataset_from_directory (alphabetical folder names in data/train)
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# one hue per emotion: used for the face box, its bar and the big label, so color carries meaning
EMOTION_COLORS = {
    "angry": (200, 48, 56),
    "disgust": (96, 128, 40),
    "fear": (116, 76, 176),
    "happy": (176, 125, 0),
    "neutral": (95, 107, 122),
    "sad": (44, 104, 184),
    "surprise": (16, 140, 140),
}
PANEL_BG = (238, 240, 242)
INK = (27, 31, 39)
MUTED = (107, 115, 128)
RULE = (205, 210, 216)
TRACK = (222, 226, 230)

VIDEO_H = 540      # camera frame is scaled to this height
PANEL_W = 380
PAD = 24
SMOOTHING = 0.35   # weight of the newest frame in the moving average (1.0 = no smoothing)
LOST_AFTER = 10    # frames without a face before the average is reset

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")


def font(weight, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, f"BarlowSemiCondensed-{weight}.ttf"), size)


F_HERO = font("SemiBold", 66)
F_BODY = font("Regular", 19)
F_BODY_BOLD = font("SemiBold", 19)
F_SMALL = font("Regular", 16)
F_TAG = font("SemiBold", 18)

READING_H = 290   # panel part redrawn every frame: emotion label + bars
ROW_H = 22        # model list row


def available_models():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob("models/*.keras"))[:9]


def read_test_scores(path="models/comparison.csv"):
    # {model_name: (accuracy, macro_f1)} from evaluate.py, if it was run
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {row[""]: (float(row["accuracy"]), float(row["macro_f1"])) for row in csv.DictReader(f)}


class _Inference(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x, training=False)


def load_fast(path):
    # Calling a Keras model eagerly costs Python overhead per layer: ~120 ms per frame for
    # MobileNetV3 (~200 layers), though the math itself takes ~1 ms. Tracing records the ops
    # once and replays them without Python. On CPU, because batch-1 inference on the GPU is
    # dominated by kernel launches. Same outputs as the eager model.
    with keras.device("cpu"):
        model = keras.models.load_model(path)
    for p in model.parameters():
        p.requires_grad_(False)
    example = torch.zeros((1, 48, 48, 1))
    # The input shape is always (1, 48, 48, 1), so the shapes the tracer bakes in as constants
    # are correct: its TracerWarnings are expected here.
    with torch.inference_mode(), keras.device("cpu"), warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        return torch.jit.trace(_Inference(model).eval(), example, check_trace=False)


class ModelCache:
    def __init__(self):
        self._models = {}

    def get(self, name):
        if name not in self._models:
            self._models[name] = load_fast(f"models/{name}.keras")
        return self._models[name]

    def loaded(self, name):
        return name in self._models


def predict(model, gray_face):
    # 48x48 grayscale, values 0-255: Rescaling(1/255) / MobileNet preprocessing live inside the models
    x = cv.resize(gray_face, (48, 48), interpolation=cv.INTER_AREA).astype("float32").reshape(1, 48, 48, 1)
    with torch.inference_mode():
        return model(torch.from_numpy(x)).numpy()[0]


def largest_face(detector, gray):
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


# drawing: PIL for text (real fonts), OpenCV for everything else. Images are BGR numpy arrays.

def to_bgr(img):
    return cv.cvtColor(np.asarray(img), cv.COLOR_RGB2BGR)


def bgr(rgb):
    return rgb[::-1]


def draw_face(frame, box, emotion, confidence):
    x, y, w, h = box
    color = EMOTION_COLORS[emotion]
    cv.rectangle(frame, (x, y), (x + w, y + h), bgr(color), 3)
    text = f"{emotion} {confidence:.0%}"
    tag = Image.new("RGB", (int(F_TAG.getlength(text)) + 16, 28), color)
    ImageDraw.Draw(tag).text((8, 4), text, font=F_TAG, fill=(255, 255, 255))
    tag = to_bgr(tag)
    ty, tx = max(0, y - 28), max(0, x - 1)
    th, tw = tag.shape[:2]
    tw = min(tw, frame.shape[1] - tx)
    frame[ty:ty + th, tx:tx + tw] = tag[:, :tw]


@functools.lru_cache(maxsize=None)
def text_sprite(text, fnt, color):
    # text on the panel background, rendered once and reused: FreeType per frame is too slow
    _, _, r, b = fnt.getbbox(text)
    img = Image.new("RGB", (max(1, int(r)), max(1, int(b))), PANEL_BG)
    ImageDraw.Draw(img).text((0, 0), text, font=fnt, fill=color)
    return to_bgr(img)


def blit(dst, src, x, y):
    h, w = src.shape[:2]
    dst[y:y + h, x:x + w] = src


def draw_reading(probs):
    # top of the panel, redrawn every frame: what the model sees right now
    img = np.empty((READING_H, PANEL_W, 3), np.uint8)
    img[:] = bgr(PANEL_BG)
    x, right = PAD, PANEL_W - PAD
    top = None if probs is None else int(np.argmax(probs))
    if top is None:
        blit(img, text_sprite("no face", F_HERO, MUTED), x, 6)
        blit(img, text_sprite("Look into the camera, face lit from the front", F_BODY, MUTED), x, 80)
    else:
        emotion = CLASS_NAMES[top]
        blit(img, text_sprite(emotion, F_HERO, EMOTION_COLORS[emotion]), x, 6)
        blit(img, text_sprite(f"{round(probs[top] * 100)}% confident", F_BODY, INK), x, 80)

    y = 118
    bar_x0, bar_x1 = x + 74, right - 42
    for i, name in enumerate(CLASS_NAMES):
        p = 0.0 if probs is None else float(probs[i])
        is_top = i == top
        f = F_BODY_BOLD if is_top else F_BODY
        color = INK if is_top else MUTED
        blit(img, text_sprite(name, f, color), x, y)
        cy = y + 12
        cv.rectangle(img, (bar_x0, cy - 5), (bar_x1, cy + 5), bgr(TRACK), -1)
        if p > 0.005:
            fill = EMOTION_COLORS[name] if is_top else (160, 167, 176)
            cv.rectangle(img, (bar_x0, cy - 5), (bar_x0 + round((bar_x1 - bar_x0) * p), cy + 5), bgr(fill), -1)
        if probs is not None:
            value = text_sprite(f"{round(p * 100)}%", f, color)
            blit(img, value, right - value.shape[1], y)
        y += 23
    return img


def draw_model_list(height, model_names, current, scores, status):
    # bottom of the panel, redrawn only when the model or status changes.
    # the numbers are the keys that select each model
    img = Image.new("RGB", (PANEL_W, height - READING_H), PANEL_BG)
    draw = ImageDraw.Draw(img)
    x, right = PAD, PANEL_W - PAD
    col_acc, col_f1 = right - 70, right
    draw.line([x, 2, right, 2], fill=RULE, width=1)
    y = 12
    draw.text((x, y), "Model", font=F_SMALL, fill=MUTED)
    if scores:
        for col, head in ((col_acc, "test acc"), (col_f1, "macro F1")):
            draw.text((col - draw.textlength(head, font=F_SMALL), y), head, font=F_SMALL, fill=MUTED)
    y += 24
    for i, name in enumerate(model_names):
        active = name == current
        f = F_BODY_BOLD if active else F_BODY
        color = INK if active else MUTED
        if active:
            draw.rectangle([0, y + 1, 5, y + 21], fill=INK)
        draw.text((x, y), str(i + 1), font=f, fill=color)
        draw.text((x + 22, y), name, font=f, fill=color)
        if name in scores:
            for col, v in zip((col_acc, col_f1), scores[name]):
                s = f"{v:.2f}"
                draw.text((col - draw.textlength(s, font=f), y), s, font=f, fill=color)
        y += ROW_H
    draw.text((x, img.height - 30), status, font=F_SMALL, fill=MUTED)
    return to_bgr(img)


def panel_height(n_models):
    return max(VIDEO_H, READING_H + 36 + n_models * ROW_H + 36)


def render(frame, box, probs, model_list):
    # model_list: cached draw_model_list() image; its height sets the window height
    h, w = frame.shape[:2]
    H = READING_H + model_list.shape[0]
    canvas = np.empty((H, w + PANEL_W, 3), np.uint8)
    canvas[:, :w] = 0
    canvas[:h, :w] = frame
    if box is not None and probs is not None:
        top = int(np.argmax(probs))
        draw_face(canvas[:h, :w], box, CLASS_NAMES[top], probs[top])
    canvas[:READING_H, w:] = draw_reading(probs)
    canvas[READING_H:, w:] = model_list
    return canvas


def main():
    model_names = available_models()
    if not model_names:
        print("No models found in models/. Train one with train.py first.")
        return

    parser = argparse.ArgumentParser(description="Live facial emotion recognition")
    parser.add_argument("--model", default="cnn_4layers" if "cnn_4layers" in model_names else model_names[0],
                        choices=model_names)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", help="read frames from a video file instead of the camera")
    parser.add_argument("--record", help="save the rendered window to this .mp4 file")
    args = parser.parse_args()

    scores = read_test_scores()
    cache = ModelCache()
    current = args.model
    model = cache.get(current)
    detector = cv.CascadeClassifier(cv.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        if args.video:
            print(f"Cannot open video file {args.video}.")
        else:
            print(f"Cannot open camera {args.camera}. Check that no other app is using it, or try --camera 1.")
        return
    fps = cap.get(cv.CAP_PROP_FPS) or 30
    writer = None

    window = "Emotion recognition"
    cv.namedWindow(window)
    keys_hint = f"1-{len(model_names)} switch model    q quit"
    list_h = panel_height(len(model_names)) - READING_H
    model_list = draw_model_list(READING_H + list_h, model_names, current, scores, keys_hint)
    smoothed, box, frames_lost = None, None, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video." if args.video else "Can't receive frame (stream end?). Exiting ...")
            break

        if not args.video:
            frame = cv.flip(frame, 1)  # mirror, like a video call
        scale = VIDEO_H / frame.shape[0]
        frame = cv.resize(frame, (round(frame.shape[1] * scale), VIDEO_H))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        found = largest_face(detector, gray)
        if found is not None:
            box, frames_lost = found, 0
            x, y, w, h = found
            probs = predict(model, gray[y:y + h, x:x + w])
            # exponential moving average over frames, so the label doesn't flicker
            smoothed = probs if smoothed is None else SMOOTHING * probs + (1 - SMOOTHING) * smoothed
        else:
            frames_lost += 1
            if frames_lost > LOST_AFTER:
                smoothed, box = None, None

        canvas = render(frame, box, smoothed, model_list)
        cv.imshow(window, canvas)
        if args.record:
            if writer is None:
                writer = cv.VideoWriter(args.record, cv.VideoWriter_fourcc(*"mp4v"), fps,
                                        (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)

        key = cv.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
            break
        if ord("1") <= key < ord("1") + len(model_names):
            name = model_names[key - ord("1")]
            if name != current:
                if not cache.loaded(name):
                    loading = draw_model_list(READING_H + list_h, model_names, name, scores, f"Loading {name}...")
                    cv.imshow(window, render(frame, box, smoothed, loading))
                    cv.waitKey(1)
                model, current, smoothed = cache.get(name), name, None
                model_list = draw_model_list(READING_H + list_h, model_names, current, scores, keys_hint)

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved {args.record}")
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
