"""
Real-Time Object Detection & Tracking
======================================
Stack  : YOLOv8 (Ultralytics) + DeepSORT (deep-sort-realtime) + OpenCV
Author : Generated for VSCode / Python 3.9+

HOW IT WORKS (high level):
  1. OpenCV reads one frame at a time from the video/webcam.
  2. Every N frames, YOLOv8 detects objects in a downscaled copy of that frame and
     DeepSORT is stepped with those detections. It assigns each object a unique Track ID
     that persists across detections — even when the object is briefly not detected.
  3. On the frames in between, each box is moved forward using the tracker's velocity
     estimate (tracking.py). Nothing heavy is re-run.
  4. The bounding boxes are scaled back up to the original resolution and drawn
     on the full-quality frame before displaying fullscreen.

Usage  :
    python main.py                              # webcam (default)
    python main.py --source video.mp4           # video file
    python main.py --source 0                   # explicit webcam index
    python main.py --conf 0.4                   # confidence threshold (default 0.5)
    python main.py --model yolov8s.pt           # larger model for better accuracy
    python main.py --proc-width 640             # smaller = faster inference (default 960)
    python main.py --skip 4                     # skip more frames for extra speed
"""

# ── Standard library imports ────────────────────────────────────────────────
import argparse          # for command-line argument parsing
import contextlib        # for the narrow torch.load workaround below
import os                # for the CPU count
import time              # for FPS timing
import sys               # for sys.exit() on errors
from pathlib import Path # for extracting filename from path

# ── Third-party imports ─────────────────────────────────────────────────────
import cv2               # OpenCV — reads frames, draws on them, displays the window
import numpy as np       # NumPy — array operations (colour palette, frame math)
from ultralytics import YOLO                              # YOLOv8 detection model
from deep_sort_realtime.deepsort_tracker import DeepSort  # multi-object tracker
import torch

from tracking import TrackView, class_colour, label_origin, max_age_cycles


# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL CONFIGURATION
# These are the default values used unless overridden by command-line arguments.
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_MODEL   = "yolov8n.pt"  # 'n' = nano model (fastest, smallest, least accurate)
                                 # alternatives: yolov8s.pt / yolov8m.pt / yolov8l.pt
DEFAULT_CONF    = 0.5            # only accept detections with ≥50% confidence
DEFAULT_IOU     = 0.45           # Intersection-over-Union threshold for NMS
                                 # (removes duplicate boxes that overlap by >45%)
DEFAULT_PROC_W  = 960            # width to resize frames to before inference
                                 # smaller = faster but less detail for the model
MAX_AGE         = 30             # how many consecutive frames DeepSORT will keep a
                                 # track alive without seeing the object (then it dies)
EMBEDDER        = "mobilenet"    # appearance model DeepSORT uses to tell objects apart
                                 # mobilenet extracts a feature vector (embedding) from
                                 # each detected crop to re-identify objects over time
WINDOW_TITLE    = "Object Detection & Tracking  |  Q = quit"
FONT            = cv2.FONT_HERSHEY_SIMPLEX   # OpenCV font used for all text
DISPLAY_W       = 1280           # legacy constant (kept for reference; window is fullscreen)



# ──────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSING
# Lets the user control behaviour from the terminal without editing the code.
# ──────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8 + DeepSORT real-time tracker")

    p.add_argument("--source", default="0",
                   help="Video source: '0' for webcam, or path to video file")
    # If the value is a digit string like '0', it's treated as a webcam index.
    # Otherwise it's treated as a file path.

    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"YOLO model weights file (default: {DEFAULT_MODEL})")
    # The .pt file is downloaded automatically on first run if not found locally.

    p.add_argument("--conf", type=float, default=DEFAULT_CONF,
                   help=f"Detection confidence threshold 0–1 (default: {DEFAULT_CONF})")
    # Lower = more detections but more false positives.
    # Higher = fewer but more reliable detections.

    p.add_argument("--iou", type=float, default=DEFAULT_IOU,
                   help=f"NMS IoU threshold 0–1 (default: {DEFAULT_IOU})")
    # Controls how aggressively overlapping duplicate boxes are suppressed.

    p.add_argument("--skip", type=int, default=9,
                   help="Skip N frames between YOLO detections (default: 9)")
    # With skip=9, YOLO runs every 10th frame. DeepSORT is stepped on those frames only; on the
    # frames in between each box is moved forward using the tracker's velocity estimate.

    p.add_argument("--proc-width", type=int, default=DEFAULT_PROC_W,
                   help=f"Resize width before inference for speed (default: {DEFAULT_PROC_W})")
    # The frame is downscaled to this width before passing to YOLO.
    # Bounding box coordinates are then scaled back up for display.
    # Note: YOLO itself always runs at 640 (imgsz in detect_objects), so this mainly changes the
    # resize cost and the size of the crops DeepSORT embeds; it is not a big speed lever.

    p.add_argument("--save", action="store_true",
                   help="Save annotated output to output.mp4")
    return p.parse_args(argv)


# ──────────────────────────────────────────────────────────────────────────────
# MODEL LOADER
# ──────────────────────────────────────────────────────────────────────────────
def load_model(weights: str) -> YOLO:
    """
    Load a YOLOv8 model from a .pt weights file.
    If the file doesn't exist locally, Ultralytics downloads it automatically
    from GitHub (~6 MB for yolov8n.pt).
    """
    print(f"[INFO] Loading model: {weights}")
    model = YOLO(weights)
    print(f"[INFO] Model loaded  — {len(model.names)} classes")
    return model


# ──────────────────────────────────────────────────────────────────────────────
# OBJECT DETECTION  (YOLOv8)
# ──────────────────────────────────────────────────────────────────────────────
def detect_objects(frame: np.ndarray,
                   model: YOLO,
                   conf: float,
                   iou: float) -> list[list]:
    """
    Run YOLOv8 inference on a single BGR frame.

    YOLOv8 divides the image into a grid and predicts bounding boxes +
    class probabilities at each grid cell simultaneously (single-pass = fast).

    Returns detections in the format DeepSORT expects:
        [ ([x1, y1, width, height], confidence, class_name), ... ]
    """
    # model.predict() returns a list of Results objects (one per image).
    # imgsz=640 tells YOLO the internal processing size — it handles its own
    # resize internally but we already passed a small frame for extra speed.
    # verbose=False silences per-frame console output.
    results = model.predict(frame, conf=conf, iou=iou,
                            imgsz=640, verbose=False, stream=False)[0]

    # Read all boxes at once (one array copy) instead of calling .tolist() three times per box.
    boxes = results.boxes
    if len(boxes) == 0:
        return []
    xyxy  = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clses = boxes.cls.cpu().numpy().astype(int)
    return [([float(x1), float(y1), float(x2 - x1), float(y2 - y1)],   # [left, top, width, height]
             float(c), model.names[k])
            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clses)]


# ──────────────────────────────────────────────────────────────────────────────
# DRAW TRACKS
# Renders each confirmed track's bounding box and label onto the frame.
# ──────────────────────────────────────────────────────────────────────────────
def draw_tracks(frame: np.ndarray, tracks: list) -> np.ndarray:
    """
    Draw bounding boxes and labels. `tracks` is a list of tracking.DrawTrack whose boxes are
    already in full-resolution pixel coordinates (see TrackView.boxes).
    """
    # ── Scale-aware font / thickness ─────────────────────────────────────────
    # At 1280px wide: scale_f = 1.0 → font_scale 0.55, thickness 2
    # At 3840px wide: scale_f = 3.0 → font_scale 1.65, thickness 6
    scale_f    = max(1.0, frame.shape[1] / 1280)
    font_scale = round(0.55 * scale_f, 2)
    box_thick  = max(2, int(2 * scale_f))    # bounding box line thickness
    txt_thick  = max(1, int(1.5 * scale_f))  # text stroke thickness
    pad        = max(4, int(6 * scale_f))    # padding inside label background

    for tr in tracks:
        x1, y1, x2, y2 = tr.ltrb

        # Same class always gets the same colour, in every run (see tracking.class_colour).
        colour = class_colour(tr.class_name)

        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, box_thick)

        # ── Label: measure text size first, then draw background behind it ───
        label = f"ID:{tr.track_id}  {tr.class_name}  {tr.conf:.0%}"
        (tw, th), baseline = cv2.getTextSize(label, FONT, font_scale, txt_thick)
        top = label_origin(y1, th, baseline, pad)          # stays on screen at the frame's top edge
        cv2.rectangle(frame, (x1, top), (x1 + tw + pad, top + th + baseline + pad), colour, -1)
        cv2.putText(frame, label, (x1 + pad // 2, top + th + pad // 2),
                    FONT, font_scale, (0, 0, 0), txt_thick, cv2.LINE_AA)

    return frame


# ──────────────────────────────────────────────────────────────────────────────
# TRACKER FACTORY
# ──────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def _bundled_weights_loadable():
    """deep-sort-realtime ships its MobileNet weights in the pre-1.6 pickle format. PyTorch 2.6+
    refuses to load that by default (weights_only=True), so DeepSort(embedder="mobilenet") crashed at
    startup on any fresh install. The file is part of the installed package, not user input, so
    loading it normally is fine. Applied only while the tracker is being constructed."""
    original = torch.load
    torch.load = lambda *a, **k: original(*a, **{**k, "weights_only": False})
    try:
        yield
    finally:
        torch.load = original


def make_tracker(skip: int) -> DeepSort:
    """
    DeepSORT combines two ideas:
      1. Kalman Filter  — predicts where each object WILL be next step and supplies its velocity
      2. Appearance Embedding (MobileNet) — a visual fingerprint of each crop, so the same
         person/car is re-identified even after being briefly occluded.
    It is stepped once per YOLO run, so n_init=2 means "seen in two detection runs" and the
    lost-track limit is converted from frames to runs.
    """
    with _bundled_weights_loadable():
        return DeepSort(
            max_age  = max_age_cycles(MAX_AGE, skip),
            n_init   = 2,
            embedder = EMBEDDER,
            half     = False,    # FP16 half-precision — set True if you have a CUDA GPU
            bgr      = True,     # our frames are BGR (OpenCV default, not RGB)
        )


# ──────────────────────────────────────────────────────────────────────────────
# HUD OVERLAY
# Draws a semi-transparent status bar at the top of the frame.
# ──────────────────────────────────────────────────────────────────────────────
def draw_hud(frame: np.ndarray,
             fps: float,
             n_tracks: int,
             source_label: str) -> np.ndarray:
    """
    Draw a heads-up display (HUD) showing FPS, object count, and source name.
    Uses addWeighted() to blend a dark bar semi-transparently so the video
    behind it is still partially visible.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()  # copy needed for alpha blending trick below

    # ── Scale all HUD dimensions with frame resolution ───────────────────────
    scale_f    = max(1.0, w / 1280)
    font_scale = round(0.65 * scale_f, 2)
    thickness  = max(2, int(2 * scale_f))
    bar_h      = max(36, int(48 * scale_f))  # height of the dark top bar
    x_fps      = int(10  * scale_f)          # x position of FPS text
    x_obj      = int(220 * scale_f)          # x position of object count text
    x_src      = int(500 * scale_f)          # x position of source name text
    y_text     = int(bar_h * 0.68)           # vertical baseline for all text

    # ── Semi-transparent dark bar ─────────────────────────────────────────────
    # Draw solid dark rectangle on the overlay copy, then blend it 60/40
    # with the original frame → creates a translucent effect.
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    # addWeighted formula: dst = src1*alpha + src2*beta + gamma
    # overlay*0.6 + frame*0.4 = 60% dark bar, 40% original video showing through

    # ── Text elements ─────────────────────────────────────────────────────────
    cv2.putText(frame, f"FPS: {fps:5.1f}",       (x_fps, y_text),
                FONT, font_scale, (0, 230, 0),    thickness, cv2.LINE_AA)  # green
    cv2.putText(frame, f"Objects: {n_tracks}",   (x_obj, y_text),
                FONT, font_scale, (0, 200, 255),  thickness, cv2.LINE_AA)  # cyan
    cv2.putText(frame, f"Source: {source_label}", (x_src, y_text),
                FONT, round(font_scale * 0.85, 2), (200, 200, 200),
                max(1, thickness - 1), cv2.LINE_AA)                         # grey
    return frame


# ──────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# Ties everything together: open video → load model → process frames → display
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))   # never more threads than cores

    # ── Resolve video source ──────────────────────────────────────────────────
    # If --source is a digit string (e.g. "0"), treat it as a webcam index.
    # Otherwise treat it as a file path string.
    source       = int(args.source) if args.source.isdigit() else args.source
    source_label = "Webcam" if isinstance(source, int) else Path(str(source)).name

    # ── Open video capture ────────────────────────────────────────────────────
    # cv2.VideoCapture works for webcam indices AND video file paths.
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open source: {source}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))   # native video width
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # native video height
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30          # native FPS (fallback 30)
    print(f"[INFO] Capture opened — {frame_w}×{frame_h} @ {src_fps:.1f} FPS")

    # ── Compute inference (processing) resolution ─────────────────────────────
    # We never exceed the native width (min guard), and keep aspect ratio intact.
    proc_w = min(args.proc_width, frame_w)
    proc_h = int(frame_h * proc_w / frame_w)
    print(f"[INFO] Processing at  — {proc_w}×{proc_h} (use --proc-width to change)")

    # ── Optional video writer ─────────────────────────────────────────────────
    # Only created if the user passes --save. Writes full-resolution annotated frames.
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")   # codec for .mp4 output
        writer = cv2.VideoWriter("output.mp4", fourcc, src_fps, (frame_w, frame_h))
        print("[INFO] Saving output to output.mp4")

    # ── Load YOLOv8 model ─────────────────────────────────────────────────────
    model = load_model(args.model)

    # ── Initialise DeepSORT tracker ───────────────────────────────────────────
    tracker = make_tracker(args.skip)
    view    = TrackView(sx=frame_w / proc_w, sy=frame_h / proc_h)   # inference px → full-res px
    print("[INFO] DeepSORT tracker initialised")
    print("[INFO] Press  Q  to quit\n")

    # ── Create fullscreen window ──────────────────────────────────────────────
    # WINDOW_NORMAL allows the window to be resized/fullscreened.
    # WND_PROP_FULLSCREEN then expands it to cover the entire monitor.
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # ── Frame counters and state ──────────────────────────────────────────────
    frame_idx         = 0      # total frames read so far
    fps_timer         = time.perf_counter()
    fps_smooth        = 0.0    # exponential moving average of FPS
    last_det_idx      = 0      # frame index of the most recent YOLO run

    # ── Main processing loop ──────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()   # read one frame from the video/webcam
        if not ret:
            # ret is False when the video ends or the webcam disconnects
            print("[INFO] End of stream.")
            break


        # ── Mirror Mode ───────────────────────────────────────────────────────
        # If using a webcam, flip the frame horizontally so it acts like a mirror.
        if isinstance(source, int):
            frame = cv2.flip(frame, 1)

      
        # ── FPS calculation (Exponential Moving Average) ──────────────────────
        # EMA smooths out frame-to-frame jitter in the displayed FPS number.
        # Formula: new_avg = 0.9 * old_avg + 0.1 * current_fps
        # Weight 0.9 means recent history is smoothed over ~10 frames.
        now        = time.perf_counter()
        elapsed    = now - fps_timer
        fps_timer  = now
        fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / max(elapsed, 1e-6))

        # ── Detection + tracking: only on every (skip+1)th frame ──────────────
        # Everything expensive happens here: resize, YOLO, and DeepSORT's MobileNet embeddings.
        # On the frames in between nothing is re-run; the boxes are moved forward instead.
        if args.skip == 0 or frame_idx % (args.skip + 1) == 0:
            small = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
            detections = detect_objects(small, model, args.conf, args.iou)
            view.refresh(tracker.update_tracks(detections, frame=small))
            last_det_idx = frame_idx

        # ── Draw on the FULL-RESOLUTION frame ─────────────────────────────────
        boxes = view.boxes(frame_idx - last_det_idx, args.skip)
        frame = draw_tracks(frame, boxes)

        # Count only confirmed (active) tracks for the HUD display
        active_tracks = len(boxes)
        frame = draw_hud(frame, fps_smooth, active_tracks, source_label)

        # ── Display and optionally save ───────────────────────────────────────
        cv2.imshow(WINDOW_TITLE, frame)  # render to the fullscreen window
        if writer:
            writer.write(frame)          # save full-res annotated frame to file

        # ── Keyboard quit ─────────────────────────────────────────────────────
        # waitKey(1) processes GUI events and waits 1 ms.
        # '& 0xFF' masks to the low byte (handles NumLock / modifier keys).
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):   # Q or ESC
            break

        frame_idx += 1  # increment counter used by the skip logic

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()            # release the video file / webcam handle
    if writer:
        writer.release()     # flush and close the output video file
    cv2.destroyAllWindows()  # close the display window
    print("[INFO] Done.")


# Only run main() when this file is executed directly,
# not when it is imported as a module by another script.
if __name__ == "__main__":
    main()
