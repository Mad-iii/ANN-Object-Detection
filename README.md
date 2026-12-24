# 🎯 Real-Time Object Detection & Tracking
### YOLOv8 + DeepSORT + OpenCV

---

## 🧠 How It Works

```mermaid
flowchart LR
    V[Webcam or video] --> Q{Detection frame?}
    Q -- yes --> Y[YOLOv8 finds objects]
    Y --> D[DeepSORT matches them<br/>to existing tracks]
    Q -- no --> E[Move each box forward<br/>with its estimated speed]
    D --> O[Draw boxes and IDs]
    E --> O
    O --> S[Screen or output.mp4]
```

YOLO and DeepSORT are the slow parts, so they run only on some frames (`--skip`).

---

## 📁 Project Structure

```
object_tracker/
├── main.py            ← Main script (video loop, YOLO, DeepSORT)
├── tracking.py        ← Box extrapolation, colours (no torch needed)
├── tests/             ← Tests
├── requirements.txt   ← Dependencies
└── README.md          ← This file
```

---

## ⚡ Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run with webcam
python main.py --source 0 --skip 2 --conf 0.5

# 3. Run with a video file
python main.py --source source.mp4 --model yolov8n.pt --conf 0.5 --skip 2

# 4. Save output to output.mp4
python main.py --source video.mp4 --save
```

---

## 🎛️ All CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | `0` = webcam, or path to video file |
| `--model`  | `yolov8n.pt` | YOLO weights (`n/s/m/l/x`) |
| `--conf`   | `0.5` | Detection confidence threshold |
| `--iou`    | `0.45` | NMS IoU threshold |
| `--skip`   | `0` | Skip N frames between detections |
| `--save`   | off | Save output to `output.mp4` |

---

## 🏃 Speed

Measured on 2 CPU cores, no GPU, `yolov8n.pt`, a 200-frame 1000×720 clip with about 3 objects per frame:

| | Before | After |
|---|---|---|
| Time per frame, default `--skip 9` | 91 ms (about 11 FPS) | 15.5 ms (about 65 FPS) |
| Time per frame, `--skip 0` | 154 ms | 160 ms (unchanged, YOLO dominates) |

YOLO time per detection run on the same machine: `yolov8n.pt` 61 ms, `yolov8s.pt` 171 ms. Other
models and GPU speeds have not been measured. They depend heavily on your hardware, so the old
table of FPS figures was removed rather than kept unverified.

### What changed and why it is faster

Before, the tracker was given the cached detections on **every** frame, so DeepSORT's appearance
network (MobileNet) re-ran on every frame even though YOLO ran only every 10th. Now the tracker is
stepped once per YOLO run. On the frames in between, each box is moved forward with the tracker's
velocity estimate and nothing is recomputed.

### Accuracy

Compared against running YOLO on every frame of the same clip (steady state, after a 40-frame
warm-up, `--skip 9`):

| | Before | After |
|---|---|---|
| Box overlap (IoU) with per-frame detections, YOLO frames | 0.75 | 0.92 |
| Box overlap (IoU), frames between YOLO runs | 0.72 | 0.80 |
| Drawn boxes that match a real detection (IoU ≥ 0.5) | 63% | 76% |
| Separate track IDs for the same objects (fewer is better) | 8 | 6 |

Before, every track was pulled back to its last detection on each frame, so boxes stood still and
then jumped. This is one synthetic clip (a real photo panned at constant speed), which suits
extrapolation, so expect a smaller gain on erratic motion.

**One trade-off:** a new object must now be seen in two YOLO runs before its box is shown (with
`--skip 9` that is about 10 frames after it appears). Before, a single detection was shown after
3 frames, which also meant a one-off false detection was displayed for about a second.

### Other fixes

- **Startup crash on current PyTorch.** With PyTorch 2.6 or newer, `DeepSort(embedder="mobilenet")`
  failed at startup with an `UnpicklingError`. Fixed.
- Box colours were different on every run (Python randomises `hash()` of strings). They are now
  stable per class.
- Labels for objects at the top edge of the frame were drawn off-screen. They now stay visible.
- PyTorch's thread count is set to the number of CPU cores (it was fixed at 8).

## 🧪 Tests

```bash
pip install numpy pytest
python -m pytest            # logic tests; the torch test skips itself if torch is not installed
```

With `torch` and `deep-sort-realtime` installed the test suite also starts a real tracker.

---

## 🔑 Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit |

---

## 📌 Notes

- YOLOv8 weights download automatically on first run (~6 MB for nano)
- DeepSORT's MobileNet embedder also downloads on first run
- Output saved as `output.mp4` in the project folder when `--save` is used

## License

MIT. See [LICENSE](LICENSE).
