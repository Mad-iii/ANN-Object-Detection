"""
Pure helpers for the tracker: no torch, YOLO or DeepSORT imports, so they can be tested quickly.

Why this exists
---------------
YOLO only runs every (skip + 1) frames. The tracker is stepped once per YOLO run, and on the
frames in between each box is moved forward with the tracker's own velocity estimate.

The earlier version fed the *same cached detections* to DeepSORT on every frame. That had three
side effects: the MobileNet appearance model ran on every frame (about 90% of the time per frame),
every track was pulled back to its last detection so boxes stood still and then jumped, and a
single false detection was "confirmed" after three frames because the same box counted three times.
"""
import zlib

import numpy as np

# 300 distinct bright colours (80-255 so they stay visible on dark video). Fixed seed: same every run.
PALETTE = np.random.default_rng(42).integers(80, 255, size=(300, 3)).tolist()


def class_colour(class_name: str) -> tuple:
    """Same class -> same colour in every run.

    Python's built-in hash() of a string is randomised per process (PYTHONHASHSEED), so the
    old `hash(name) % len(PALETTE)` gave different colours each time the program started.
    """
    return tuple(PALETTE[zlib.crc32(class_name.encode("utf-8")) % len(PALETTE)])


def max_age_cycles(max_age_frames: int, skip: int) -> int:
    """DeepSORT counts missed *tracker steps*. One step now equals one YOLO run, so convert the
    old "keep a lost track for N frames" into a number of detection cycles (at least 2)."""
    return max(2, -(-max_age_frames // (skip + 1)))   # ceiling division


def label_origin(y1: int, text_h: int, baseline: int, pad: int) -> int:
    """Top edge of the label background. Normally just above the box; when the box touches the
    top of the frame the label is moved inside the box instead of being drawn off-screen."""
    top = y1 - text_h - baseline - pad
    return top if top >= 0 else y1


class DrawTrack:
    """One box ready to draw, in full-resolution pixel coordinates."""
    __slots__ = ("track_id", "class_name", "conf", "ltrb")

    def __init__(self, track_id, class_name, conf, ltrb):
        self.track_id, self.class_name, self.conf, self.ltrb = track_id, class_name, conf, ltrb


class TrackView:
    """Turns the tracker's state into boxes for any frame between two detection runs."""

    def __init__(self, sx: float = 1.0, sy: float = 1.0):
        self.sx, self.sy = sx, sy
        self._snap = {}        # track_id -> (class, conf, cx, cy, w, h, vx, vy) in inference pixels

    def refresh(self, tracks) -> None:
        """Call right after tracker.update_tracks(). Confirmed tracks only (tentative ones are
        unproven). A track matched in this run starts from the detector's own box, which is more
        exact than the smoothed estimate; a track that was not matched starts from its prediction."""
        previous, snap = self._snap, {}
        for t in tracks:
            if not t.is_confirmed():
                continue
            ltwh = getattr(t, "original_ltwh", None)
            if t.time_since_update == 0 and ltwh is not None:
                x, y, w, h = ltwh
                cx, cy = x + w / 2.0, y + h / 2.0
            else:
                cx, cy, aspect, h = (float(v) for v in t.mean[:4])
                w = aspect * h
            conf = t.det_conf
            if conf is None:                       # DeepSORT clears it on unmatched steps
                conf = previous[t.track_id][1] if t.track_id in previous else 0.0
            snap[t.track_id] = (t.det_class or "object", float(conf), cx, cy, w, h,
                                float(t.mean[4]), float(t.mean[5]))
        self._snap = snap

    def boxes(self, frames_since_detection: int, skip: int):
        """Boxes for the frame `frames_since_detection` frames after the last detection run."""
        f = frames_since_detection / float(skip + 1)       # fraction of one tracker step
        out = []
        for track_id, (cls, conf, cx, cy, w, h, vx, vy) in self._snap.items():
            cx, cy = cx + vx * f, cy + vy * f
            out.append(DrawTrack(track_id, cls, conf,
                                 (int((cx - w / 2) * self.sx), int((cy - h / 2) * self.sy),
                                  int((cx + w / 2) * self.sx), int((cy + h / 2) * self.sy))))
        return out
