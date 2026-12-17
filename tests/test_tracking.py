import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tracking import TrackView, class_colour, label_origin, max_age_cycles

ROOT = Path(__file__).resolve().parent.parent


class FakeTrack:
    """Just the attributes of a deep_sort_realtime Track that TrackView reads."""

    def __init__(self, track_id, ltwh=None, mean=None, confirmed=True, tsu=0, conf=0.9, cls="person"):
        self.track_id, self.original_ltwh, self.time_since_update = track_id, ltwh, tsu
        self.mean = np.array(mean if mean is not None else [0, 0, 1, 1, 0, 0, 0, 0], float)
        self._confirmed, self.det_conf, self.det_class = confirmed, conf, cls

    def is_confirmed(self):
        return self._confirmed


def test_class_colour_is_stable_across_processes():
    code = "from tracking import class_colour; print(class_colour('person'), class_colour('bus'))"
    outs = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2", "3")}
    assert len(outs) == 1 and "(" in outs.pop()


def test_class_colour_is_visible_and_differs_between_classes():
    assert all(80 <= c < 255 for c in class_colour("person"))
    assert class_colour("person") != class_colour("bus")


@pytest.mark.parametrize("frames,skip,expected", [(30, 0, 30), (30, 4, 6), (30, 9, 3), (30, 100, 2)])
def test_max_age_is_converted_from_frames_to_detection_runs(frames, skip, expected):
    assert max_age_cycles(frames, skip) == expected


def test_label_moves_inside_the_box_at_the_top_edge():
    assert label_origin(100, 14, 4, 6) == 100 - 14 - 4 - 6      # normal: above the box
    assert label_origin(10, 14, 4, 6) == 10                      # would be off-screen: inside the box


def test_matched_track_starts_from_the_detector_box_and_moves_with_velocity():
    view = TrackView()
    view.refresh([FakeTrack(1, ltwh=[100, 50, 40, 80], mean=[0, 0, .5, 80, 10, -4, 0, 0])])
    assert view.boxes(0, skip=9)[0].ltrb == (100, 50, 140, 130)            # exactly the detection
    half = view.boxes(5, skip=9)[0].ltrb                                   # 5 of 10 frames = 0.5 step
    assert half == (105, 48, 145, 128)
    near_end = view.boxes(9, skip=9)[0].ltrb
    assert near_end[0] > half[0] and near_end[1] < half[1]                # keeps moving the same way


def test_unmatched_track_uses_its_predicted_position():
    view = TrackView()
    # centre (200, 100), aspect 0.5, height 80 -> width 40
    view.refresh([FakeTrack(2, ltwh=None, tsu=1, conf=None, mean=[200, 100, .5, 80, 0, 0, 0, 0])])
    assert view.boxes(0, skip=9)[0].ltrb == (180, 60, 220, 140)


def test_tentative_tracks_are_not_drawn():
    view = TrackView()
    view.refresh([FakeTrack(3, ltwh=[0, 0, 10, 10], confirmed=False)])
    assert view.boxes(0, skip=9) == []


def test_confidence_is_remembered_when_the_tracker_clears_it():
    view = TrackView()
    view.refresh([FakeTrack(4, ltwh=[0, 0, 10, 10], conf=0.77)])
    view.refresh([FakeTrack(4, ltwh=None, tsu=1, conf=None, mean=[5, 5, 1, 10, 0, 0, 0, 0])])
    assert view.boxes(0, skip=9)[0].conf == pytest.approx(0.77)


def test_boxes_are_scaled_to_full_resolution_and_dead_tracks_disappear():
    view = TrackView(sx=2.0, sy=4.0)
    view.refresh([FakeTrack(5, ltwh=[10, 10, 20, 5])])
    assert view.boxes(0, skip=0)[0].ltrb == (20, 40, 60, 60)
    view.refresh([])
    assert view.boxes(0, skip=0) == []


def test_skip_zero_never_extrapolates():
    view = TrackView()
    view.refresh([FakeTrack(6, ltwh=[0, 0, 10, 10], mean=[5, 5, 1, 10, 50, 50, 0, 0])])
    assert view.boxes(0, skip=0)[0].ltrb == (0, 0, 10, 10)
