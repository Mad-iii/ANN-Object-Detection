"""Needs torch + deep-sort-realtime (skipped without them, e.g. in the lightweight CI job)."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("deep_sort_realtime")

from main import make_tracker  # noqa: E402
from tracking import TrackView  # noqa: E402


def test_tracker_starts_on_current_torch():
    """Regression: DeepSort(embedder='mobilenet') raised UnpicklingError on torch >= 2.6."""
    assert make_tracker(skip=9) is not None


def test_track_confirms_after_two_runs_and_moves_between_runs():
    tracker, view = make_tracker(skip=9), TrackView()
    frame = np.full((540, 960, 3), 128, np.uint8)

    def run(x):
        view.refresh(tracker.update_tracks([([x, 200, 100, 200], 0.9, "person")], frame=frame))

    run(100)
    assert view.boxes(0, skip=9) == []                     # one sighting is not enough
    run(140)                                               # object moved 40 px per detection run
    start, middle = view.boxes(0, skip=9)[0], view.boxes(5, skip=9)[0]
    assert start.class_name == "person" and start.ltrb[0] == 140
    assert middle.ltrb[0] > start.ltrb[0]                  # drawn further along on a skipped frame
