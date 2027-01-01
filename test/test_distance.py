import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from distance import DistanceKeeper, person_distance  # noqa: E402

BOX, SIZE = (400, 0, 560, 600), (960, 600)


def depth_map(person, background=4.0, shape=(600, 960)):
    depth = np.full(shape, background, np.float32)
    sx, sy = shape[1] / 960, shape[0] / 600
    depth[:int(600 * sy), int(400 * sx):int(560 * sx)] = person
    return depth


def test_measures_person_not_background():
    depth = depth_map(1.3)
    depth[300:, 465:495] = 4.0      # background visible between the legs
    assert abs(person_distance(depth, BOX, SIZE) - 1.3) < 0.01


def test_other_depth_size():
    assert abs(person_distance(depth_map(1.3, shape=(300, 480)), BOX, SIZE) - 1.3) < 0.01


def test_missing_depth_is_unknown():
    assert person_distance(depth_map(np.nan), BOX, SIZE) is None
    assert person_distance(depth_map(np.inf), BOX, SIZE) is None


def test_too_close_for_the_camera_is_zero():
    assert person_distance(depth_map(-np.inf), BOX, SIZE) == 0.0


def test_keeper():
    keeper = DistanceKeeper(0.9, 0.1, 0.3, 0.05)
    assert keeper.speed(0.95) == 0.0        # not far enough to start
    assert keeper.speed(2.0) == 0.05        # never above the maximum
    assert 0.0 < keeper.speed(0.95) < 0.05  # slows down but keeps going
    assert keeper.speed(0.9) == 0.0
    assert keeper.speed(0.95) == 0.0        # does not start again at once
    assert keeper.speed(1.01) > 0.0
    assert keeper.speed(None) == 0.0        # unknown distance: stop at once
    assert keeper.speed(0.95) > 0.0         # a short gap does not end the approach
    keeper.speed(0.9)
    keeper.speed(None)
    assert keeper.speed(0.95) == 0.0
