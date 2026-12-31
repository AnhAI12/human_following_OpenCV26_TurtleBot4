import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
pytest.importorskip('rclpy')
from follower_base import FollowerBase  # noqa: E402


@pytest.mark.parametrize('box, expected', [
    ((420, 150, 540, 450), 0.05),      # far away, fully visible
    ((420, 50, 540, 580), 0.0),        # tall: close
    ((420, 0, 540, 400), 0.0),         # head cut off: too close, although the box is short
])
def test_forward_speed(box, expected):
    node = SimpleNamespace(stop_box_height=500.0, forward_speed=0.05,
                           steering_gain=0.001, last_direction=1.0)
    linear, _ = FollowerBase.follow(node, SimpleNamespace(xyxy=[box]), 960, 600)
    assert linear == expected
