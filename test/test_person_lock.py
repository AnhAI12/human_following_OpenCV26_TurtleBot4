import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from person_lock import Person, PersonLock  # noqa: E402

RED, BLUE, BLACK, WHITE = (30, 30, 200), (200, 60, 30), (20, 20, 20), (235, 235, 235)


def scene(*people):
    """people: (track_id, centre_x, shirt, trousers[, scale[, top]]), image 960x600"""
    image = np.full((600, 960, 3), 128, np.uint8)
    out = []
    for track_id, x, shirt, trousers, *rest in people:
        s = rest[0] if rest else 1.0
        top = rest[1] if len(rest) > 1 else 60

        def y(v):
            return int(np.clip(top + v * s, 0, 600))
        w = int(60 * s)
        image[y(70):y(230), max(x - w, 0):x + w] = shirt
        image[y(230):y(450), max(x - w, 0):x + w] = trousers
        points = np.zeros((17, 3))
        for i, dx, dy in ((5, 45, 80), (6, -45, 80), (11, 30, 225), (12, -30, 225),
                          (13, 30, 340), (14, -30, 340)):
            py = top + dy * s
            points[i] = (x + dx * s, py, 0.9 if 0 <= py < 600 else 0.1)
        out.append(Person(track_id, (x - w, y(0), x + w, y(450)), points))
    noise = np.random.default_rng(0).integers(-8, 8, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8), out


NOBODY = ()
TARGET = (1, 480, RED, BLACK)


def play(lock, people, frames):
    for _ in range(frames):
        result = lock.update(*scene(*people))
    return result


def locked_on_red():
    lock = PersonLock()
    assert play(lock, [TARGET, (2, 800, BLUE, BLACK)], 10) == (0, False)
    assert lock.target_id == 1
    return lock


def test_waits_then_locks_centre_person():
    lock = PersonLock()
    assert play(lock, [(2, 100, BLUE, BLACK), TARGET], 9) == (None, True)
    assert play(lock, [(2, 100, BLUE, BLACK), TARGET], 1) == (1, False)


def test_ignores_other_person():
    assert play(locked_on_red(), [(2, 480, BLUE, BLACK)], 50) == (None, False)


def test_far_near_far_keeps_target():
    """The failure of 2026-12-31: walk up to the camera, then walk back."""
    lock = locked_on_red()
    for scale, top in ((0.6, 100), (1.0, 60), (1.5, 20), (2.2, -30), (3.0, -300), (3.0, -700),
                       (3.0, -300), (2.2, -30), (1.5, 20), (1.0, 60), (0.6, 100)):
        assert play(lock, [(1, 480, RED, BLACK, scale, top)], 15) == (0, False)


def test_found_again_near_after_locking_far():
    lock = PersonLock()
    play(lock, [(1, 480, RED, BLACK, 0.6, 100)], 10)
    play(lock, NOBODY, 5)
    assert play(lock, [(9, 480, RED, BLACK, 2.2, -30)], 5) == (0, False)     # legs cut off


def test_found_again_with_new_id():
    lock = locked_on_red()
    play(lock, NOBODY, 1)
    people = [(7, 300, RED, BLACK), (2, 700, BLUE, BLACK)]
    assert play(lock, people, 4) == (None, True)
    assert play(lock, people, 1) == (0, False)
    assert lock.target_id == 7


def test_id_taken_by_other_person_after_a_gap():
    lock = locked_on_red()
    play(lock, NOBODY, 3)
    assert play(lock, [(1, 480, BLUE, BLACK)], 12) == (None, False)
    assert lock.target_id is None


def test_id_swapped_while_crossing():
    lock = locked_on_red()
    play(lock, [TARGET, (2, 520, BLUE, BLACK)], 5)
    # The IDs are exchanged: 1 is now the blue person.
    assert play(lock, [(1, 700, BLUE, BLACK), (2, 300, RED, BLACK)], 20) == (1, False)
    assert lock.target_id == 2


def test_crossing_does_not_teach_the_other_look():
    lock = locked_on_red()
    looks = len(lock.looks)
    play(lock, [TARGET, (2, 520, BLUE, BLACK)], 20)
    play(lock, [(1, 700, BLUE, BLACK)], 9)
    assert len(lock.looks) == looks


def test_black_and_white_are_different():
    lock = PersonLock()
    play(lock, [(1, 480, BLACK, BLACK)], 10)
    play(lock, NOBODY, 1)
    assert play(lock, [(5, 480, WHITE, BLACK)], 10)[0] is None


def test_black_grey_and_white_are_different():
    shades = {'black': (40, 40, 40), 'grey': (115, 115, 115), 'white': (225, 225, 225)}
    for name, shirt in shades.items():
        for other, other_shirt in shades.items():
            lock = PersonLock()
            play(lock, [(1, 480, shirt, BLACK)], 10)
            play(lock, NOBODY, 1)
            found = play(lock, [(5, 480, other_shirt, BLACK)], 10)[0] is not None
            assert found == (name == other), (name, other)


def test_same_clothes_is_treated_as_unclear():
    lock = locked_on_red()
    play(lock, NOBODY, 1)
    assert play(lock, [(5, 300, RED, BLACK), (6, 700, RED, BLACK)], 10) == (None, False)


def test_never_locks_without_a_visible_shirt():
    trousers_only = [(1, 480, RED, BLACK, 3.0, -700)]
    assert play(PersonLock(), trousers_only, 30) == (None, True)
