import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from person_lock import Person, PersonLock  # noqa: E402

RED, BLUE, BLACK, WHITE = (30, 30, 200), (200, 60, 30), (20, 20, 20), (235, 235, 235)


def scene(*people):
    """people: (track_id, centre_x, shirt, trousers)"""
    image = np.full((600, 960, 3), 128, np.uint8)
    out = []
    for track_id, x, shirt, trousers in people:
        image[100:300, x - 60:x + 60] = shirt
        image[300:500, x - 60:x + 60] = trousers
        out.append(Person(track_id, (x - 60, 100, x + 60, 500)))
    noise = np.random.default_rng(0).integers(-8, 8, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8), out


def locked_on_red():
    lock = PersonLock()
    for _ in range(10):
        result = lock.update(*scene((1, 480, RED, BLACK), (2, 800, BLUE, BLACK)))
    assert result == (0, False) and lock.target_id == 1
    return lock


def test_waits_then_locks_centre_person():
    lock = PersonLock()
    assert lock.update(*scene((2, 100, BLUE, BLACK), (1, 480, RED, BLACK))) == (None, True)
    locked_on_red()


def test_ignores_other_person():
    lock = locked_on_red()
    for _ in range(50):
        assert lock.update(*scene((2, 480, BLUE, BLACK))) == (None, False)


def test_order_and_position_do_not_matter():
    lock = locked_on_red()
    assert lock.update(*scene((2, 480, BLUE, BLACK), (1, 800, RED, BLACK))) == (1, False)


def test_found_again_with_new_id():
    lock = locked_on_red()
    lock.update(*scene())
    results = [lock.update(*scene((7, 300, RED, BLACK), (2, 700, BLUE, BLACK))) for _ in range(5)]
    assert results[:4] == [(None, True)] * 4
    assert results[4] == (0, False) and lock.target_id == 7


def test_id_taken_by_other_person():
    lock = locked_on_red()
    results = [lock.update(*scene((1, 480, BLUE, BLACK))) for _ in range(10)]
    assert results[-1] == (None, False) and lock.target_id is None


def test_black_and_white_are_different():
    lock = PersonLock()
    for _ in range(10):
        lock.update(*scene((1, 480, BLACK, BLACK)))
    lock.update(*scene())
    for _ in range(10):
        assert lock.update(*scene((5, 480, WHITE, BLACK)))[0] is None


def test_same_clothes_is_treated_as_unclear():
    lock = locked_on_red()
    lock.update(*scene())
    for _ in range(10):
        assert lock.update(*scene((5, 300, RED, BLACK), (6, 700, RED, BLACK))) == (None, False)


def mixed(track_id, other_part):
    """The red person, with part of the visible shirt replaced by blue."""
    image, people = scene((track_id, 480, RED, BLACK))
    image[100:300, 450:450 + int(60 * other_part)] = BLUE
    return image, people


def test_similar_person_is_not_learned():
    lock = locked_on_red()
    before = [p.copy() for p in lock.profile]
    for _ in range(100):
        assert lock.update(*mixed(1, 0.45))[0] == 0
    assert all(np.array_equal(a, b) for a, b in zip(before, lock.profile))


def test_partly_different_clothes_are_refused():
    lock = locked_on_red()
    lock.update(*scene())
    for _ in range(50):
        assert lock.update(*mixed(9, 0.65)) == (None, False)
    assert 0.38 < lock.last_distance < 0.50     # the old 0.45 limit accepted this


def test_different_clothes_with_same_id_are_dropped():
    lock = locked_on_red()
    for _ in range(12):
        result = lock.update(*mixed(1, 0.85))
    assert result == (None, False) and lock.target_id is None


def trousers_only(track_id):
    """Very close: the head and shirt are above the image."""
    image, _ = scene()
    image[0:450, 400:560] = BLACK
    return image, [Person(track_id, (400, 0, 560, 450))]


def test_keeps_target_when_only_trousers_are_visible():
    lock = locked_on_red()
    for _ in range(60):
        assert lock.update(*trousers_only(1)) == (0, False)
    assert lock.update(*scene((1, 480, RED, BLACK))) == (0, False)


def test_other_person_is_dropped_once_fully_visible():
    lock = locked_on_red()
    lock.update(*trousers_only(1))
    for _ in range(12):
        result = lock.update(*scene((1, 480, BLUE, BLACK)))
    assert result == (None, False)


def test_never_locks_or_finds_a_cut_person():
    lock = PersonLock()
    for _ in range(30):
        assert lock.update(*trousers_only(1)) == (None, True)
    lock = locked_on_red()
    lock.update(*scene())
    for _ in range(30):
        assert lock.update(*trousers_only(8)) == (None, False)
