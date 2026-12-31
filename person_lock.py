"""N2 logic: choose one person, keep them, and recognise them again. No ROS here.

YOLO's tracking ID follows the person between frames. The ID can change after the
person is hidden, so clothing colour decides whether a new ID is the same person.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Person:
    track_id: int       # None while YOLO has not assigned an ID
    xyxy: tuple


def colour_profile(image, xyxy):
    """HSV histograms of the upper and lower clothing, or None if the box is too small."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    # Use the middle of the box, to leave out most of the background.
    left, right = int(max(0, x1 + 0.25 * w)), int(min(width, x2 - 0.25 * w))
    parts = []
    for top, bottom in ((0.18, 0.48), (0.55, 0.85)):
        crop = image[int(max(0, y1 + top * h)):int(min(height, y1 + bottom * h)), left:right]
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Brightness is included, because black and white clothes have no useful hue.
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
        parts.append((hist / hist.sum()).astype(np.float32).flatten())
    return parts


def is_cut(image, xyxy):
    """True if the box touches the top or a side of the image: the clothes cannot be judged."""
    height, width = image.shape[:2]
    x1, y1, x2, _ = xyxy
    return y1 <= 0.02 * height or x1 <= 0.02 * width or x2 >= 0.98 * width


def profile_distance(a, b):
    """0 = same colours, 1 = completely different."""
    upper, lower = (cv2.compareHist(p, q, cv2.HISTCMP_BHATTACHARYYA) for p, q in zip(a, b))
    # The shirt counts more: many people wear similar dark trousers.
    return 0.7 * upper + 0.3 * lower


def overlaps(a, b):
    return (min(a[2], b[2]) > max(a[0], b[0])) and (min(a[3], b[3]) > max(a[1], b[1]))


class PersonLock:
    def __init__(self, lock_frames=10, confirm_frames=5, mismatch_frames=10,
                 match_threshold=0.38, reject_threshold=0.50, learn_threshold=0.25,
                 match_margin=0.08):
        self.lock_frames = lock_frames            # frames before the first lock
        self.confirm_frames = confirm_frames      # frames before accepting a new ID
        self.mismatch_frames = mismatch_frames    # wrong-colour frames before dropping an ID
        self.match_threshold = match_threshold
        self.reject_threshold = reject_threshold
        self.learn_threshold = learn_threshold
        self.match_margin = match_margin          # required lead over the second-best person
        self.reset()

    def reset(self):
        self.target_id = None
        self.first_profile = None       # never changes, so the lock cannot drift away
        self.profile = None             # adapts slowly to the lighting
        self.candidate_id = None
        self.candidate_count = 0
        self.mismatch_count = 0
        self.last_distance = None

    @property
    def locked(self):
        return self.first_profile is not None

    def distance(self, profile):
        return min(profile_distance(self.first_profile, profile),
                   profile_distance(self.profile, profile))

    def update(self, image, people):
        """Return (index of the target or None, hold). hold=True means stand still."""
        if not self.locked:
            return self._choose(image, people)

        for i, person in enumerate(people):
            if self.target_id is not None and person.track_id == self.target_id:
                if self._still_same(image, i, people):
                    self.candidate_id, self.candidate_count = None, 0
                    return i, False
                self.target_id = None       # the ID moved to somebody else
                break
        return self._find_again(image, people)

    def _count_candidate(self, track_id):
        self.candidate_count = self.candidate_count + 1 if track_id == self.candidate_id else 1
        self.candidate_id = track_id
        return self.candidate_count

    def _choose(self, image, people):
        """Lock the person nearest the image centre after enough steady frames."""
        centre = image.shape[1] / 2.0
        tracked = [i for i, p in enumerate(people)
                   if p.track_id is not None and not is_cut(image, p.xyxy)]
        if not tracked:
            self.candidate_id, self.candidate_count = None, 0
            return None, True
        i = min(tracked, key=lambda k: abs((people[k].xyxy[0] + people[k].xyxy[2]) / 2 - centre))
        if self._count_candidate(people[i].track_id) < self.lock_frames:
            return None, True
        profile = colour_profile(image, people[i].xyxy)
        if profile is None:
            return None, True
        self.first_profile = profile
        self.profile = [p.copy() for p in profile]
        self._accept(people[i].track_id)
        return i, False

    def _still_same(self, image, index, people):
        box = people[index].xyxy
        if is_cut(image, box):
            return True         # e.g. only the trousers are visible: trust YOLO's ID for now
        if any(overlaps(box, p.xyxy) for k, p in enumerate(people) if k != index):
            return True         # colours are mixed while people cross; judge afterwards
        profile = colour_profile(image, box)
        if profile is None:
            return True
        self.last_distance = self.distance(profile)
        if self.last_distance > self.reject_threshold:
            self.mismatch_count += 1
            return self.mismatch_count < self.mismatch_frames
        self.mismatch_count = 0
        # Compare with the first profile only, so another person can never be learned.
        if profile_distance(self.first_profile, profile) < self.learn_threshold:
            self.profile = [0.95 * old + 0.05 * new for old, new in zip(self.profile, profile)]
        return True

    def _find_again(self, image, people):
        scores = []
        for i, person in enumerate(people):
            if person.track_id is None or is_cut(image, person.xyxy):
                continue
            profile = colour_profile(image, person.xyxy)
            if profile is not None:
                scores.append((self.distance(profile), i))
        scores.sort()
        self.last_distance = scores[0][0] if scores else None
        unclear = len(scores) > 1 and scores[1][0] - scores[0][0] < self.match_margin
        if not scores or scores[0][0] > self.match_threshold or unclear:
            self.candidate_id, self.candidate_count = None, 0
            return None, False
        i = scores[0][1]
        if self._count_candidate(people[i].track_id) < self.confirm_frames:
            return None, True   # looks right: stand still while confirming
        self._accept(people[i].track_id)
        return i, False

    def _accept(self, track_id):
        self.target_id = track_id
        self.candidate_id, self.candidate_count, self.mismatch_count = None, 0, 0
