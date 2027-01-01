"""N2 logic: choose one person, keep them, and recognise them again. No ROS here.

- YOLO's tracking ID follows the person from frame to frame.
- Clothing colour is only used when the ID can be wrong: after the person was lost,
  or after they overlapped with somebody else.
- YOLO-pose gives the shoulders, hips and knees, so the shirt and trousers are found
  correctly at any distance, also when the head or legs are outside the image.
"""
from dataclasses import dataclass

import cv2
import numpy as np

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE = 5, 6, 11, 12, 13, 14


@dataclass
class Person:
    track_id: int           # None while YOLO has not assigned an ID
    xyxy: tuple
    keypoints: np.ndarray   # 17 rows of x, y, confidence


def _histogram(hsv, mask):
    if cv2.countNonZero(mask) < 150:
        return None
    # Black, grey and white only differ in brightness, so brightness gets 8 levels, like hue.
    h = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 4, 8], [0, 180, 0, 256, 0, 256])
    # Share each bin with its neighbours, so a small lighting change is a small difference.
    h = 0.6 * h + 0.2 * np.roll(h, 1, axis=0) + 0.2 * np.roll(h, -1, axis=0)
    for axis in (1, 2):
        n = h.shape[axis]
        padded = np.concatenate([h.take([0], axis), h, h.take([-1], axis)], axis)
        h = (0.2 * padded.take(range(0, n), axis) + 0.6 * padded.take(range(1, n + 1), axis)
             + 0.2 * padded.take(range(2, n + 2), axis))
    return (h / h.sum()).astype(np.float32).flatten()


def clothes_profile(image, keypoints, min_confidence=0.5):
    """(shirt, trousers) colour histograms. None if the shirt cannot be seen well.

    The trousers are None when the legs are not visible.
    """
    height, width = image.shape[:2]

    def point(i):
        x, y, confidence = keypoints[i]
        inside = 0 <= x < width and 0 <= y < height
        return np.array([x, y]) if confidence > min_confidence and inside else None

    shoulders = [p for p in (point(L_SHOULDER), point(R_SHOULDER)) if p is not None]
    hips = [p for p in (point(R_HIP), point(L_HIP)) if p is not None]
    if not shoulders or not hips:
        return None
    top, bottom = np.mean(shoulders, axis=0), np.mean(hips, axis=0)
    length = np.linalg.norm(bottom - top)
    if length < 20:
        return None

    # Only convert the part of the image around this person.
    knees = [p for p in (point(L_KNEE), point(R_KNEE)) if p is not None]
    points = np.array(shoulders + hips + knees)
    x0, y0 = np.maximum(points.min(axis=0) - 0.3 * length, 0).astype(int)
    x1, y1 = (points.max(axis=0) + 0.3 * length).astype(int) + 1
    crop = image[y0:y1, x0:x1]
    offset = np.array([x0, y0])
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    def line(mask, a, b, thickness):
        a, b = (a - offset).astype(int), (b - offset).astype(int)
        cv2.line(mask, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 255, max(3, thickness))

    shirt = np.zeros(crop.shape[:2], np.uint8)
    if len(shoulders) == 2 and len(hips) == 2:
        corners = np.array(shoulders + hips) - offset
        centre = corners.mean(axis=0)
        corners = centre + 0.8 * (corners - centre)     # stay away from the edges
        cv2.fillConvexPoly(shirt, cv2.convexHull(corners.astype(np.int32)), 255)
    # Also covers a person seen from the side, whose shoulders are close together.
    line(shirt, top + 0.15 * (bottom - top), bottom - 0.1 * (bottom - top), int(0.2 * length))

    trousers = np.zeros(crop.shape[:2], np.uint8)
    for hip, knee in ((point(L_HIP), point(L_KNEE)), (point(R_HIP), point(R_KNEE))):
        if hip is not None and knee is not None:
            line(trousers, hip + 0.25 * (knee - hip), hip + 0.9 * (knee - hip),
                 int(0.12 * length))

    shirt_histogram = _histogram(hsv, shirt)
    if shirt_histogram is None:
        return None
    return shirt_histogram, _histogram(hsv, trousers)


def profile_distance(a, b):
    """0 = same colours, 1 = completely different. Uses only what both profiles show."""
    shirt = cv2.compareHist(a[0], b[0], cv2.HISTCMP_BHATTACHARYYA)
    if a[1] is None or b[1] is None:
        return shirt
    trousers = cv2.compareHist(a[1], b[1], cv2.HISTCMP_BHATTACHARYYA)
    # The shirt counts more: many people wear similar dark trousers.
    return 0.9 * shirt + 0.1 * trousers


def overlaps(a, b):
    return (min(a[2], b[2]) > max(a[0], b[0])) and (min(a[3], b[3]) > max(a[1], b[1]))


class PersonLock:
    def __init__(self, lock_frames=10, confirm_frames=5, mismatch_frames=10,
                 match_threshold=0.33, reject_threshold=0.40, learn_threshold=0.15,
                 match_margin=0.08, max_looks=8):
        self.lock_frames = lock_frames            # frames before the first lock
        self.confirm_frames = confirm_frames      # frames before accepting a new ID
        self.mismatch_frames = mismatch_frames    # wrong-colour frames before dropping an ID
        self.match_threshold = match_threshold
        self.reject_threshold = reject_threshold
        self.learn_threshold = learn_threshold    # remember a look that differs by this much
        self.match_margin = match_margin          # required lead over the second-best person
        self.max_looks = max_looks
        self.reset()

    def reset(self):
        self.target_id = None
        self.looks = []             # how the person looks when near, far, turned, ...
        self.doubt = False          # True when the ID may have moved to somebody else
        self.good_count = 0
        self.mismatch_count = 0
        self.candidate_id = None
        self.candidate_count = 0
        self.last_distance = None   # None when the clothes were not compared in this frame

    @property
    def locked(self):
        return bool(self.looks)

    def distance(self, profile):
        return min(profile_distance(look, profile) for look in self.looks)

    def update(self, image, people):
        """Return (index of the target or None, hold). hold=True means stand still."""
        self.last_distance = None
        if not self.locked:
            return self._choose(image, people)

        for i, person in enumerate(people):
            if self.target_id is not None and person.track_id == self.target_id:
                if self._still_same(image, i, people):
                    self.candidate_id, self.candidate_count = None, 0
                    return i, False
                self.target_id = None       # the ID moved to somebody else
                break
        self.doubt = True                   # the target is not visible in this frame
        self.good_count = 0
        return self._find_again(image, people)

    def _count_candidate(self, track_id):
        self.candidate_count = self.candidate_count + 1 if track_id == self.candidate_id else 1
        self.candidate_id = track_id
        return self.candidate_count

    def _choose(self, image, people):
        """Lock the person nearest the image centre after enough steady frames."""
        centre = image.shape[1] / 2.0
        visible = []
        for i, person in enumerate(people):
            if person.track_id is not None:
                profile = clothes_profile(image, person.keypoints)
                if profile is not None:
                    middle = (person.xyxy[0] + person.xyxy[2]) / 2
                    visible.append((abs(middle - centre), i, profile))
        if not visible:
            self.candidate_id, self.candidate_count = None, 0
            return None, True
        _, i, profile = min(visible, key=lambda v: v[0])
        if self._count_candidate(people[i].track_id) < self.lock_frames:
            return None, True
        self.looks = [profile]
        self._accept(people[i].track_id)
        return i, False

    def _still_same(self, image, index, people):
        box = people[index].xyxy
        if any(overlaps(box, p.xyxy) for k, p in enumerate(people) if k != index):
            self.doubt = True       # the ID can jump while people cross
            self.good_count = 0
            return True             # colours are mixed now; judge afterwards
        profile = clothes_profile(image, people[index].keypoints)
        if profile is None:
            return True             # shirt not visible: trust the ID for now
        self.last_distance = self.distance(profile)

        if not self.doubt:
            # Tracked without a break, so this is the same person: remember new looks.
            if self.last_distance > self.learn_threshold and len(self.looks) < self.max_looks:
                self.looks.append(profile)
            return True

        if self.last_distance > self.reject_threshold:
            self.mismatch_count += 1
            self.good_count = 0
            return self.mismatch_count < self.mismatch_frames
        self.mismatch_count = 0
        self.good_count = self.good_count + 1 if self.last_distance <= self.match_threshold else 0
        if self.good_count >= self.confirm_frames:
            self.doubt = False
        return True

    def _find_again(self, image, people):
        scores = []
        for i, person in enumerate(people):
            if person.track_id is None:
                continue
            profile = clothes_profile(image, person.keypoints)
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
        self.doubt = False
        self.candidate_id, self.candidate_count = None, 0
        self.mismatch_count, self.good_count = 0, 0
