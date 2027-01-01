"""N2: follow one person, ignore the others, and rotate in place to find them again."""
import numpy as np
from std_srvs.srv import Trigger

from follower_base import FollowerBase, run
from person_lock import Person, PersonLock


class FollowOnePerson(FollowerBase):
    def __init__(self):
        super().__init__('follow_one_person')
        settings = {
            'lock_frames': 10,
            'confirm_frames': 5,
            'mismatch_frames': 10,
            'match_threshold': 0.33,
            'reject_threshold': 0.40,
            'learn_threshold': 0.15,
            'match_margin': 0.08,
            'max_looks': 8,
        }
        for name, value in settings.items():
            settings[name] = self.declare_parameter(name, value).value
        self.lock = PersonLock(**settings)
        self.create_service(Trigger, '~/reset_target', self.reset_target)

    def select_target(self, image, boxes, keypoints):
        if keypoints is None:
            raise RuntimeError('N2 needs a pose model: set model_path to yolo26n-pose.pt')
        people = [Person(None if b.id is None else int(b.id[0]),
                         tuple(float(v) for v in b.xyxy[0]),
                         np.array(k.tolist())) for b, k in zip(boxes, keypoints)]
        was_locked, old_id = self.lock.locked, self.lock.target_id
        index, hold = self.lock.update(image, people)

        if self.lock.target_id != old_id:
            if self.lock.target_id is None:
                self.get_logger().warning(f'ID {old_id} is no longer the target')
            else:
                action = 'Found the target again' if was_locked else 'Locked onto a person'
                self.get_logger().info(f'{action}: ID {self.lock.target_id}')
        if not self.lock.locked and people:
            self.get_logger().info(
                'Waiting to lock: shoulders and hips must be visible',
                throttle_duration_sec=2.0)
        if self.lock.last_distance is not None:
            self.get_logger().info(
                f'colour distance {self.lock.last_distance:.2f} (0 = same clothes)',
                throttle_duration_sec=2.0)
        return (None if index is None else boxes[index]), hold

    def reset_target(self, request, response):
        self.lock.reset()
        self.lost_since = None
        self.searched_angle = 0.0
        response.success = True
        response.message = 'Target cleared; the person nearest the image centre is next'
        return response


if __name__ == '__main__':
    run(FollowOnePerson)
