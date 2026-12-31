"""Step 1: the original demo behaviour, plus the safety rules in follower_base.py.

Follows the first person detected. Use it as the "before" case when showing N2.
"""
from follower_base import FollowerBase, run


class SafeFollower(FollowerBase):
    def __init__(self):
        super().__init__('safe_follower')


if __name__ == '__main__':
    run(SafeFollower)
