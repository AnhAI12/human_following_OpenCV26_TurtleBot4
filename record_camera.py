"""Record the ZED image to a video, to replay and tune N2 without the robot.

Stop N2 first. Usage: python record_camera.py [name] [seconds]
"""
import sys
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile
from sensor_msgs.msg import Image

TOPIC = '/zed/zed_node/rgb/color/rect/image'
FPS = 10.0


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else time.strftime('%Y%m%d_%H%M%S')
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 90.0
    path = f'recording_{name}.avi'
    rclpy.init()
    node = rclpy.create_node('record_camera')
    bridge = CvBridge()
    newest = []
    node.create_subscription(
        Image, TOPIC, lambda m: newest.__setitem__(slice(None), [m]), QoSProfile(depth=1))
    writer, frame, start, written, received = None, None, None, 0, 0
    print('Waiting for the camera... Ctrl+C stops early')
    try:
        while start is None or time.monotonic() - start < seconds:
            rclpy.spin_once(node, timeout_sec=0.02)
            if newest:
                frame = bridge.imgmsg_to_cv2(newest.pop(), 'bgr8')
                received += 1
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), FPS, size)
                    if not writer.isOpened():
                        raise RuntimeError(f'Cannot write {path}')
                    start = time.monotonic()
                    print(f'Recording {path} for {seconds:.0f} s, image {size[0]}x{size[1]}')
            # Repeat the last image during gaps, so the video keeps the real timing.
            while start is not None and written < (time.monotonic() - start) * FPS:
                writer.write(frame)
                written += 1
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
            print(f'Saved {path}: {received / max(time.monotonic() - start, 0.1):.1f} '
                  'camera images/s received')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
