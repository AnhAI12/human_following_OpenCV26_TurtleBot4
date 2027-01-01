"""Shared base for every feature node (N1, N2, ...).

It owns the camera input, YOLO, steering, searching and all safety rules.
A feature node only overrides `select_target()`.
"""
import math
import time

import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image

from distance import DistanceKeeper, person_distance


class FollowerBase(Node):
    def __init__(self, node_name):
        super().__init__(node_name)

        # Safety: the robot never moves unless this is explicitly set to true.
        self.declare_parameter('enable_motion', False)

        # The defaults repeat the original demo. Each feature changes them in the YAML file.
        defaults = {
            'image_topic': '/zed/zed_node/rgb/color/rect/image',
            'cmd_vel_topic': '/cmd_vel',
            'model_path': 'yolo26n.pt',
            'confidence': 0.5,
            'forward_speed': 0.05,        # m/s
            'steering_gain': 0.001,       # rad/s per pixel
            'stop_box_height': 500.0,     # pixels, stop when the person looks this tall
            'max_linear': 0.15,           # m/s, hard limit
            'max_angular': 0.5,           # rad/s, hard limit
            'search_speed': 0.05,         # rad/s
            'search_angle_deg': 46.0,     # total rotation before giving up
            'lost_wait': 0.0,             # s, stand still before searching
            # True: distance from ZED depth. False: guess from the person's height in the image.
            'use_depth': False,
            'depth_topic': '/zed/zed_node/depth/depth_registered',
            'follow_distance': 0.9,       # m, stop at this distance
            'restart_margin': 0.1,        # m, drive again when this much farther
            'distance_gain': 0.3,         # m/s per metre, slows down when close
            'max_depth_age': 0.5,         # s between the image and its depth
            'camera_timeout': 0.5,        # s without an image before stopping
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
            setattr(self, name, self.get_parameter(name).value)

        self.bridge = CvBridge()
        self.model = self.load_model()

        self.last_direction = 1.0         # 1.0 = left, -1.0 = right
        self.lost_since = None
        self.searched_angle = 0.0         # rad, estimated from the commanded speed
        self.last_frame_time = None       # end of processing, used by the watchdog
        self.last_callback_time = None    # start of processing, used to measure rotation
        self.frame_count, self.busy_time, self.report_time = 0, 0.0, time.monotonic()
        self.yolo_time = 0.0
        self.motion_was_enabled = False
        self.state = 'STARTING'
        self.depth_msg = None
        self.keeper = DistanceKeeper(self.follow_distance, self.restart_margin,
                                     self.distance_gain, self.forward_speed)

        self.vel_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        # Always published, so the commands can be checked while motion is off.
        self.preview_pub = self.create_publisher(Twist, '/follower/cmd_vel_preview', 10)
        self.viz_pub = self.create_publisher(Image, '/yolo/visualization', 1)
        # Depth 1: always use the newest image, never a queue of old ones.
        self.create_subscription(
            Image, self.image_topic, self.image_callback, QoSProfile(depth=1))
        if self.use_depth:
            self.create_subscription(
                Image, self.depth_topic, self.depth_callback, QoSProfile(depth=1))
        self.create_timer(0.1, self.watchdog)

        self.get_logger().info(
            'MOTION ENABLED: the robot can move' if self.motion_enabled()
            else 'Motion is OFF: commands only go to /follower/cmd_vel_preview')

    def load_model(self):
        from ultralytics import YOLO
        return YOLO(self.model_path)

    # ---------- override this in a feature node ----------
    def select_target(self, image, boxes, keypoints):
        """Return (box or None, hold). hold=True means stand still for now.

        keypoints has one entry per box, or is None without a pose model.
        """
        return (boxes[0] if boxes else None), False

    # ---------- distance ----------
    def depth_callback(self, msg):
        self.depth_msg = msg

    def measure_distance(self, box, image_msg):
        """Metres to the person, or None if there is no recent, usable depth."""
        if self.depth_msg is None:
            return None
        image_time, depth_time = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                                  for m in (image_msg, self.depth_msg))
        if abs(image_time - depth_time) > self.max_depth_age:
            return None
        depth = self.bridge.imgmsg_to_cv2(self.depth_msg, '32FC1')
        return person_distance(depth, [float(v) for v in box.xyxy[0]],
                               (image_msg.width, image_msg.height))

    # ---------- main loop ----------
    def image_callback(self, msg):
        now = time.monotonic()
        # Limit the step, so a slow frame cannot add a large fake rotation.
        # Measured from start to start: the robot also turns while YOLO is working.
        dt = 0.0 if self.last_callback_time is None else min(now - self.last_callback_time, 0.5)
        self.last_callback_time = now

        image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        result = self.model.track(image, classes=[0], persist=True, verbose=False)[0]
        self.yolo_time += time.monotonic() - now
        keep = [i for i, b in enumerate(result.boxes) if float(b.conf[0]) >= self.confidence]
        boxes = [result.boxes[i] for i in keep]
        keypoints = None
        if result.keypoints is not None:
            data = result.keypoints.data.cpu()
            keypoints = [data[i] for i in keep]
        target, hold = self.select_target(image, boxes, keypoints)

        if target is not None:
            self.lost_since = None
            self.searched_angle = 0.0
            linear, angular = self.follow(target, image.shape[1], image.shape[0])
            if self.use_depth:
                linear = self.follow_by_distance(self.measure_distance(target, msg))
        elif hold:
            self.keeper.driving = False
            linear, angular = 0.0, 0.0
            self.state = 'HOLD'
        else:
            self.keeper.driving = False
            linear, angular = self.search(now, dt)

        self.publish_velocity(linear, angular)
        self.last_frame_time = time.monotonic()
        self.get_logger().info(
            f'{self.state} linear={linear:.2f} angular={angular:.2f}',
            throttle_duration_sec=2.0)
        self.publish_visualization(result, target)
        self.report_speed(now)

    def report_speed(self, start):
        self.frame_count += 1
        end = time.monotonic()
        self.busy_time += end - start
        elapsed = end - self.report_time
        if elapsed >= 5.0:
            self.get_logger().info(
                f'speed: {self.frame_count / elapsed:.1f} frames/s, '
                f'{1000 * self.busy_time / self.frame_count:.0f} ms work per frame '
                f'(YOLO {1000 * self.yolo_time / self.frame_count:.0f} ms '
                f'on {getattr(self.model, "device", "?")})')
            self.frame_count, self.busy_time, self.report_time = 0, 0.0, end
            self.yolo_time = 0.0

    def follow(self, box, image_width, image_height):
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        # Head cut off by the image = very close. The box height is then too small to trust.
        head_cut = y1 <= 0.02 * image_height
        too_close = head_cut or (y2 - y1) >= self.stop_box_height
        linear = 0.0 if too_close else self.forward_speed
        error = image_width / 2.0 - (x1 + x2) / 2.0      # positive = person on the left
        angular = error * self.steering_gain
        if abs(error) > 0.05 * image_width:
            self.last_direction = math.copysign(1.0, error)
        self.state = 'FOLLOWING, TOO CLOSE' if too_close else 'FOLLOWING'
        return linear, angular

    def follow_by_distance(self, distance):
        linear = self.keeper.speed(distance)
        if distance is None:
            self.state = 'FOLLOWING, NO DISTANCE, NOT DRIVING'
        elif linear == 0.0:
            self.state = f'FOLLOWING, CLOSE ENOUGH {distance:.2f} m'
        else:
            self.state = f'FOLLOWING {distance:.2f} m'
        return linear

    def search(self, now, dt):
        """Wait, rotate in place up to the limit, then stop and keep watching."""
        if self.lost_since is None:
            self.lost_since = now
        if now - self.lost_since < self.lost_wait:
            self.state = 'LOST, WAITING'
            return 0.0, 0.0
        if self.searched_angle >= math.radians(self.search_angle_deg):
            self.state = 'SEARCH FINISHED, STOPPED'
            return 0.0, 0.0
        speed = min(self.search_speed, self.max_angular)
        self.searched_angle += speed * dt
        self.state = f'SEARCHING {math.degrees(self.searched_angle):.0f} deg'
        return 0.0, self.last_direction * speed

    # ---------- safety ----------
    def motion_enabled(self):
        # Read every time, so `ros2 param set` can turn motion off while running.
        return self.get_parameter('enable_motion').value is True

    def publish_velocity(self, linear, angular):
        msg = Twist()
        msg.linear.x = max(-self.max_linear, min(self.max_linear, float(linear)))
        msg.angular.z = max(-self.max_angular, min(self.max_angular, float(angular)))
        self.preview_pub.publish(msg)

        enabled = self.motion_enabled()
        if enabled:
            self.vel_pub.publish(msg)
        elif self.motion_was_enabled:
            self.vel_pub.publish(Twist())       # motion was just turned off
        self.motion_was_enabled = enabled

    def watchdog(self):
        """Stop when images stop arriving, or as soon as motion is turned off."""
        if self.last_frame_time is None:
            return
        age = time.monotonic() - self.last_frame_time
        if age > self.camera_timeout:
            self.state = 'NO CAMERA IMAGE, STOPPED'
            self.get_logger().warning(self.state, throttle_duration_sec=2.0)
            self.publish_velocity(0.0, 0.0)
        elif self.motion_was_enabled and not self.motion_enabled():
            self.publish_velocity(0.0, 0.0)

    def stop_robot(self):
        if self.motion_was_enabled:
            self.vel_pub.publish(Twist())

    # ---------- display ----------
    def publish_visualization(self, result, target):
        if self.viz_pub.get_subscription_count() == 0:
            return              # nobody is watching, save the time
        import cv2
        image = result.plot()
        if target is not None:
            x1, y1, x2, y2 = (int(v) for v in target.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 6)
            cv2.putText(image, 'TARGET', (x1, max(y1 - 30, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        motion = 'MOTION ON' if self.motion_enabled() else 'motion off'
        cv2.putText(image, f'{self.state} | {motion}', (10, image.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        image = cv2.resize(image, None, fx=0.5, fy=0.5)     # less data to send
        self.viz_pub.publish(self.bridge.cv2_to_imgmsg(image, 'bgr8'))


def run(node_class):
    # Handle Ctrl+C here: ROS would otherwise shut down before the stop is sent.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = node_class()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.stop_robot()
            time.sleep(0.2)         # give the stop message time to leave
            node.destroy_node()
        rclpy.shutdown()
