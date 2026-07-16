from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image as PILImage

from .core import RuleAvoidanceRuntime, VelocityCommand
from .diffusion_policy_runtime import DiffusionNavigationRuntime
from .runtime_profiler import profile_block


def _trace(message: str) -> None:
    print(f"[TRACE] real_navigation.ros_interface: {message}", flush=True)


class CommandSink(Protocol):
    def publish(self, command: VelocityCommand, metadata: dict[str, Any]) -> None:
        ...


@dataclass(frozen=True)
class RosTopicConfig:
    image: str = "/camera/color/image_raw"
    camera_info: str = "/camera/color/camera_info"
    odometry: str = "/odom"
    cmd_vel: str = "/cmd_vel"
    status: str = "/omniguard/status"


def camera_info_message_to_dict(message: Any) -> dict[str, Any]:
    k = list(getattr(message, "K", []) or [])
    p = list(getattr(message, "P", []) or [])
    fx = float(k[0] if len(k) >= 1 and k[0] else p[0])
    fy = float(k[4] if len(k) >= 5 and k[4] else p[5])
    cx = float(k[2] if len(k) >= 3 else p[2])
    cy = float(k[5] if len(k) >= 6 else p[6])
    header = getattr(message, "header", None)
    return {
        "width": int(message.width),
        "height": int(message.height),
        "frame_id": "" if header is None else str(getattr(header, "frame_id", "")),
        "distortion_model": str(getattr(message, "distortion_model", "") or "plumb_bob"),
        "d": list(getattr(message, "D", []) or []),
        "k": k,
        "r": list(getattr(message, "R", []) or []),
        "p": p,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
    }


def ros_image_message_to_rgb_array(message: Any) -> np.ndarray:
    encoding = str(getattr(message, "encoding", "rgb8")).lower()
    height = int(message.height)
    width = int(message.width)
    step = int(getattr(message, "step", 0) or 0)
    data = np.frombuffer(message.data, dtype=np.uint8)

    if encoding in {"rgb8", "bgr8"}:
        row_width = step if step > 0 else width * 3
        frame = data.reshape(height, row_width)[:, : width * 3].reshape(height, width, 3)
        if encoding == "bgr8":
            frame = frame[:, :, ::-1]
        return np.ascontiguousarray(frame)
    if encoding in {"rgba8", "bgra8"}:
        row_width = step if step > 0 else width * 4
        frame = data.reshape(height, row_width)[:, : width * 4].reshape(height, width, 4)
        if encoding == "bgra8":
            frame = frame[:, :, [2, 1, 0]]
        else:
            frame = frame[:, :, :3]
        return np.ascontiguousarray(frame)
    if encoding in {"mono8", "8uc1"}:
        row_width = step if step > 0 else width
        frame = data.reshape(height, row_width)[:, :width]
        return np.repeat(frame[:, :, None], 3, axis=2)

    row_width = step if step > 0 else max(data.size // max(height, 1), width)
    channels = max(row_width // max(width, 1), 1)
    frame = data.reshape(height, row_width)[:, : width * channels].reshape(height, width, channels)
    if channels == 1:
        return np.repeat(frame[:, :, :1], 3, axis=2)
    return np.ascontiguousarray(frame[:, :, :3])


def ros_image_message_to_pil(message: Any) -> PILImage.Image:
    return PILImage.fromarray(ros_image_message_to_rgb_array(message), mode="RGB")


def twist_from_command(command: VelocityCommand) -> Any:
    try:
        from geometry_msgs.msg import Twist
    except ModuleNotFoundError as exc:
        raise RuntimeError("geometry_msgs is required to build Twist messages.") from exc
    twist = Twist()
    twist.linear.x = float(command.linear_x_mps)
    twist.angular.z = float(command.angular_z_rps)
    return twist


def _status_publish_period(status_publish_hz: float | None) -> float | None:
    if status_publish_hz is None:
        return 0.0
    value = float(status_publish_hz)
    if value <= 0.0:
        return None
    return 1.0 / max(value, 1e-6)


def yaw_from_quat_xyzw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def odometry_message_to_pose(message: Any) -> dict[str, float]:
    pose = message.pose.pose
    yaw_rad = yaw_from_quat_xyzw(
        float(pose.orientation.x),
        float(pose.orientation.y),
        float(pose.orientation.z),
        float(pose.orientation.w),
    )
    return {
        "x_m": float(pose.position.x),
        "y_m": float(pose.position.y),
        "z_m": float(pose.position.z),
        "yaw_rad": float(yaw_rad),
        "yaw_deg": float(np.degrees(yaw_rad)),
    }


class Ros1RuleAvoidanceNode:
    """ROS1 adapter for the rule-based runtime.

    The callbacks are intentionally thin: camera images and CameraInfo are the
    inputs, while cmd_vel/status are the outputs for real robot integration.
    """

    def __init__(
        self,
        *,
        runtime: RuleAvoidanceRuntime,
        topics: RosTopicConfig = RosTopicConfig(),
        goal_heading_rad: float = 0.0,
        goal_distance_m: float = 999.0,
        point_goal_active: bool = False,
        rate_hz: float = 10.0,
        status_publish_hz: float | None = 2.0,
    ) -> None:
        try:
            import rospy
            from geometry_msgs.msg import Twist
            from sensor_msgs.msg import CameraInfo, Image
            from std_msgs.msg import String
        except ModuleNotFoundError as exc:
            raise RuntimeError("ROS1 Python packages are required for Ros1RuleAvoidanceNode.") from exc

        self.rospy = rospy
        self.Twist = Twist
        self.String = String
        self.runtime = runtime
        self.topics = topics
        self.goal_heading_rad = float(goal_heading_rad)
        self.goal_distance_m = float(goal_distance_m)
        self.point_goal_active = bool(point_goal_active)
        self.rate_hz = float(rate_hz)
        self._status_publish_period_sec = _status_publish_period(status_publish_hz)
        self._last_status_publish_time = -math.inf
        self._lock = threading.Lock()
        self._image: np.ndarray | None = None
        self._camera_info: dict[str, Any] | None = None
        self._frame_id = 0
        self._first_image_logged = False
        self._first_camera_info_logged = False
        self._last_wait_image_log_time = 0.0
        self._last_wait_new_frame_log_time = 0.0
        self._compute_count = 0

        self._image_sub = rospy.Subscriber(topics.image, Image, self._image_callback, queue_size=1)
        self._camera_info_sub = rospy.Subscriber(
            topics.camera_info,
            CameraInfo,
            self._camera_info_callback,
            queue_size=1,
        )
        self._cmd_vel_pub = rospy.Publisher(topics.cmd_vel, Twist, queue_size=1)
        self._status_pub = rospy.Publisher(topics.status, String, queue_size=1)
        _trace(
            "ROS1 rule node subscribed "
            f"image={topics.image} camera_info={topics.camera_info}; "
            f"publishing cmd_vel={topics.cmd_vel} status={topics.status}"
        )

    def _image_callback(self, message: Any) -> None:
        try:
            with profile_block("ros.rule.image_decode"):
                image = ros_image_message_to_rgb_array(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard image decode failed: %s", exc)
            return
        with self._lock:
            self._image = image
            self._frame_id += 1
            frame_id = self._frame_id
            log_first = not self._first_image_logged
            self._first_image_logged = True
        if log_first:
            _trace(
                "received first image "
                f"topic={self.topics.image} frame_id={frame_id} "
                f"size={getattr(message, 'width', '?')}x{getattr(message, 'height', '?')} "
                f"encoding={getattr(message, 'encoding', '?')}"
            )

    def _camera_info_callback(self, message: Any) -> None:
        try:
            with profile_block("ros.rule.camera_info_decode"):
                camera_info = camera_info_message_to_dict(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard CameraInfo decode failed: %s", exc)
            return
        with self._lock:
            camera_info_changed = self._camera_info != camera_info
            if camera_info_changed:
                self._camera_info = camera_info
            log_first = not self._first_camera_info_logged
            self._first_camera_info_logged = True
        if camera_info_changed:
            self.runtime.set_camera_info(camera_info)
        if log_first:
            _trace(
                "received first CameraInfo "
                f"topic={self.topics.camera_info} "
                f"size={camera_info['width']}x{camera_info['height']} "
                f"fx={camera_info['fx']:.2f} fy={camera_info['fy']:.2f} "
                f"cx={camera_info['cx']:.2f} cy={camera_info['cy']:.2f} "
                f"model={camera_info['distortion_model']}"
            )

    def _snapshot(self) -> tuple[int, np.ndarray | None, bool]:
        with self._lock:
            image = self._image
            return self._frame_id, image, self._camera_info is not None

    def _should_publish_status(self, now: float) -> bool:
        if self._status_publish_period_sec is None:
            return False
        if self._status_publish_period_sec <= 0.0:
            return True
        if now - self._last_status_publish_time < self._status_publish_period_sec:
            return False
        self._last_status_publish_time = now
        return True

    def spin(self) -> None:
        _trace(f"spin loop started rate_hz={self.rate_hz}")
        rate = self.rospy.Rate(max(self.rate_hz, 1e-3))
        last_frame_id = -1
        while not self.rospy.is_shutdown():
            frame_id, image, has_camera_info = self._snapshot()
            if image is None:
                now = time.perf_counter()
                if now - self._last_wait_image_log_time >= 2.0:
                    _trace(
                        "waiting for first image "
                        f"topic={self.topics.image}; check `rostopic hz {self.topics.image}`"
                    )
                    self._last_wait_image_log_time = now
                rate.sleep()
                continue
            if frame_id == last_frame_id:
                now = time.perf_counter()
                if now - self._last_wait_new_frame_log_time >= 5.0:
                    _trace(
                        "waiting for a new image frame "
                        f"topic={self.topics.image} last_frame_id={frame_id}"
                    )
                    self._last_wait_new_frame_log_time = now
                rate.sleep()
                continue
            last_frame_id = frame_id
            self._compute_count += 1
            trace_this_frame = self._compute_count <= 3 or self._compute_count % 30 == 0
            if trace_this_frame:
                _trace(
                    "computing rule avoidance "
                    f"frame_id={frame_id} camera_info={'yes' if has_camera_info else 'no'}"
                )
            start = time.perf_counter()
            with profile_block("ros.rule.loop_total"):
                try:
                    with profile_block("rule.runtime_compute"):
                        decision = self.runtime.compute(
                            image,
                            goal_heading_rad=self.goal_heading_rad,
                            goal_distance_m=self.goal_distance_m,
                            camera_info=None,
                            point_goal_active=self.point_goal_active,
                        )
                except Exception as exc:
                    self.rospy.logerr("OmniGuard rule avoidance failed: %s", exc)
                    rate.sleep()
                    continue
                loop_sec = float(time.perf_counter() - start)
                with profile_block("ros.rule.publish_cmd_vel"):
                    self._cmd_vel_pub.publish(twist_from_command(decision.command))
                now = time.perf_counter()
                if self._should_publish_status(now):
                    metadata = decision.to_dict()
                    metadata["ros_frame_id"] = int(frame_id)
                    metadata["ros_loop_sec"] = loop_sec
                    with profile_block("ros.rule.publish_status"):
                        self._status_pub.publish(self.String(data=json.dumps(metadata, ensure_ascii=False)))
            if trace_this_frame:
                _trace(
                    "published command "
                    f"linear={decision.command.linear_x_mps:.3f} "
                    f"angular={decision.command.angular_z_rps:.3f} "
                    f"loop_sec={loop_sec:.3f}"
                )
            rate.sleep()


class Ros1DiffusionPolicyNode:
    """ROS1 adapter for the full diffusion navigation runtime."""

    def __init__(
        self,
        *,
        runtime: DiffusionNavigationRuntime,
        topics: RosTopicConfig = RosTopicConfig(),
        rate_hz: float = 10.0,
        subscribe_odometry: bool = True,
        status_publish_hz: float | None = 2.0,
    ) -> None:
        try:
            import rospy
            from geometry_msgs.msg import Twist
            from nav_msgs.msg import Odometry
            from sensor_msgs.msg import CameraInfo, Image
            from std_msgs.msg import String
        except ModuleNotFoundError as exc:
            raise RuntimeError("ROS1 Python packages are required for Ros1DiffusionPolicyNode.") from exc

        self.rospy = rospy
        self.String = String
        self.runtime = runtime
        self.topics = topics
        self.rate_hz = float(rate_hz)
        self._status_publish_period_sec = _status_publish_period(status_publish_hz)
        self._last_status_publish_time = -math.inf
        self._lock = threading.Lock()
        self._image: np.ndarray | None = None
        self._camera_info: dict[str, Any] | None = None
        self._pose: dict[str, float] | None = None
        self._frame_id = 0

        self._image_sub = rospy.Subscriber(topics.image, Image, self._image_callback, queue_size=1)
        self._camera_info_sub = rospy.Subscriber(
            topics.camera_info,
            CameraInfo,
            self._camera_info_callback,
            queue_size=1,
        )
        self._odom_sub = (
            rospy.Subscriber(topics.odometry, Odometry, self._odometry_callback, queue_size=1)
            if subscribe_odometry
            else None
        )
        self._cmd_vel_pub = rospy.Publisher(topics.cmd_vel, Twist, queue_size=1)
        self._status_pub = rospy.Publisher(topics.status, String, queue_size=1)

    def _image_callback(self, message: Any) -> None:
        try:
            with profile_block("ros.diffusion.image_decode"):
                image = ros_image_message_to_rgb_array(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard diffusion image decode failed: %s", exc)
            return
        with self._lock:
            self._image = image
            self._frame_id += 1

    def _camera_info_callback(self, message: Any) -> None:
        try:
            with profile_block("ros.diffusion.camera_info_decode"):
                camera_info = camera_info_message_to_dict(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard diffusion CameraInfo decode failed: %s", exc)
            return
        with self._lock:
            camera_info_changed = self._camera_info != camera_info
            if camera_info_changed:
                self._camera_info = camera_info
        if camera_info_changed:
            self.runtime.set_camera_info(camera_info)

    def _odometry_callback(self, message: Any) -> None:
        try:
            with profile_block("ros.diffusion.odometry_decode"):
                pose = odometry_message_to_pose(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard diffusion odometry decode failed: %s", exc)
            return
        with self._lock:
            self._pose = pose

    def _snapshot(self) -> tuple[int, np.ndarray | None, dict[str, float] | None]:
        with self._lock:
            image = self._image
            pose = None if self._pose is None else dict(self._pose)
            return self._frame_id, image, pose

    def _should_publish_status(self, now: float) -> bool:
        if self._status_publish_period_sec is None:
            return False
        if self._status_publish_period_sec <= 0.0:
            return True
        if now - self._last_status_publish_time < self._status_publish_period_sec:
            return False
        self._last_status_publish_time = now
        return True

    def spin(self) -> None:
        rate = self.rospy.Rate(max(self.rate_hz, 1e-3))
        last_frame_id = -1
        while not self.rospy.is_shutdown():
            frame_id, image, pose = self._snapshot()
            if image is None or frame_id == last_frame_id:
                rate.sleep()
                continue
            last_frame_id = frame_id
            start = time.perf_counter()
            with profile_block("ros.diffusion.loop_total"):
                try:
                    with profile_block("diffusion.append_observation"):
                        self.runtime.append_observation(image, frame_id=frame_id)
                    with profile_block("diffusion.runtime_step"):
                        decision = self.runtime.step(pose=pose)
                except Exception as exc:
                    self.rospy.logerr("OmniGuard diffusion policy failed: %s", exc)
                    rate.sleep()
                    continue
                loop_sec = float(time.perf_counter() - start)
                with profile_block("ros.diffusion.publish_cmd_vel"):
                    self._cmd_vel_pub.publish(twist_from_command(decision.command))
                now = time.perf_counter()
                if self._should_publish_status(now):
                    metadata = decision.to_dict()
                    metadata["ros_frame_id"] = int(frame_id)
                    metadata["ros_loop_sec"] = loop_sec
                    with profile_block("ros.diffusion.publish_status"):
                        self._status_pub.publish(self.String(data=json.dumps(metadata, ensure_ascii=False)))
            rate.sleep()
