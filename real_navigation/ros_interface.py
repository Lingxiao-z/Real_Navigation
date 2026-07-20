from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image as PILImage

from .core import RuleAvoidanceRuntime, VelocityCommand
from .diffusion_policy_runtime import DiffusionNavigationRuntime
from .point_goal import (
    coordinate_goal_from_pose,
    normalize_angle_rad,
    resolve_optional_coordinate_goal,
)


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
    localization_status: str = "/stella_vslam/status"
    point_goal_distance: str = "/omniguard/point_goal_distance"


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


def localization_unavailable_reason(
    *,
    pose: dict[str, float] | None,
    pose_age_sec: float | None,
    status: dict[str, Any] | None,
    status_age_sec: float | None,
    timeout_sec: float,
) -> str | None:
    if pose is None or pose_age_sec is None:
        return "waiting_for_stella_odometry"
    if status is None or status_age_sec is None:
        return "waiting_for_stella_status"
    if pose_age_sec > float(timeout_sec):
        return "stella_odometry_timeout"
    if status_age_sec > float(timeout_sec):
        return "stella_status_timeout"
    tracking_state = str(status.get("tracking_state", ""))
    navigation_mode = str(status.get("navigation_mode", ""))
    if tracking_state != "Tracking" and navigation_mode != "wheel_odometry_fallback":
        return "stella_tracking_not_ready"
    if not bool(status.get("pose_valid", False)):
        return "stella_pose_invalid"
    if not bool(status.get("origin_initialized", False)):
        return "stella_origin_not_initialized"
    return None


@dataclass(frozen=True)
class LocalizationRecoveryDecision:
    mode: str
    reason: str | None
    loss_elapsed_sec: float


class LocalizationRecoveryGate:
    def __init__(self, *, recovery_confirm_sec: float) -> None:
        self.recovery_confirm_sec = max(float(recovery_confirm_sec), 0.0)
        self._had_tracking = False
        self._loss_started_at: float | None = None
        self._recovery_started_at: float | None = None

    def update(
        self,
        *,
        localization_ready: bool,
        now_sec: float,
        failure_reason: str | None,
    ) -> LocalizationRecoveryDecision:
        now_sec = float(now_sec)
        if localization_ready:
            if not self._had_tracking:
                self._had_tracking = True
                return LocalizationRecoveryDecision("tracking", None, 0.0)
            if self._loss_started_at is None:
                return LocalizationRecoveryDecision("tracking", None, 0.0)
            if self._recovery_started_at is None:
                self._recovery_started_at = now_sec
            loss_elapsed_sec = max(0.0, now_sec - self._loss_started_at)
            if now_sec - self._recovery_started_at < self.recovery_confirm_sec:
                return LocalizationRecoveryDecision(
                    "avoidance_only", "stella_recovery_confirming", loss_elapsed_sec
                )
            self._loss_started_at = None
            self._recovery_started_at = None
            return LocalizationRecoveryDecision("tracking", None, 0.0)

        self._recovery_started_at = None
        if not self._had_tracking:
            return LocalizationRecoveryDecision(
                "avoidance_only", failure_reason or "waiting_for_stella_localization", 0.0
            )
        if self._loss_started_at is None:
            self._loss_started_at = now_sec
        loss_elapsed_sec = max(0.0, now_sec - self._loss_started_at)
        return LocalizationRecoveryDecision(
            "avoidance_only", failure_reason or "stella_localization_lost", loss_elapsed_sec
        )


@dataclass
class CommandIntegratedPose:
    """Simple unicycle pose estimate from the commands this node publishes."""

    x_m: float = 0.0
    y_m: float = 0.0
    yaw_rad: float = 0.0
    linear_scale: float = 1.0
    angular_scale: float = 1.0
    last_update_sec: float | None = None
    last_command: VelocityCommand = VelocityCommand(0.0, 0.0)

    def update(self, now_sec: float, *, max_dt_sec: float = 0.5) -> None:
        now_sec = float(now_sec)
        if self.last_update_sec is None:
            self.last_update_sec = now_sec
            return
        dt = max(0.0, min(now_sec - self.last_update_sec, float(max_dt_sec)))
        self.last_update_sec = now_sec
        if dt <= 0.0:
            return

        linear_x_mps = float(self.last_command.linear_x_mps) * float(self.linear_scale)
        angular_z_rps = float(self.last_command.angular_z_rps) * float(self.angular_scale)
        yaw_before = float(self.yaw_rad)
        if abs(angular_z_rps) < 1e-6:
            self.x_m += linear_x_mps * dt * float(np.cos(yaw_before))
            self.y_m += linear_x_mps * dt * float(np.sin(yaw_before))
            return

        yaw_after = normalize_angle_rad(yaw_before + angular_z_rps * dt)
        radius_m = linear_x_mps / angular_z_rps
        self.x_m += radius_m * (float(np.sin(yaw_after)) - float(np.sin(yaw_before)))
        self.y_m -= radius_m * (float(np.cos(yaw_after)) - float(np.cos(yaw_before)))
        self.yaw_rad = yaw_after

    def set_command(self, command: VelocityCommand, now_sec: float) -> None:
        self.update(now_sec)
        self.last_command = command

    def stop(self, now_sec: float) -> None:
        self.set_command(VelocityCommand(0.0, 0.0), now_sec)

    def as_pose(self) -> dict[str, float]:
        return {
            "x_m": float(self.x_m),
            "y_m": float(self.y_m),
            "z_m": 0.0,
            "yaw_rad": float(self.yaw_rad),
            "yaw_deg": float(np.degrees(self.yaw_rad)),
            "cmd_vel_integrated_linear_scale": float(self.linear_scale),
            "cmd_vel_integrated_angular_scale": float(self.angular_scale),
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
        goal_x_m: float | None = None,
        goal_y_m: float | None = None,
        localization_timeout_sec: float = 1.0,
        localization_recovery_confirm_sec: float = 0.5,
        point_goal_pose_source: str = "stella",
        cmd_vel_integrated_linear_scale: float = 1.0,
        cmd_vel_integrated_angular_scale: float = 1.0,
        rate_hz: float = 10.0,
    ) -> None:
        coordinate_goal = resolve_optional_coordinate_goal(goal_x_m, goal_y_m)
        point_goal_pose_source = str(point_goal_pose_source or "stella").strip().lower()
        valid_pose_sources = {"stella", "cmd_vel_integrated"}
        if point_goal_pose_source not in valid_pose_sources:
            raise ValueError(
                "point_goal_pose_source must be one of "
                f"{sorted(valid_pose_sources)}, got {point_goal_pose_source!r}."
            )
        try:
            import rospy
            from geometry_msgs.msg import Twist
            from sensor_msgs.msg import CameraInfo, Image
            from std_msgs.msg import Float64, String
        except ModuleNotFoundError as exc:
            raise RuntimeError("ROS1 Python packages are required for Ros1RuleAvoidanceNode.") from exc

        self.rospy = rospy
        self.Twist = Twist
        self.Float64 = Float64
        self.String = String
        self.runtime = runtime
        self.topics = topics
        self.goal_heading_rad = float(goal_heading_rad)
        self.goal_distance_m = float(goal_distance_m)
        self.coordinate_goal = coordinate_goal
        self.point_goal_active = bool(point_goal_active or coordinate_goal is not None)
        self.point_goal_pose_source = point_goal_pose_source
        self.cmd_vel_integrated_linear_scale = float(cmd_vel_integrated_linear_scale)
        self.cmd_vel_integrated_angular_scale = float(cmd_vel_integrated_angular_scale)
        if not np.isfinite(self.cmd_vel_integrated_linear_scale) or self.cmd_vel_integrated_linear_scale <= 0.0:
            raise ValueError("cmd_vel_integrated_linear_scale must be a positive finite number.")
        if not np.isfinite(self.cmd_vel_integrated_angular_scale) or self.cmd_vel_integrated_angular_scale < 0.0:
            raise ValueError("cmd_vel_integrated_angular_scale must be a non-negative finite number.")
        self.localization_timeout_sec = float(localization_timeout_sec)
        self.uses_external_localization = (
            self.coordinate_goal is not None and self.point_goal_pose_source == "stella"
        )
        if self.uses_external_localization and self.localization_timeout_sec <= 0.0:
            raise ValueError("localization_timeout_sec must be positive.")
        self.localization_recovery_confirm_sec = max(
            float(localization_recovery_confirm_sec), 0.0
        )
        self._localization_recovery_gate = LocalizationRecoveryGate(
            recovery_confirm_sec=self.localization_recovery_confirm_sec,
        )
        self.rate_hz = float(rate_hz)
        self._lock = threading.Lock()
        self._image: np.ndarray | None = None
        self._camera_info: dict[str, Any] | None = None
        self._pose: dict[str, float] | None = None
        self._pose_received_at: float | None = None
        self._localization_status: dict[str, Any] | None = None
        self._localization_status_received_at: float | None = None
        self._frame_id = 0
        self._first_image_logged = False
        self._first_camera_info_logged = False
        self._last_wait_image_log_time = 0.0
        self._last_wait_new_frame_log_time = 0.0
        self._compute_count = 0
        self._last_stop_reason: str | None = None
        self._last_localization_mode: str | None = None
        self._last_goal_distance_log_time = 0.0
        self._command_pose = CommandIntegratedPose(
            linear_scale=self.cmd_vel_integrated_linear_scale,
            angular_scale=self.cmd_vel_integrated_angular_scale,
        )

        self._image_sub = rospy.Subscriber(topics.image, Image, self._image_callback, queue_size=1)
        self._camera_info_sub = rospy.Subscriber(
            topics.camera_info,
            CameraInfo,
            self._camera_info_callback,
            queue_size=1,
        )
        if self.uses_external_localization:
            try:
                from nav_msgs.msg import Odometry
            except ModuleNotFoundError as exc:
                raise RuntimeError("nav_msgs is required for coordinate point-goal mode.") from exc
            self._odom_sub = rospy.Subscriber(
                topics.odometry,
                Odometry,
                self._odometry_callback,
                queue_size=1,
            )
            self._localization_status_sub = rospy.Subscriber(
                topics.localization_status,
                String,
                self._localization_status_callback,
                queue_size=1,
            )
            self._goal_distance_pub = rospy.Publisher(
                topics.point_goal_distance,
                Float64,
                queue_size=1,
            )
        elif self.coordinate_goal is not None:
            self._odom_sub = None
            self._localization_status_sub = None
            self._goal_distance_pub = rospy.Publisher(
                topics.point_goal_distance,
                Float64,
                queue_size=1,
            )
        else:
            self._odom_sub = None
            self._localization_status_sub = None
            self._goal_distance_pub = None
        self._cmd_vel_pub = rospy.Publisher(topics.cmd_vel, Twist, queue_size=1)
        self._status_pub = rospy.Publisher(topics.status, String, queue_size=1)
        rospy.on_shutdown(self._shutdown_callback)
        _trace(
            "ROS1 rule node subscribed "
            f"image={topics.image} camera_info={topics.camera_info}; "
            f"publishing cmd_vel={topics.cmd_vel} status={topics.status}"
        )
        if self.coordinate_goal is not None:
            _trace(
                "coordinate point-goal enabled "
                f"goal=({self.coordinate_goal[0]:.3f}, {self.coordinate_goal[1]:.3f}) "
                f"pose_source={self.point_goal_pose_source} "
                f"odometry={topics.odometry if self.uses_external_localization else 'disabled'} "
                f"localization_status={topics.localization_status if self.uses_external_localization else 'disabled'} "
                f"distance_topic={topics.point_goal_distance} "
                f"timeout_sec={self.localization_timeout_sec:.3f} "
                f"recovery_confirm_sec={self.localization_recovery_confirm_sec:.3f}"
                f" cmd_vel_linear_scale={self.cmd_vel_integrated_linear_scale:.3f} "
                f"cmd_vel_angular_scale={self.cmd_vel_integrated_angular_scale:.3f}"
            )

    def _image_callback(self, message: Any) -> None:
        try:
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
            camera_info = camera_info_message_to_dict(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard CameraInfo decode failed: %s", exc)
            return
        with self._lock:
            self._camera_info = camera_info
            log_first = not self._first_camera_info_logged
            self._first_camera_info_logged = True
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

    def _odometry_callback(self, message: Any) -> None:
        try:
            pose = odometry_message_to_pose(message)
            coordinate_goal_from_pose(
                goal_x_m=self.coordinate_goal[0],
                goal_y_m=self.coordinate_goal[1],
                current_pose=pose,
            )
        except Exception as exc:
            self.rospy.logwarn_throttle(2.0, "Invalid stella_vslam odometry: %s", exc)
            return
        with self._lock:
            self._pose = pose
            self._pose_received_at = time.monotonic()

    def _localization_status_callback(self, message: Any) -> None:
        try:
            status = json.loads(str(message.data))
            if not isinstance(status, dict):
                raise ValueError("status payload must be a JSON object")
        except Exception as exc:
            self.rospy.logwarn_throttle(2.0, "Invalid stella_vslam status: %s", exc)
            return
        with self._lock:
            self._localization_status = status
            self._localization_status_received_at = time.monotonic()

    def _snapshot(
        self,
    ) -> tuple[
        int,
        np.ndarray | None,
        dict[str, Any] | None,
        dict[str, float] | None,
        float | None,
        dict[str, Any] | None,
        float | None,
    ]:
        with self._lock:
            image = self._image
            camera_info = None if self._camera_info is None else dict(self._camera_info)
            pose = None if self._pose is None else dict(self._pose)
            localization_status = (
                None if self._localization_status is None else dict(self._localization_status)
            )
            return (
                self._frame_id,
                image,
                camera_info,
                pose,
                self._pose_received_at,
                localization_status,
                self._localization_status_received_at,
            )

    def _publish_coordinate_stop(
        self,
        *,
        reason: str,
        frame_id: int,
        pose: dict[str, float] | None,
        localization_status: dict[str, Any] | None,
        localization_mode: str = "stopped",
        loss_elapsed_sec: float = 0.0,
    ) -> None:
        goal_x_m, goal_y_m = self.coordinate_goal
        metadata = {
            "runtime": "rule_esdf",
            "task_mode": "point_goal_extension",
            "target_required": True,
            "world_coordinate_required": True,
            "goal_x_m": float(goal_x_m),
            "goal_y_m": float(goal_y_m),
            "robot_pose": pose,
            "localization_ready": False,
            "localization_mode": str(localization_mode),
            "localization_loss_elapsed_sec": float(loss_elapsed_sec),
            "localization_tracking_state": None
            if localization_status is None
            else localization_status.get("tracking_state"),
            "point_goal_suspended": True,
            "safety_stop_reason": str(reason),
            "ros_frame_id": int(frame_id),
            "linear_x_mps": 0.0,
            "angular_z_rps": 0.0,
        }
        self._command_pose.stop(time.monotonic())
        self._cmd_vel_pub.publish(self.Twist())
        self._status_pub.publish(self.String(data=json.dumps(metadata, ensure_ascii=False)))
        if reason != self._last_stop_reason:
            _trace(f"point-goal safety stop reason={reason}")
            self._last_stop_reason = reason

    def _shutdown_callback(self) -> None:
        try:
            self._command_pose.stop(time.monotonic())
            self._cmd_vel_pub.publish(self.Twist())
        except Exception:
            pass

    def spin(self) -> None:
        _trace(f"spin loop started rate_hz={self.rate_hz}")
        rate = self.rospy.Rate(max(self.rate_hz, 1e-3))
        last_frame_id = -1
        while not self.rospy.is_shutdown():
            (
                frame_id,
                image,
                camera_info,
                pose,
                pose_received_at,
                localization_status,
                localization_status_received_at,
            ) = self._snapshot()
            coordinate_goal_state = None
            localization_decision = None
            if self.coordinate_goal is not None:
                now = time.monotonic()
                if self.point_goal_pose_source == "cmd_vel_integrated":
                    self._command_pose.update(now)
                    pose = self._command_pose.as_pose()
                    coordinate_goal_state = coordinate_goal_from_pose(
                        goal_x_m=self.coordinate_goal[0],
                        goal_y_m=self.coordinate_goal[1],
                        current_pose=pose,
                    )
                else:
                    pose_age_sec = None if pose_received_at is None else max(0.0, now - pose_received_at)
                    status_age_sec = (
                        None
                        if localization_status_received_at is None
                        else max(0.0, now - localization_status_received_at)
                    )
                    health_reason = localization_unavailable_reason(
                        pose=pose,
                        pose_age_sec=pose_age_sec,
                        status=localization_status,
                        status_age_sec=status_age_sec,
                        timeout_sec=self.localization_timeout_sec,
                    )
                    localization_decision = self._localization_recovery_gate.update(
                        localization_ready=health_reason is None,
                        now_sec=now,
                        failure_reason=health_reason,
                    )
                    if localization_decision.mode != self._last_localization_mode:
                        _trace(
                            "localization control mode changed "
                            f"mode={localization_decision.mode} "
                            f"reason={localization_decision.reason}"
                        )
                        self._last_localization_mode = localization_decision.mode
                    if localization_decision.mode == "waiting":
                        self._publish_coordinate_stop(
                            reason=localization_decision.reason or "stella_localization_unavailable",
                            frame_id=frame_id,
                            pose=pose,
                            localization_status=localization_status,
                            localization_mode=localization_decision.mode,
                            loss_elapsed_sec=localization_decision.loss_elapsed_sec,
                        )
                        rate.sleep()
                        continue
                    if localization_decision.mode == "tracking":
                        coordinate_goal_state = coordinate_goal_from_pose(
                            goal_x_m=self.coordinate_goal[0],
                            goal_y_m=self.coordinate_goal[1],
                            current_pose=pose,
                        )
            if image is None:
                if self.coordinate_goal is not None:
                    self._publish_coordinate_stop(
                        reason="waiting_for_camera_image",
                        frame_id=frame_id,
                        pose=pose,
                        localization_status=localization_status,
                    )
                now = time.perf_counter()
                if now - self._last_wait_image_log_time >= 2.0:
                    _trace(
                        "waiting for first image "
                        f"topic={self.topics.image}; check `rostopic hz {self.topics.image}`"
                    )
                    self._last_wait_image_log_time = now
                rate.sleep()
                continue
            if self.coordinate_goal is not None and self._last_stop_reason is not None:
                mode = "tracking" if localization_decision is None else localization_decision.mode
                _trace(f"control output resumed localization_mode={mode}")
                self._last_stop_reason = None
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
                    f"frame_id={frame_id} camera_info={'yes' if camera_info is not None else 'no'}"
                )
            start = time.perf_counter()
            try:
                localization_unavailable = (
                    localization_decision is not None
                    and localization_decision.mode == "avoidance_only"
                )
                resolved_goal_heading_rad = (
                    self.goal_heading_rad
                    if coordinate_goal_state is None
                    else coordinate_goal_state["goal_heading_rad"]
                )
                resolved_goal_distance_m = (
                    self.goal_distance_m
                    if coordinate_goal_state is None
                    else coordinate_goal_state["goal_distance_m"]
                )
                decision = self.runtime.compute(
                    image,
                    goal_heading_rad=resolved_goal_heading_rad,
                    goal_distance_m=resolved_goal_distance_m,
                    camera_info=camera_info,
                    point_goal_active=self.point_goal_active and not localization_unavailable,
                )
            except Exception as exc:
                self.rospy.logerr("OmniGuard rule avoidance failed: %s", exc)
                if self.coordinate_goal is not None:
                    self._publish_coordinate_stop(
                        reason="rule_avoidance_compute_failed",
                        frame_id=frame_id,
                        pose=pose,
                        localization_status=localization_status,
                    )
                rate.sleep()
                continue
            metadata = decision.to_dict()
            metadata["ros_frame_id"] = int(frame_id)
            metadata["ros_loop_sec"] = float(time.perf_counter() - start)
            published_command = decision.command
            if coordinate_goal_state is not None:
                metadata.update(coordinate_goal_state)
                metadata["localization_ready"] = True
                metadata["localization_tracking_state"] = (
                    None if localization_status is None else localization_status.get("tracking_state")
                )
                metadata["localization_navigation_mode"] = (
                    "cmd_vel_integrated"
                    if self.point_goal_pose_source == "cmd_vel_integrated"
                    else localization_status.get("navigation_mode")
                )
                metadata["localization_pose_age_sec"] = (
                    0.0 if self.point_goal_pose_source == "cmd_vel_integrated" else float(pose_age_sec)
                )
                metadata["localization_status_age_sec"] = (
                    0.0
                    if self.point_goal_pose_source == "cmd_vel_integrated"
                    else float(status_age_sec)
                )
                metadata["localization_mode"] = self.point_goal_pose_source
                metadata["robot_pose"] = pose
                if self.point_goal_pose_source == "cmd_vel_integrated":
                    metadata["cmd_vel_integrated_linear_scale"] = float(
                        self.cmd_vel_integrated_linear_scale
                    )
                    metadata["cmd_vel_integrated_angular_scale"] = float(
                        self.cmd_vel_integrated_angular_scale
                    )
                metadata["point_goal_suspended"] = False
                goal_distance_m = float(coordinate_goal_state["goal_distance_m"])
                self._goal_distance_pub.publish(self.Float64(data=goal_distance_m))
                now = time.monotonic()
                if now - self._last_goal_distance_log_time >= 1.0:
                    _trace(f"point-goal distance remaining_m={goal_distance_m:.3f}")
                    self._last_goal_distance_log_time = now
            elif localization_decision is not None and localization_decision.mode == "avoidance_only":
                metadata.update(
                    {
                        "task_mode": "point_goal_localization_lost_rule_avoidance",
                        "target_required": True,
                        "world_coordinate_required": True,
                        "goal_x_m": float(self.coordinate_goal[0]),
                        "goal_y_m": float(self.coordinate_goal[1]),
                        "point_goal_suspended": True,
                        "localization_ready": False,
                        "localization_mode": "avoidance_only",
                        "localization_tracking_state": None
                        if localization_status is None
                        else localization_status.get("tracking_state"),
                        "localization_loss_reason": localization_decision.reason,
                        "localization_loss_elapsed_sec": float(
                            localization_decision.loss_elapsed_sec
                        ),
                        "normal_speed_control": True,
                    }
                )
            metadata.update(published_command.to_dict())
            self._cmd_vel_pub.publish(twist_from_command(published_command))
            self._command_pose.set_command(published_command, time.monotonic())
            self._status_pub.publish(self.String(data=json.dumps(metadata, ensure_ascii=False)))
            if trace_this_frame:
                _trace(
                    "published command "
                    f"linear={published_command.linear_x_mps:.3f} "
                    f"angular={published_command.angular_z_rps:.3f} "
                    f"loop_sec={metadata['ros_loop_sec']:.3f}"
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
            image = ros_image_message_to_rgb_array(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard diffusion image decode failed: %s", exc)
            return
        with self._lock:
            self._image = image
            self._frame_id += 1

    def _camera_info_callback(self, message: Any) -> None:
        try:
            camera_info = camera_info_message_to_dict(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard diffusion CameraInfo decode failed: %s", exc)
            return
        with self._lock:
            self._camera_info = camera_info
        self.runtime.set_camera_info(camera_info)

    def _odometry_callback(self, message: Any) -> None:
        try:
            pose = odometry_message_to_pose(message)
        except Exception as exc:
            self.rospy.logwarn("OmniGuard diffusion odometry decode failed: %s", exc)
            return
        with self._lock:
            self._pose = pose

    def _snapshot(self) -> tuple[int, np.ndarray | None, dict[str, Any] | None, dict[str, float] | None]:
        with self._lock:
            image = self._image
            camera_info = None if self._camera_info is None else dict(self._camera_info)
            pose = None if self._pose is None else dict(self._pose)
            return self._frame_id, image, camera_info, pose

    def spin(self) -> None:
        rate = self.rospy.Rate(max(self.rate_hz, 1e-3))
        last_frame_id = -1
        while not self.rospy.is_shutdown():
            frame_id, image, camera_info, pose = self._snapshot()
            if image is None or frame_id == last_frame_id:
                rate.sleep()
                continue
            last_frame_id = frame_id
            start = time.perf_counter()
            try:
                self.runtime.set_camera_info(camera_info)
                self.runtime.append_observation(image, frame_id=frame_id)
                decision = self.runtime.step(pose=pose)
            except Exception as exc:
                self.rospy.logerr("OmniGuard diffusion policy failed: %s", exc)
                rate.sleep()
                continue
            metadata = decision.to_dict()
            metadata["ros_frame_id"] = int(frame_id)
            metadata["ros_loop_sec"] = float(time.perf_counter() - start)
            self._cmd_vel_pub.publish(twist_from_command(decision.command))
            self._status_pub.publish(self.String(data=json.dumps(metadata, ensure_ascii=False)))
            rate.sleep()
