from __future__ import annotations

import math
import sys
import time
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from real_navigation.point_goal import (
    coordinate_goal_from_pose,
    resolve_optional_coordinate_goal,
)
from real_navigation.core import VelocityCommand
from real_navigation.ros_interface import (
    CommandIntegratedPose,
    LocalizationRecoveryGate,
    Ros1RuleAvoidanceNode,
    RosTopicConfig,
    localization_unavailable_reason,
)
from run_rule_avoidance import build_parser


class CoordinateGoalTest(unittest.TestCase):
    def test_forward_goal(self) -> None:
        state = coordinate_goal_from_pose(
            goal_x_m=20.0,
            goal_y_m=0.0,
            current_pose={"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0},
        )
        self.assertAlmostEqual(state["goal_distance_m"], 20.0)
        self.assertAlmostEqual(state["goal_heading_rad"], 0.0)

    def test_left_goal_converts_ros_yaw_to_controller_sign(self) -> None:
        state = coordinate_goal_from_pose(
            goal_x_m=0.0,
            goal_y_m=2.0,
            current_pose={"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0},
        )
        self.assertAlmostEqual(state["goal_bearing_ros_rad"], math.pi / 2.0)
        self.assertAlmostEqual(state["goal_heading_rad"], -math.pi / 2.0)

    def test_robot_yaw_is_removed_from_world_goal_heading(self) -> None:
        state = coordinate_goal_from_pose(
            goal_x_m=0.0,
            goal_y_m=4.0,
            current_pose={"x_m": 0.0, "y_m": 0.0, "yaw_rad": math.pi / 2.0},
        )
        self.assertAlmostEqual(state["goal_heading_rad"], 0.0)

    def test_goal_coordinates_must_be_supplied_as_a_pair(self) -> None:
        self.assertIsNone(resolve_optional_coordinate_goal(None, None))
        self.assertEqual(resolve_optional_coordinate_goal(20.0, 0.0), (20.0, 0.0))
        with self.assertRaises(ValueError):
            resolve_optional_coordinate_goal(20.0, None)

    def test_existing_command_defaults_to_target_free_mode(self) -> None:
        args = build_parser().parse_args(["--ros1"])
        self.assertIsNone(args.goal_x_m)
        self.assertIsNone(args.goal_y_m)
        self.assertFalse(args.point_goal_active)

    def test_cmd_vel_integrated_pose_source_is_explicit(self) -> None:
        args = build_parser().parse_args(
            [
                "--ros1",
                "--goal-x-m",
                "20",
                "--goal-y-m",
                "0",
                "--point-goal-pose-source",
                "cmd_vel_integrated",
                "--cmd-vel-integrated-linear-scale",
                "0.6",
                "--cmd-vel-integrated-angular-scale",
                "0.0",
            ]
        )
        self.assertEqual(args.point_goal_pose_source, "cmd_vel_integrated")
        self.assertAlmostEqual(args.cmd_vel_integrated_linear_scale, 0.6)
        self.assertAlmostEqual(args.cmd_vel_integrated_angular_scale, 0.0)


class CommandIntegratedPoseTest(unittest.TestCase):
    def test_straight_command_integrates_forward_distance(self) -> None:
        pose = CommandIntegratedPose()
        pose.set_command(VelocityCommand(linear_x_mps=0.4, angular_z_rps=0.0), 0.0)
        for step in range(1, 51):
            pose.update(step * 0.1)
        state = pose.as_pose()
        self.assertAlmostEqual(state["x_m"], 2.0, places=6)
        self.assertAlmostEqual(state["y_m"], 0.0, places=6)
        self.assertAlmostEqual(state["yaw_rad"], 0.0, places=6)

    def test_turning_command_integrates_yaw(self) -> None:
        pose = CommandIntegratedPose()
        pose.set_command(VelocityCommand(linear_x_mps=0.0, angular_z_rps=0.5), 0.0)
        pose.update(2.0, max_dt_sec=2.0)
        state = pose.as_pose()
        self.assertAlmostEqual(state["x_m"], 0.0, places=6)
        self.assertAlmostEqual(state["y_m"], 0.0, places=6)
        self.assertAlmostEqual(state["yaw_rad"], 1.0, places=6)

    def test_linear_scale_calibrates_estimated_physical_distance(self) -> None:
        pose = CommandIntegratedPose(linear_scale=0.6)
        pose.set_command(VelocityCommand(linear_x_mps=1.0, angular_z_rps=0.0), 0.0)
        pose.update(5.0, max_dt_sec=5.0)
        state = pose.as_pose()
        self.assertAlmostEqual(state["x_m"], 3.0, places=6)
        self.assertAlmostEqual(state["cmd_vel_integrated_linear_scale"], 0.6)


class LocalizationHealthTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pose = {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "yaw_rad": 0.0}
        self.status = {
            "tracking_state": "Tracking",
            "pose_valid": True,
            "origin_initialized": True,
        }

    def test_tracking_inputs_are_accepted(self) -> None:
        reason = localization_unavailable_reason(
            pose=self.pose,
            pose_age_sec=0.1,
            status=self.status,
            status_age_sec=0.1,
            timeout_sec=1.0,
        )
        self.assertIsNone(reason)

    def test_missing_or_stale_inputs_are_unavailable(self) -> None:
        self.assertEqual(
            localization_unavailable_reason(
                pose=None,
                pose_age_sec=None,
                status=self.status,
                status_age_sec=0.1,
                timeout_sec=1.0,
            ),
            "waiting_for_stella_odometry",
        )
        self.assertEqual(
            localization_unavailable_reason(
                pose=self.pose,
                pose_age_sec=1.1,
                status=self.status,
                status_age_sec=0.1,
                timeout_sec=1.0,
            ),
            "stella_odometry_timeout",
        )

    def test_lost_tracking_is_unavailable(self) -> None:
        status = dict(self.status, tracking_state="Lost", pose_valid=False)
        self.assertEqual(
            localization_unavailable_reason(
                pose=self.pose,
                pose_age_sec=0.1,
                status=status,
                status_age_sec=0.1,
                timeout_sec=1.0,
            ),
            "stella_tracking_not_ready",
        )

    def test_explicit_wheel_fallback_is_accepted_during_visual_loss(self) -> None:
        status = dict(
            self.status,
            tracking_state="Lost",
            pose_valid=True,
            navigation_mode="wheel_odometry_fallback",
        )
        self.assertIsNone(
            localization_unavailable_reason(
                pose=self.pose,
                pose_age_sec=0.1,
                status=status,
                status_age_sec=0.1,
                timeout_sec=1.0,
            )
        )


class LocalizationRecoveryGateTest(unittest.TestCase):
    def test_initial_missing_localization_keeps_normal_avoidance_active(self) -> None:
        gate = LocalizationRecoveryGate(recovery_confirm_sec=0.5)
        decision = gate.update(
            localization_ready=False,
            now_sec=10.0,
            failure_reason="waiting_for_stella_odometry",
        )
        self.assertEqual(decision.mode, "avoidance_only")

    def test_tracking_loss_keeps_avoidance_active_without_time_limit(self) -> None:
        gate = LocalizationRecoveryGate(recovery_confirm_sec=0.5)
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=10.0, failure_reason=None).mode,
            "tracking",
        )
        lost = gate.update(
            localization_ready=False,
            now_sec=11.0,
            failure_reason="stella_tracking_not_ready",
        )
        self.assertEqual(lost.mode, "avoidance_only")
        self.assertEqual(
            gate.update(
                localization_ready=False,
                now_sec=1016.0,
                failure_reason="stella_odometry_timeout",
            ).mode,
            "avoidance_only",
        )

    def test_recovery_must_be_stable_before_point_goal_resumes(self) -> None:
        gate = LocalizationRecoveryGate(recovery_confirm_sec=0.5)
        gate.update(localization_ready=True, now_sec=1.0, failure_reason=None)
        gate.update(localization_ready=False, now_sec=2.0, failure_reason="lost")
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=3.0, failure_reason=None).mode,
            "avoidance_only",
        )
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=3.6, failure_reason=None).mode,
            "tracking",
        )

class _FakePublisher:
    def __init__(self, topic: str) -> None:
        self.topic = topic
        self.messages: list[object] = []

    def publish(self, message: object) -> None:
        self.messages.append(message)


class _FakeRospy(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("rospy")
        self.subscriber_topics: list[str] = []
        self.publishers: list[_FakePublisher] = []
        self.shutdown_callbacks: list[object] = []
        self.shutdown_checks = 0

    def Subscriber(self, topic: str, message_type: object, callback: object, queue_size: int):
        self.subscriber_topics.append(topic)
        return object()

    def Publisher(self, topic: str, message_type: object, queue_size: int) -> _FakePublisher:
        publisher = _FakePublisher(topic)
        self.publishers.append(publisher)
        return publisher

    def on_shutdown(self, callback: object) -> None:
        self.shutdown_callbacks.append(callback)

    def Rate(self, rate_hz: float):
        return types.SimpleNamespace(sleep=lambda: None)

    def is_shutdown(self) -> bool:
        self.shutdown_checks += 1
        return self.shutdown_checks > 1


class _FakeTwist:
    def __init__(self) -> None:
        self.linear = types.SimpleNamespace(x=0.0)
        self.angular = types.SimpleNamespace(z=0.0)


class _FakeString:
    def __init__(self, data: str = "") -> None:
        self.data = data


@contextmanager
def fake_ros_modules():
    rospy = _FakeRospy()
    geometry_msgs = types.ModuleType("geometry_msgs")
    geometry_msgs_msg = types.ModuleType("geometry_msgs.msg")
    geometry_msgs_msg.Twist = _FakeTwist
    sensor_msgs = types.ModuleType("sensor_msgs")
    sensor_msgs_msg = types.ModuleType("sensor_msgs.msg")
    sensor_msgs_msg.CameraInfo = type("CameraInfo", (), {})
    sensor_msgs_msg.Image = type("Image", (), {})
    std_msgs = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")
    std_msgs_msg.String = _FakeString
    std_msgs_msg.Float64 = _FakeString
    nav_msgs = types.ModuleType("nav_msgs")
    nav_msgs_msg = types.ModuleType("nav_msgs.msg")
    nav_msgs_msg.Odometry = type("Odometry", (), {})
    modules = {
        "rospy": rospy,
        "geometry_msgs": geometry_msgs,
        "geometry_msgs.msg": geometry_msgs_msg,
        "sensor_msgs": sensor_msgs,
        "sensor_msgs.msg": sensor_msgs_msg,
        "std_msgs": std_msgs,
        "std_msgs.msg": std_msgs_msg,
        "nav_msgs": nav_msgs,
        "nav_msgs.msg": nav_msgs_msg,
    }
    with patch.dict(sys.modules, modules):
        yield rospy


class RosSubscriptionSwitchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.topics = RosTopicConfig(
            image="/image",
            camera_info="/camera_info",
            odometry="/stella_vslam/odom",
            cmd_vel="/cmd_vel",
            status="/omniguard/status",
            localization_status="/stella_vslam/status",
            point_goal_distance="/omniguard/point_goal_distance",
        )

    def test_target_free_mode_does_not_subscribe_to_stella(self) -> None:
        with fake_ros_modules() as rospy:
            node = Ros1RuleAvoidanceNode(runtime=object(), topics=self.topics)
        self.assertEqual(rospy.subscriber_topics, ["/image", "/camera_info"])
        self.assertIsNone(node._odom_sub)
        self.assertIsNone(node._localization_status_sub)

    def test_coordinate_mode_subscribes_to_stella(self) -> None:
        with fake_ros_modules() as rospy:
            node = Ros1RuleAvoidanceNode(
                runtime=object(),
                topics=self.topics,
                goal_x_m=20.0,
                goal_y_m=0.0,
            )
        self.assertEqual(
            rospy.subscriber_topics,
            ["/image", "/camera_info", "/stella_vslam/odom", "/stella_vslam/status"],
        )
        self.assertIsNotNone(node._odom_sub)
        self.assertIsNotNone(node._localization_status_sub)

    def test_cmd_vel_integrated_coordinate_mode_does_not_subscribe_to_stella(self) -> None:
        with fake_ros_modules() as rospy:
            node = Ros1RuleAvoidanceNode(
                runtime=object(),
                topics=self.topics,
                goal_x_m=20.0,
                goal_y_m=0.0,
                point_goal_pose_source="cmd_vel_integrated",
                cmd_vel_integrated_linear_scale=0.6,
                cmd_vel_integrated_angular_scale=0.0,
            )
        self.assertEqual(rospy.subscriber_topics, ["/image", "/camera_info"])
        self.assertIsNone(node._odom_sub)
        self.assertIsNone(node._localization_status_sub)
        self.assertIsNotNone(node._goal_distance_pub)
        self.assertAlmostEqual(node._command_pose.linear_scale, 0.6)
        self.assertAlmostEqual(node._command_pose.angular_scale, 0.0)

    def test_tracking_loss_publishes_unmodified_normal_speed_command(self) -> None:
        class Runtime:
            def __init__(self) -> None:
                self.point_goal_active: bool | None = None

            def compute(self, image: object, **kwargs: object):
                self.point_goal_active = bool(kwargs["point_goal_active"])
                command = VelocityCommand(linear_x_mps=0.4, angular_z_rps=0.3)
                return types.SimpleNamespace(command=command, to_dict=command.to_dict)

        runtime = Runtime()
        with fake_ros_modules():
            node = Ros1RuleAvoidanceNode(
                runtime=runtime,
                topics=self.topics,
                goal_x_m=20.0,
                goal_y_m=0.0,
            )
            now = time.monotonic()
            node._localization_recovery_gate.update(
                localization_ready=True,
                now_sec=now,
                failure_reason=None,
            )
            node._image = object()
            node._frame_id = 1
            node._pose = {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "yaw_rad": 0.0}
            node._pose_received_at = now
            node._localization_status = {
                "tracking_state": "Lost",
                "pose_valid": False,
                "origin_initialized": True,
            }
            node._localization_status_received_at = now

            node.spin()

        command = node._cmd_vel_pub.messages[-1]
        self.assertFalse(runtime.point_goal_active)
        self.assertAlmostEqual(command.linear.x, 0.4)
        self.assertAlmostEqual(command.angular.z, 0.3)
        self.assertEqual(node._goal_distance_pub.messages, [])

    def test_tracking_publishes_remaining_goal_distance(self) -> None:
        class Runtime:
            def compute(self, image: object, **kwargs: object):
                command = VelocityCommand(linear_x_mps=0.4, angular_z_rps=0.0)
                return types.SimpleNamespace(command=command, to_dict=command.to_dict)

        with fake_ros_modules():
            node = Ros1RuleAvoidanceNode(
                runtime=Runtime(),
                topics=self.topics,
                goal_x_m=20.0,
                goal_y_m=0.0,
            )
            now = time.monotonic()
            node._image = object()
            node._frame_id = 1
            node._pose = {"x_m": 5.0, "y_m": 0.0, "z_m": 0.0, "yaw_rad": 0.0}
            node._pose_received_at = now
            node._localization_status = {
                "tracking_state": "Tracking",
                "pose_valid": True,
                "origin_initialized": True,
            }
            node._localization_status_received_at = now

            node.spin()

        distance = node._goal_distance_pub.messages[-1]
        self.assertAlmostEqual(distance.data, 15.0)

    def test_cmd_vel_integrated_mode_publishes_remaining_goal_distance(self) -> None:
        class Runtime:
            def __init__(self) -> None:
                self.point_goal_active: bool | None = None

            def compute(self, image: object, **kwargs: object):
                self.point_goal_active = bool(kwargs["point_goal_active"])
                command = VelocityCommand(linear_x_mps=0.4, angular_z_rps=0.0)
                return types.SimpleNamespace(command=command, to_dict=command.to_dict)

        runtime = Runtime()
        with fake_ros_modules():
            node = Ros1RuleAvoidanceNode(
                runtime=runtime,
                topics=self.topics,
                goal_x_m=20.0,
                goal_y_m=0.0,
                point_goal_pose_source="cmd_vel_integrated",
            )
            node._image = object()
            node._frame_id = 1
            node.spin()

        self.assertTrue(runtime.point_goal_active)
        distance = node._goal_distance_pub.messages[-1]
        self.assertAlmostEqual(distance.data, 20.0)

    def test_wheel_fallback_keeps_point_goal_active(self) -> None:
        class Runtime:
            def __init__(self) -> None:
                self.point_goal_active: bool | None = None

            def compute(self, image: object, **kwargs: object):
                self.point_goal_active = bool(kwargs["point_goal_active"])
                command = VelocityCommand(linear_x_mps=0.4, angular_z_rps=0.0)
                return types.SimpleNamespace(command=command, to_dict=command.to_dict)

        runtime = Runtime()
        with fake_ros_modules():
            node = Ros1RuleAvoidanceNode(
                runtime=runtime,
                topics=self.topics,
                goal_x_m=20.0,
                goal_y_m=0.0,
            )
            now = time.monotonic()
            node._image = object()
            node._frame_id = 1
            node._pose = {"x_m": 5.0, "y_m": 0.0, "z_m": 0.0, "yaw_rad": 0.0}
            node._pose_received_at = now
            node._localization_status = {
                "tracking_state": "Lost",
                "pose_valid": True,
                "origin_initialized": True,
                "navigation_mode": "wheel_odometry_fallback",
            }
            node._localization_status_received_at = now

            node.spin()

        self.assertTrue(runtime.point_goal_active)
        distance = node._goal_distance_pub.messages[-1]
        self.assertAlmostEqual(distance.data, 15.0)


if __name__ == "__main__":
    unittest.main()
