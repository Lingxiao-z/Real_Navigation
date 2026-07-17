from __future__ import annotations

import math
import sys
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
    LocalizationRecoveryGate,
    Ros1RuleAvoidanceNode,
    RosTopicConfig,
    clamp_velocity_command,
    localization_stop_reason,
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


class LocalizationHealthTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pose = {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "yaw_rad": 0.0}
        self.status = {
            "tracking_state": "Tracking",
            "pose_valid": True,
            "origin_initialized": True,
        }

    def test_tracking_inputs_are_accepted(self) -> None:
        reason = localization_stop_reason(
            pose=self.pose,
            pose_age_sec=0.1,
            status=self.status,
            status_age_sec=0.1,
            timeout_sec=1.0,
        )
        self.assertIsNone(reason)

    def test_missing_or_stale_inputs_stop(self) -> None:
        self.assertEqual(
            localization_stop_reason(
                pose=None,
                pose_age_sec=None,
                status=self.status,
                status_age_sec=0.1,
                timeout_sec=1.0,
            ),
            "waiting_for_stella_odometry",
        )
        self.assertEqual(
            localization_stop_reason(
                pose=self.pose,
                pose_age_sec=1.1,
                status=self.status,
                status_age_sec=0.1,
                timeout_sec=1.0,
            ),
            "stella_odometry_timeout",
        )

    def test_lost_tracking_stops(self) -> None:
        status = dict(self.status, tracking_state="Lost", pose_valid=False)
        self.assertEqual(
            localization_stop_reason(
                pose=self.pose,
                pose_age_sec=0.1,
                status=status,
                status_age_sec=0.1,
                timeout_sec=1.0,
            ),
            "stella_tracking_not_ready",
        )


class LocalizationRecoveryGateTest(unittest.TestCase):
    def test_initial_missing_localization_waits_without_degraded_motion(self) -> None:
        gate = LocalizationRecoveryGate(grace_sec=5.0, recovery_confirm_sec=0.5)
        decision = gate.update(
            localization_ready=False,
            now_sec=10.0,
            failure_reason="waiting_for_stella_odometry",
        )
        self.assertEqual(decision.mode, "waiting")

    def test_tracking_loss_enters_degraded_mode_then_stops(self) -> None:
        gate = LocalizationRecoveryGate(grace_sec=5.0, recovery_confirm_sec=0.5)
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=10.0, failure_reason=None).mode,
            "tracking",
        )
        degraded = gate.update(
            localization_ready=False,
            now_sec=11.0,
            failure_reason="stella_tracking_not_ready",
        )
        self.assertEqual(degraded.mode, "degraded")
        self.assertEqual(
            gate.update(
                localization_ready=False,
                now_sec=16.0,
                failure_reason="stella_odometry_timeout",
            ).mode,
            "stopped",
        )

    def test_zero_grace_stops_on_first_tracking_failure(self) -> None:
        gate = LocalizationRecoveryGate(grace_sec=0.0, recovery_confirm_sec=0.5)
        gate.update(localization_ready=True, now_sec=1.0, failure_reason=None)

        decision = gate.update(
            localization_ready=False,
            now_sec=2.0,
            failure_reason="stella_tracking_not_ready",
        )

        self.assertEqual(decision.mode, "stopped")

    def test_recovery_must_be_stable_before_point_goal_resumes(self) -> None:
        gate = LocalizationRecoveryGate(grace_sec=5.0, recovery_confirm_sec=0.5)
        gate.update(localization_ready=True, now_sec=1.0, failure_reason=None)
        gate.update(localization_ready=False, now_sec=2.0, failure_reason="lost")
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=3.0, failure_reason=None).mode,
            "degraded",
        )
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=3.6, failure_reason=None).mode,
            "tracking",
        )

    def test_recovery_after_safety_stop_remains_stopped_until_confirmed(self) -> None:
        gate = LocalizationRecoveryGate(grace_sec=5.0, recovery_confirm_sec=0.5)
        gate.update(localization_ready=True, now_sec=1.0, failure_reason=None)
        gate.update(localization_ready=False, now_sec=2.0, failure_reason="lost")
        self.assertEqual(
            gate.update(localization_ready=False, now_sec=7.0, failure_reason="lost").mode,
            "stopped",
        )
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=8.0, failure_reason=None).mode,
            "recovering",
        )
        self.assertEqual(
            gate.update(localization_ready=True, now_sec=8.6, failure_reason=None).mode,
            "tracking",
        )

    def test_degraded_velocity_is_limited(self) -> None:
        command = clamp_velocity_command(
            VelocityCommand(linear_x_mps=0.3, angular_z_rps=-0.4),
            max_linear_mps=0.08,
            max_angular_rps=0.15,
        )
        self.assertAlmostEqual(command.linear_x_mps, 0.08)
        self.assertAlmostEqual(command.angular_z_rps, -0.15)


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

    def Subscriber(self, topic: str, message_type: object, callback: object, queue_size: int):
        self.subscriber_topics.append(topic)
        return object()

    def Publisher(self, topic: str, message_type: object, queue_size: int) -> _FakePublisher:
        publisher = _FakePublisher(topic)
        self.publishers.append(publisher)
        return publisher

    def on_shutdown(self, callback: object) -> None:
        self.shutdown_callbacks.append(callback)


class _FakeTwist:
    pass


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


if __name__ == "__main__":
    unittest.main()
