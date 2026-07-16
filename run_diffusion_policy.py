#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from real_navigation.diffusion_policy_runtime import DiffusionNavigationRuntime
from real_navigation.ros_interface import Ros1DiffusionPolicyNode, RosTopicConfig
from real_navigation.runtime_profiler import print_runtime_profile
from real_navigation.runtime_paths import configure_import_paths


def build_parser() -> argparse.ArgumentParser:
    root = configure_import_paths(Path(__file__).resolve())
    parser = argparse.ArgumentParser(
        description="Run real_navigation OmniGuard target-free diffusion exploration with ROS1 topics."
    )
    parser.add_argument(
        "--config",
        default=str(root / "deployment" / "config" / "omniguard_navi_algorithm.yaml"),
        help="Path to omniguard_navi_algorithm.yaml.",
    )
    parser.add_argument("--device", default="auto", help="Torch device, e.g. auto/cuda/cuda:0/cpu.")
    parser.add_argument("--output-dir", default="", help="Optional debug/output directory.")
    parser.add_argument("--ros1", action="store_true", help="Use ROS1 Image/CameraInfo input and cmd_vel output.")
    parser.add_argument("--node-name", default="omniguard_diffusion_policy", help="ROS1 node name.")
    parser.add_argument("--image-topic", default="/camera/color/image_raw", help="ROS1 sensor_msgs/Image topic.")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info", help="ROS1 CameraInfo topic.")
    parser.add_argument("--odom-topic", default="/odom", help=argparse.SUPPRESS)
    parser.add_argument(
        "--use-odom",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--no-odom", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cmd-vel-topic", default="/cmd_vel", help="ROS1 geometry_msgs/Twist output topic.")
    parser.add_argument("--status-topic", default="/omniguard/status", help="ROS1 JSON status output topic.")
    parser.add_argument("--rate-hz", type=float, default=10.0, help="ROS1 control loop rate.")
    parser.add_argument(
        "--status-hz",
        type=float,
        default=2.0,
        help="ROS1 status JSON publish rate. Use 0 to disable status output; cmd_vel still publishes every loop.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.ros1:
        raise SystemExit("run_diffusion_policy.py currently exposes the full policy through --ros1.")

    import rospy

    rospy.init_node(args.node_name, anonymous=True)
    runtime = DiffusionNavigationRuntime.from_config_path(
        args.config,
        device=args.device,
        output_dir=args.output_dir or None,
    )
    subscribe_odometry = bool(args.use_odom or runtime.is_point_goal) and not bool(args.no_odom)
    node = Ros1DiffusionPolicyNode(
        runtime=runtime,
        topics=RosTopicConfig(
            image=args.image_topic,
            camera_info=args.camera_info_topic,
            odometry=args.odom_topic,
            cmd_vel=args.cmd_vel_topic,
            status=args.status_topic,
        ),
        rate_hz=float(args.rate_hz),
        subscribe_odometry=subscribe_odometry,
        status_publish_hz=float(args.status_hz),
    )
    node.spin()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print_runtime_profile("ctrl_c")
        raise SystemExit(130)
