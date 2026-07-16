#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from real_navigation.core import RuleAvoidanceRuntime, load_camera_info_json
from real_navigation.ros_interface import Ros1RuleAvoidanceNode, RosTopicConfig
from real_navigation.runtime_profiler import print_runtime_profile
from real_navigation.runtime_paths import configure_import_paths


def _trace(message: str) -> None:
    print(f"[TRACE] run_rule_avoidance: {message}", flush=True)


def _first_debug_rule_overrides() -> dict[str, object]:
    return {
        "debug_save_first_esdf": True,
        "debug_save_first_rule": True,
        "visualization": {
            "first_esdf_debug": {
                "enabled": True,
            },
            "output": {
                "save_subplots": True,
            },
        },
    }


def _timestamped_output_dir(base_dir: str | Path) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return str(Path(base_dir).expanduser() / f"run_{timestamp}")


def build_parser() -> argparse.ArgumentParser:
    root = configure_import_paths(Path(__file__).resolve())
    parser = argparse.ArgumentParser(
        description="Run real_navigation OmniGuard target-free rule-based exploration."
    )
    parser.add_argument(
        "--config",
        default=str(root / "deployment" / "config" / "omniguard_algorithm.yaml"),
        help="Path to omniguard_algorithm.yaml.",
    )
    parser.add_argument("--device", default="auto", help="Torch device, e.g. auto/cuda/cuda:0/cpu.")
    parser.add_argument(
        "--output-dir",
        default="",
        help="Optional debug/output directory. With --save-first-debug this is treated as a run root.",
    )
    parser.add_argument(
        "--save-first-debug",
        "--offline-visualization",
        dest="save_first_debug",
        action="store_true",
        help=(
            "Save first-frame OmniGuard ESDF debug images. If --output-dir is omitted, "
            "outputs are written to <repo>/outputs."
        ),
    )
    parser.add_argument("--image", default="", help="Offline RGB image path. Omit when using --ros1.")
    parser.add_argument("--camera-info-json", default="", help="Optional CameraInfo JSON for offline mode.")
    parser.add_argument(
        "--explore-heading-deg",
        "--goal-heading-deg",
        dest="explore_heading_deg",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--explore-distance-m",
        "--goal-distance-m",
        dest="explore_distance_m",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--point-goal-active",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--ros1", action="store_true", help="Use ROS1 Image/CameraInfo input and cmd_vel output.")
    parser.add_argument("--node-name", default="omniguard_rule_avoidance", help="ROS1 node name.")
    parser.add_argument("--image-topic", default="/camera/color/image_raw", help="ROS1 sensor_msgs/Image topic.")
    parser.add_argument("--camera-info-topic", default="/camera/color/camera_info", help="ROS1 CameraInfo topic.")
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
    root = configure_import_paths(Path(__file__).resolve())
    output_dir = args.output_dir
    rule_overrides = None
    if args.save_first_debug:
        output_root = output_dir or str(root / "outputs")
        output_dir = _timestamped_output_dir(output_root)
        rule_overrides = _first_debug_rule_overrides()
        _trace(f"first-frame debug visualization enabled output_dir={output_dir}")
    _trace(
        "parsed args "
        f"ros1={args.ros1} config={args.config} device={args.device} "
        f"image_topic={args.image_topic} camera_info_topic={args.camera_info_topic}"
    )
    _trace("creating RuleAvoidanceRuntime")
    runtime = RuleAvoidanceRuntime.from_config_path(
        args.config,
        device=args.device,
        rule_overrides=rule_overrides,
        output_dir=output_dir or None,
    )
    _trace(f"RuleAvoidanceRuntime ready on device={runtime.device}")
    explore_heading_deg = (
        runtime.no_goal_heading_deg
        if args.explore_heading_deg is None
        else float(args.explore_heading_deg)
    )
    explore_distance_m = (
        runtime.no_goal_distance_m
        if args.explore_distance_m is None
        else float(args.explore_distance_m)
    )
    goal_heading_rad = math.radians(float(explore_heading_deg))

    if args.ros1:
        _trace(f"importing rospy and initializing ROS node name={args.node_name}")
        import rospy

        rospy.init_node(args.node_name, anonymous=True)
        _trace("ROS node initialized; creating subscribers and publishers")
        node = Ros1RuleAvoidanceNode(
            runtime=runtime,
            topics=RosTopicConfig(
                image=args.image_topic,
                camera_info=args.camera_info_topic,
                cmd_vel=args.cmd_vel_topic,
                status=args.status_topic,
            ),
            goal_heading_rad=goal_heading_rad,
            goal_distance_m=float(explore_distance_m),
            point_goal_active=bool(args.point_goal_active),
            rate_hz=float(args.rate_hz),
            status_publish_hz=float(args.status_hz),
        )
        _trace("ROS adapter ready; entering spin loop")
        node.spin()
        return 0

    if not args.image:
        raise SystemExit("Offline mode requires --image, or use --ros1 for ROS topic mode.")

    _trace(f"running offline image inference image={args.image}")
    camera_info = load_camera_info_json(args.camera_info_json or None)
    decision = runtime.compute(
        args.image,
        goal_heading_rad=goal_heading_rad,
        goal_distance_m=float(explore_distance_m),
        camera_info=camera_info,
        point_goal_active=bool(args.point_goal_active),
    )
    print(json.dumps(decision.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print_runtime_profile("ctrl_c")
        raise SystemExit(130)
