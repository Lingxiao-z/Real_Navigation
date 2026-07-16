#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from real_navigation.core import DiffusionGuidanceRuntime, load_camera_info_json
from real_navigation.runtime_profiler import print_runtime_profile
from real_navigation.runtime_paths import configure_import_paths


def build_parser() -> argparse.ArgumentParser:
    root = configure_import_paths(Path(__file__).resolve())
    parser = argparse.ArgumentParser(
        description="Build OmniGuard ESDF risk map for diffusion guidance from one image."
    )
    parser.add_argument(
        "--config",
        default=str(root / "deployment" / "config" / "omniguard_navi_algorithm.yaml"),
        help="Path to omniguard_navi_algorithm.yaml.",
    )
    parser.add_argument("--device", default="auto", help="Torch device, e.g. auto/cuda/cuda:0/cpu.")
    parser.add_argument("--output-dir", default="", help="Optional debug/output directory.")
    parser.add_argument("--image", required=True, help="Offline RGB image path.")
    parser.add_argument("--camera-info-json", default="", help="Optional CameraInfo JSON.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    runtime = DiffusionGuidanceRuntime.from_config_path(
        args.config,
        device=args.device,
        output_dir=args.output_dir or None,
    )
    camera_info = load_camera_info_json(args.camera_info_json or None)
    summary = runtime.update_cost_map(args.image, camera_info=camera_info)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print_runtime_profile("ctrl_c")
        raise SystemExit(130)
