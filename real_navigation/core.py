from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image as PILImage

from .runtime_profiler import profile_block
from .runtime_paths import configure_import_paths


DEFAULT_ACTION_STATS = {
    "min": np.array([-2.5, -4.0], dtype=np.float32),
    "max": np.array([5.0, 4.0], dtype=np.float32),
}


def _trace(message: str) -> None:
    print(f"[TRACE] real_navigation.core: {message}", flush=True)


@dataclass(frozen=True)
class VelocityCommand:
    linear_x_mps: float
    angular_z_rps: float

    def to_dict(self) -> dict[str, float]:
        return {
            "linear_x_mps": float(self.linear_x_mps),
            "angular_z_rps": float(self.angular_z_rps),
        }


@dataclass(frozen=True)
class AvoidanceDecision:
    command: VelocityCommand
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.metadata)
        payload.update(self.command.to_dict())
        return payload


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _as_pil_rgb(image: PILImage.Image | np.ndarray | str | Path) -> PILImage.Image:
    if isinstance(image, PILImage.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return PILImage.open(image).convert("RGB")
    array = np.asarray(image)
    if array.ndim == 2:
        return PILImage.fromarray(array.astype(np.uint8, copy=False), mode="L").convert("RGB")
    if array.ndim != 3 or array.shape[2] not in {3, 4}:
        raise ValueError(f"Expected image as HxW, HxWx3, or HxWx4 array, got {array.shape}")
    if array.shape[2] == 4:
        return PILImage.fromarray(array.astype(np.uint8, copy=False), mode="RGBA").convert("RGB")
    return PILImage.fromarray(array.astype(np.uint8, copy=False), mode="RGB")


def _resolve_device(device_name: str):
    import torch

    value = str(device_name or "auto").strip()
    if value and value != "auto":
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_runtime_config(config_path: str | Path) -> dict[str, Any]:
    configure_import_paths()
    from omniguard_esdf.config import load_yaml_config

    return load_yaml_config(Path(config_path).expanduser())


def default_config_path(name: str) -> Path:
    root = configure_import_paths()
    return root / "deployment" / "config" / name


class RuleAvoidanceRuntime:
    """Rule-based OmniGuard ESDF avoidance runtime.

    Inputs are RGB images plus optional camera_info dictionaries. Output is a
    differential-drive velocity command that can be published to cmd_vel.
    """

    def __init__(
        self,
        *,
        config: dict[str, Any],
        device: str = "auto",
        rule_overrides: dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        _trace("configuring import paths")
        configure_import_paths()
        _trace("importing deployment guide module")
        import guide

        _trace("resolving torch device")
        baseline_cfg = dict(config.get("baseline") or {})
        resolved_device = _resolve_device(device if device != "auto" else str(baseline_cfg.get("device", "auto")))
        self.device = resolved_device
        _trace(f"resolved device={self.device}")
        self.config = copy.deepcopy(config)
        rule_cfg = copy.deepcopy(self.config.get("omniguard_rule") or {})
        if rule_overrides:
            rule_cfg = _deep_merge(rule_cfg, rule_overrides)
        if output_dir is not None:
            rule_cfg["output_dir"] = str(Path(output_dir).expanduser())
        self.rule_cfg = rule_cfg
        self.no_goal_heading_deg = float(self.rule_cfg.get("no_goal_heading_deg", 0.0))
        self.no_goal_distance_m = float(self.rule_cfg.get("no_goal_distance_m", 999.0))
        _trace("constructing guide.RuleEsdfNavigator")
        self.navigator = guide.RuleEsdfNavigator(self.device, rule_cfgs=self.rule_cfg)
        _trace("guide.RuleEsdfNavigator ready")

    @classmethod
    def from_config_path(
        cls,
        config_path: str | Path | None = None,
        *,
        device: str = "auto",
        rule_overrides: dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> "RuleAvoidanceRuntime":
        path = Path(config_path).expanduser() if config_path else default_config_path("omniguard_algorithm.yaml")
        _trace(f"loading runtime config from {path}")
        return cls(
            config=load_runtime_config(path),
            device=device,
            rule_overrides=rule_overrides,
            output_dir=output_dir,
        )

    def set_camera_info(self, camera_info: dict[str, Any] | None) -> None:
        self.navigator.set_runtime_camera_info(camera_info)

    def compute(
        self,
        image: PILImage.Image | np.ndarray | str | Path,
        *,
        goal_heading_rad: float | None = None,
        goal_distance_m: float | None = None,
        camera_info: dict[str, Any] | None = None,
        point_goal_active: bool = False,
    ) -> AvoidanceDecision:
        resolved_goal_heading_rad = (
            np.deg2rad(self.no_goal_heading_deg)
            if goal_heading_rad is None
            else float(goal_heading_rad)
        )
        resolved_goal_distance_m = (
            self.no_goal_distance_m
            if goal_distance_m is None
            else float(goal_distance_m)
        )
        with profile_block("rule.navigator_compute_control"):
            decision = self.navigator.compute_control(
                image,
                goal_heading_rad=float(resolved_goal_heading_rad),
                goal_distance_m=float(resolved_goal_distance_m),
                camera_info=camera_info,
                point_goal_active=bool(point_goal_active),
            )
        command = VelocityCommand(
            linear_x_mps=float(decision["linear_velocity_mps"]),
            angular_z_rps=float(decision["angular_velocity_rps"]),
        )
        metadata = dict(decision)
        metadata["runtime"] = "rule_esdf"
        metadata["task_mode"] = "point_goal_extension" if point_goal_active else "target_free_rule_exploration"
        metadata["target_required"] = bool(point_goal_active)
        metadata["world_coordinate_required"] = bool(point_goal_active)
        if not point_goal_active:
            metadata.update(
                {
                    "goal_heading_rad": None,
                    "goal_heading_deg": None,
                    "goal_distance_m": None,
                    "goal_reached": False,
                    "goal_blocked": None,
                    "goal_visible": None,
                    "goal_trackable": None,
                    "goal_in_reachable_sector": None,
                    "align_goal_active": False,
                    "pano_goal_align_active": False,
                    "known_goal_align_active": False,
                }
            )
        return AvoidanceDecision(command=command, metadata=metadata)


class DiffusionGuidanceRuntime:
    """OmniGuard ESDF guidance runtime used by a diffusion navigation policy.

    This class owns the traversability model and the ESDF risk map. A downstream
    diffusion policy can call update_cost_map(...) once per image, then call
    gradient(...) during denoising.
    """

    def __init__(
        self,
        *,
        config: dict[str, Any],
        device: str = "auto",
        action_stats: dict[str, np.ndarray] | None = None,
        guidance_overrides: dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        configure_import_paths()
        import guide

        baseline_cfg = dict(config.get("baseline") or {})
        resolved_device = _resolve_device(device if device != "auto" else str(baseline_cfg.get("device", "auto")))
        self.device = resolved_device
        self.config = copy.deepcopy(config)
        guidance_cfg = copy.deepcopy(self.config.get("guidance") or {})
        if guidance_overrides:
            guidance_cfg = _deep_merge(guidance_cfg, guidance_overrides)
        if output_dir is not None:
            guidance_cfg["output_dir"] = str(Path(output_dir).expanduser())
        self.guidance_cfg = guidance_cfg
        self.action_stats = action_stats or DEFAULT_ACTION_STATS
        self.pathguide = guide.PathGuide(self.device, self.action_stats, guide_cfgs=self.guidance_cfg)

    @classmethod
    def from_config_path(
        cls,
        config_path: str | Path | None = None,
        *,
        device: str = "auto",
        action_stats: dict[str, np.ndarray] | None = None,
        guidance_overrides: dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> "DiffusionGuidanceRuntime":
        path = Path(config_path).expanduser() if config_path else default_config_path("omniguard_navi_algorithm.yaml")
        return cls(
            config=load_runtime_config(path),
            device=device,
            action_stats=action_stats,
            guidance_overrides=guidance_overrides,
            output_dir=output_dir,
        )

    def set_camera_info(self, camera_info: dict[str, Any] | None) -> None:
        self.pathguide.set_runtime_camera_info(camera_info)

    def update_cost_map(
        self,
        image: PILImage.Image | np.ndarray | str | Path,
        *,
        camera_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with profile_block("diffusion_guidance.update_cost_map"):
            self.pathguide.get_cost_map_via_esdf(_as_pil_rgb(image), camera_info=camera_info)
        risk_map = self.pathguide.latest_risk_map
        esdf_grid = self.pathguide.latest_esdf_grid_m
        return {
            "runtime": "diffusion_esdf_guidance",
            "risk_map_shape": None if risk_map is None else [int(v) for v in risk_map.shape],
            "risk_map_min": None if risk_map is None else float(np.nanmin(risk_map)),
            "risk_map_max": None if risk_map is None else float(np.nanmax(risk_map)),
            "risk_map_mean": None if risk_map is None else float(np.nanmean(risk_map)),
            "esdf_grid_shape": None if esdf_grid is None else [int(v) for v in esdf_grid.shape],
            "esdf_min_m": None if esdf_grid is None else float(np.nanmin(esdf_grid)),
            "esdf_max_m": None if esdf_grid is None else float(np.nanmax(esdf_grid)),
        }

    def gradient(self, trajs: Any, *, scale_factor: float | None = None):
        with profile_block("diffusion_guidance.gradient"):
            return self.pathguide.get_gradient(trajs, goal_pos=None, scale_factor=scale_factor)


def load_camera_info_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None or not str(path).strip():
        return None
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Camera info JSON root must be a mapping: {path}")
    return payload
