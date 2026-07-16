from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image as PILImage

from omniguard_esdf.config import load_yaml_config
from omniguard_esdf.controllers.polar_esdf_controller import PolarEsdfController
from omniguard_esdf.controllers.radar import analyze_radar
from omniguard_esdf.models.inference import TraversabilityInference
from omniguard_esdf.visualization.first_esdf_debug import save_first_esdf_debug_panel
from omniguard_esdf.visualization.rule_avoidance_debug import save_rule_avoidance_debug_panel
from omniguard_esdf.visualization.snapshot_visualization import (
    apply_visualization_runtime_overrides,
    load_visualization_chain_config,
)
from real_navigation.runtime_profiler import profile_block


def _trace(message: str) -> None:
    print(f"[TRACE] deployment.guide: {message}", flush=True)


def from_numpy(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).float()


def _image_to_rgb_array(img) -> np.ndarray:
    if isinstance(img, np.ndarray):
        array = np.asarray(img)
        if array.ndim == 2:
            return cv2.cvtColor(array.astype(np.uint8, copy=False), cv2.COLOR_GRAY2RGB)
        if array.ndim != 3 or array.shape[2] not in {3, 4}:
            raise ValueError(f"Expected image as HxW, HxWx3, or HxWx4 array, got {array.shape}")
        if array.shape[2] == 4:
            array = array[:, :, :3]
        return np.ascontiguousarray(array.astype(np.uint8, copy=False))
    if isinstance(img, (str, Path)):
        return np.array(PILImage.open(img).convert("RGB"), copy=True)
    if isinstance(img, PILImage.Image):
        return np.array(img.convert("RGB"), copy=True)
    if hasattr(img, "convert"):
        return np.array(img.convert("RGB"), copy=True)
    raise TypeError(f"Unsupported image type: {type(img)!r}")


def _rgb_to_bgr(frame_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)


def _config_section(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key, {})
    return value if isinstance(value, dict) else {}


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_visualization_config(config_path: str | Path | None, owner_cfgs: dict[str, Any]) -> dict[str, Any]:
    visualization_config = load_visualization_chain_config(config_path)
    visualization_overrides = owner_cfgs.get("visualization")
    if isinstance(visualization_overrides, dict):
        visualization_config = _deep_merge(visualization_config, visualization_overrides)
    return visualization_config


def _build_navigation_config(
    runtime_config: dict[str, Any],
    navigation_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    controllers_cfg = runtime_config.setdefault("controllers", {})
    esdf_cfg = copy.deepcopy(controllers_cfg.get("esdf") or {})
    if not isinstance(esdf_cfg, dict):
        esdf_cfg = {}

    navigation_cfg = copy.deepcopy(controllers_cfg.get("navigation") or {})
    if not isinstance(navigation_cfg, dict):
        navigation_cfg = {}

    polar_cfg = {}
    if isinstance(navigation_cfg.get("polar_esdf"), dict):
        polar_cfg = copy.deepcopy(navigation_cfg["polar_esdf"])
    polar_cfg = _deep_merge(esdf_cfg, polar_cfg)

    if isinstance(navigation_overrides, dict):
        overrides = copy.deepcopy(navigation_overrides)
        if "rule" in overrides:
            navigation_cfg["rule"] = overrides["rule"]
        if isinstance(overrides.get("polar_esdf"), dict):
            polar_cfg = _deep_merge(polar_cfg, overrides["polar_esdf"])
        for key, value in overrides.items():
            if key in {"rule", "polar_esdf"}:
                continue
            if isinstance(value, dict) and isinstance(navigation_cfg.get(key), dict):
                navigation_cfg[key] = _deep_merge(navigation_cfg[key], value)
            else:
                navigation_cfg[key] = copy.deepcopy(value)

    navigation_cfg.setdefault("rule", "polar_esdf")
    navigation_cfg["polar_esdf"] = polar_cfg
    controllers_cfg["navigation"] = navigation_cfg
    return navigation_cfg


class _EsdfGridMapper:
    def __init__(self, *, x_min_m: float, x_max_m: float, y_min_m: float, y_max_m: float) -> None:
        self.x_min_m = float(x_min_m)
        self.x_max_m = float(x_max_m)
        self.y_min_m = float(y_min_m)
        self.y_max_m = float(y_max_m)

    def pos_to_normalized(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = points[..., 0]
        y = points[..., 1]
        valid = (
            (x >= self.x_min_m)
            & (x < self.x_max_m)
            & (y >= self.y_min_m)
            & (y < self.y_max_m)
        )
        x_norm = 2.0 * (x - self.x_min_m) / max(self.x_max_m - self.x_min_m, 1e-6) - 1.0
        y_norm = 2.0 * (y - self.y_min_m) / max(self.y_max_m - self.y_min_m, 1e-6) - 1.0
        grid = torch.stack(
            [
                torch.clamp(x_norm, -1.0, 1.0),
                torch.clamp(y_norm, -1.0, 1.0),
            ],
            dim=-1,
        )
        return grid, valid


class PathGuide:
    def __init__(self, device, ACTION_STATS, guide_cfgs=None):
        self.device = device
        self.guide_cfgs = dict(guide_cfgs or {})
        self.mse_loss = nn.MSELoss(reduction="mean")
        self.l1_loss = nn.L1Loss(reduction="mean")
        self.delta_min = from_numpy(ACTION_STATS["min"]).to(self.device)
        self.delta_max = from_numpy(ACTION_STATS["max"]).to(self.device)

        self.runtime_config = self._load_runtime_config(self.guide_cfgs)
        self.runtime_config["model"]["device"] = str(self.device)
        self.visualization_config = _load_visualization_config(
            self.guide_cfgs.get("visualization_config_path"),
            self.guide_cfgs,
        )
        apply_visualization_runtime_overrides(self.runtime_config, self.visualization_config)
        _build_navigation_config(
            self.runtime_config,
            self.guide_cfgs.get("navigation") if isinstance(self.guide_cfgs.get("navigation"), dict) else None,
        )
        apply_visualization_runtime_overrides(self.runtime_config, self.visualization_config)
        self.inference = TraversabilityInference(self.runtime_config)
        self.controller = PolarEsdfController(self.runtime_config["controllers"]["navigation"])
        guidance_runtime_cfg = dict(self.runtime_config.get("guidance") or {})
        loss_cfg = _config_section(guidance_runtime_cfg, "loss")
        robot_cfg = _config_section(guidance_runtime_cfg, "robot")
        risk_map_cfg = _config_section(guidance_runtime_cfg, "risk_map")

        self.goal_loss_scale = float(loss_cfg.get("goal_scale", guidance_runtime_cfg.get("goal_loss_scale", 0.05)))
        self.collision_cost_scale = float(
            loss_cfg.get(
                "collision_scale",
                guidance_runtime_cfg.get(
                    "collision_cost_scale",
                    guidance_runtime_cfg.get("collision_loss_scale", 0.03),
                ),
            )
        )
        self.trajectory_scale_power = float(
            loss_cfg.get("trajectory_scale_power", guidance_runtime_cfg.get("trajectory_scale_power", 1.0))
        )
        self.robot_width = float(robot_cfg.get("width_m", guidance_runtime_cfg.get("robot_width", 0.6)))
        self.risk_map_power = float(risk_map_cfg.get("power", guidance_runtime_cfg.get("risk_map_power", 1.0)))
        self.debug_goal_heading_deg = float(guidance_runtime_cfg.get("debug_goal_heading_deg", 0.0))
        self.debug_goal_distance_m = float(guidance_runtime_cfg.get("debug_goal_distance_m", 999.0))
        self.debug_save_first_esdf = bool(
            self.guide_cfgs.get(
                "debug_save_first_esdf",
                self.guide_cfgs.get(
                    "debug_save_first_tsdf",
                    guidance_runtime_cfg.get("save_first_debug", True),
                ),
            )
        )
        debug_output_root = str(self.guide_cfgs.get("output_dir", "")).strip()
        debug_dirname = str(self.guide_cfgs.get("debug_dirname", "guidance_debug")).strip() or "guidance_debug"
        self.debug_dir = None
        if debug_output_root:
            self.debug_dir = Path(debug_output_root).expanduser() / debug_dirname
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            camera_cfg = self.runtime_config.setdefault("model", {}).setdefault("camera", {})
            if not str(camera_cfg.get("rays_cache_dir") or "").strip():
                camera_cfg["rays_cache_dir"] = str(Path(debug_output_root).expanduser() / "runtime_camera_rays")
            depth_cfg = self.runtime_config.setdefault("visualization", {}).setdefault("depth", {})
            if not str(depth_cfg.get("cache_dir") or "").strip():
                depth_cfg["cache_dir"] = str(Path(debug_output_root).expanduser() / "runtime_depth")
        self.debug_panel_width = int(self.guide_cfgs.get("panel_width", guidance_runtime_cfg.get("panel_width", 1600)))
        self.debug_panel_height = int(self.guide_cfgs.get("panel_height", guidance_runtime_cfg.get("panel_height", 1200)))
        self.debug_subplot_width = int(self.guide_cfgs.get("subplot_width", guidance_runtime_cfg.get("subplot_width", 960)))
        self.debug_subplot_height = int(self.guide_cfgs.get("subplot_height", guidance_runtime_cfg.get("subplot_height", 720)))
        self._first_esdf_debug_saved = False

        self.grid_mapper: _EsdfGridMapper | None = None
        self.cost_map: torch.Tensor | None = None
        self.latest_esdf_grid_m: np.ndarray | None = None
        self.latest_risk_map: np.ndarray | None = None
        self.latest_model_output: Any | None = None
        self.latest_camera_info: dict[str, Any] | None = None

    def _default_config_path(self) -> Path:
        return Path(__file__).resolve().parents[1] / "config" / "esdf_guidance.yaml"

    def _load_runtime_config(self, guide_cfgs: dict[str, Any]) -> dict[str, Any]:
        config_path = Path(
            str(
                guide_cfgs.get("esdf_config_path")
                or guide_cfgs.get("config_path")
                or self._default_config_path()
            )
        ).expanduser().resolve()
        config = load_yaml_config(config_path)
        overrides: dict[str, Any] = {}
        traversability_checkpoint = guide_cfgs.get("traversability_checkpoint")
        if traversability_checkpoint:
            overrides.setdefault("model", {})["checkpoint_path"] = str(Path(str(traversability_checkpoint)).expanduser())
        guidance_overrides = {
            key: value
            for key, value in guide_cfgs.items()
            if key
            not in {
                "esdf_config_path",
                "config_path",
                "traversability_checkpoint",
                "guidance",
                "esdf",
                "navigation",
            }
        }
        if isinstance(guide_cfgs.get("guidance"), dict):
            guidance_overrides.update(dict(guide_cfgs["guidance"]))
        if guidance_overrides:
            overrides["guidance"] = guidance_overrides
        if isinstance(guide_cfgs.get("esdf"), dict):
            overrides.setdefault("controllers", {})["esdf"] = dict(guide_cfgs["esdf"])
        if isinstance(guide_cfgs.get("navigation"), dict):
            overrides.setdefault("controllers", {})["navigation"] = dict(guide_cfgs["navigation"])
        return _deep_merge(config, overrides)

    def _norm_delta_to_ori_trajs(self, trajs):
        delta_tmp = (trajs + 1) / 2
        delta_ori = delta_tmp * (self.delta_max - self.delta_min) + self.delta_min
        return delta_ori.cumsum(dim=1)

    def goal_cost(self, trajs, goal, scale_factor=None):
        trajs_ori = self._norm_delta_to_ori_trajs(trajs)
        if scale_factor is not None:
            trajs_ori *= scale_factor
        trajs_end_positions = trajs_ori[:, -1, :]
        distances = torch.norm(goal - trajs_end_positions, dim=1)
        loss = self.goal_loss_scale * torch.sum(distances)
        if trajs.grad is not None:
            trajs.grad.zero_()
        loss.backward()
        return trajs.grad

    def generate_scale(self, n):
        return torch.linspace(0, 1, steps=n, device=self.device) ** self.trajectory_scale_power

    def add_robot_dim(self, world_ps):
        tangent = world_ps[:, 1:, 0:2] - world_ps[:, :-1, 0:2]
        tangent = tangent / torch.clamp(torch.norm(tangent, dim=2, keepdim=True), min=1e-6)
        normals = tangent[:, :, [1, 0]] * torch.tensor([-1, 1], dtype=torch.float32, device=world_ps.device)
        world_ps_inflated = torch.vstack([world_ps[:, :-1, :]] * 3)
        world_ps_inflated[:, :, 0:2] = torch.vstack(
            [
                world_ps[:, :-1, 0:2] + normals * self.robot_width / 2,
                world_ps[:, :-1, 0:2],
                world_ps[:, :-1, 0:2] - normals * self.robot_width / 2,
            ]
        )
        return world_ps_inflated

    def _frame_to_rgb(self, img) -> np.ndarray:
        return _image_to_rgb_array(img)

    def _frame_to_bgr(self, img) -> np.ndarray:
        return _rgb_to_bgr(self._frame_to_rgb(img))

    def _build_guidance_risk_map(self, esdf_grid_m: np.ndarray, occupancy_grid: np.ndarray) -> np.ndarray:
        esdf_max_dist = float(self.controller.rule_config["esdf_max_dist"])
        risk = 1.0 - np.clip(esdf_grid_m / max(esdf_max_dist, 1e-6), 0.0, 1.0)
        if self.risk_map_power != 1.0:
            risk = np.power(risk, self.risk_map_power, dtype=np.float32)
        occupied_mask = occupancy_grid == 1
        unknown_mask = occupancy_grid == -1
        risk[occupied_mask] = 1.0
        risk[unknown_mask] = np.maximum(risk[unknown_mask], 0.85)
        return risk.astype(np.float32)

    def set_runtime_camera_info(self, camera_info: dict[str, Any] | None) -> None:
        self.latest_camera_info = None if camera_info is None else dict(camera_info)
        self.inference.set_runtime_camera_info(camera_info)

    def get_cost_map_via_esdf(self, img, camera_info: dict[str, Any] | None = None) -> None:
        if camera_info is not None:
            self.set_runtime_camera_info(camera_info)
        with profile_block("guidance.frame_to_rgb"):
            frame_rgb = self._frame_to_rgb(img)
        with profile_block("guidance.traversability_inference"):
            output = self.inference.run(frame_rgb, color_format="rgb")
        self.latest_model_output = output
        goal_heading_rad = np.deg2rad(self.debug_goal_heading_deg)
        with profile_block("guidance.radar_analysis"):
            radar_state = analyze_radar(
                effective_distance_m=output.effective_distance_m,
                raw_distance_m=output.raw_distance_m,
                exist_probability=output.exist_probability,
                config=self.runtime_config,
                goal_angle_rad=float(goal_heading_rad),
            )
        with profile_block("guidance.local_geometry"):
            geometry = self.controller.build_local_geometry(
                radar_state,
                observed_angle_mask=getattr(output, "observed_angle_mask", None),
            )

        with profile_block("guidance.risk_map_build"):
            risk_map = self._build_guidance_risk_map(
                esdf_grid_m=geometry.esdf_grid_m,
                occupancy_grid=geometry.occupancy.occupancy_grid,
            )
        self.grid_mapper = _EsdfGridMapper(
            x_min_m=geometry.occupancy.grid_spec.x_min_m,
            x_max_m=geometry.occupancy.grid_spec.x_max_m,
            y_min_m=geometry.occupancy.grid_spec.y_min_m,
            y_max_m=geometry.occupancy.grid_spec.y_max_m,
        )
        self.latest_esdf_grid_m = geometry.esdf_grid_m.copy()
        self.latest_risk_map = risk_map.copy()
        with profile_block("guidance.cost_map_tensor"):
            self.cost_map = torch.tensor(risk_map, dtype=torch.float32, device=self.device, requires_grad=False)

        if not self._first_esdf_debug_saved and self.debug_save_first_esdf and self.debug_dir is not None:
            with profile_block("guidance.first_debug_save"):
                self._save_first_esdf_debug(
                    frame_bgr=_rgb_to_bgr(frame_rgb),
                    output=output,
                    geometry=geometry,
                )

    def _save_first_esdf_debug(
        self,
        *,
        frame_bgr: np.ndarray,
        output: Any,
        geometry: Any,
    ) -> None:
        save_first_esdf_debug_panel(
            path=self.debug_dir / "first_esdf_debug.png",
            frame_bgr=frame_bgr,
            output=output,
            config=self.runtime_config,
            grid_spec=geometry.occupancy.grid_spec,
            occupancy_grid=geometry.occupancy.occupancy_grid,
            esdf_grid_m=geometry.esdf_grid_m,
            camera_info=self.latest_camera_info,
        )
        self._first_esdf_debug_saved = True

    def collision_cost(self, trajs, scale_factor=None):
        if self.cost_map is None or self.grid_mapper is None:
            return torch.zeros_like(trajs), None
        trajs_ori = self._norm_delta_to_ori_trajs(trajs)
        trajs_ori = self.add_robot_dim(trajs_ori)
        if scale_factor is not None:
            trajs_ori *= scale_factor
        norm_inds, valid_mask = self.grid_mapper.pos_to_normalized(trajs_ori)
        cost_grid = self.cost_map.unsqueeze(0).unsqueeze(0).expand(trajs_ori.shape[0], 1, -1, -1)
        sampled = F.grid_sample(
            cost_grid,
            norm_inds[:, None, :, :],
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).squeeze(1).squeeze(1)
        sampled = sampled.to(torch.float32) * valid_mask.to(torch.float32)
        loss = self.collision_cost_scale * torch.sum(sampled, axis=1)
        if trajs.grad is not None:
            trajs.grad.zero_()
        loss.backward(torch.ones_like(loss))
        cost_list = loss[1::3] if loss.numel() >= 3 else loss
        generate_scale = self.generate_scale(trajs.shape[1])
        return generate_scale.unsqueeze(1).unsqueeze(0) * trajs.grad, cost_list

    def get_gradient(self, trajs, alpha=0.3, t=None, goal_pos=None, ACTION_STATS=None, scale_factor=None):
        del alpha, t, ACTION_STATS
        trajs_in = trajs.detach().requires_grad_(True).to(self.device)
        if goal_pos is not None:
            goal_pos = torch.tensor(goal_pos).to(self.device)
            with profile_block("guidance.goal_cost_gradient"):
                goal_cost = self.goal_cost(trajs_in, goal_pos, scale_factor=scale_factor)
            return goal_cost, None
        with profile_block("guidance.collision_cost_gradient"):
            collision_cost, cost_list = self.collision_cost(trajs_in, scale_factor=scale_factor)
        return collision_cost, cost_list


class RuleEsdfNavigator:
    def __init__(self, device, rule_cfgs=None):
        _trace(f"RuleEsdfNavigator init start device={device}")
        self.device = device
        self.rule_cfgs = dict(rule_cfgs or {})
        _trace("loading ESDF runtime config")
        self.runtime_config = self._load_runtime_config(self.rule_cfgs)
        self.runtime_config["model"]["device"] = str(self.device)
        _trace("loading visualization config")
        self.visualization_config = _load_visualization_config(
            self.rule_cfgs.get("visualization_config_path"),
            self.rule_cfgs,
        )
        _trace("applying visualization runtime overrides")
        apply_visualization_runtime_overrides(self.runtime_config, self.visualization_config)
        _trace("building navigation config")
        _build_navigation_config(
            self.runtime_config,
            self.rule_cfgs.get("navigation") if isinstance(self.rule_cfgs.get("navigation"), dict) else None,
        )
        apply_visualization_runtime_overrides(self.runtime_config, self.visualization_config)
        _trace("constructing PolarEsdfController")
        self.controller = PolarEsdfController(self.runtime_config["controllers"]["navigation"])

        output_root = str(self.rule_cfgs.get("output_dir", "")).strip()
        debug_dirname = str(self.rule_cfgs.get("debug_dirname", "guidance_debug")).strip() or "guidance_debug"
        self.debug_dir = None
        if output_root:
            output_root_path = Path(output_root).expanduser()
            self.debug_dir = output_root_path / debug_dirname
            self.debug_dir.mkdir(parents=True, exist_ok=True)
            camera_cfg = self.runtime_config.setdefault("model", {}).setdefault("camera", {})
            if not str(camera_cfg.get("rays_cache_dir") or "").strip():
                camera_cfg["rays_cache_dir"] = str(output_root_path / "runtime_camera_rays")
            depth_cfg = self.runtime_config.setdefault("visualization", {}).setdefault("depth", {})
            if not str(depth_cfg.get("cache_dir") or "").strip():
                depth_cfg["cache_dir"] = str(output_root_path / "runtime_depth")

        checkpoint_path = self.runtime_config.get("model", {}).get("checkpoint_path", "")
        _trace(f"constructing TraversabilityInference checkpoint={checkpoint_path}")
        self.inference = TraversabilityInference(self.runtime_config)
        _trace("TraversabilityInference ready")
        self.debug_save_first_esdf = bool(self.rule_cfgs.get("debug_save_first_esdf", True))
        self.debug_filename = str(self.rule_cfgs.get("debug_filename", "first_esdf_debug.png")).strip()
        if not self.debug_filename:
            self.debug_filename = "first_esdf_debug.png"
        self.debug_save_first_rule = bool(self.rule_cfgs.get("debug_save_first_rule", True))
        self.debug_rule_filename = str(self.rule_cfgs.get("debug_rule_filename", "first_rule_avoidance_debug.png")).strip()
        if not self.debug_rule_filename:
            self.debug_rule_filename = "first_rule_avoidance_debug.png"
        self._first_esdf_debug_saved = False
        self.latest_model_output: Any | None = None
        self.latest_camera_info: dict[str, Any] | None = None
        self._compute_trace_count = 0
        _trace("RuleEsdfNavigator init complete")

    def _default_config_path(self) -> Path:
        return Path(__file__).resolve().parents[1] / "config" / "esdf_guidance.yaml"

    def _load_runtime_config(self, rule_cfgs: dict[str, Any]) -> dict[str, Any]:
        config_path = Path(
            str(
                rule_cfgs.get("esdf_config_path")
                or rule_cfgs.get("config_path")
                or self._default_config_path()
            )
        ).expanduser().resolve()
        config = load_yaml_config(config_path)
        overrides: dict[str, Any] = {}
        traversability_checkpoint = rule_cfgs.get("traversability_checkpoint")
        if traversability_checkpoint:
            overrides.setdefault("model", {})["checkpoint_path"] = str(Path(str(traversability_checkpoint)).expanduser())
        if isinstance(rule_cfgs.get("esdf"), dict):
            overrides.setdefault("controllers", {})["esdf"] = dict(rule_cfgs["esdf"])
        if isinstance(rule_cfgs.get("navigation"), dict):
            overrides.setdefault("controllers", {})["navigation"] = dict(rule_cfgs["navigation"])
        return _deep_merge(config, overrides)

    def set_runtime_camera_info(self, camera_info: dict[str, Any] | None) -> None:
        self.latest_camera_info = None if camera_info is None else dict(camera_info)
        self.inference.set_runtime_camera_info(camera_info)

    def _frame_to_rgb(self, img) -> np.ndarray:
        return _image_to_rgb_array(img)

    def _frame_to_bgr(self, img) -> np.ndarray:
        return _rgb_to_bgr(self._frame_to_rgb(img))

    def compute_control(
        self,
        img,
        *,
        goal_heading_rad: float,
        goal_distance_m: float,
        camera_info: dict[str, Any] | None = None,
        point_goal_active: bool = False,
    ) -> dict[str, Any]:
        if camera_info is not None:
            self.set_runtime_camera_info(camera_info)
        self._compute_trace_count += 1
        trace_this_frame = self._compute_trace_count <= 3 or self._compute_trace_count % 30 == 0
        if trace_this_frame:
            _trace(
                "compute_control start "
                f"frame={self._compute_trace_count} "
                f"camera_info={'yes' if camera_info is not None else 'no'} "
                f"point_goal_active={point_goal_active}"
            )
        with profile_block("rule.frame_to_rgb"):
            frame_rgb = self._frame_to_rgb(img)
        if trace_this_frame:
            _trace(f"frame converted to RGB shape={frame_rgb.shape}")
        with profile_block("rule.traversability_inference"):
            output = self.inference.run(frame_rgb, color_format="rgb")
        if trace_this_frame:
            _trace("traversability inference finished")
        self.latest_model_output = output
        if trace_this_frame:
            _trace("building radar state")
        with profile_block("rule.radar_analysis"):
            radar_state = analyze_radar(
                effective_distance_m=output.effective_distance_m,
                raw_distance_m=output.raw_distance_m,
                exist_probability=output.exist_probability,
                config=self.runtime_config,
                goal_angle_rad=float(goal_heading_rad),
            )
        if trace_this_frame:
            _trace("building local ESDF geometry")
        with profile_block("rule.local_geometry"):
            geometry = self.controller.build_local_geometry(
                radar_state,
                observed_angle_mask=getattr(output, "observed_angle_mask", None),
            )
        if trace_this_frame:
            _trace("scoring candidate directions")
        with profile_block("rule.candidate_scoring"):
            scoring = self.controller.score_candidate_directions(
                esdf_grid_m=geometry.esdf_grid_m,
                grid_spec=geometry.occupancy.grid_spec,
                theta_goal_rad=float(goal_heading_rad),
                observed_angle_mask=geometry.processed.observed_angle_mask,
                processed=geometry.processed,
                goal_distance_m=float(goal_distance_m),
                point_goal_active=bool(point_goal_active),
            )

        front_min_esdf_m = (
            float(scoring.min_esdf_m[scoring.front_index])
            if scoring.front_index is not None and scoring.front_index < scoring.min_esdf_m.shape[0]
            else 0.0
        )
        if scoring.align_goal_active:
            linear_velocity, angular_velocity = self.controller.compute_control_from_scoring(
                scoring=scoring,
                goal_distance_m=float(goal_distance_m),
            )
            mode = str(scoring.selected_mode)
        elif scoring.best_index is None:
            linear_velocity, angular_velocity = 0.0, 0.0
            mode = "no_valid_candidate"
        else:
            linear_velocity, angular_velocity = self.controller.compute_control_from_scoring(
                scoring=scoring,
                goal_distance_m=float(goal_distance_m),
            )
            mode = str(scoring.selected_mode)

        best_theta_rad: float | None = None
        best_score: float | None = None
        path_min_esdf_m: float | None = None
        path_mean_esdf_m: float | None = None
        chosen_linear_velocity: float | None = None
        chosen_angular_velocity: float | None = None
        chosen_candidate_kind: str | None = None
        if scoring.best_index is not None and np.isfinite(scoring.scores[scoring.best_index]):
            best_theta_rad = float(scoring.angles_rad[scoring.best_index])
            best_score = float(scoring.scores[scoring.best_index])
            path_min_esdf_m = float(scoring.min_esdf_m[scoring.best_index])
            path_mean_esdf_m = float(scoring.mean_esdf_m[scoring.best_index])
            if scoring.linear_velocity_mps is not None:
                chosen_linear_velocity = float(scoring.linear_velocity_mps[scoring.best_index])
            if scoring.angular_velocity_rps is not None:
                chosen_angular_velocity = float(scoring.angular_velocity_rps[scoring.best_index])
            if scoring.candidate_kinds is not None:
                chosen_candidate_kind = str(scoring.candidate_kinds[scoring.best_index])
        if chosen_linear_velocity is None:
            chosen_linear_velocity = float(linear_velocity)
        if chosen_angular_velocity is None:
            chosen_angular_velocity = float(angular_velocity)
        if trace_this_frame:
            _trace(
                "control selected "
                f"mode={mode} linear={chosen_linear_velocity:.3f} angular={chosen_angular_velocity:.3f}"
            )

        if (
            not self._first_esdf_debug_saved
            and self.debug_dir is not None
            and (self.debug_save_first_esdf or self.debug_save_first_rule)
        ):
            frame_bgr = _rgb_to_bgr(frame_rgb)
            with profile_block("rule.first_debug_save"):
                if self.debug_save_first_esdf:
                    save_first_esdf_debug_panel(
                        path=self.debug_dir / self.debug_filename,
                        frame_bgr=frame_bgr,
                        output=output,
                        config=self.runtime_config,
                        grid_spec=geometry.occupancy.grid_spec,
                        occupancy_grid=geometry.occupancy.occupancy_grid,
                        esdf_grid_m=geometry.esdf_grid_m,
                        camera_info=self.latest_camera_info,
                    )
                if self.debug_save_first_rule:
                    save_rule_avoidance_debug_panel(
                        path=self.debug_dir / self.debug_rule_filename,
                        grid_spec=geometry.occupancy.grid_spec,
                        occupancy_grid=geometry.occupancy.occupancy_grid,
                        esdf_grid_m=geometry.esdf_grid_m,
                        scoring=scoring,
                        theta_goal_rad=float(goal_heading_rad),
                        best_theta_rad=best_theta_rad,
                        best_score=best_score,
                        path_min_esdf_m=path_min_esdf_m,
                        path_mean_esdf_m=path_mean_esdf_m,
                        linear_velocity_mps=linear_velocity,
                        angular_velocity_rps=angular_velocity,
                    )
            self._first_esdf_debug_saved = True

        return {
            "linear_velocity_mps": float(linear_velocity),
            "angular_velocity_rps": float(angular_velocity),
            "mode": mode,
            "goal_heading_rad": float(goal_heading_rad),
            "goal_heading_deg": float(np.degrees(goal_heading_rad)),
            "chosen_heading_rad": None if best_theta_rad is None else float(best_theta_rad),
            "chosen_heading_deg": None if best_theta_rad is None else float(np.degrees(best_theta_rad)),
            "chosen_linear_velocity_mps": chosen_linear_velocity,
            "chosen_angular_velocity_rps": chosen_angular_velocity,
            "chosen_candidate_kind": chosen_candidate_kind,
            "goal_distance_m": float(goal_distance_m),
            "goal_reached": bool(goal_distance_m <= float(self.controller.rule_config["goal_tolerance_m"])),
            "nearest_obstacle_distance_m": float(radar_state.nearest_distance_m),
            "front_min_distance_m": float(radar_state.front_min_distance_m),
            "front_min_esdf_m": float(front_min_esdf_m),
            "path_min_esdf_m": None if path_min_esdf_m is None else float(path_min_esdf_m),
            "path_mean_esdf_m": None if path_mean_esdf_m is None else float(path_mean_esdf_m),
            "best_candidate_score": None if best_score is None else float(best_score),
            "goal_blocked": bool(radar_state.goal_blocked),
            "goal_visible": bool(scoring.goal_visible),
            "point_goal_active": bool(scoring.point_goal_active),
            "goal_trackable": bool(scoring.goal_trackable),
            "goal_in_reachable_sector": bool(scoring.goal_in_reachable_sector),
            "align_goal_active": bool(scoring.align_goal_active),
            "pano_goal_align_active": bool(scoring.pano_goal_align_active),
            "known_goal_align_active": bool(scoring.known_goal_align_active),
            "is_panoramic_observation": bool(scoring.is_panoramic_observation),
            "reachable_min_deg": float(scoring.reachable_min_deg),
            "reachable_max_deg": float(scoring.reachable_max_deg),
            "side_unknown": bool(scoring.side_unknown),
            "rule_reason": str(scoring.selected_reason),
            "candidate_rank": scoring.selected_rank,
            "recovery_active": bool(scoring.fallback_active),
            "observed_angle_width_deg": float(scoring.observed_angle_width_deg),
            "visible_min_deg": scoring.visible_min_deg,
            "visible_max_deg": scoring.visible_max_deg,
            "visible_width_deg": float(scoring.visible_width_deg),
            "observed_bins": int(scoring.observed_bins),
            "observed_angle_bins": int(np.count_nonzero(geometry.processed.observed_angle_mask)),
            "traversability_latency_ms": float(output.latency_ms),
            "geometry_time_ms": float(geometry.geometry_time_ms),
        }


class PathOpt:
    def __init__(self):
        self.traj_cache = None

    def angle_between_vectors(self, vec1, vec2):
        dot_product = np.sum(vec1 * vec2, axis=1)
        norm_product = np.linalg.norm(vec1, axis=1) * np.linalg.norm(vec2, axis=1)
        norm_product = np.clip(norm_product, 1e-6, None)
        cosine = np.clip(dot_product / norm_product, -1.0, 1.0)
        return np.degrees(np.arccos(cosine))

    def select_trajectory(self, trajs, l=2, angle_threshold=45, collision_min_idx=None):
        if self.traj_cache is None or len(self.traj_cache) <= l:
            idx = collision_min_idx if collision_min_idx is not None else 0
            self.traj_cache = trajs[idx]
        else:
            directions = trajs[:, l, :]
            historical_directions = np.broadcast_to(self.traj_cache[l], directions.shape)
            angle_diffs = self.angle_between_vectors(directions, historical_directions)
            sorted_indices = np.argsort(angle_diffs)
            if angle_diffs[sorted_indices[0]] > angle_threshold:
                idx = 0
                self.traj_cache = trajs[idx]
            else:
                idx = sorted_indices[0]
                self.traj_cache = trajs[idx]
        return trajs[idx], idx
