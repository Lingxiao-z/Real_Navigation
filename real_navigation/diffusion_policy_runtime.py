from __future__ import annotations

import importlib
import math
import time
import types
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .core import (
    DEFAULT_ACTION_STATS,
    AvoidanceDecision,
    VelocityCommand,
    _as_pil_rgb,
    _deep_merge,
    _resolve_device,
    default_config_path,
    load_runtime_config,
)
from .point_goal import (
    load_position_file,
    resolve_goal_node,
    resolve_init_node,
    select_point_goal_state,
)
from .runtime_profiler import profile_block
from .runtime_paths import configure_import_paths


class DiffusionNavigationRuntime:
    """Full NoMaD/NaviDiffusor runtime with optional OmniGuard ESDF guidance."""

    def __init__(
        self,
        *,
        config: dict[str, Any],
        device: str = "auto",
        overrides: dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.repo_root = configure_import_paths()
        self.config = _deep_merge(config, overrides or {})
        if output_dir is not None:
            self.config.setdefault("guidance", {})["output_dir"] = str(Path(output_dir).expanduser())
        self.deployment_src_dir = self.repo_root / "deployment" / "src"
        self.train_dir = self.repo_root / "train"
        self.diffusion_policy_dir = self.repo_root / "diffusion_policy"

        import torch
        import yaml

        self._torch = torch
        self._yaml = yaml
        baseline_cfg = dict(self.config.get("baseline") or {})
        self.device = _resolve_device(device if device != "auto" else str(baseline_cfg.get("device", "auto")))
        self.model_key = str(baseline_cfg.get("model_key", "omniguard_navi")).strip() or "omniguard_navi"
        self.use_guide = bool(baseline_cfg.get("use_guide", True))
        self.guidance_cfg = dict(self.config.get("guidance") or {})
        self.goal_loss_scale = float(
            (self.guidance_cfg.get("loss") or {}).get(
                "goal_scale",
                self.guidance_cfg.get("goal_loss_scale", 0.05),
            )
        )

        task_cfg = dict(self.config.get("task") or {})
        self.goal_type = str(task_cfg.get("goal_type", "no_goal")).strip().lower()
        self.is_goal_masked = self.goal_type in {"goal_masked", "goal_mask", "no_goal", "none", ""}
        self.is_point_goal = self.goal_type == "point_goal"
        self.use_goal_image = bool(
            task_cfg.get(
                "use_goal_image",
                self.goal_type not in {"goal_masked", "goal_mask", "point_goal", "no_goal", "none", ""},
            )
        )

        self._load_modules()
        self.model_params = self._load_model_params()
        if self.model_params["model_type"] != "nomad":
            raise NotImplementedError("DiffusionNavigationRuntime currently supports the NoMaD/NaviDiffusor chain.")

        self.context_size = int(self.model_params["context_size"])
        self.context_queue: deque[Any] = deque(maxlen=self.context_size + 1)
        self.context_tensor_queue: deque[Any] = deque(maxlen=self.context_size + 1)
        self.topomap_positions: np.ndarray | None = None
        self.topomap: list[Any] = []
        self.topomap_tensors: list[Any] = []
        self.closest_node = -1
        self.goal_node = -1
        if self.use_goal_image:
            self.topomap = self._load_topomap_images(Path(str(task_cfg["topomap_dir"])).expanduser())
            self.topomap_tensors = [self._transform_single_image(image) for image in self.topomap]
            self.closest_node = int(task_cfg.get("init_node", 0))
            goal_node = int(task_cfg.get("goal_node", -1))
            self.goal_node = len(self.topomap) - 1 if goal_node < 0 else goal_node
            if self.goal_node >= len(self.topomap):
                raise ValueError(f"goal_node out of range: {self.goal_node} >= {len(self.topomap)}")
        elif self.is_point_goal:
            self.topomap_positions = load_position_file(task_cfg["topomap_position_file"])
            num_nodes = int(self.topomap_positions.shape[0])
            self.closest_node = resolve_init_node(int(task_cfg.get("init_node", 0)), num_nodes)
            self.goal_node = resolve_goal_node(int(task_cfg.get("goal_node", -1)), num_nodes)

        control_cfg = dict(self.config.get("control") or {})
        baseline_cfg = dict(self.config.get("baseline") or {})
        success_cfg = dict(self.config.get("success") or {})
        run_cfg = dict(self.config.get("run") or {})
        self.max_v = float(control_cfg.get("max_v", 0.4))
        self.max_w = float(control_cfg.get("max_w", 0.3))
        self.frame_rate = float(control_cfg.get("frame_rate", 10.0))
        self.scale = float(baseline_cfg.get("scale", 3.0))
        self.scale_factor = self.scale * self.max_v / max(self.frame_rate, 1e-6)
        self.radius = int(baseline_cfg.get("radius", 4))
        self.close_threshold = float(baseline_cfg.get("close_threshold", 3.0))
        self.num_samples = int(baseline_cfg.get("num_samples", 8))
        self.waypoint_index = int(baseline_cfg.get("waypoint_index", 2))
        self.goal_reach_node_tolerance = int(success_cfg.get("goal_reach_node_tolerance", 1))
        self.goal_reach_distance_threshold = float(success_cfg.get("localization_distance_threshold", 3.0))
        self.goal_position_tolerance_m = float(
            success_cfg.get("goal_position_tolerance_m", self.goal_reach_distance_threshold)
        )
        self.clear_cuda_cache = bool(run_cfg.get("clear_cuda_cache", False))
        self.step_index = 0
        self._frame_id = -1
        self.runtime_camera_info: dict[str, Any] | None = None

        self.action_stats = DEFAULT_ACTION_STATS
        self.delta_min = self._torch.as_tensor(
            self.action_stats["min"],
            dtype=self._torch.float32,
            device=self.device,
        )
        self.delta_max = self._torch.as_tensor(
            self.action_stats["max"],
            dtype=self._torch.float32,
            device=self.device,
        )
        self.pathopt = self.guide_mod.PathOpt()
        self.pathguide = None

        self.num_diffusion_iters = int(self.model_params["num_diffusion_iters"])
        self.noise_scheduler = self.DDPMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        if self.use_guide:
            self.pathguide = self.guide_mod.PathGuide(self.device, self.action_stats, guide_cfgs=self.guidance_cfg)

        self.model = self.utils_mod.load_model(self.ckpt_path, self.model_params, self.device)
        self.model = self.model.to(self.device)
        self.model.eval()

    @classmethod
    def from_config_path(
        cls,
        config_path: str | Path | None = None,
        *,
        device: str = "auto",
        overrides: dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
    ) -> "DiffusionNavigationRuntime":
        path = Path(config_path).expanduser() if config_path else default_config_path("omniguard_navi_algorithm.yaml")
        return cls(
            config=load_runtime_config(path),
            device=device,
            overrides=overrides,
            output_dir=output_dir,
        )

    def _load_modules(self) -> None:
        self._install_diffusers_torch_compat()
        self.utils_mod = importlib.import_module("utils")
        self.guide_mod = importlib.import_module("guide")
        self.train_utils_mod = importlib.import_module("vint_train.training.train_utils")
        self.schedulers_mod = importlib.import_module("diffusers.schedulers.scheduling_ddpm")
        self.DDPMScheduler = self.schedulers_mod.DDPMScheduler

    def _install_diffusers_torch_compat(self) -> None:
        """Expose minimal torch.xpu hooks expected by newer diffusers builds."""
        if hasattr(self._torch, "xpu"):
            return
        self._torch.xpu = types.SimpleNamespace(
            empty_cache=lambda: None,
            device_count=lambda: 0,
            is_available=lambda: False,
            manual_seed=lambda seed: None,
            manual_seed_all=lambda seed: None,
        )

    def _load_model_params(self) -> dict[str, Any]:
        models_path = self.repo_root / "deployment" / "config" / "models.yaml"
        with models_path.open("r", encoding="utf-8") as handle:
            model_paths = self._yaml.safe_load(handle)
        if self.model_key not in model_paths:
            raise KeyError(f"models.yaml has no model key: {self.model_key}")
        model_entry = model_paths[self.model_key]
        config_root = self.repo_root / "deployment" / "config"
        ckpt_path = (config_root / Path(str(model_entry["ckpt_path"]))).resolve()
        config_path = (config_root / Path(str(model_entry["config_path"]))).resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"diffusion checkpoint not found: {ckpt_path}")
        if not config_path.exists():
            raise FileNotFoundError(f"diffusion model config not found: {config_path}")
        self.ckpt_path = str(ckpt_path)
        with config_path.open("r", encoding="utf-8") as handle:
            return self._yaml.safe_load(handle)

    @staticmethod
    def _load_topomap_images(images_dir: Path) -> list[Any]:
        if not images_dir.exists():
            raise FileNotFoundError(f"topomap directory not found: {images_dir}")
        filenames = sorted(
            [path for path in images_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}],
            key=lambda path: int(path.stem) if path.stem.isdigit() else path.stem,
        )
        if not filenames:
            raise FileNotFoundError(f"topomap directory contains no images: {images_dir}")
        return [_as_pil_rgb(path) for path in filenames]

    def _transform_single_image(self, image: Any) -> Any:
        return self.utils_mod.transform_images(
            image,
            self.model_params["image_size"],
            center_crop=False,
        )

    def set_camera_info(self, camera_info: dict[str, Any] | None) -> None:
        self.runtime_camera_info = None if camera_info is None else dict(camera_info)
        if self.pathguide is not None:
            self.pathguide.set_runtime_camera_info(self.runtime_camera_info)

    def append_observation(self, image: Any, frame_id: int | None = None) -> bool:
        resolved_frame_id = self._frame_id + 1 if frame_id is None else int(frame_id)
        if resolved_frame_id == self._frame_id:
            return False
        with profile_block("diffusion.observation_to_pil"):
            pil_image = _as_pil_rgb(image)
        with profile_block("diffusion.transform_observation"):
            image_tensor = self._transform_single_image(pil_image)
        self.context_queue.append(pil_image)
        self.context_tensor_queue.append(image_tensor)
        self._frame_id = resolved_frame_id
        return True

    def ready(self) -> bool:
        return len(self.context_queue) > self.context_size and len(self.context_tensor_queue) > self.context_size

    def _task_mode(self) -> str:
        if self.use_goal_image:
            return "image_goal_extension"
        if self.is_point_goal:
            return "point_goal_extension"
        if self.is_goal_masked:
            return "target_free_diffusion_exploration"
        return self.goal_type or "target_free_diffusion_exploration"

    def _build_target_free_condition(self, obs_images: Any, goal_image: Any) -> tuple[Any, dict[str, Any]]:
        torch = self._torch
        goal_mask = torch.ones(1).long().to(self.device)
        # The NoMaD encoder requires a goal_img tensor, but input_goal_mask=1
        # tells the model to ignore it. No target image or world goal is used.
        obsgoal_cond = self.model(
            "vision_encoder",
            obs_img=obs_images,
            goal_img=goal_image,
            input_goal_mask=goal_mask,
        )
        return obsgoal_cond, {
            "closest_node": None,
            "subgoal_node": None,
            "goal_node": None,
            "distance_score": None,
        }

    def _build_point_goal_condition(self, obs_images: Any, goal_image: Any, pose: dict[str, float]) -> tuple[Any, dict[str, Any]]:
        obs_cond, goal_meta = self._build_target_free_condition(obs_images, goal_image)
        if self.topomap_positions is None:
            raise RuntimeError("point_goal requires task.topomap_position_file.")
        point_goal_state = select_point_goal_state(
            positions=self.topomap_positions,
            current_pose=pose,
            closest_node=self.closest_node,
            goal_node=self.goal_node,
            radius=self.radius,
        )
        self.closest_node = int(point_goal_state["closest_node"])
        goal_meta.update(point_goal_state)
        goal_meta["distance_score"] = float(point_goal_state["goal_world_distance_m"])
        return obs_cond, goal_meta

    def _goal_cost_gradient(self, trajs: Any, goal_vector_robot: np.ndarray) -> Any:
        torch = self._torch
        trajs_in = trajs.detach().requires_grad_(True).to(self.device)
        delta_tmp = (trajs_in + 1.0) / 2.0
        delta_ori = delta_tmp * (self.delta_max - self.delta_min) + self.delta_min
        trajs_ori = delta_ori.cumsum(dim=1) * self.scale_factor
        goal = torch.as_tensor(goal_vector_robot, dtype=trajs_in.dtype, device=self.device)
        goal_loss = self.goal_loss_scale * torch.sum(torch.norm(goal - trajs_ori[:, -1, :], dim=1))
        if trajs_in.grad is not None:
            trajs_in.grad.zero_()
        goal_loss.backward()
        return trajs_in.grad

    def _pd_controller(self, waypoint: np.ndarray) -> tuple[float, float]:
        eps = 1e-8
        dt = 1.0 / max(self.frame_rate, 1e-6)
        if len(waypoint) == 2:
            dx, dy = waypoint
            hx, hy = 0.0, 0.0
        else:
            dx, dy, hx, hy = waypoint
        if len(waypoint) == 4 and abs(dx) < eps and abs(dy) < eps:
            v = 0.0
            w = self._clip_angle(math.atan2(hy, hx)) / dt
        elif abs(dx) < eps:
            v = 0.0
            w = float(np.sign(dy) * np.pi / (2 * dt))
        else:
            v = float(dx / dt)
            w = float(np.arctan(dy / dx) / dt)
        v = float(np.clip(v, 0.0, self.max_v))
        w = float(np.clip(w, -self.max_w, self.max_w))
        return v, w

    @staticmethod
    def _clip_angle(theta: float) -> float:
        theta %= 2 * np.pi
        if -np.pi < theta < np.pi:
            return theta
        return theta - 2 * np.pi

    def step(self, pose: dict[str, float] | None = None) -> AvoidanceDecision:
        self.step_index += 1
        if not self.ready():
            return AvoidanceDecision(
                command=VelocityCommand(0.0, 0.0),
                metadata={
                    "status": "warming_up",
                    "runtime": "diffusion_navigation",
                    "task_mode": self._task_mode(),
                    "step_index": self.step_index,
                    "context_len": len(self.context_queue),
                    "context_size": self.context_size,
                    "closest_node": int(self.closest_node),
                    "goal_node": int(self.goal_node),
                    "goal_type": self.goal_type,
                    "target_free_condition": bool(self.is_goal_masked),
                    "target_required": bool(self.is_point_goal or self.use_goal_image),
                    "world_coordinate_required": bool(self.is_point_goal),
                },
            )

        t0 = time.perf_counter()
        torch = self._torch
        with profile_block("diffusion.build_observation_tensor"):
            with torch.no_grad():
                obs_images = torch.cat(list(self.context_tensor_queue), dim=1).to(self.device)
                latest_image_tensor = obs_images[:, -3:, :, :]
        if self.use_guide and self.pathguide is not None:
            with profile_block("diffusion.guidance_cost_map"):
                self.pathguide.get_cost_map_via_esdf(self.context_queue[-1], camera_info=self.runtime_camera_info)
        traversability_latency_ms = (
            None
            if self.pathguide is None or self.pathguide.latest_model_output is None
            else float(self.pathguide.latest_model_output.latency_ms)
        )

        if self.use_goal_image:
            with profile_block("diffusion.image_goal_condition"):
                start = max(self.closest_node - self.radius, 0)
                end = min(self.closest_node + self.radius + 1, self.goal_node)
                mask = torch.zeros(1).long().to(self.device)
                goal_images = torch.cat(
                    [goal_tensor.to(self.device) for goal_tensor in self.topomap_tensors[start : end + 1]],
                    dim=0,
                )
                obsgoal_cond = self.model(
                    "vision_encoder",
                    obs_img=obs_images.repeat(len(goal_images), 1, 1, 1),
                    goal_img=goal_images,
                    input_goal_mask=mask.repeat(len(goal_images)),
                )
                dists = self.model("dist_pred_net", obsgoal_cond=obsgoal_cond)
                dists_np = self.utils_mod.to_numpy(dists.flatten())
                min_idx = int(np.argmin(dists_np))
                sg_idx = min(min_idx + int(dists_np[min_idx] < self.close_threshold), len(obsgoal_cond) - 1)
                self.closest_node = min_idx + start
                subgoal_node = sg_idx + start
                obs_cond = obsgoal_cond[sg_idx].unsqueeze(0)
                distance_score = float(dists_np[min_idx])
                closest_node = int(self.closest_node)
                goal_node = int(self.goal_node)
                goal_vector_robot = None
                goal_world_distance_m = None
                goal_position_world = None
        else:
            if self.is_point_goal:
                if pose is None:
                    raise RuntimeError("point_goal requires the current odometry pose.")
                with profile_block("diffusion.point_goal_condition"):
                    obs_cond, goal_meta = self._build_point_goal_condition(obs_images, latest_image_tensor, pose)
                goal_vector_robot = goal_meta["goal_vector_robot"]
                goal_world_distance_m = float(goal_meta["goal_world_distance_m"])
                goal_position_world = goal_meta["goal_position_world"]
            else:
                with profile_block("diffusion.target_free_condition"):
                    obs_cond, goal_meta = self._build_target_free_condition(obs_images, latest_image_tensor)
                goal_vector_robot = None
                goal_world_distance_m = None
                goal_position_world = None
            subgoal_node = goal_meta["subgoal_node"]
            distance_score = goal_meta["distance_score"]
            closest_node = goal_meta["closest_node"]
            goal_node = goal_meta["goal_node"]

        if len(obs_cond.shape) == 2:
            obs_cond = obs_cond.repeat(self.num_samples, 1)
        else:
            obs_cond = obs_cond.repeat(self.num_samples, 1, 1)

        naction = torch.randn(
            (self.num_samples, self.model_params["len_traj_pred"], 2),
            device=self.device,
        )
        self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
        with profile_block("diffusion.denoising_loop"):
            for k in self.noise_scheduler.timesteps[:]:
                with torch.no_grad():
                    with profile_block("diffusion.noise_prediction"):
                        noise_pred = self.model(
                            "noise_pred_net",
                            sample=naction,
                            timestep=k,
                            global_cond=obs_cond,
                        )
                    with profile_block("diffusion.scheduler_step"):
                        naction = self.noise_scheduler.step(
                            model_output=noise_pred,
                            timestep=k,
                            sample=naction,
                        ).prev_sample
                goal_grad = None
                if self.is_point_goal and goal_vector_robot is not None:
                    with profile_block("diffusion.goal_gradient"):
                        goal_grad = self._goal_cost_gradient(naction, goal_vector_robot)
                collision_grad = None
                if self.use_guide and self.pathguide is not None and k <= 6:
                    naction_for_grad = naction if k > 2 else naction.detach().clone()
                    with profile_block("diffusion.collision_gradient"):
                        collision_grad, _ = self.pathguide.get_gradient(
                            naction_for_grad,
                            goal_pos=None,
                            scale_factor=self.scale_factor,
                        )
                    if k <= 2:
                        if goal_grad is not None:
                            naction_for_grad -= goal_grad
                        if collision_grad is not None:
                            naction_for_grad -= collision_grad
                        naction = naction_for_grad
                        continue
                if goal_grad is not None:
                    naction -= goal_grad
                if collision_grad is not None:
                    naction -= collision_grad

        with profile_block("diffusion.action_selection"):
            naction_np = self.utils_mod.to_numpy(self.train_utils_mod.get_action(naction))
            selected_traj, selected_num = self.pathopt.select_trajectory(
                naction_np,
                l=self.waypoint_index,
                angle_threshold=45,
            )
            chosen_waypoint = np.array(selected_traj[self.waypoint_index], dtype=np.float32)
        if self.model_params.get("normalize", False):
            chosen_waypoint[:2] *= self.scale_factor / self.scale

        with profile_block("diffusion.pd_controller"):
            linear_x_mps, angular_z_rps = self._pd_controller(chosen_waypoint)
        inference_sec = float(time.perf_counter() - t0)
        if self.clear_cuda_cache and torch.cuda.is_available():
            with profile_block("diffusion.clear_cuda_cache"):
                torch.cuda.empty_cache()

        metadata = {
            "status": "running",
            "runtime": "diffusion_navigation",
            "task_mode": self._task_mode(),
            "step_index": self.step_index,
            "closest_node": closest_node,
            "subgoal_node": subgoal_node,
            "goal_node": goal_node,
            "distance_score": distance_score,
            "selected_sample_index": int(selected_num),
            "waypoint": chosen_waypoint.tolist(),
            "inference_sec": inference_sec,
            "traversability_latency_ms": traversability_latency_ms,
            "use_guide": bool(self.use_guide),
            "model_key": self.model_key,
            "goal_type": self.goal_type,
            "goal_masked": bool(self.is_goal_masked),
            "target_free_condition": bool(self.is_goal_masked),
            "point_goal_active": bool(self.is_point_goal),
            "image_goal_active": bool(self.use_goal_image),
            "target_required": bool(self.is_point_goal or self.use_goal_image),
            "world_coordinate_required": bool(self.is_point_goal),
            "goal_vector_robot": None if goal_vector_robot is None else np.asarray(goal_vector_robot).tolist(),
            "goal_world_distance_m": goal_world_distance_m,
            "goal_position_world": None if goal_position_world is None else np.asarray(goal_position_world).tolist(),
        }
        if self.use_goal_image:
            metadata["goal_reached"] = bool(
                self.closest_node >= self.goal_node - self.goal_reach_node_tolerance
                and float(distance_score) <= self.goal_reach_distance_threshold
            )
        elif self.is_point_goal:
            metadata["goal_reached"] = bool(
                goal_world_distance_m is not None
                and float(goal_world_distance_m) <= self.goal_position_tolerance_m
            )
        else:
            metadata["goal_reached"] = False
        command = VelocityCommand(float(linear_x_mps), float(angular_z_rps))
        return AvoidanceDecision(command=command, metadata=metadata)
