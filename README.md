# real_navigation

`real_navigation` 是从 `navigation/algorithm_layer/OmniGuard` 拆出来的真机运行目录。默认运行最基础的 **无目标探索（target-free exploration）**：机器人不接收 point goal，不接收 image goal，不依赖 topomap、odom 或世界坐标，只根据当前相机视野决定下一步怎么走。规则式入口也提供可选的 stella_vslam 相对坐标 point-goal 模式；只有显式传入 `--goal-x-m` 和 `--goal-y-m` 时才启用。

当前主流程和可选扩展如下：

- **规则式无目标探索**：RGB 图像 + CameraInfo -> traversability / 局部 ESDF -> 在视野候选方向里选择更安全的方向 -> `cmd_vel`。
- **规则式坐标目标扩展**：在同一套局部 ESDF 避障上，根据 `/stella_vslam/odom` 实时更新目标方向和距离；定位丢失时暂停目标打分，并以正常规则避障速度持续执行无目标避障，重定位后恢复坐标目标。
- **扩散式无目标探索**：RGB 图像上下文 -> NoMaD/NaviDiffusor 的 no-goal/goal-mask 条件 -> 可选 ESDF guidance 避开风险轨迹 -> `cmd_vel`。

这里的 `goal_masked` 只是扩散模型接口里的“忽略 goal 输入”实现方式，不表示需要 image goal。

坐标目标模式在 stella_vslam 丢失后不会设置额外的时间或速度限制，而是持续使用
`omniguard_rule.navigation.polar_esdf` 的正常控制速度执行无目标规则避障。定位连续恢复
`0.5 s` 后重新启用 point goal。若定位长期不恢复，机器人仍会避障运动，但无法向坐标
目标收敛。启动入口会拒绝距离 `stella_start` 超过 `--max-goal-distance-m`（默认
`100 m`）的目标，避免误输入超大坐标。

坐标目标模式会在定位有效时把机器人到目标的剩余米制距离实时发布到
`/omniguard/point_goal_distance`（`std_msgs/Float64`），并每秒在算法终端打印一次。
定位不可用期间不发布虚假的距离值；可用下面的命令监控：

```bash
rostopic echo /omniguard/point_goal_distance
```

启动脚本会把本目录内的 `deployment/src`、`train`、`diffusion_policy` 和 `third_party/unified-depth-processor` 加入 `sys.path`。

## 目录结构

```text
real_navigation/
  deployment/
    config/
      esdf_guidance.yaml              # traversability / ESDF / 相机配置
      omniguard_algorithm.yaml        # 规则式无目标探索默认配置
      omniguard_navi_algorithm.yaml   # 扩散式无目标探索默认配置
      omniguard_visualization.yaml    # 首帧调试可视化配置
      models.yaml                     # 扩散模型配置与 checkpoint 路径
    src/
      guide.py                        # PathGuide 与 RuleEsdfNavigator
      omniguard_esdf/                 # traversability、ESDF、控制器、可视化
  diffusion_policy/                   # NoMaD / NaviDiffusor 扩散策略依赖
  train/                              # NoMaD / ViNT 模型结构依赖
  third_party/unified-depth-processor/ # traversability 上游模型代码
  real_navigation/
    core.py                           # 真机侧 Python API
    diffusion_policy_runtime.py       # no_goal 扩散探索运行时
    point_goal.py                     # 非主流程：目标导航扩展工具
    ros_interface.py                  # ROS1 topic 适配层与 ROS 消息转换
    runtime_paths.py                  # 本目录独立路径初始化
  run_rule_avoidance.py               # 规则式无目标探索离线/ROS1 入口
  run_diffusion_guidance.py           # 扩散 guidance risk map 离线入口
  run_diffusion_policy.py             # 完整扩散无目标探索 ROS1 入口
```

## 运行环境

建议在已有 OmniGuard/IsaacLab 可用的 Python 环境中运行，核心依赖包括：

- `torch`, `torchvision`, `diffusers`
- `numpy`, `opencv-python`, `Pillow`, `scipy`, `pyyaml`
- ROS1 接入时需要 `rospy`, `sensor_msgs`, `geometry_msgs`, `std_msgs`

必要权重位于本目录内：

- `deployment/checkpoints/traversability_omni/best_fine_tuning.pth`
- `deployment/checkpoints/navidiffusor.pth`
- `third_party/unified-depth-processor/model/*.pth`

## 真机接入：Kinect 相机 + Diablo 底盘

真机运行时建议按 4 个终端分开启动：ROS Master、Kinect 相机、Diablo 底盘 SDK、本仓库算法节点。关键原则是所有机器必须使用同一个 `ROS_MASTER_URI`，并且各自的 `ROS_IP` 要填本机在机器人局域网里的 IP。

以下示例假设：

- 本仓库算法和 Kinect 驱动运行在本机 `rapidlab`。
- Diablo SDK 运行在机载嵌入式平台 `192.168.2.105`。
- ROS Master 开在本机；`<本机IP>` 用 `hostname -I` 查到的机器人局域网 IP 替换。
- 登录密码不写入文档，按现场提供的密码输入。

终端 1：启动 ROS Master。

```bash
source /opt/ros/noetic/setup.bash
hostname -I
export ROS_MASTER_URI=http://<本机IP>:11311
export ROS_IP=<本机IP>
roscore
```

终端 2：启动 Azure Kinect ROS 驱动。Kinect 插在哪台机器，就在哪台机器执行这一组命令；如果不在本机，记得把 `ROS_IP` 改成那台机器的 IP。

```bash
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://<本机IP>:11311
export ROS_IP=<本机IP>

cd ~/kinect_ws/
source devel/setup.bash
roslaunch azure_kinect_ros_driver driver.launch
```

启动后确认图像和内参 topic。Azure Kinect 常见输出是 `/rgb/image_raw` 和 `/rgb/camera_info`，但以现场 `rostopic list` 为准。

```bash
rostopic list | grep -E "rgb|camera|image"
rostopic hz /rgb/image_raw
rostopic echo -n 1 /rgb/camera_info
```

如果实际 topic 是 `/camera/color/image_raw`、`/camera/color/camera_info`，后续算法启动参数也要同步改成这两个名字。

终端 3：登录机载平台并启动 Diablo SDK。

```bash
ssh root@192.168.2.105
```

在机载平台内执行：

```bash
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://<本机IP>:11311
export ROS_IP=192.168.2.105

cd ~/diablo_sdk-main/
source devel/setup.bash
roslaunch diablo_sdk slam_chassis.launch
```

确认底盘接收速度 topic。正常情况下 Diablo SDK 应该订阅 `/cmd_vel`；如果现场 SDK 使用了别的速度 topic，后续算法的 `--cmd-vel-topic` 也要改成对应 topic。

```bash
rostopic list | grep -E "cmd_vel|odom"
rostopic info /cmd_vel
```

第一次运动前，先在安全区域低速手动测试底盘，确认 `/cmd_vel` 确实能控制机器人。测试时保证机器人周围空旷，并随时准备急停。

```bash
rostopic pub -r 10 /cmd_vel geometry_msgs/Twist "{linear: {x: 0.05, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

停止底盘：

```bash
rostopic pub -1 /cmd_vel geometry_msgs/Twist "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

终端 4：启动本仓库算法节点。建议先跑规则式无目标探索，确认相机、ESDF 和底盘控制链路都通了以后，再切换扩散式探索。

```bash
cd ~/project/real_navigation
conda activate navidiffusor
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://<本机IP>:11311
export ROS_IP=<本机IP>

python run_rule_avoidance.py --ros1 \
  --image-topic /rgb/image_raw \
  --camera-info-topic /rgb/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 4 \
  --device auto
```

如果要先做首帧调试可视化检查，可以在同一条规则式启动命令后增加 `--save-first-debug` 和 `--output-dir`。该模式会在 `outputs` 下自动创建带时间戳的运行目录，保存 OmniGuard ESDF 可视化链路的首帧调试图，看到图片后即可检查相机、traversability、ESDF 和规则避障候选方向是否正常；只想检查首帧时，生成图片后可以停止节点。

```bash
python run_rule_avoidance.py --ros1 \
  --image-topic /rgb/image_raw \
  --camera-info-topic /rgb/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 4 \
  --device auto \
  --save-first-debug \
  --output-dir /home/rapidlab/project/real_navigation/outputs
```

首帧调试图默认保存在本次运行的时间戳目录下，例如：

```text
/home/rapidlab/project/real_navigation/outputs/run_YYYYMMDD_HHMMSS_xxxxxx/guidance_debug/first_esdf_debug.png
/home/rapidlab/project/real_navigation/outputs/run_YYYYMMDD_HHMMSS_xxxxxx/guidance_debug/first_rule_avoidance_debug.png
```

如果要运行完整扩散式无目标探索：

```bash
cd ~/project/real_navigation
conda activate OmniGuard
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://<本机IP>:11311
export ROS_IP=<本机IP>

python run_diffusion_policy.py --ros1 \
  --image-topic /rgb/image_raw \
  --camera-info-topic /rgb/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 4 \
  --device auto \
  --no-odom
```

运行时可以用下面的命令看算法状态和速度输出:

```bash
rostopic echo /omniguard/status
rostopic echo /cmd_vel
rostopic info /cmd_vel
```

注意不要同时启动规则式和扩散式两个算法节点，因为它们都会向 `/cmd_vel` 发布速度。`rosbag record` 只是录制数据，demo 运动时可以先不跑；需要记录时再按现场 topic 选择图像、内参、速度和状态，例如：

```bash
rosbag record --lz4 /rgb/image_raw /rgb/camera_info /cmd_vel /omniguard/status
```

## 主流程一：规则式无目标探索

规则式探索不使用任何目标方向。控制器只在当前可观测视野里生成若干候选 heading，沿每个 heading rollout 一段局部路径，读取 ESDF clearance，然后选择更安全、可观测覆盖更好的方向前进；如果候选路径不安全则减速或停车。

离线单帧测试：

```bash
cd /path/to/real_navigation
python run_rule_avoidance.py \
  --image /path/to/rgb.png \
  --device auto
```

如果离线图像需要指定相机内参：

```bash
python run_rule_avoidance.py \
  --image /path/to/rgb.png \
  --camera-info-json /path/to/camera_info.json \
  --device auto
```

ROS1 topic 模式：

```bash
cd /path/to/real_navigation
python run_rule_avoidance.py --ros1 \
  --image-topic /camera/color/image_raw \
  --camera-info-topic /camera/color/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 10
```

常用状态字段：

- `linear_x_mps`, `angular_z_rps`: 发布到 `Twist.linear.x` / `Twist.angular.z` 的速度。
- `task_mode`: 默认是 `target_free_rule_exploration`。
- `target_required`: 主流程为 `false`。
- `world_coordinate_required`: 主流程为 `false`。
- `rule_reason`: 正常探索时通常是 `safest_heading_candidate`。
- `front_min_esdf_m`, `path_min_esdf_m`: 正前方/候选路径的局部 ESDF 安全距离。

主要配置在 `deployment/config/omniguard_algorithm.yaml`：

- `navigation.polar_esdf.no_goal_safety_only`: 主流程保持 `true`，表示不做目标方向打分。
- `navigation.polar_esdf.w_no_goal_min_esdf`: 最小 ESDF clearance 权重。
- `navigation.polar_esdf.w_no_goal_mean_esdf`: 平均 ESDF clearance 权重。
- `navigation.polar_esdf.w_no_goal_observed_fraction`: 已观测区域覆盖奖励。
- `navigation.polar_esdf.candidate_angle_min_deg/max_deg`: 候选前进方向范围。
- `navigation.polar_esdf.phi_stop/phi_slow/phi_safe`: 停车、减速和安全距离阈值。
- `navigation.polar_esdf.max_linear_speed/max_angular_speed`: 最大线速度和角速度。

## 主流程二：扩散式无目标探索

扩散探索默认使用 `task.goal_type: no_goal`。运行时不会加载 topomap，不会读取 odom，不会使用 image goal；NoMaD/NaviDiffusor 仍需要一个 goal tensor 作为模型接口输入，但代码会设置 goal mask 让模型忽略它。

离线构建单帧 ESDF risk map：

```bash
cd /path/to/real_navigation
python run_diffusion_guidance.py \
  --image /path/to/rgb.png \
  --device auto
```

完整扩散策略 ROS1 运行：

```bash
cd /path/to/real_navigation
python run_diffusion_policy.py --ros1 \
  --image-topic /camera/color/image_raw \
  --camera-info-topic /camera/color/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 10
```

默认配置应保持：

```yaml
task:
  goal_type: no_goal
  use_goal_image: false
  topomap_dir: ""
  topomap_position_file: ""
```

常用状态字段：

- `task_mode`: 默认是 `target_free_diffusion_exploration`。
- `target_required`: 主流程为 `false`。
- `image_goal_active`: 主流程为 `false`。
- `world_coordinate_required`: 主流程为 `false`。
- `waypoint`: 扩散策略当前选中的局部 waypoint。
- `use_guide`: 是否启用 ESDF guidance。

主要配置在 `deployment/config/omniguard_navi_algorithm.yaml`：

- `task.goal_type`: 主流程使用 `no_goal`。
- `task.use_goal_image`: 主流程必须保持 `false`。
- `baseline.use_guide`: 是否启用 ESDF risk map guidance。
- `baseline.num_samples`: 每步扩散候选轨迹数量。
- `baseline.waypoint_index`: 选择第几个 waypoint 转成速度。
- `control.max_v/max_w/frame_rate`: 轨迹到 `cmd_vel` 的速度约束。
- `guidance.loss.collision_scale`: ESDF 碰撞项 guidance 强度。

## CameraInfo 约定

离线模式可通过 `--camera-info-json` 提供内参。JSON 字段与 ROS `CameraInfo` 对齐：

```json
{
  "width": 1920,
  "height": 1080,
  "frame_id": "camera",
  "distortion_model": "plumb_bob",
  "fx": 960.0,
  "fy": 960.0,
  "cx": 960.0,
  "cy": 540.0,
  "d": [0, 0, 0, 0, 0],
  "k": [960, 0, 960, 0, 960, 540, 0, 0, 1],
  "r": [1, 0, 0, 0, 1, 0, 0, 0, 1],
  "p": [960, 0, 960, 0, 0, 960, 540, 0, 0, 0, 1, 0]
}
```

`distortion_model` 支持：

- `plumb_bob` / `pinhole` / `rational_polynomial`
- 包含 `fisheye` 的模型名
- 包含 `spherical` / `equirect` / `pano` 的模型名

鱼眼相机如果不想在线生成 rays，需要在 CameraInfo JSON 或 ROS 适配层里额外提供 `rays_path`。

## 调试输出

规则式和扩散配置默认关闭首帧调试图，避免真机在线运行时加载可选深度后端。需要排查 ESDF 时，可以在配置中打开：

- `omniguard_algorithm.yaml`: `omniguard_rule.debug_save_first_esdf`, `debug_save_first_rule`
- `omniguard_navi_algorithm.yaml`: `guidance.debug_save_first_esdf`

然后运行时传入：

```bash
python run_rule_avoidance.py \
  --image /path/to/rgb.png \
  --output-dir /tmp/omniguard_debug
```

调试图和缓存会写入 `output-dir/guidance_debug/` 与相邻 runtime cache 目录。

## 非当前主流程

以下能力不是本阶段的基础探索，不要在默认真机探索中启用：

- `point_goal`: 需要 odom 和 `task.topomap_position_file`。
- `image_goal/topomap`: 需要 `task.topomap_dir`，并设置 `task.use_goal_image: true`。
- 全局任务成功判定、语义目标、地图级规划等更高层导航逻辑。
- ROS2 接入：保留 `core.py` 不变，在 `ros_interface.py` 旁新增 `rclpy` 适配器。
