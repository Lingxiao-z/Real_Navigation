# 真机实验

# 真机实验

## Ref
- https://xvl88f4w8qw.feishu.cn/wiki/W8bnwHH91iP5P7km8mrcNjednYf
- https://blog.csdn.net/weixin_44029896/article/details/128555481

## Tips
电池充电：长按最右键，再按几次到下述图片即可。
![](media/17823574968025.jpg)


查看 IP 地址使用：
```bash
ip a
```

如果打算使用 no machine 用 mac 操作 orin，记得给 orin 接上 DP 欺骗器 / 显卡欺骗器。否则会出现你直接运行 no machine 无法操控 orin 的远程界面。

当前 Orin 的供电器插在192的桌子左侧排插，可以直接连接充电使用，调试等。如果需要使用跑起来则换成电池。显卡欺骗器插在 Orin 上。

车的充电器在智哥工位后面的机器臂下面的位置，可以给汽车充电。电池和电压器放在192的桌子上，和 Orin 放在一起。使用的时候只需要把网线、扩展坞、电源线插上去就可以使用。

## 复现 CVPR 项目
```bash
# Orin password: "123456"

# 机载传感器、算法输出等信息基于ROS系统进行录制，使用rosbag record记录相应topic的msg信息，topic应根据具体情况进行修改，demo 的时候不用跑
rosbag record --lz4 /rgb/image_raw /path

# 微软Kinect相机驱动启动方式
cd ~/kinect_ws/ && source devel/setup.bash && roslaunch azure_kinect_ros_driver driver.launch

# 机载嵌入式平台登录
# root@192.168.2.105 password is a space: " "
ssh root@192.168.2.105

# 机载嵌入式平台Diablo SDK启动
cd diablo_sdk-main/ && source devel/setup.bash && roslaunch diablo_sdk slam_chassis.launch
```
算法部分：
```bash
# 进入 strnet 部署目录，执行 navigate_new.sh 脚本，并把一串参数传给它。这个不能跑，是 Lab1，是传统的跑法。
cd ~/project/strnet/deployment/src/ && ./navigate_new.sh "--model strnetnew --dir lab1"


# 执行 ulvn.sh 脚本，启动一个基于 拓扑地图 + 图像输入 + 模型推理 的导航流程。
./ulvn.sh --bass --img_dir ../topomaps/assets/roundabout/ --descriptors_path ../topomaps/assets/roundabout/data_features_roundabout.npy --adjacency_matrix_path ../topomaps/assets/roundabout/adjacency_matrix_roundabout.npy --goal_image_index 70 --image_paths_file ../topomaps/assets/roundabout/data_paths_roundabout.txt --image_topic /rgb/image_raw --nav --image-topic /rgb/image_raw --topomap-root topomaps/assets/roundabout/roundabout --init-node 0 --goal-node 70 --model vint
```


## OmniGuard
密码：123456

连接 Wifi: RAPID-LAB-5G

查看网络设置，是否手动。如有需要可以设置手动固定 IP 地址：192.168.1.113/24，否则自行查询ip地址连接。重点注意 rapidlab 的用户名不能有下划线。
```bash
Host orin_nx
    HostName rapidlab.local
    User rapidlab
    ForwardX11 yes
```

下载梯子：Jetson AGX Orin / JetPack 默认跑的是 Ubuntu，它属于 Debian 家族。使用自己的订阅地址。


ROS1 里有两个很容易混的变量：ROS_MASTER_URI 表示 ROS Master 在哪里。所有机器都应该指向同一个 master。
```bash
ROS_MASTER_URI
ROS_IP
```
```bash
ROS_MASTER_URI=http://192.168.2.50:11311
```

之前 rapidlab 的 ROS_IP=192.168.2.90，但 hostname -I 里没有这个 IP，所以 ROS 节点会把一个不存在的地址注册出去。改成 192.168.2.50 后，相机节点终于能正确对外发布图像和内参。

启动相机：
```bash
# 微软Kinect相机驱动启动方式
cd ~/kinect_ws/
source devel/setup.bash
roslaunch azure_kinect_ros_driver driver.launch
```

开rviz检查：
```bash
rviz
```

底盘的话没有操作修改，所以将启动时候进行 export，具体的内容可以后续再进行研究。
```bash
conda deactivate
# root@192.168.2.105 password is a space: " "
ssh root@192.168.2.105

source /opt/ros/noetic/setup.bash
cd ~/diablo_sdk-main/
source devel/setup.bash

unset ROS_HOSTNAME
export ROS_IP=192.168.2.105
export ROS_MASTER_URI=http://192.168.2.50:11311

echo $ROS_IP
echo $ROS_MASTER_URI

roslaunch diablo_sdk slam_chassis.launch
```

测试是否可以控制底盘：
```bash
# 检查底盘节点是否已经起来
rostopic list | grep -E "cmd_vel|diablo|odom|power"

rostopic info /cmd_vel

# 测试左转
rostopic pub -r 10 /cmd_vel geometry_msgs/Twist "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.2}}"

# 停止
rostopic pub -1 /cmd_vel geometry_msgs/Twist "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

运行算法：则可直接规则式避障。
```bash
conda activate navidiffusor
cd ~/project/real_navigation
python run_rule_avoidance.py --ros1 \
  --image-topic /rgb/image_raw \
  --camera-info-topic /rgb/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 10 \
  --device auto \
  --save-first-debug \
  --output-dir /home/rapidlab/project/real_navigation/outputs
```

不添加目标坐标时，上面的命令仍然运行原有的无目标规则避障。需要导航到相对启动位置的坐标时，如果不使用 stella_vslam，可以使用 `cmd_vel_integrated` 模式：算法会从启动时刻开始积分自己发布到 `/cmd_vel` 的速度，估计相对启动点的位姿，并实时发布剩余目标距离。该模式不需要底盘 SDK 发布 `/diablo/wheel_odom`。

```bash
python run_rule_avoidance.py --ros1 \
  --image-topic /rgb/image_raw \
  --camera-info-topic /rgb/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 10 \
  --device auto \
  --save-first-debug \
  --output-dir /home/rapidlab/project/real_navigation/outputs \
  --goal-x-m 20.0 \
  --goal-y-m 0.0 \
  --point-goal-pose-source cmd_vel_integrated \
  --cmd-vel-integrated-linear-scale 1.0 \
  --cmd-vel-integrated-angular-scale 1.0 \
  --goal-distance-topic /omniguard/point_goal_distance
```

如果后续重新启用了可靠的 stella_vslam 定位，也可以使用 stella 模式。启动 stella_vslam 并确认 `/stella_vslam/status` 为 `Tracking` 后，在同一条命令末尾增加目标参数。例如正前方 20 m：

```bash
python run_rule_avoidance.py --ros1 \
  --image-topic /rgb/image_raw \
  --camera-info-topic /rgb/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 10 \
  --device auto \
  --save-first-debug \
  --output-dir /home/rapidlab/project/real_navigation/outputs \
  --goal-x-m 20.0 \
  --goal-y-m 0.0 \
  --point-goal-pose-source stella \
  --odometry-topic /stella_vslam/odom \
  --localization-status-topic /stella_vslam/status \
  --localization-timeout-sec 1.0 \
  --goal-distance-topic /omniguard/point_goal_distance
```

坐标系为启动时刻的机器人坐标系：`x` 正方向是机器人启动时的正前方，`y` 正方向是启动时的左侧。只提供 `goal-x-m` 或只提供 `goal-y-m` 会直接拒绝启动。`cmd_vel_integrated` 是开环积分，适合简单场地和低速测试；如果轮子打滑、被外力推动或长时间绕行，距离误差会累积。若实测距离短于设定距离，用 `--cmd-vel-integrated-linear-scale` 标定，计算方式为 `实测直线距离 / 设定目标距离`；例如设定 5 m、实测约 3 m，则使用 `--cmd-vel-integrated-linear-scale 0.6`。


conda activate navidiffusor
cd ~/project/real_navigation

python run_rule_avoidance.py --ros1 \
  --image-topic /rgb/image_raw \
  --camera-info-topic /rgb/camera_info \
  --cmd-vel-topic /cmd_vel \
  --status-topic /omniguard/status \
  --rate-hz 10 \
  --device auto \
  --output-dir /home/rapidlab/project/real_navigation/outputs \
  --goal-x-m 100.0 \
  --goal-y-m 0.0 \
  --point-goal-pose-source cmd_vel_integrated \
  --cmd-vel-integrated-linear-scale 1.0 \
  --cmd-vel-integrated-angular-scale 1.0 \
  --goal-distance-topic /omniguard/point_goal_distance
