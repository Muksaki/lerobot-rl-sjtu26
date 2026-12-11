> **本文档已过期，仅作历史留存，不要按这里的流程训练或部署。** 面向真机部署的仿真训练与上机说明以 [README_SIM2REAL.md](README_SIM2REAL.md) 为准。

# 期末大作业：仿真训练与真机部署

## 1. 项目目标

本项目的目标是在真机环境中，针对**分布内**和**外推**的物体布局，完成 SO101 机械臂的抓取—放置实验。

RL 有助于提升策略在外推布局上的泛化能力，但在真机上直接做 RL 的代价过高（采样效率、设备磨损、单次实验时间长）。因此流程是：

1. 在课题组提供的仿真环境中用遥操采集演示数据；
2. **按你们自己相机的实际位姿重渲染图像**，得到与真机视角一致的数据（见 §4）；
3. 在仿真中完成 BC 初始化与 RL 训练；
4. 把策略部署到真机，在课题组提供的布局图纸上评测。

真机评测包含 **3 个见过的布局**和 **3 个没有见过的布局**。物体摆放位置由课题组提供的图纸确定，按图纸 1:1 摆放即可复现。

---

## 2. 课题组提供的仿真环境

任务 ID：`LeIsaac-SO101-PickPlaceMulti-Cube-v0`，核心代码位于 `leisaac/source/leisaac/leisaac/tasks/pick_place_multi_cube/` 与共享模块 `pick_place_multi/`。

- **场景**（`pick_place_multi/pick_place_multi_env_cfg.py:103-193`）：白色桌面（`0.80 × 0.60 × 0.04 m`，顶面在世界系 `z = 0`），SO101 底座固定在 `(0, 0, 0.01)`。
- **四个标准物体**（`pick_place_multi/object_set.py:194-246`，对应资产 `assets/objects/duplo/{yellow_cube,blue_step,green_bridge,black_diag}.usda`；颜色已按真机实物更新，沿用原资产名以保持已采数据与布局兼容）：
  - slot 0 `yellow_cube`（目标）：两块 2×2 大颗粒积木竖叠，截面 `31.7 × 31.7 mm`、主体高 `38.4 mm`（含顶部凸点总高 `42.9 mm`），珊瑚橙色；
  - slot 1 `blue_step`（干扰物）：2 块错位台阶（`47.7 × 31.7 × 42.9 mm`），薄荷绿 / 浅青色；
  - slot 2 `green_bridge`（干扰物）：3 块搭桥（`63.7 × 31.7 × 42.9 mm`），暖黄色；
  - slot 3 `black_diag`（干扰物）：2 块对角错位（`47.7 × 47.7 × 42.9 mm`），炭黑色。

  ![四个标准物体模型渲染图](artifacts/duplo_objects_4.png)
- **放置区**（`object_set.py:65-71`、`cube_task.py:26-35`）：`10 × 10 cm` 的红色线框，有 3 个候选槽位（`ZONE_SLOTS`：slot 0 `(-0.0581, -0.1597)`、slot 1 `(0.0, -0.1700)`、slot 2 `(+0.0581, -0.1597)`），每个 episode 按布局指定。下图为三种槽位各选一个训练布局的正俯视示例（为避免遮挡工作区，机械臂收折于底座后方）：

  ![三个目标放置区槽位俯视布局示例](artifacts/zone_slots_3.png)
- **控制与相机**：
  - 控制频率 30 Hz（`sim.dt = 1/120`，`decimation = 4`），每局 30 s；
  - 夹爪执行器力矩上限 `gripper_effort_limit_sim` 在 `PickPlaceMultiCubeEnvCfg` 中直接设为 **`0.07 N·m`**（覆盖 `SO101_FOLLOWER_CFG` 默认的 `10 N·m`，与遥操脚本 `dynamic_reset_gripper_effort_limit_sim` 对 10 g 目标积木计算的 `0.067 N·m` 一致），确保遥操采集、状态回放、BC 仿真评测与并行 RL 训练在相同夹持动力学下运行，避免直接通过 `ManagerBasedRLEnv` 跑 RL/评测时因力矩过大将 10 g 方块穿透或弹飞，也无需在外部训练循环中每步额外覆盖力矩；
  - 前置相机 `front` 与腕部相机 `wrist` 均为 `640 × 640` RGB，任务默认前置相机位姿为 `FRONT_CAMERA_EYE = (-0.22, -0.55, 0.28)`、看向 `FRONT_CAMERA_TARGET = (0.00, -0.18, 0.02)`。
- **成功条件**：
  - 由 `success_easy` 判定，单步需同时满足 4 项并连续保持 `SUCCESS_HOLD_STEPS = 10` 个控制步：
    1. 目标所有 3D 角点投影完全落入 `10 × 10 cm` 线框内（`target_corners_in_zone`）；
    2. 任一外表面贴合桌面（该面 4 个角点距桌面顶面均 `< 1 cm`，`_some_face_on_table`）；
    3. 夹爪已松开（`gripper_joint > GRASP_OPEN_THRESH = 0.55 rad`，`mdp/observations.py:32`）；
    4. 夹爪参考点高于目标最高点 `3 cm` 以上。
- **语言描述与稀疏奖励**：
  - 任务句固定为 `"Pick up the yellow cube and place it in the target zone."`；
  - `CubeRewardsCfg` 仅提供**纯稀疏终止奖励** `sparse_success_reward`：只在成功终止那一控制步给一次 `1.0`（内部除以 `env.step_dt` 抵消 Isaac Lab `RewardManager.compute` 的 `* dt`），其余所有步均为 `0.0`，不提供额外稠密引导奖励。
- **视觉域随机化开关**（`pick_place_multi_cube_env_cfg.py:56-79`、`pick_place_multi_env_cfg.py:313-325, 446-562`、`mdp/events.py:426-622`）：
  - `randomize_camera_mount`（默认 `False`）：第一层相机位姿扰动（`mode="startup"`），启动时为每个并行 env 独立采一次固定安装误差（默认 `camera_mount_pos_m = 0.02` 即 `±2 cm`，`camera_mount_rot_deg = 3.0` 即 `±3°`），同一 env 内跨 reset 不变，用于模拟真机支架安装偏差（`events.py:randomize_camera_mount`）。
  - `randomize_camera`（默认 `True`）：第二层相机位姿扰动（`mode="reset"`），每次 reset 围绕安装基准（未开第一层则为缓存的名义位姿）均匀采样微抖（默认 `camera_jitter_pos_m = 0.005` 即 `±5 mm`，`camera_jitter_rot_deg = 0.5` 即 `±0.5°`），零累积漂移（`events.py:randomize_camera_pose`）。两层均只作用于 `front` 相机（`opengl` 约定），不扰动刚性挂在夹爪上的 `wrist` 相机。
  - `randomize_light`（默认 `False`）：光照强度随机化开关，**开不开由学生自行决定**。全局穹顶灯与平行光均作为 `/World/light`、`/World/distant_light` 单例挂在世界根下（避免多 env 并行渲染时光源叠加过曝）；开启 `randomize_light` 后，会在标称强度 `1200.0`（`scene.light.spawn.intensity`）上乘以均匀随机倍率（`dr_level="basic"` 为 `[0.8, 1.2]`，`full` 为 `[0.5, 1.5]`），避免连乘漂移（`events.py:504-550`）。
  - `randomize_color`（默认 `False`）：物块颜色固定烘焙在 `.usda` 资产中，默认不做 HSV 随机化。

---

## 3. 固定的内容与可调参数

课题组提供 `source/leisaac/leisaac/tasks/pick_place_multi/layouts/cube_layouts_60.json`（由 `PickPlaceMultiCubeEnvCfg` 的 `layout_file` / `layout_limit` / `layout_id` 控制采样，见 `pick_place_multi_cube_env_cfg.py:71-73` 与 `mdp/events.py:193-235`）：

- **50 个训练布局**（`layout_id` 0–49，默认 `layout_limit = 50`、`layout_sampling = "random"`），用于采集演示和 RL 训练。每次 reset 从前 50 个中随机抽取，也可设置 `env.cfg.layout_id = k` 固定到某一个。
- **10 个留出布局**（`layout_id` 50–59），不参与训练，只用于仿真评测和真机评测。

**"见过的 / 没有见过的"指的是是否参与过训练。** 留出布局可以拿来在仿真里评测，但不能用于训练或调参。

以下内容由课题组固定，**不要修改**：

- 积木的几何尺寸、放置区的位置与尺寸（`object_set.py`、`assets/objects/duplo/*.usda`）；
- 机器人底座的安装位姿（`pick_place_multi_env_cfg.py:360-361`、`object_set.py:7-13`）；
- `layouts/cube_layouts_60.json` 的内容；
- 成功判据（`pick_place_multi_cube/success.py`）。

原因是它们决定了布局是否合法、成功判据是否成立。

可以按你们的训练方案自由调整的，是**域随机化（DR）开关与幅度、图像增广、以及训练超参**（见 §5.2），例如 `dr_level`、`action_delay_max`、`randomize_light`、`randomize_camera_mount`、`randomize_camera` 及其范围参数，或在此基础上补充自定义的物理/视觉随机化。

---

## 4. 数据采集与仿真重渲染

这一节是本次作业与常规流程最大的不同，也是你们处理 sim2real 的主要手段。

### 4.1 遥操采集与 HDF5 记录结构

宿主机一键启动遥操采集：

```bash
# 默认 TASK=LeIsaac-SO101-PickPlaceMulti-Cube-v0
# 默认 DATASET=./datasets/ppm_cube_leader.hdf5
bash scripts/pick_place_multi/teleop_sparse_leader.sh
```

脚本位于 `scripts/pick_place_multi/teleop_sparse_leader.sh:21-25`，底层调用 `scripts/environments/teleoperation/teleop_se3_agent.py`，录制器使用 `StreamingRecorderManager`（`enhance/managers/recorder_manager.py:10-96`）配合 Isaac Lab 的 `ActionStateRecorderManagerCfg`（`IsaacLab/.../recorders_cfg.py:49-55`）与 `StreamingHDF5DatasetFileHandler`（`enhance/datasets/hdf5_dataset_file_handler.py:15-146`）。

每条录下来的 `data/demo_k` 会把**整张场景的初始状态与逐帧完整状态**一并写入 HDF5，而不只是动作和策略观测：

| HDF5 路径 | 来源（代码） | 形状 / 内容 | 用途 |
|---|---|---|---|
| `data/demo_k/initial_state/...` | `InitialStateRecorder` (`scene.get_state(is_relative=True)`) | `articulation/robot/{root_pose, root_velocity, joint_position, joint_velocity}` 及 `rigid_object/{yellow_cube, blue_step, green_bridge, black_diag, table, zone, zone_edge_*}/{root_pose, root_velocity}` | 复原开局整张场景 |
| `data/demo_k/states/...` | `PostStepStatesRecorder` (`scene.get_state(is_relative=True)`) | 同上，逐帧序列 `(T, 7)` / `(T, 6)` | 逐帧精确重放与重渲染，无需重新跑物理 |
| `data/demo_k/actions` | `PreStepActionsRecorder` | `(T, 6)` 控制动作 | BC / 动作重放标签 |
| `data/demo_k/obs/*` | `PreStepFlatPolicyObservationsRecorder` (`PolicyCfg`) | `joint_pos`、`front` (`T, 640, 640, 3`)、`wrist` (`T, 640, 640, 3`) 等 | 采集时的原始策略观测（**不含物体位姿**，物体位姿在 `initial_state` 和 `states` 里） |
| `data/demo_k.attrs` | `StreamingRecorderManager.export_episodes` (`recorder_manager.py:70-76`) | `layout_id`、`target_slot`、`layout_mode`、`task`、`success`、`seed`、`num_samples` | 布局复原、成功筛选、语言指令 |

> **采集注意事项**：
>
> 1. `teleop_sparse_leader.sh` 打开 `--dataset_file` 使用写模式，**再次启动指向同一文件名会覆盖旧文件**；续采请修改 `DATASET` 环境变量（例如 `DATASET=./datasets/ppm_cube_part2.hdf5`）。
> 2. 进程异常退出前若已分片 flush，末尾可能留下无 `success=True` 标记的未完成 demo；重渲染或转换数据集时注意过滤（`--skip_failed` 或检查 `demo.attrs["success"]`）。

### 4.2 状态重放与不同视角重渲染

仓库已提供状态重放与重渲染脚本 `scripts/pick_place_multi/replay_states.py`。

- **默认关闭全部 DR**（`disable_all_dr`，行 62–94）：强制设 `dr_level="none"`，关闭 `randomize_camera_mount` / `randomize_camera` / `randomize_light` / `randomize_color`，清除 `events` 上已挂载的 `domain_randomize_*` 项及观测噪声，确保重渲染画面干净、稳定（如需带 DR 渲染可加 `--enable_dr`）。
- **运动学逐帧还原**（`mode="state"`，行 563–615）：开局 `env.reset_to(initial_state)`，随后每帧执行 `env.scene.reset_to(as_batched_state(state_t), env_ids, is_relative=True)` → `env.sim.forward()` → `env.sim.render()` → `env.scene.update(...)`。因为直接写回记录状态，没有物理积分漂移；也支持 `--mode action` 走开环物理重放做对照。
- **重点可配置参数**（`build_arg_parser`，行 263–337）：
  - 数据集：`--dataset_file`（HDF5 路径）、`--select_episodes`（要渲染的 demo 下标，如 `0`）、`--video_file`（输出前置相机 H.264 mp4，30 fps，自动关闭实时节拍等待）、`--output_hdf5`（输出重渲染后的 HDF5：原样复制 `initial_state`、`states`、`attrs` 与其余 `obs` 字段，替换 `obs/front` 和 `obs/wrist`；第 `t` 帧图像是第 `t` 个动作执行前的场景，与 `obs/joint_pos`、`actions` 逐帧对齐；仅支持 `--mode state`，不能覆盖输入文件）、`--keep_sim_joints`（默认会把 `actions`、`obs/joint_pos` 等关节量换成真机 LeRobot 读数：手臂扣除零位偏差后归一化到 `[-100, 100]`，夹爪把仿真 `[-10°, 100°]` 线性对应到真机 `[21.402%, 97.470%]`，并在 demo 上标记 `joint_units="lerobot_real"`，`isaaclab2lerobot.py` 不再重复归一化；渲染仍用原始仿真关节角；加此参数则保留原始仿真弧度）、`--skip_failed`（跳过 `success=False` 的 demo）；
  - 相机：`--calibration PATH`，读取与 RL / 仿真评测相同的 `lerobot-rl-stu/calibration/camera.json`（位姿相对机器人底座，内参 `fx, fy, cx, cy` 与分辨率）。不写时 `find_calibration_file`（行 361–387）依次查找环境变量 `CALIBRATION_FILE`、`/lerobot-rl-stu/calibration/camera.json` 以及当前目录/脚本父目录下的相对路径（宿主机包装脚本 `replay_states.sh` 会另外读取 `CALIBRATION` / `LEROBOT_RL` 环境变量并转为 `--calibration` 传入）。视频帧与 HDF5 中的 `obs/front` 都是主点裁剪后的标定图像；JSON 里写了 `wrist` 时 `obs/wrist` 也按标定位姿渲染，否则用任务默认腕部相机。

**示例 1：容器内离屏重渲染指定视角视频（无需连接 WebRTC）**

```bash
/isaac-sim/python.sh scripts/pick_place_multi/replay_states.py \
  --headless --enable_cameras --device cuda:0 \
  --dataset_file ./datasets/ppm_cube_leader.hdf5 \
  --select_episodes 0 \
  --calibration /lerobot-rl-stu/calibration/camera.json \
  --video_file ./videos/ppm_cube/demo_0_rerender.mp4 \
  --pause_between 0
```

**示例 2：容器内把全部成功 demo 重渲染为训练用 HDF5**

```bash
/isaac-sim/python.sh scripts/pick_place_multi/replay_states.py \
  --headless --enable_cameras --device cuda:0 \
  --dataset_file ./datasets/ppm_cube_leader.hdf5 \
  --skip_failed \
  --calibration /lerobot-rl-stu/calibration/camera.json \
  --output_hdf5 ./datasets/ppm_cube_rerendered.hdf5
```

**示例 3：宿主机一键启动 WebRTC 实时查看重放**

```bash
DATASET=./datasets/ppm_cube_leader.hdf5 SELECT_EPISODES="0" \
  EXTRA_ARGS="--loop" \
  bash scripts/pick_place_multi/replay_states.sh
```

**按真机标定结果生成训练图像（完整流程）**：

1. **标定相机**：用图纸上的 ArUco 求相机相对机器人底座的位姿（外参），并从相机读取内参（`fx, fy, cx, cy`）与分辨率，写进 `lerobot-rl-stu/calibration/camera.json` 的 `front`。这份文件同时给重渲染、RL 和仿真评测使用。
2. **重渲染**：`replay_states.py` 读取该文件，设置前置相机的位姿和内参，用 `--output_hdf5` 写出图像替换后的 HDF5（见示例 2，可同时用 `--video_file` 导出 mp4 目检）。腕部相机默认仍是任务默认值；只有 JSON 里写了 `wrist` 且训练配置打开 `use_wrist_camera` 时，RL 才会使用腕部图像。
3. **转成 LeRobot BC 数据集**：在 LeRobot 环境中运行 `scripts/convert/isaaclab2lerobot.py`：
   ```bash
              python scripts/convert/isaaclab2lerobot.py \
                --repo-id local/so101_cube \
                --hdf5 ./datasets/ppm_cube_rerendered.hdf5
   ```
4. **训练与部署**：用重渲染并转换后的数据做 BC 初始化与 RL 训练；真机部署时相机保持在与渲染时相同的位置。

### 4.3 这样安排的好处

- **相机不阻塞数据采集**：先采数据，之后慢慢标定，不冲突。
- **一份数据服务不同设备**：换一台相机、换一个支架，只需重新渲染，不用重采。
- **相机位姿增广是免费的**：同一条轨迹可以用 `replay_states.py` 渲染多个相机位姿，直接当数据增广用，比训练时在线随机化更省算力。

### 4.4 注意事项

- **内参也要填对**。只填外参不填内参，像素尺度就和真机不一致。在 `lerobot-rl-stu/calibration/camera.json` 里同时填好 `fx, fy, cx, cy` 与 `width, height`，重渲染脚本和仿真适配器会通过 `src/starter/envs/calibration.py:apply_camera_calibration` 自动写入 `PinholeCameraCfg` 并按主点裁剪，不需要手动修改任务源码。
- **渲染完不要再挪相机**。重渲染用的位姿就是部署用的位姿。
- **目标在输入图里要够大**。建议把工作区（约 45 cm 宽）裁出来再缩放到 128×128 作为策略输入；如果方块在策略输入里小于 8 px，很难学（参考：3.17 cm 的方块在 1 m 外、87° 视场下只有约 10 px）。
- **重渲染解决的是"视角"，不解决"成像"**。真实镜头的噪声、曝光、白平衡、畸变仍然存在，这部分要靠视觉随机化（例如开启 `randomize_light=True`、`randomize_camera_mount=True` 或图像增广）处理。
- 腕部相机可以一起重渲染，但它的位姿是相对夹爪的手眼关系（写入 `calibration/camera.json` 的 `wrist` 字段，对应 `scene.wrist.offset`，`pick_place_multi_env_cfg.py:175-181`），需要单独标定。

---

## 5. 标定项与 Sim2Real Gap 处理

### 5.1 必做的两项标定

真正需要在真机上显式标定的只有两件事：

1. **机械臂标定（LeRobot 官方标定程序标一次即可）**
   - 直接按 LeRobot 官方流程运行一次机械臂标定，真机驱动就会把 6 个舵机的物理零位与行程归一化到标准范围（5 个臂关节 `[-100, 100]`，夹爪 `[0, 100]`）。
   - 不要直接调用 `leisaac.utils.robot_utils` 里的 `convert_leisaac_action_to_lerobot` / `convert_lerobot_action_to_leisaac`。它们只做 USD 限位到 LeRobot 标准范围的线性映射，没有零点偏差和真实舵机量程。仿真与真机读数的换算用 `leisaac.utils.so101_real.sim_to_real` / `real_to_sim`，说明见 `README_SIM2REAL.md`。
   - 因此**不需要**去手改 `lerobot.py` 里的 `init_state.joint_pos` 或关节限位（手改反而会破坏与标准模型的对应关系）。标定完成后，用同一组关节角目视核对一次仿真与真机姿态是否一致（排除舵机装反或零位偏半圈）即可。
2. **相机标定（服务于 §4 重渲染）**
   - 用图纸上的 ArUco 标定前置相机相对机器人底座的外参，并读取真实内参（`fx, fy, cx, cy`）与分辨率，写入 `lerobot-rl-stu/calibration/camera.json` 供 §4 重渲染、RL 与仿真评测共用；若同时使用腕部相机，另行标定其相对夹爪的手眼关系并写入同一文件的 `wrist` 字段（对应 `scene.wrist.offset`，`pick_place_multi_env_cfg.py:175-181`）。

### 5.2 Sim2Real Gap：不要求硬对齐，鼓励用域随机化覆盖

物体质量、物块/桌面摩擦、环境光照与色温、桌面背景、夹爪力矩与舵机刚度、控制与推理延迟等都属于 **sim2real gap**。这些物理和成像细节在仿真中很难逐项精确对齐，过度拟合单一标称值反而脆弱。**不要求也不建议在仿真中手动精确测量并逐项对齐这些参数**；鼓励各小组在这些维度上使用或扩展**域随机化（DR）与图像数据增广**，让策略具备应对在线 gap 的鲁棒性。

环境在 `pick_place_multi/pick_place_multi_env_cfg.py:313-340, 380-391, 446-562` 中已经内置了以下随机化维度与开关（`Cube-v0` 默认 `dr_level="basic"`、`randomize_camera=True`、`randomize_camera_mount=False`、`randomize_light=False`、`randomize_color=False`），具体如下：

| Sim2Real Gap 维度 | 已内置的随机化 / 开关 | 默认范围（`basic` / `full`） | 代码位置 |
|---|---|---|---|
| 物体质量 | `randomize_rigid_body_mass`（`dr_level` 控制，`startup`） | `0.8–1.2×` / `0.5–2.0×` | `pick_place_multi_env_cfg.py:458-468` |
| 物体静/动摩擦 | `randomize_rigid_body_material`（`dr_level` 控制，`startup`） | 静 `0.4–0.6`、动 `0.32–0.48` / 静 `0.25–0.75`、动 `0.20–0.60` | `pick_place_multi_env_cfg.py:469-481` |
| 舵机刚度/阻尼（夹爪与臂动力学） | `randomize_actuator_gains`（`dr_level="full"` 开启，`reset`）；夹爪标称力矩已内置统一为 `gripper_effort_limit_sim = 0.07 N·m` | `stiffness`、`damping` 均 `0.8–1.2×` | `pick_place_multi_env_cfg.py:482-494`、`pick_place_multi_cube_env_cfg.py:75, 85-87` |
| 控制与通信延迟 | `action_delay_max`（`dr_level="full"` 时默认 `≥ 2` 步，需配合 `rl_action_mode`） | 每局在 `[0, action_delay_max]` 步内随机延迟 | `pick_place_multi_env_cfg.py:340, 380-381, 401-435` |
| 相机安装偏差与微抖 | `randomize_camera_mount`（`startup`）+ `randomize_camera`（`reset`） | 默认 `±2 cm / ±3°`（关）+ `±5 mm / ±0.5°`（开） | `pick_place_multi_cube_env_cfg.py:76-77`、`pick_place_multi_env_cfg.py:495-536`、`mdp/events.py:459-501` |
| 光照强度 | `randomize_light`（默认 `False`，由学生决定是否开启；作用于 `/World/light` 单例全局光） | 穹顶灯标称 `1200.0` × `[0.8, 1.2]` / `[0.5, 1.5]` | `pick_place_multi_cube_env_cfg.py:78`、`pick_place_multi_env_cfg.py:195-204, 537-547`、`mdp/events.py:504-550` |
| 物体颜色外观 | `randomize_color`（默认 `False`，`reset`） | HSV 色相 `±8° / ±15°`、饱和度与明度缩放 | `pick_place_multi_cube_env_cfg.py:79`、`pick_place_multi_env_cfg.py:548-560`、`mdp/events.py:587-622` |

**鼓励小组进一步探索的随机化方向**（可作为加分消融实验）：

- **桌面摩擦与物理扰动**：当前 `table.spawn` 未显式设置 `physics_material`（`pick_place_multi_env_cfg.py:103-112`），可按需补充并在 `startup` 做随机化；也可调宽 `mass_scale` / `mu_scale` 或显式增大 `action_delay_max`。
- **光照方向、色温与背景**：除 `randomize_light`（穹顶灯强度）外，可随机化 `scene.distant_light`（行 200–204）的方向/强度/颜色，或在桌面后方增加随机纹理背景。
- **离线多视角重渲染 + 训练端图像增广**：利用 `replay_states.py` 对同一批轨迹渲染多组相机位姿（§4.2），并在策略训练端叠加亮度/对比度/色彩抖动、高斯噪声与随机裁剪。

---

## 6. 仿真中的 BC / RL 训练与评测

§4 产出了按真机视角重渲染、并转换为 LeRobot 格式的演示数据，§5.2 列出了可用的域随机化开关。本节说明如何用课题组提供的 starter 代码 `lerobot-rl-stu/startcode-lerobot` 在 `LeIsaac-SO101-PickPlaceMulti-Cube-v0` 上完成 **BC 初始化 → RL 训练 → 留出布局仿真评测**。真机部署不在本节范围内。

本节命令默认在 `lerobot-rl-stu/startcode-lerobot/` 中执行，下文代码路径均相对于该目录。示例策略 `SmallCNNPolicy` 和配置里的默认短跑参数只用于**验证管线能跑通**，**不保证完成任务**。能跑通训练、loss 下降、获得非零仿真成功率是三个不同的验收结果；本节第 6.4 小节列出的模块需要各小组自行设计和实现。

### 6.1 目录布局与运行环境

推荐目录如下，BC 默认数据路径 `../datasets/ppm_cube` 对应该布局：

```text
lerobot-rl-stu/
  startcode-lerobot/
    configs/                  # pick_place_cube / bc_ / rl_ / eval_pick_place_cube.yaml
    src/starter/
  datasets/ppm_cube/          # §4.2 第 3 步转换得到的 LeRobot v2.1 数据集
```

`isaaclab2lerobot.py` 默认把数据集写到 `$HF_LEROBOT_HOME/<repo-id>`（未设置时为 `~/.cache/huggingface/lerobot/local/so101_cube`）。转换完成后把该目录复制到 `lerobot-rl-stu/datasets/ppm_cube`，或在训练时用 `--data-path` 指向它。使用软链接时，链接目标也必须挂进容器。

**三类命令对运行环境的要求不同：**

| 命令 | 是否需要 Isaac | 说明 |
|---|---|---|
| `starter.scripts.inspect_dataset`、`starter.training.train_bc` | 否 | 离线读取 LeRobot 数据集，任意装有 torch 的 Python 环境即可：`python -m pip install -e ".[data]"`（`[data]` 安装 `pyarrow` 与 `av`，用于读 Parquet 和 MP4） |
| `starter.scripts.smoke_test`、`starter.training.train_rl`、`starter.evaluation.evaluate` | 是 | 需要 Isaac Lab + LeIsaac，在课程镜像 `isaac-lab:4.5.0-v2.1.1-leisaac-v0.1.2-src` 中运行；镜像内 `/leisaac` 已包含 `pick_place_multi_cube` 任务 |

需要 Isaac 的命令有两种运行方式：

1. **宿主机直接执行，自动进容器**（`src/starter/envs/container.py:55-170`）：当前解释器找不到 `isaaclab` / `leisaac` 时，`python -m starter...` 会以同样的参数在课程镜像里重新执行自己，并把整个 `lerobot-rl-stu` 按原路径挂进去。前提是设置 `ISAAC_CACHE`，并在其中建好 `kit ov pip glcache computecache logs data documents` 8 个子目录。若课题组更新了 leisaac 仓库、需要使用本地版本而非镜像内置版本，再设置 `LEISAAC_LOCAL_PATH=<你的 leisaac 仓库根目录>`，脚本会把它挂入容器并放到 `PYTHONPATH` 最前面（`envs/pick_place_cube.py:91-121`）。镜像名可用 `LEISAAC_IMAGE` 覆盖。
2. **手动进入容器**：设备与缓存挂载方式与 §4.1 的 `teleop_sparse_leader.sh` 相同，额外加 `-v "$LEROBOT_RL:/lerobot-rl-stu"`。进入后执行：
   ```bash
            cd /lerobot-rl-stu/startcode-lerobot
            export PYTHONPATH="$PWD/src:/leisaac/source/leisaac:$PYTHONPATH"
            /isaac-sim/python.sh -m starter.scripts.smoke_test --config configs/pick_place_cube.yaml --steps 80 --layout-id 0
   ```

smoke test 会输出 `reset` 后的图像形状、`layout_id`、本体向量维度，以及特权状态各字段的形状（`src/starter/scripts/smoke_test.py:28-107`）。**这一步不通过，不要开始训练。**

### 6.2 starter 中的 Cube 环境

starter 不直接把 Isaac 的观测字典交给策略，而是由适配器 `PickPlaceCubeEnvAdapter`（`src/starter/envs/pick_place_cube.py:134-590`）统一完成批维、数据类型、图像布局、动作单位与终止信号的转换。BC、RL 与评测代码都只看到下面这套 Gym 风格接口。

**创建方式**（`_make_raw_env`，行 210–254）：用 YAML 中 `env:` 段的参数构造 `PickPlaceMultiCubeEnvCfg(**cfg_kwargs)`，因此 §2 和 §5.2 中的 DR 开关在构造时就会生效；随后清空 `recorders`（RL/评测不导出 HDF5），通过 `_apply_calibration`（行 256–269）应用 `calibration_file` 中的相机标定，切换为 `so101leader` 绝对关节位置动作，并把 `episode_length_s` 设为 `max_episode_steps × step_dt`（默认 900 步，即 30 s）。YAML 字段与环境配置的对应关系见 `src/starter/envs/factory.py:16-47`：

| YAML `env.` 字段                                                                                                        | 对应 `PickPlaceMultiCubeEnvCfg` / 适配器行为                    |
| --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `dr_level`、`randomize_camera_mount`、`randomize_camera`、`randomize_light`、`randomize_color`、`gripper_effort_limit_sim` | 同名字段，含义见 §2、§5.2                                         |
| `layout_limit`、`layout_sampling`、`layout_id`                                                                          | 同名字段，含义见 §3；`layout_id` 为默认值，`reset(layout_id=k)` 可逐回合覆盖 |
| `calibration_file`、`use_wrist_camera`                                                                                 | 相机标定 JSON 路径（默认 `../calibration/camera.json`），以及是否把腕部图像水平拼在右侧 |
| `camera`、`image_height`、`image_width`                                                                                 | 策略取哪个相机，以及单视角缩放后的输入分辨率（默认 `front`、`64×64`；开腕部相机时总宽为 `2 × image_width`） |
| `max_episode_steps`、`control_hz`、`include_ee_in_proprio`                                                              | 回合时限、控制频率、本体向量是否带末端位置                                    |
| `n_envs`、`sim_device`                                                                                                 | 并行环境数与仿真设备；**当前适配器只读写第 0 个环境，**`n_envs` **必须为 1**（见 6.4） |

**观测、动作与反馈**：

- `env.reset(seed=None, *, layout_id=None)` 返回 `(Observation, info)`；`env.step(action)` 返回 `(Observation, reward, terminated, truncated, info)`。
- **修复：丢弃每个 episode 初始化前的第一帧。** Isaac 在 `reset` 刚返回时，相机里仍是场景初始化完成之前的那一帧：四根红边叠在放置区中心，看起来像十字架，桌面外的地毯也还没画上。适配器 `_drop_spawn_frame`（`src/starter/envs/pick_place_cube.py:315-339`）用当前关节目标再走一步控制，丢掉这一帧，`reset` 交给策略的是红框和地毯都已就位的画面。这一步不计入 `episode_length_buf`，回合仍从第 0 步开始，时限仍是 `max_episode_steps`。
- `Observation.image`：RGB，`uint8`，形状 `(image_height, image_width, 3)`（开启 `use_wrist_camera` 时为 `(image_height, 2 * image_width, 3)`）。Isaac 按 `calibration/camera.json` 渲染的图像在 `_policy_image` / `_crop` / `_resize`（行 388–445）中先做主点裁剪，再用最近邻索引取样缩放到目标分辨率。
- `Observation.proprio`：21 维（`include_ee_in_proprio=false` 时 18 维），依次是 6 维关节位置、6 维关节速度、6 维上一步动作（均为电机单位）和 3 维末端位置（`src/starter/interfaces/observation.py:79-100`）。**策略输入中不含任何物体或放置区真值。**
- `action`：6 维**绝对关节位置目标**，LeRobot 电机单位（前五维 `[-100, 100]`，夹爪 `[0, 100]`），与 §5.1 机械臂标定后的真机范围和 `isaaclab2lerobot.py` 的转换结果一致。适配器先裁剪到合法范围，再用 `motor_to_radians`（`src/starter/interfaces/action.py:164-167`）换算为 Isaac 关节弧度。策略不能直接输出弧度。
- `reward`：公开奖励，与 §2 的稀疏终止奖励一致，`success_easy` 触发的那一步为 `1.0`，其余为 `0.0`。
- `info`：`success`、`termination_reason`（`success` / `dropped` / `timeout` 等）、`episode_id`、`step_id`、`layout_id`、`env_name`、`reward_total`（**该步**公开奖励，不是累计回报）。`dropped` 来自 `object_dropped` 终止项：**任一**物体（包括干扰物）在底座坐标系下低于 `-5 cm`（即掉下桌面）或离开工作区半径，回合即终止（`pick_place_multi/mdp/terminations.py:77-84`）。

**特权状态**：`env.get_privileged_state()`（行 484–520）返回 `PickPlaceCubePrivilegedState`（`src/starter/envs/pick_place_cube_privileged.py`），坐标均为环境局部坐标系（世界坐标减去 `env_origins`），单位米：

| 特权字段 | 含义与单位 |
|---|---|
| `cube_pos` | 目标 `yellow_cube` 根位置，`(3,)` |
| `zone_pos` | 放置区中心，`(3,)`；放置区边长 `0.10 m` |
| `robot_base_pos` | 机器人底座位置，`(3,)` |
| `ee_jaw_pos` | 末端 jaw 参考点位置（`ee_frame` 第 1 个目标），`(3,)` |
| `gripper_joint_rad` | 仿真夹爪关节角，弧度；`> 0.55 rad` 视为松开。**不是**策略使用的电机单位 |
| `distractor_positions` | `(blue_step, green_bridge, black_diag)` 的位置，`(3, 3)` |
| `layout_id` | 当前布局编号（0–49 训练，50–59 留出） |

**特权字段只能用于训练奖励或调试，不能放进策略** `Observation`**，也不能在评测推理中读取。**

**三份配置的分工**：

| 配置 | 用途 | 关键默认值 |
|---|---|---|
| `configs/pick_place_cube.yaml` | smoke test | 与 RL 相同的环境设置 |
| `configs/bc_pick_place_cube.yaml` | 离线 BC | `data.path: ../datasets/ppm_cube`，`data.action_units: motor`，按 episode 划分 25% 验证集 |
| `configs/rl_pick_place_cube.yaml` | 在线 RL | `dr_level: basic`，`layout_limit: 50` + `random`（只采训练布局），`randomize_camera: true` |
| `configs/eval_pick_place_cube.yaml` | 统一评测 | `dr_level: none`，关闭全部视觉 DR，`eval.layout_ids: [50 … 59]`，确定性动作，900 步时限 |

### 6.3 起步命令

```bash
# 在 startcode-lerobot/ 中。数据检查与 BC 可以离线执行；RL 与评测需要 Isaac（见 6.1）。
python -m starter.scripts.inspect_dataset --path ../datasets/ppm_cube
python -m starter.training.train_bc --config configs/bc_pick_place_cube.yaml --epochs 1 --max-frames 1000

# RL 从头训练（冒烟规模：1 次更新、采 900 步）
python -m starter.training.train_rl --config configs/rl_pick_place_cube.yaml --num-updates 1 --rollout-steps 900

# 用 BC checkpoint 初始化 PPO；路径须在 RL 运行环境内可见
python -m starter.training.train_rl --config configs/rl_pick_place_cube.yaml --bc-checkpoint outputs/bc/checkpoint.pt

# 数据集不在 ../datasets/ppm_cube 时
python -m starter.training.train_bc --config configs/bc_pick_place_cube.yaml --data-path /path/to/ppm_cube
```

- `inspect_dataset` 打印数据集版本、帧数、字段名与形状。`isaaclab2lerobot.py` 产出的是 LeRobot **v2.1**，`action` / `observation.state` 已是电机单位，因此 BC 配置使用 `action_units: motor`（`src/starter/data/hf_adapter.py:81-87`）。若改用 v3 数据或其它单位，需要先核对并改写 `hf_adapter.py`。
- 三个脚本共用 `--config`、`--seed`、`--device`、`--checkpoint`（输出路径）、`--log-dir`（`src/starter/config.py:49-72`）。配置默认 `device: cpu`，有 GPU 时加 `--device cuda`。
- BC 产出 `outputs/bc/checkpoint.pt` 与 `train_log.json`；RL 产出 `outputs/rl/checkpoint.pt` 与逐次更新的 `train_log.json`。
- `--bc-checkpoint` 覆盖 `ppo.bc_checkpoint_path`，两者都未设置时随机初始化。加载时会逐项比较 BC 与 RL 的观测规范（相机、分辨率、本体维度、控制频率）和动作规范，不一致直接报错（`src/starter/training/train_rl.py:30-51`）。因此 **BC 与 RL 配置里的** `camera`**、**`image_height`**、**`image_width`**、**`include_ee_in_proprio` **必须保持一致**。只加载可信的 PyTorch checkpoint。

### 6.4 需要完成的模块

下表是各小组需要（或可以）编写的部分。请保持成功判定和统一评测协议不变。

| 部分               | 文件/位置                                                                                                                                                        | 需要完成的逻辑与约束                                                                                                                                                                                                                                                                                                        |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **仿真相机标定** | `lerobot-rl-stu/calibration/camera.json`、`src/starter/envs/calibration.py` | RL 和仿真评测的前置相机从这份 JSON 读取（`env.calibration_file`，三份仿真配置都指向它）。把 `front` 换成真机标定：位姿相对机器人底座，`convention` 用 `opencv`（光轴 +Z）或 `opengl`（光轴 -Z）。仓库里的文件只是任务默认相机，不替换就和重渲染视角不一致。`use_wrist_camera: true` 时把腕部图像拼在右侧，图像宽度加倍；JSON 里写了 `wrist` 就覆盖腕部相机，不写则用任务默认腕部相机。BC 与 RL 的 `use_wrist_camera` 和分辨率必须一致 |
| **图像预处理**        | `src/starter/envs/pick_place_cube.py:_policy_image` / `_resize`（行 388–445）、`src/starter/data/hf_adapter.py:_as_uint8_hwc`（行 453–468）、`src/starter/interfaces/vision.py` | 两个入口目前均用最近邻索引取样把图像缩放到 `image_height × image_width`；如需改用双线性/区域插值或按 §4.4 先裁工作区再缩放（例如 128×128），建议统一抽成同一个函数，在**标定裁剪后的原分辨率**上对训练数据和环境观测**同时**生效，并同步修改三份配置的 `image_height` / `image_width`                                                                                                                                 |
| **策略模型**         | `src/starter/interfaces/model.py`、`interfaces/policy.py`、`src/starter/utils.py:build_policy`                                                                 | `SmallCNNPolicy.features`（`model.py:74-83`）目前**只用图像特征**，本体融合分支被注释掉了。可以补上融合，或换成时序模型、Transformer 等。需实现 `PolicyModel` 的 `act` / `forward` / `update` / `save` / `load`；若要复用现有 PPO，还要提供 `act_with_info`、`evaluate_actions` 与价值头。换模型时同步修改 `build_policy`，否则 BC、RL 仍会构造示例模型                                             |
| **BC 数据**        | `configs/bc_pick_place_cube.yaml`、`src/starter/data/`                                                                                                        | 只使用训练布局（`layout_id` 0–49）上采集的成功 demo（转换脚本已跳过 `success=False` 的 demo 与每条开头 5 帧）。注意 v2.1 加载器只填入关节位置和上一步动作，**关节速度与末端位置全为 0**，而环境会给出真实值；启用本体融合时，要么在策略中屏蔽这几维，要么在转换时补录                                                                                                                                                  |
| **BC 算法**        | `src/starter/algorithms/bc.py`、`training/train_bc.py`                                                                                                        | 损失、§5.2 所述图像增广、历史帧 / 动作分块、采样与训练配方。                                                                                                                                                                                                                                                                                |
| **奖励塑形**         | `src/starter/rewards/pick_place_cube.py:shape_reward`                                                                                                        | 默认只返回稀疏公开奖励。可利用 6.2 的特权状态设计接近、抓取、抬起、搬运、放置、松爪等阶段奖励，以及碰倒干扰物的惩罚。**注意**：Isaac Lab 在终止那一步内部就会自动 reset，所以在 `terminated or truncated` 为真的那一步，`get_privileged_state()` 和 `info["layout_id"]` 已经属于**下一回合的初始场景**；依赖物体几何的奖励项在这一步应跳过，改用 `public_reward` / `terminated` 判断                                                     |
| **RL 算法**        | `src/starter/algorithms/reference/ppo.py`、`training/train_rl.py`、`configs/rl_pick_place_cube.yaml`                                                           | 参考 PPO（GAE + clip）只用于教学。可调整超参与采样规模，设计 BC 初始化后的保守更新（如减小初始 `log_std`、加入 BC / KL 正则、先只训练价值头），或自行实现其它算法。PPO 在每步 `step` 之后、下一次 `reset` 之前调用 `shape_reward`（`ppo.py:120-145`）                                                                                                                                           |
| **并行采样（可选）**     | `src/starter/envs/pick_place_cube.py`                                                                                                                        | 适配器目前固定取第 0 个环境（观测 `img[0]`、动作 `reshape(1, -1)`），只支持 `n_envs: 1`。若要利用 Isaac 并行加速 RL，需要把观测、动作、终止与特权状态改为批量版本，并同步修改 `RolloutBuffer` 与 PPO                                                                                                                                                                            |
| **训练期域随机化**      | `src/starter/envs/factory.py:16-47`、`envs/pick_place_cube.py:144-254`                                                                                        | 适配器只透传 6.2 表中的开关。`dr_scale`、`camera_*_pos_m` / `camera_*_rot_deg`、自定义 DR 事件等需要在两处同时加参数。`action_delay_max` 只对 `rl_action_mode` 下的 `Delayed*` 动作项生效，而适配器固定使用 `so101leader` 绝对关节动作（行 241），要模拟控制延迟需自行实现。**评测配置保持关闭 DR**                                                                                               |
| **策略评测适配**       | `src/starter/evaluation/evaluate.py`、学生模型                                                                                                                    | 自定义策略类提供 `@classmethod load(path, device=...)` 后，用 `--policy-class package.module:ClassName` 加载，复用统一评测协议与输出                                                                                                                                                                                                       |

### 6.5 统一仿真评测

**评测协议**：`src/starter/evaluation/evaluate.py:131-198`接收已构造的策略。对 `eval.layout_ids` 中的第 `i` 个布局调用 `env.reset(seed=基础种子+i, layout_id=layout_ids[i])`，然后循环 `policy.act(obs, deterministic=True)` 与 `env.step(action)`，直到 `terminated`、`truncated` 或达到 900 步。

默认配置对 10 个留出布局（50–59）各评测 1 回合，关闭全部 DR，使用确定性动作。结果写入 `--log-dir`：

- `metrics.json`：成功率、回合长度均值/中位数、成功回合长度、平均公开回报、超时率、失败类别计数（来自 `termination_reason`，例如 `dropped` / `timeout`），以及逐回合记录；
- `episodes.csv`：逐回合数据，**含** `layout_id` **列**，可直接列出每个留出布局的成败。

```bash
# 需要 Isaac。在留出布局 50–59 上评测 RL 策略
python -m starter.evaluation.evaluate \
  --config configs/eval_pick_place_cube.yaml \
  --checkpoint outputs/rl/checkpoint.pt \
  --log-dir outputs/eval_rl_heldout

# 同一策略在部分训练布局上的表现（"见过的"布局），用于对比分布内 / 外推
python -m starter.evaluation.evaluate \
  --config configs/eval_pick_place_cube.yaml \
  --checkpoint outputs/rl/checkpoint.pt \
  --layout-ids 0 1 2 3 4 5 6 7 8 9 \
  --log-dir outputs/eval_rl_train
```

- `--layout-ids` 覆盖配置中的布局列表；`--num-episodes N` 只取布局列表的前 `N` 个，不会超出列表长度。
- BC 策略同样用 `--checkpoint outputs/bc/checkpoint.pt` 评测，建议 BC、BC+RL、从头 RL 三者在同一配置下对比。
- 比较不同策略时，固定种子、布局列表、时限、图像分辨率和其余环境配置。**留出布局只用于最终报告**；调参请在训练布局上进行（例如从 0–49 中自留一部分，训练时用 `layout_limit` 排除）。
- 仿真评测的相机必须与训练数据一致，即 6.4 第一行的标定视角；评测配置会读取 `env.calibration_file`（默认 `../calibration/camera.json`）并关闭相机抖动，请确保其中的 `front` 已替换为真机标定。

**自定义策略**：直接调用评测只要求对象实现 `act(Observation, deterministic=False) -> np.ndarray`，返回有限的 6 维电机单位动作。随机策略示例 `src/starter/evaluation/random_policy.py` 只用于验证评测接口，**不应预期成功**：

```bash
python -c "from starter.evaluation.random_policy import RandomPolicy; RandomPolicy().save('outputs/random/policy.json')"
python -m starter.evaluation.evaluate \
  --config configs/eval_pick_place_cube.yaml \
  --policy-class starter.evaluation.random_policy:RandomPolicy \
  --checkpoint outputs/random/policy.json \
  --log-dir outputs/eval_random
```

也可以在已配置 Isaac 的同一 Python 进程中调用：

```python
from starter.config import resolve_config
from starter.evaluation.evaluate import evaluate_policy
from starter.evaluation.random_policy import RandomPolicy
from starter.envs.pick_place_cube import shutdown_sim_app

cfg = resolve_config("configs/eval_pick_place_cube.yaml")
cfg["logging"]["dir"] = "outputs/eval_random_python"
result = evaluate_policy(RandomPolicy(), cfg, shutdown=False)
print(result["summary"])
shutdown_sim_app()  # 关闭 Isaac Kit 后进程可能直接结束，因此放在最后。
```

离线 BC 的验证 loss 不能代替仿真成功率评测；仿真成功率也不能代替 §1 所述的真机评测。

---

## 7. 流程

```
机械臂官方标定 → 遥操采集（录状态） → 相机标定 → 重渲染 → 转 LeRobot 数据集 → BC → RL（结合 DR） → 留出布局仿真评测 → 真机部署
```

1. **机械臂标定**：用 LeRobot 官方标定程序完成真机标定，确认仿真与真机姿态一致。
2. **遥操采集**：用 `scripts/pick_place_multi/teleop_sparse_leader.sh` 在 50 个训练布局上采集演示（录下 `initial_state` 和逐帧 `states`）。此时用什么相机、什么视角都不影响后续。
3. **相机标定**：ArUco 求外参，读内参，写进 `lerobot-rl-stu/calibration/camera.json`。
4. **重渲染**：基于 `scripts/pick_place_multi/replay_states.py` 按标定结果重渲染训练图像并写出 HDF5，再用 `scripts/convert/isaaclab2lerobot.py` 转成 LeRobot 数据集。
5. **仿真训练**（见 §6.1–6.4）：先跑通 smoke test，确认仿真前置相机已读取标定文件；用重渲染数据训练 BC，再以 BC 权重初始化、结合 §5.2 的域随机化与图像增广做 RL。
6. **仿真评测**（见 §6.5）：在留出布局 50–59 和部分训练布局上分别评测 BC 与 BC+RL 策略，保存 `metrics.json` / `episodes.csv`。
7. **部署**：相机保持与重渲染时相同的位置。

**依赖关系**：调整 DR 配置或训练策略时，重渲染后的数据仍然有效，只需重新训练；相机位姿改了，需要更新 `calibration/camera.json` 并重新渲染（仿真环境、RL 与评测会自动读取同一份标定文件），但**不需要重新采集**。

---

## 8. 需要提交的东西

1. `calibration/camera.json`（及说明）：相机外参、内参、分辨率、标定方法与日期，以及机械臂已完成官方标定的记录。
2. **改动清单**：`git diff` 或 patch，说明你们启用/调整了哪些域随机化配置、训练改动。
3. **仿真评测结果**：BC 与 BC+RL 策略在留出布局 50–59（及所选训练布局）上的 `metrics.json` / `episodes.csv`，以及对应的训练与评测配置。
4. **真机部署 Demo**：策略部署到真机后，在评测布局图纸上的运行录像及成功率记录。
5. **实验报告**：完整说明标定与重渲染等流程、BC 与 RL 方法（网络结构、奖励塑形、域随机化/数据增广等设计）、仿真与真机评测结果分析、失败案例总结及对比消融结论。
6. **对比消融与拓展实验（加分）**：不限定具体题目，重点看能否围绕自己的方法或假设设计合理的对比实验，并用仿真或真机数据得出有依据的结论（如算法/奖励设计、视角重渲染、域随机化或数据增广等方向的对照）。在不影响标准评测基准的前提下，鼓励在加分实验中充分修改任务源码，客制化新的目标仿真测试环境乃至真机测试环境，并在报告中展示设计与结果。

---

## 9. 常见错误清单

1. 自行改了物体尺寸、颜色或放置区 → 违反标准化要求，且布局可能失效。
2. 手改 `lerobot.py` 里的关节限位或零位，而不是跑 LeRobot 官方标定程序 → 破坏与 `robot_utils.py` 映射关系的对齐。
3. 渲染完又挪了相机 → 重渲染白做，训练与部署视角不一致。
4. 只改了外参、没改内参或分辨率 → 像素尺度与真机不符。
5. 用采集时的相机原图训练，忘了重渲染。
6. 训练时完全关掉所有域随机化与图像增广 → 策略过拟合仿真外观与理想动力学，真机掉点严重。
7. 重复运行 `teleop_sparse_leader.sh` 未修改 `DATASET` → 新启动以写模式覆盖已有 HDF5，旧演示丢失。
8. 用标定视角重渲染数据训练 BC，却在默认相机位姿的仿真里做 RL / 评测 → 训练与评测视角不一致，仿真成功率失真。
9. BC 与 RL 配置的相机、分辨率或 `include_ee_in_proprio` 不一致 → `--bc-checkpoint` 加载时报规范不匹配。
10. 用留出布局 50–59 调参或采集演示 → "没有见过的布局"不再成立，外推结论无效。
11. 在终止步用 `get_privileged_state()` 计算塑形奖励 → 读到的是自动 reset 后下一回合的场景。
12. 把 `get_privileged_state()` 中的方块/放置区真值放进策略观测（`Observation`）或在推理中读取 → 违反视觉策略边界且真机无法获取；特权状态只能用于训练期的奖励塑形（`shape_reward`）。
