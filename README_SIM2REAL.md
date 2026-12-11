# 真机部署训练指南（Sim2Real）

本文档是当前有效的说明：仿真里为真机部署所做的数据重渲染、BC / RL 训练，以及上机评测，都按这里执行。仓库里的 [README.md](README.md) 已过期，只留作历史记录，其中的相机标定、场景和分辨率描述不要再照做。

下文说明仿真环境与课题组真机评测台之间的对齐约定、部署前必做步骤、常见坑位与残余 Sim2Real Gap 的处理。

> **核心结论（先看这 5 条）**
>
> 1. **底座垫高约 40 mm**：真机机械臂底座需稳固垫高 **40.1 mm**（front 相机不动），以匹配已采集遥操数据与仿真桌面高度。
> 2. **front 不去畸变，wrist 必须去畸变**：front 相机直接喂原始 1280×720 鱼眼图；如果用到 wrist 相机，真机原始 640×480 图**必须先用本文档 §3.2 的** `K_new` **去畸变**再输入策略。
> 3. **动作与状态直接用 LeRobot 真机读数**：重渲染数据集与 `startcode-lerobot` 仿真环境已经完成精确的零点偏差、舵机量程与夹爪换算，**部署时策略直接读/写 LeRobot** `use_degrees=False` **数值，不要再二次加减偏置**。
> 4. **插拔相机后先恢复硬件参数**：相机参数不掉电保存，每次上机前必须按 §1.3 恢复并校验两台相机的 UVC 硬件参数；**不要动相机支架、不要动焦距、不要重跑机械臂标定**。
> 5. **残余 Gap 靠训练期 DR / 增广覆盖**：标定残差（~6–7 px）、wrist 自动白平衡（AWB）偏色、光照与控制延迟不会在仿真中硬对齐，需要通过域随机化与图像增广解决。

---

## 1. 硬件与评测台准备

### 1.1 机械臂底座垫高 40.1 mm

- **原因**：已采集的遥操数据与仿真任务中，桌面顶面位于环境坐标 `z = 0`，机器人 `base` 原点位于 `z = 0.01 m`，而 SO101 底座网格最低支撑面位于 `base` 系 `z = 0.03008 m`。因此仿真中底座底面比桌面高 **40.08 mm**（`BASE_LIFT = 0.0400817 m`）。
- **真机做法**：
  - 在真机机械臂底座下方垫一块高度尽量接近 **40 mm（标称 40.1 mm）** 的刚性垫块，用夹具固定牢靠，避免机械臂运动时底座晃动。
  - **front 相机支架保持原位不动**，不需要因为垫高底座而挪动或重标相机。
- **对应外参文件**：
  - 垫高后的统一外参为 `leisaac/assets/cameras/correction_camera_raised.json`，由原底座贴桌标定 `correction_camera_updated.json` 沿底座 `+Z` 平移 `40.0817 mm` 推导得到（旋转不变，相机在底座坐标系中的位置从 `(252.17, 101.59, 361.36) mm` 变为 `(252.17, 101.59, 321.28) mm`）。
  - 如果实际垫块高度与 40.1 mm 相差超过几毫米，桌面物体在底座系里会整体偏高/偏低；应以实测高度为准同步更新 `BASE_LIFT` 与 `correction_camera_raised.json`。

### 1.2 机械臂舵机标定、舵机量程重映射、关节零点偏差已经标定完成

这三个概念分别负责不同环节的对齐，**课题组已经全部标定好并接入了主流程**：

1. **舵机标定文件（**`calibration/so101_follower.json`**）——真机驱动直接加载**
   - **是什么**：LeRobot 驱动连接真机从臂时读取的配置文件，记录了 6 个舵机的零位偏移（`homing_offset`）和活动行程上下限（`range_min` / `range_max`，单位为 12 位编码器 tick `0~4095`）。
   - **怎么用**：LeRobot 驱动靠它把原始舵机 tick 归一化成 `[-100, 100]`（5 个臂关节）和 `[0, 100]`（夹爪百分比）。**上真机时必须直接加载仓库里的** `calibration/so101_follower.json`**，不要重跑官方标定**（重跑会改写舵机内部寄存器，导致后面的量程与零偏全部失效）。
2. **舵机量程常量（**`MOTOR_RANGE_TICKS` **/** `ARM_HALF_SPAN_DEG`**）——仿真与数据自动换算用**
   - **是什么**：由上述 `range_min` / `range_max` 算出的各关节真实半行程角度（`half_span_deg = (range_max - range_min) / 2 * 360 / 4095`），外加夹爪真机开合百分比端点（全闭 `21.402%` ↔ 全开 `97.470%`）。
   - **为什么需要**：真机 LeRobot 的 `[-100, 100]` 对应的是每个舵机各自标定的真实物理行程，**并不是**仿真 URDF 里的默认关节限位（如 `±110°`），也不是夹爪 `0% ~ 100%`。没有这组量程常量，仿真弧度和真机读数之间就会出现比例错位。
3. **关节零点偏差（**`JOINT_BIAS_DEG` **/** `ARM_BIAS_DEG`**）——仿真与数据自动换算用**
   - **是什么**：真机从臂的机械零位（LeRobot `0°`）与仿真 URDF 模型的 `0°` 之间存在固定的装配与定义偏差：`q_urdf_deg = q_lerobot_deg + bias_deg`（前 4 个关节约 `-1.2° ~ -6.9°`，`wrist_roll` 为 `-90°`）。
   - **为什么需要**：如果不补零点偏差，仿真里把夹爪对准方块时的关节角直接发给真机，末端会偏出几厘米，手腕还会转错 `90°`。

> **实操一句话总结**：只要按本文档的标准流程重渲染数据、在 `startcode-lerobot` 中训练并部署到真机，**不需要在自己的策略或真机推理代码里手动套用“量程常量”和“零点偏差”**——这两项已经在数据重渲染和仿真环境边界自动生效了。只需要在真机端加载 `calibration/so101_follower.json`，并让策略直接读写 LeRobot `use_degrees=False` 数值即可。

#### 真机端如何加载 `calibration/so101_follower.json`（二选一）

1. **显式指定目录**（推荐）：初始化 `SO101FollowerConfig(id="so101_follower", calibration_dir=Path(".../calibration"))`，直接指向本仓库的 `calibration/` 目录（无需复制文件，也不受本地缓存目录影响）。
2. **放到 LeRobot 默认目录**：把 `calibration/so101_follower.json` 复制到真机运行电脑的

   `~/.cache/huggingface/lerobot/calibration/robots/so101_follower/<robot_id>.json`
        （若设置了 `HF_LEROBOT_HOME`，则路径为 `$HF_LEROBOT_HOME/calibration/robots/so101_follower/<robot_id>.json`），其中 `<robot_id>` 与你传给 `SO101FollowerConfig(id=...)` 的 `id` 一致（例如 `id="so101_follower"` 时直接叫 `so101_follower.json`）。

- 如果连接时 LeRobot 提示找不到标定文件或标定不匹配、询问是否重新标定，请先中止并检查上述路径，**不要按提示重跑标定**。

| 功能 / 入口                  | 代码位置                                                                                                      | 接入状态           | 说明                                                                                                                                                                                                        |
| ------------------------ | --------------------------------------------------------------------------------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **遥操数据重渲染**              | `leisaac/scripts/pick_place_multi/replay_states.py`                                                       | **已接入**        | 默认调用 `so101_real.sim_to_real`，用零偏 + 舵机量程 + 夹爪端点把关节位置与动作转为真机读数，并标记 `joint_units="lerobot_real"`                                                                                                            |
| **转 LeRobot 数据集**        | `leisaac/scripts/convert/isaaclab2lerobot.py`                                                             | **已接入**        | 识别到 `joint_units="lerobot_real"` 直接透传；若误传未转换的仿真弧度 HDF5 会直接报错拦截                                                                                                                                            |
| **仿真 wrist 手眼修正**        | `leisaac/.../pick_place_multi_env_cfg.py`                                                                 | **已接入**        | 自动按 `WRIST_HANDEYE_ROLL_CORRECTION_DEG = -JOINT_BIAS_DEG["wrist_roll"]`（`+90°`）对齐 wrist 相机与真实夹爪轮廓                                                                                                         |
| **RL 训练与仿真评测**           | `startcode-lerobot/src/starter/envs/pick_place_cube.py`                                                   | **已接入**        | 通过 `starter/interfaces/action.py` 在观测读取和动作下发处自动完成双向精确换算                                                                                                                                                   |
| **BC 数据加载**              | `startcode-lerobot/src/starter/data/hf_adapter.py`                                                        | **已接入**        | v2.1 真机单位数据直接透传；v3 仿真弧度数据自动调用 `action.py` 精确换算                                                                                                                                                            |
| **运行时读 JSON 配置**         | `so101_real.py`、`action.py`                                                                               | **未动态读取**      | 两处目前是与 JSON 数值一致的**代码常量**（不会运行时读 JSON）；若更换从臂或重标，改 JSON 后须同步修改两处常量                                                                                                                                         |
| `leisaac` **自带外部策略评测入口** | `leisaac/scripts/evaluation/policy_inference.py`、`leisaac/.../service_policy_clients.py`、`robot_utils.py` | **不要直接用** | 仍调用旧的 `convert_leisaac_action_to_lerobot` / `convert_lerobot_action_to_leisaac`。本任务不要调用这两个函数，替代见下方 |
| **遥操采集**                 | `teleop_sparse_leader.sh`、`so101_leader.py`                                                               | **无需接入**       | 遥操在仿真 URDF 空间录轨迹，统一在重渲染阶段换算到真机从臂空间                                                                                                                                                                        |
| **真机推理脚本**               | 学生自行编写                                                                                                    | **无需再换算**      | 策略已训练在真机 LeRobot 空间，真机脚本只需加载 `calibration/so101_follower.json`、做好相机预处理并按 30 Hz 收发关节值                                                                                                                      |

#### 不要直接调用 leisaac 的两个旧关节换算

`leisaac.utils.robot_utils.convert_leisaac_action_to_lerobot` 和 `convert_lerobot_action_to_leisaac` 只把仿真 USD 关节限位线性映射到 LeRobot 的 `[-100, 100]` / `[0, 100]`，**没有**关节零点偏差，也没有各舵机的真实量程。`scripts/evaluation/policy_inference.py` 和 `service_policy_clients.py` 仍在调用它们。评测本任务时不要直接用这两个函数，也不要直接用这个入口去跑已经按真机单位训练的策略。

替代方案：

- **仿真弧度与真机读数互转**：用 `leisaac.utils.so101_real.sim_to_real`（仿真弧度 → LeRobot 真机读数）和 `real_to_sim`（反向）。这与 `startcode-lerobot` 的 `starter/interfaces/action.py` 是同一套零偏、舵机量程和夹爪端点。
- **真机推理**：直接读写 LeRobot `use_degrees=False` 的 6 维数值，不要再调用上面任何一对换算函数。

#### 参数位置与当前数值核对表

- **标准舵机标定文件**：`calibration/so101_follower.json`
- **完整标定 JSON**：`leisaac/assets/cameras/correction_camera_raised.json`（含 `motor_calibration_snapshot` 与 `joint_offsets_deg`，与代码数值完全一致）
- **代码常量位置**：
  - `leisaac/source/leisaac/leisaac/utils/so101_real.py`（`MOTOR_RANGE_TICKS`、`JOINT_BIAS_DEG`）
  - `startcode-lerobot/src/starter/interfaces/action.py`（`ARM_HALF_SPAN_DEG`、`ARM_BIAS_DEG`）

| 关节 | 舵机 `id` | `drive_mode` | `homing_offset` | `range_min` | `range_max` | 零点偏差 `bias_deg` |
|---|---:|---:|---:|---:|---:|---:|
| `shoulder_pan` | `1` | `0` | `8` | `692` | `3250` | `-5.405120°` |
| `shoulder_lift` | `2` | `0` | `458` | `1106` | `3495` | `-4.211569°` |
| `elbow_flex` | `3` | `0` | `-481` | `824` | `3038` | `-6.910000°` |
| `wrist_flex` | `4` | `0` | `-680` | `938` | `3235` | `-1.184518°` |
| `wrist_roll` | `5` | `0` | `-882` | `0` | `4095` | `-90.000000°` |
| `gripper` | `6` | `0` | `-493` | `1370` | `3267` | 全闭 `21.402%` ↔ 全开 `97.470%` |

- 若更换了另一台从臂或重新标定了舵机，上表中的量程与零偏都会失效，必须重新测定对应参数、同步更新 JSON 与两处代码常量后再重渲染数据。

### 1.3 上机前恢复相机硬件参数

两台 ICSpring USB 相机的曝光、白平衡、Gamma 等参数**不会写入非易失存储**，断电、重插或被其他软件打开后都可能恢复默认。每次上机部署前必须重新写入并核对以下 UVC 硬件参数（按 USB `VID:PID` 匹配，不依赖可能变化的 `/dev/video`* 索引）：

| 参数 | front (`cam1`) | wrist (`cam2`) |
|---|---:|---:|
| USB `VID:PID` | `32e6:9221` | `32e6:9005` |
| 部署分辨率 | `1280 × 720` | `640 × 480` |
| 自动曝光 (AE) | 关闭（`exposure_mode_uvc = 1`） | 关闭（`exposure_mode_uvc = 1`） |
| 曝光时间 | `2.4 ms` | `2.5 ms` |
| 自动白平衡 (AWB) | **关闭**（固定 `2800 K`） | **开启（自动）** |
| Gamma / 饱和度 | `115` / `50` | `67` / `25` |
| 亮度 / 对比度 / 色调 (Hue) / 锐度 | `0` / `32` / `0` / `31` | `0` / `27` / `0` / `4` |
| 逆光补偿 | 关闭 | 关闭 |
| 防闪烁 | `50 Hz` | `50 Hz` |

> **切勿碰动相机支架与镜头对焦环**！**切勿碰动相机支架与镜头对焦环！切勿碰动相机支架与镜头对焦环！**支架挪动会使外参失效，调焦会使内参和畸变系数失效。

### 1.4 四个标准物体模型与最新配色

四个标准得宝（Duplo）积木模型的颜色已按真机实物重新匹配。**注意：下表中的 `yellow_cube` / `blue_step` / `green_bridge` / `black_diag` 是资产库（以及已采集 HDF5、布局 JSON、任务代码）中沿用的资产命名，不代表当前的真实颜色**，请以“实际外观颜色”一列与下方渲染图为准：

| 槽位与资产名（不代表真实颜色） | 角色 | 实际外观颜色 |
|---|---|---|
| `slot 0`: `yellow_cube` | **目标物体（Target）** | **珊瑚橙（Coral Orange）** |
| `slot 1`: `blue_step` | 干扰物（Distractor） | **薄荷绿 / 浅青（Pastel Mint）** |
| `slot 2`: `green_bridge` | 干扰物（Distractor） | **暖黄色（Warm Yellow）** |
| `slot 3`: `black_diag` | 干扰物（Distractor） | **炭黑色（Charcoal Black）** |

![四个标准物体模型渲染图](artifacts/duplo_objects_4.png)

---

## 2. 数据重渲染与仿真环境对齐确认

在旧版或新版仿真中采集的遥操 HDF5 **不需要重新采集，只需要重新渲染**。仿真任务已经直接内置了课题组评测台的真机标定相机：`front` 为 `1280×720` 鱼眼相机（读取 `leisaac/assets/cameras/correction_camera_raised.json`），`wrist` 为 `640×480` 去畸变针孔相机（读取 `leisaac/assets/cameras/handeye.json` 并已补上 `wrist_roll` 旋转修正），**不再需要学生自己标定相机**。只需按下面两步重渲染并转换数据，即可与 RL 仿真环境及真机保持一致：

1. **用** `replay_states.py` **重渲染（默认即用内置真机相机并转换真机单位）**
   ```bash
       # 在容器内执行
       /isaac-sim/python.sh scripts/pick_place_multi/replay_states.py \
         --headless --enable_cameras --device cuda:0 \
         --dataset_file ./datasets/ppm_cube_leader.hdf5 \
         --skip_failed \
         --output_hdf5 ./datasets/ppm_cube_rerendered.hdf5
   ```
   - 脚本会自动把录制状态里的旧桌子位姿替换为当前任务的新桌子（`pin_table`），并在第 0 帧预渲染多帧避免 RTX 时序残影。
   - 默认不加 `--keep_sim_joints` 时，脚本自动把 `obs/joint_pos` 和 `actions` 转为真机 LeRobot 读数，并写入 `attrs["joint_units"] = "lerobot_real"`。该开关是 为了回放仿真中的动作设计的。
2. **用** `isaaclab2lerobot.py` **转换数据集**
   ```bash
       python scripts/convert/isaaclab2lerobot.py \
         --repo-id local/so101_cube \
         --hdf5 ./datasets/ppm_cube_rerendered.hdf5
   ```
   - 转换脚本会检查 `joint_units == "lerobot_real"` 并直接透传，不再重复归一化；若误传了未经重渲染转换的原始仿真弧度 HDF5，脚本会直接报错拦截（除非显式传 `--allow-sim-units`）。
   - 转换前建议抽帧目检重渲染出的 `obs/front` 与 `obs/wrist` 图像，确认：能看到桌沿、深灰地毯、墙面与清晰积木，没有全白、没有首帧残影。

---

## 3. 相机图像管线（真机端必读）

**front 和 wrist 在真机端的处理方式不同，请务必区分清楚：**

| 相机        | 仿真端渲染模型                                                            | 真机端处理要求                                 | 原图分辨率        |
| --------- | ------------------------------------------------------------------ | --------------------------------------- | ------------ |
| **front** | 真实鱼眼模型（`FisheyeCameraCfg` / `fisheyePolynomial`，对角线拟合误差 ≤ 0.15 px） | **直接使用原始画面，不要去畸变**                      | `1280 × 720` |
| **wrist** | 去畸变针孔模型（`PinholeCameraCfg`，`K_new`）                                | **必须先用 OpenCV fisheye 去畸变到同一份** `K_new` | `640 × 480`  |

### 3.1 front 相机（不去畸变）

- 直接按 `1280 × 720` 取流，将 BGR 转为 RGB 后进入与训练完全一致的裁剪/缩放预处理。
- 参考鱼眼内参（`correction_camera_raised.json`，供调试脚本或叠图参考，部署推理无需去畸变）：
  - `K = [[597.24181295, 0, 642.41891858], [0, 595.18591982, 352.78545387], [0, 0, 1]]`
  - `D = [-0.06754162, 0.09130981, -0.08038551, 0.02264860]`

### 3.2 wrist 相机（必须去畸变）

如果策略启用了腕部相机（`use_wrist_camera: true`），真机取到的 `640 × 480` 原始画面带有明显鱼眼畸变，而仿真端 `obs/wrist` 是按 `K_new` 渲染的无畸变针孔图。真机推理前**必须预先初始化映射表并逐帧** `cv2.remap`：

```python
import cv2
import numpy as np

WRIST_SIZE = (640, 480)  # (width, height)

# wrist 相机 640x480 原始 OpenCV fisheye 标定内参（标定留出角点 RMS 0.91 px）
WRIST_K = np.array(
    [
        [530.1595313266955, 0.0, 345.2353630260644],
        [0.0, 526.662982698596, 223.97539179540357],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
WRIST_D = np.array(
    [-0.19470280398690026, -0.06514626674818502, 0.24379130798958007, -0.21909206783415877],
    dtype=np.float64,
)

# 与仿真 leisaac.utils.so101_real.WRIST_K 完全一致的目标针孔内参
WRIST_K_NEW = np.array(
    [
        [530.0, 0.0, 320.0],
        [0.0, 530.0, 240.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# 启动时计算一次即可
wrist_map1, wrist_map2 = cv2.fisheye.initUndistortRectifyMap(
    WRIST_K, WRIST_D, np.eye(3), WRIST_K_NEW, WRIST_SIZE, cv2.CV_16SC2
)


def preprocess_wrist_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """将真机 640x480 BGR 原始帧去畸变并转为 RGB，与仿真 obs/wrist 对齐。"""
    rectified_bgr = cv2.remap(
        frame_bgr, wrist_map1, wrist_map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    return cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB)
```

### 3.3 色彩空间、图像预处理

- **BGR → RGB**：仿真和 LeRobot 数据集全部是 **RGB (**`uint8`**)**；OpenCV 读出的是 BGR，切勿漏转（否则珊瑚橙目标方块会变成青蓝色，与干扰物混淆）。可以实际 输出看一下策略读到的视觉输入是什么样的。
- **预处理严格一致**：训练数据加载（`hf_adapter.py`）、仿真环境适配器（`pick_place_cube.py`）和真机推理脚本，必须使用**相同的裁剪框、相同的缩放插值方法、相同的目标分辨率**，以及（若开双相机）相同的图像拼接顺序（starter 默认左 front、右 wrist 水平拼接），保证训推一致性。

### 3.4 仿真曝光与真机 UVC 成像参数说明

- **仿真已显式关闭 RTX 自动曝光**：`PickPlaceMultiEnvCfg`（及其子任务 `PickPlaceMulti-Cube-v0`）在环境启动时通过 `EventCfg.disable_auto_exposure`（`pick_place_multi/mdp/events.py:disable_rtx_auto_exposure`）关闭 RTX 直方图自动曝光（`/rtx/post/histogram/enabled = False`），重渲染、RL 与仿真评测均默认生效。这样既保证手臂进入视野时画面亮度不会随之波动（与真机两台相机均关闭 AE 一致），也避免自动曝光把开启 `randomize_light=True` 后的光照随机化强行拉平。
- **不将真机 UVC 成像参数照搬进仿真**：§1.3 中的曝光时间、2800 K 白平衡、Gamma、饱和度、对比度、锐度属于物理摄像头 ISP 的硬件寄存器设置，在渲染器中没有一一对应的物理参数；且真机 `wrist` 开启了自动白平衡（AWB），色温会随画面内容动态漂移。因此仿真端只严格对齐**几何与光学参数**（外参、分辨率、内参、畸变模型），**不硬对齐成像寄存器**，外观与色温差异统一交由训练期光照/颜色域随机化与图像增广覆盖（见 §5）。

---

## 4. 动作空间、关节换算与本体观测

### 4.1 真机部署接口约定

- **控制频率**：**30 Hz**，控制类型为 **6 维绝对关节位置目标**。
- **关节顺序**：
`[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`
- **数值单位（LeRobot 默认** `use_degrees=False`**）**：
  - 前 5 维臂关节：`RANGE_M100_100`，范围 `[-100, 100]`
  - 第 6 维夹爪：`RANGE_0_100`，范围 `[0, 100]`（百分比）
- **无需二次补偿**：
  - `replay_states.py`（调用 `leisaac.utils.so101_real.sim_to_real`）和 `startcode-lerobot`（`starter/interfaces/action.py`）已经把仿真 URDF 弧度与真机 LeRobot 读数做了完全一致的双向精确换算。
  - 因此在真机上部署用该流程训练出的策略时，**直接把 LeRobot 读出的 6 维位置送进策略，把策略输出的 6 维动作限幅到** `[-100, 100]` **/** `[0, 100]` **后直接下发给 LeRobot 即可，不要再手动加减零点偏差**。

### 4.2 精确换算公式与参数表（参考用）

换算关系（`q_urdf_deg = q_lerobot_deg + bias_deg`，`MOTOR_MAX_TICK = 4095`）：

- **前 5 维臂关节**：
  $$
  \text{half\_span\_deg} = \frac{\text{range\_max} - \text{range\_min}}{2} \times \frac{360}{4095}
  $$
  $$
  \text{value}_{[-100,100]} = \operatorname{clip}\!\left(\frac{q_{\text{urdf\_deg}} - \text{bias\_deg}}{\text{half\_span\_deg}} \times 100,\ -100,\ 100\right)
  $$
- **第 6 维夹爪**：仿真 `[-10°, 100°]` 线性对应真机 `[21.402%, 97.470%]`，**仅在** `[0, 100]` **处截断**（保留 `< 21.402%` 的指令以提供持续夹紧力）。

| 关节 | 零点偏差 `bias_deg` | 舵机标定量程 `(range_min, range_max)` | 半行程 `half_span_deg` |
|---|---:|---:|---:|
| `shoulder_pan` | `-5.4051°` | `(692, 3250)` | `112.44°` |
| `shoulder_lift` | `-4.2116°` | `(1106, 3495)` | `105.01°` |
| `elbow_flex` | `-6.9100°` | `(824, 3038)` | `97.32°` |
| `wrist_flex` | `-1.1845°` | `(938, 3235)` | `100.97°` |
| `wrist_roll` | `-90.0000°` | `(0, 4095)` | `180.00°` |
| `gripper` | 端点线性映射 | `(1370, 3267)` | 全闭 `21.402%` ↔ 全开 `97.470%` |

> **两个边界注意**：
>
> 1. `wrist_roll` **截断边界**：因为存在 `-90°` 零偏，仿真中 `wrist_roll > +90°` 对应真机 `> +180°`，会被截断在 `+100`。正常抓取姿态不会触及，但训练/采集时避免让手腕极端旋转。
> 2. **夹爪不要在** `21.4%` **人为截断**：真机夹紧 31.7 mm 积木时指令需要能下探到闭合点附近或以下，部署代码只应在 `[0, 100]` 限幅。

### 4.3 本体观测（Proprio）维度对齐陷阱

- `startcode-lerobot` 默认的 v2.1 BC 数据加载器只填入 **6 维关节位置** 和 **6 维上一步动作**，把 **6 维关节速度** 和 **3 维末端位置** 全填为 `0`；而仿真环境适配器在 RL/评测中会填入真实值。
- 真机部署时务必确认：
  - 你的策略到底用了本体向量的哪几维；
  - 如果策略训练时只用了 6 维当前关节位置（或把速度/末端置零），真机推理时就严格保持同样输入，**不要在真机上临时塞入训练时为 0 的字段或漏掉上一步动作**。

---

## 5. 已知的残余 Sim2Real Gap 与应对建议

下面这些差异在仿真中**刻意没有做死对齐**，属于正常的 Sim2Real Gap，需要在训练阶段用域随机化（DR）、图像增广和部署保护来覆盖：

| Gap 来源              | 实际情况                                                                             | 建议应对方式                                                                                                                      |
| ------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| **标定与机械残差**         | front 留出验证 RMS `6.38 px`（~4–5 mm），wrist 手眼 RMS `7.24 px`；底座垫块手工安装也可能引入 1–3 mm 误差 | 训练时保持 `randomize_camera=True`，并建议开启 `randomize_camera_mount=True`（如 `±1–2 cm, ±2–3°`）；或用 `replay_states.py` 离线渲染多组轻微扰动视角做增广 |
| **wrist 相机 AWB 色偏** | front 固定 2800 K 白平衡，但 **wrist 开启了自动白平衡（AWB）**，靠近白桌面或彩色积木时整体色温会动态漂移               | 对 front 和 wrist **分别独立**做颜色/亮度/对比度/色温抖动与噪声增广，**wrist 的色彩增广强度要明显更强**；仿真中可开启 `randomize_light=True` / `randomize_color=True`  |
| **灯光、反光与背景差异**      | 真实白桌面反光、房间环境光、积木质感与仿真材质存在差异                                                      | 训练端加入随机亮度/对比度/Gamma/色彩抖动、轻微模糊与高斯噪声；避免过度依赖单一绝对 RGB 阈值                                                                        |
| **动力学与控制延迟**        | 真机存在串口通信延迟、相机采集与机械臂读数非硬件同步、策略推理耗时，以及舵机刚度/阻尼与积木摩擦差异                               | 仿真训练开启 `dr_level="basic"` 或 `"full"`；尽量把真机单步推理控制在 `< 33 ms`（30 Hz），超耗时采用 Action Chunking 或异步执行                              |
| **起始姿态与动作突变**       | 策略第一帧输出可能与机械臂当前位置相差较远，直接下发会导致机械臂猛甩或砸桌面                                           | 真机启动时先用插值缓慢移动到与仿真初始姿态接近的安全准备姿态；推理循环内对单步最大关节变化量加安全限幅                                                                         |

> **若部署端有几何调试代码（叠图、外参自检、3D 反算）**：纯视觉策略推理本身不读取 front 外参矩阵，但任何用到 front 外参的调试脚本都必须读取垫高版 `correction_camera_raised.json`。若日后需要在垫高底座状态下用桌面标定板重新标定，请注意桌面标定板在底座坐标系下的 `z` 坐标比底座贴桌时低 `40.08 mm`。

---

## 6. 真机上机前自检清单（Checklist）

- [ ] **机械与场景**：SO101 底座已稳固垫高约 `40 mm`、无松动；布局图纸与 4 组积木按 1:1 摆放到位；未碰动 front/wrist 相机支架与焦距。
- [ ] **机械臂驱动**：已直接加载仓库提供的 `calibration/so101_follower.json`（未重跑从臂标定）；LeRobot 驱动以 `use_degrees=False` 运行（前 5 维 `[-100, 100]`，夹爪 `[0, 100]`）。
- [ ] **相机硬件参数**：本次插拔/开机后已按 §1.3 表格恢复并校验两台相机的 UVC 硬件参数（关闭 AE、front 固定 2800 K、wrist 开启 AWB、50 Hz 防闪烁等）。
- [ ] **图像管线**：
  - [ ] front 为 `1280 × 720` 原始鱼眼图、已转 **RGB**、**未去畸变**；
  - [ ] wrist（若使用）为 `640 × 480`、已用 `WRIST_K_NEW` 完成 **fisheye 去畸变**、已转 **RGB**；
  - [ ] 实际送入网络的图像已落盘抽查 1 帧，确认无 BGR/RGB 反转、无镜像/倒置、裁剪与分辨率和训练完全一致。
- [ ] **状态与动作**：
  - [ ] 本体观测维度与数值含义和训练期严格一致；
  - [ ] 策略输出直接下发，未重复加减零点偏差；动作已限幅在 `[-100, 100]` / `[0, 100]`（未在 `21.4%` 截断夹爪）；
  - [ ] 控制循环稳定在约 `30 Hz`，已加首帧平滑过渡与单步步长安全限幅。
- [ ] **安全试跑**：先空桌跑一遍，确认不会下探撞击桌面或超限卡死，手边随时可断电/急停，再放积木正式评测。
