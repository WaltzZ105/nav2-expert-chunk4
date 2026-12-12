# NAV2 Expert Chunk-4

本仓库对应 **2026-12-11 官方专家实走、沿线距离热图、四步动作均衡版**。它提供数据读取与验收、Habitat 构造核心、动作重分配、Qwen3.5-4B 双卡训练和 R2R 闭环评测代码。首次接手项目，建议先下载固定版本，用下方命令读出一帧，再准备 GPU 环境。

**[公开数据集与下载申请](https://huggingface.co/datasets/WaltzZ105/nav2-expert-chunk4-20261211)** · **[固定数据版本](https://huggingface.co/datasets/WaltzZ105/nav2-expert-chunk4-20261211/tree/9a296464b305b27aed299f87f810e0d5a0a46f73)**

| 内容 | 发布值 |
|---|---:|
| R2R 英文训练 episode | 10,819 |
| RxR 英文训练 episode | 19,933 |
| 合计 | 30,752 |
| 四步训练窗口 | 648,572 |
| 共享数据分片 | 12,134 |
| 归档字节数 | 19,900,163,072 |

一个 episode 保留自己的任务 ID 和指令。每条指令沿官方专家动作在 Habitat 的实走轨迹，每 4 个动作取一次位姿。分枝从采样位姿出发，提供该窗口的候选落点和动作。相同几何与专家轨迹允许共享 RGB 和回放文件，因此 episode、分片、训练窗口的数量分别统计。

## 1. 下载、验收、读一帧

先在数据集页接受 Matterport3D 使用条件。以下命令在仓库根目录执行。Linux 或 macOS 均可读取数据，只需要 Python、NumPy 和 Pillow。下载仓库使用 Hugging Face CLI。下载与解包同时保留时预留约 40 GB，加上余量建议 45 GB。

```bash
python -m pip install numpy Pillow huggingface_hub
hf auth login
export NAV2_DATA="$PWD/downloads"
hf download WaltzZ105/nav2-expert-chunk4-20261211 nav2-expert-chunk4.tar SHA256SUMS \
  --repo-type dataset --revision 9a296464b305b27aed299f87f810e0d5a0a46f73 --local-dir "$NAV2_DATA"
(cd "$NAV2_DATA" && shasum -a 256 -c SHA256SUMS && tar -xf nav2-expert-chunk4.tar)
export RELEASE="$NAV2_DATA/expert_reference_action_balanced_20261211"
python data/validate_release.py "$RELEASE"
python data/inspect_frame.py "$RELEASE" --episode R2R/train/5186 --step 4
```

归档的 SHA256 为 `75d1788c4453c7d4e6649222bb96be883307d60ba586400a8d706888f47a0de6`。Linux 也可使用 `sha256sum -c SHA256SUMS`。验证器校验发布元数据、新旧动作索引及逐 episode 对应关系，并实际读取代表性窗口。正常结果包含 `episodes=30752` 和 `windows=648572`。保留解包后的同级目录结构，读取器按索引里的相对路径打开分片。

### 一帧里有什么

| 字段 | 训练含义 |
|---|---|
| `episode`、`instruction`、`step` | 原始任务 ID、英文指令、专家动作时间步 |
| `rgb` | `uint8[480,640,3]`，从 JPEG 解码的前视 RGB |
| `cell_xy_m` | `float32[131,2]`，相机向右、向前为正，单位米 |
| `heatmap` | 131 个鸡蛋形区域内的分数；区域内不可行格以 0 参与热图损失 |
| `actions` | 稀疏的 `(格子序号, 四字符动作串)` 列表；F 前进、L 左转、R 右转、S 停止 |
| `terminal`、`action_loss` | 末窗口标记、本帧是否有动作监督；首个 S 之后的填充在动作损失中忽略 |

把上述命令改为 `--episode R2R/train/5186 --step 104` 可查看 STOP 标签。用 `--episode RxR/train/2946 --step 0` 可查看仅有热图监督的一帧。全库有 78 个这样的窗口。途中通常为三个动作标签，末窗最多六个；真实标签数量取决于可执行落点和终点证据。

Python 调用与命令行使用同一个读取器：

```python
import os
from pathlib import Path
from data.reference_reader import episodes, read_episode

release = Path(os.environ["RELEASE"])
row = next(episodes(release))
frame = next(read_episode(release, row))
print(frame["episode"], frame["rgb"].shape, frame["actions"])
```

读取器会把最终索引的 `action_updates` 叠加到分片内的基础标签上。直接读取 tar 里的基础动作会得到均衡前的标签。

## 2. 从回放到热图和动作

1. [专家回放与候选生成](construction/expert_capture.py)保留原始移动动作，执行 STOP 并记录位姿。途中枚举四步离散动作，去除碰撞、相邻左右抵消等候选。步长为 0.25 m，单次转向为 15°。
2. [网格](construction/grid_targets.py)以 5 cm 网格表示四步可达外形，共 131 格。[局部投影](construction/route_heat.py)把候选点投到专家实走线从当前步向前最多 1 m 的段上。剩余代价由落点接回路线的可行走距离、投影后剩余弧长和专家终点到目标的余量组成。原点使用当前路线的剩余代价；官方终点距离不可用时使用[实走终点回退](construction/trajectory.py)。
3. 有效格按 `exp(-(cost - min_cost)/0.25)` 打分。每帧最优格得 1，允许并列；整只鸡蛋参与监督。热图训练与稀疏动作训练分别计算损失。
4. [动作筛选](construction/ranked_policy.py)检查真实落点、朝向、向峰值方向的进度，以及重复位姿和多余旋转。[终点选择](construction/terminal.py)核对实际 STOP，优先保留终点视觉证据。证据不足的 episode 继续保留官方实走终点，并记录证据等级。
5. [候选统计](construction/balance_pool.py)和[全局均衡](construction/upper_balance.py)从回放中重新分配途中动作。可用最高点标签优先保留，移动标签向边缘倾斜；STOP 独立统计。最终 53.00% 的途中移动标签落在边缘。

**在发布包上重算最终动作索引**用下面两条命令。输入来自包内的 V2 索引和原始分片，输出写入独立目录；建议 Linux、多核 CPU 和充足内存。

```bash
python -m pip install numpy scipy networkx
export NAV2_BUILD="$PWD/runs/rebalance"
export NAV2_WORKERS=4
python construction/balance_pool.py
python construction/upper_balance.py
```

结果在 `$NAV2_BUILD/expert_reference_action_balanced_20261211-upper/`。比较解压后的 JSONL 可避开 gzip 版本、文件头导致的字节差异。发布版最终索引压缩文件的 SHA256 为 `e6cf1ced8bb299a451d203c0c5c37cc1d647076188f08e3a18b010485530dc7d`。

从空场景**重新渲染**另需 Habitat、获授权的 MP3D 场景和语义网格、VLN-CE episode、冻结专家动作和各指令终点要求。构造代码中的函数接收这些输入。语义视图组件从 `NAV2_SCENES` 加载场景，可在 Linux 用 `c++ -O3 -std=c++17 -fPIC -shared construction/visibility.cpp -o construction/visibility.so` 编译。历史集群的调度器和逐指令人工整理的输入不在本仓库；从发布包读数据、重算最终动作标签和训练均可跳过重新渲染。

## 3. 双卡训练与闭环

正式训练配置是 **Qwen3.5-4B、语言层 LoRA、无记忆模块**，输入含最近最多 16 个专家动作。使用两张 CUDA GPU 分摊原来的有效 batch；四个长度段的有效 batch 分别为 1024、512、512、256。一次全量为 988 次参数更新，学习率峰值 6e-5，预热 30 步。长度分组和配置文件随代码提供，绑定上述数据版本。

准备两个环境。训练环境安装与硬件匹配的 CUDA PyTorch、torchvision 和 [Python 依赖](training/requirements.txt)；历史 H100 环境使用 PyTorch 2.6.0+cu124。模拟器环境使用 Habitat-Lab/Sim 0.2.4 和可用的 EGL 渲染。准备本地 Qwen3.5-4B 权重、R2R VLN-CE 的 val_unseen 标注和 MP3D 场景。训练缓存约再占 20 GB，另为权重、检查点和评测轨迹预留空间。

```bash
# NAV2_DATA 仍指向前面解包的目录。以下路径替换为接手机器上的绝对路径。
export NAV2_MODEL=/path/to/Qwen3.5-4B
export NAV2_RUN="$PWD/runs/expert-chunk4"
export NAV2_SIM_PYTHON=/path/to/habitat-env/bin/python
export NAV2_EVAL_SCENES=/path/to/scene_datasets
export NAV2_EVAL_EPISODES=/path/to/r2r/val_unseen/val_unseen.json.gz
python -m pip install -r training/requirements.txt
bash training/train.sh
```

入口尊重调度器的 `CUDA_VISIBLE_DEVICES`，需要恰好两张可见 GPU。模拟器有额外库路径时设置 `NAV2_SIM_PYTHONPATH` 和 `NAV2_SIM_LD_LIBRARY_PATH`。首次启动从分片生成随机读取缓存，再启动 DDP。显存不足会降低微批大小并从检查点重试。使用同一个专用 `NAV2_RUN` 可恢复中断训练；同一目录同时只运行一个训练作业。

第 200、400、600、800 步和最后的第 988 步运行[固定 128 个 R2R val_unseen episode](training/eval/panel128.json)。闭环真正执行动作，每轮最多 220 个基础动作。训练日志在 `logs/`，恢复点在 `resume.pt`，每次评测的 `summary.json`、逐条轨迹和最终完成记录在 `published/`。

## 4. 接手时核对什么

- 下载文件大小、SHA256、episode 和窗口数应与本页一致。
- 缓存构建器会逐个校验 tar 的 SHA256，核对帧索引、1,946,591 条动作标签及 78 个仅热图窗口。
- 训练配置中的 `plan_sha` 应为 `b3d42a5551a602a99a033a5910c597bedb986b33c8ad6e56a78b103a0827ada5`，总更新数为 988。每次评测应覆盖完整的 128 个 episode。
- 发布数据与代码分别版本化。引用或复现实验时同时记录本 Git 提交和上面的 HF revision。使用条款见 [NOTICE.md](NOTICE.md)。
