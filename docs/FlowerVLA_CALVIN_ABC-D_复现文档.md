# FlowerVLA — CALVIN ABC→D 评估复现技术文档

> 目标：用官方发布的 ABC_D 预训练权重，复现 FlowerVLA 在 CALVIN ABC→D 上的评估结果
> （论文：L1=99.3% … L5=77.5%，Avg. Len.=4.54）。
>
> 复现日期：2026-06-11　机器：2× NVIDIA RTX 3090 (24GB)，驱动 CUDA 12.7

---

## 0. 结论速览（TL;DR）

| 指标 | 论文 | 本次复现 |
|---|---|---|
| **L1 成功率（1000 条链）** | 99.3% | **99.6%** ✅ |
| 完整 1→5 / Avg. Len. | 4.54 | 待跑（命令见 §7.2） |

L1 已验证整套 setup 正确（权重加载、仿真环境、动作执行链路全对）。
99.6% 与 99.3% 的微小差异属正常的运行间随机波动（物理仿真种子、库版本差异）。

---

## 1. 目录与关键路径

| 内容 | 路径 | 大小 | 在项目内? |
|---|---|---|---|
| 项目根目录 | `/home/huangyixuan/yejinxuan/flower_vla_calvin` | 4.7G | — |
| 官方权重（HF 格式） | `checkpoint/ABC_D/`（`model.safetensors` + `config.yaml`） | ~1.5G | ✅ 是 |
| 我们写的评估脚本 | `flower/evaluation/eval_shard.py`、`merge_shards.py` | — | ✅ 是 |
| 本文档 | `docs/` | — | ✅ 是 |
| **CALVIN 数据集（task_ABC_D）** | `/home/huangyixuan/yejinxuan/ce-ais/data/task_ABC_D` | 524G | ❌ **否** |
| **Florence-2-large 基座（HF 缓存）** | `~/.cache/huggingface/hub/models--microsoft--Florence-2-large` | 3.0G | ❌ **否** |
| **conda 环境 `flower_cal`** | `~/miniconda3/envs/flower_cal`（Python 3.9） | 6.5G | ❌ **否** |
| 评估结果 | `eval_logs/`（L1 结果在 `eval_logs/L1/`） | — | ✅ 是 |

> ⚠️ **注意：有 3 样关键依赖在项目目录之外**（数据集 / Florence-2 / conda 环境），
> 仅复制项目文件夹**无法**在新机器直接运行。完整迁移步骤见 **§11 迁移到其他机器**。

> 环境变量（运行评估前必须 export）：
> ```bash
> export flower_calvin_ROOT=/home/huangyixuan/yejinxuan/flower_vla_calvin
> ```
> `conf/eval_calvin.yaml` 用 `${oc.env:flower_calvin_ROOT}` 定位 checkpoint。

---

## 2. 模型 / 权重说明

### 2.1 模型架构（FLOWERVLA）

- 入口类：`flower.models.flower.FLOWERVLA`（`flower/models/flower.py`）
- 约 10 亿参数的 Vision-Language-Action（VLA）流匹配（rectified flow）策略。
- 关键组件：
  - **VLM 主干 = Florence-2-large**（DaViT 图像编码器 + 一半的 Florence LLM 层做视觉-语言融合）
  - **Rectified Flow** 动作预测，仅 **4 步去噪**（`num_sampling_steps=4`）
  - **Global AdaLN** 条件注入
  - **Action chunking**：一次预测 10 步动作（`act_seq_len=10`、`multistep=10`）
- 输入：RGB static 相机 + RGB gripper 相机 + 语言指令文本
- 输出：`(B, T, 7)` 的相对末端执行器（delta EEF）动作

### 2.2 权重的两段来源（重要）

加载时权重来自**两个**地方，缺一不可：

1. **Florence-2-large 基座**（约 1.5GB）——从 HuggingFace 下载，提供 VLM 的初始权重。
2. **`checkpoint/ABC_D/model.safetensors`**——FlowerVLA 在 ABC 上训练好的权重，
   通过 `load_state_dict(strict=False)` **覆盖**基座中对应的参数。

加载逻辑：`flower/evaluation/utils.py` → `load_mode_from_safetensor()`
- 检测到 HF 格式（同目录有 `model.safetensors` + `config.yaml`）
- 实例化模型时把 `pretrained_model_path` 指向 `model.safetensors`
- 模型 `__init__` 里先 `_setup_vlm()` 加载 Florence-2-large，再 `_load_pretrained_weights()` 覆盖

### 2.3 加载时的 2 个 missing keys（可忽略）

```
⚠️ Missing keys:    ['vlm.language_model.final_logits_bias', 'vlm.language_model.model.shared.weight']
⚠️ Unexpected keys: ['vlm.language_final_logits_bias',       'vlm.language_shared.weight']
```

这是权重保存时的命名差异（已知问题，对应 git 提交 `237b7e5 Handle key mismatches...`）：
- `model.shared.weight`：绑定的词嵌入，Florence-2-large 基座已提供正确值 → 无影响
- `final_logits_bias`：BART 风格 LM head 的 bias，**只用于文本生成，不参与动作预测** → 无影响

L1 跑出 99.6% 已证明权重加载正确。

---

## 3. 数据集说明

- 用的是 **task_ABC_D** 数据集（在 A、B、C 上训练，在 **D** 上测试）。
- 评估只用到 `validation/` 这一份：
  - `validation/lang_annotations/`：`auto_lang_ann.npy`（语言标注）、`embeddings.npy`
  - `validation/ep_start_end_ids.npy`、`ep_lens.npy`（序列边界）
- **注意**：原始 config 里 `use_extracted_rel_actions: true`，需要一个预处理过的 `extracted/` 目录
  （`ep_rel_actions.npy` 等）。我们的数据集**没有**做这个预处理，所以在评估配置里**强制改成 `false`**。
  - 安全性：评估是「环境 rollout + `model.step`」驱动的，**验证集的 `__getitem__` 根本不会被调用**，
    验证集只用于提供 lang_embeddings / transforms / observation_space。故改 false 完全正确。

---

## 4. 环境搭建（conda: flower_cal）

### 4.1 关键软件版本（已验证可用）

| 包 | 版本 | 备注 |
|---|---|---|
| python | 3.9 | |
| torch | 2.2.2+cu121 | 驱动 CUDA 12.7 兼容 |
| torchvision | 0.17.2 | |
| **transformers** | **4.45.2** | ⚠️ **关键**：不能用最新版，见 §6.2 |
| tokenizers | 0.20.3 | 随 transformers |
| numpy | 1.26.4 | numba 0.60 要求 <2.1 |
| pytorch-lightning | 2.0.8 | |
| hydra-core | 1.1.1 | |
| omegaconf | 2.1.2 | 支持 `oc.env` resolver |
| pybullet | 3.2.7 | 随 tacto |
| gym | 0.26.2 | calvin_env 依赖 |
| numba | 0.60.0 | |

### 4.2 完整安装步骤（从零复刻）

```bash
ROOT=/home/huangyixuan/yejinxuan/flower_vla_calvin
source /home/huangyixuan/miniconda3/etc/profile.d/conda.sh

# 1) 建环境
conda create -n flower_cal python=3.9 -y
conda activate flower_cal

# 2) 基础工具 + torch
pip install setuptools==57.5.0
pip install torch==2.2.2 torchvision==0.17.2

# 3) 项目 requirements
cd $ROOT
pip install -r requirements.txt

# 4) calvin_env（先 tacto 再本体）
cd $ROOT/calvin_env/tacto && pip install -e .
cd $ROOT/calvin_env       && pip install -e .

# 5) pyhash（评估里做确定性随机种子用）
cd $ROOT/pyhash-0.9.3
python setup.py build && python setup.py install

# 6) flower 包本身
cd $ROOT && pip install -e . --no-deps

# 7) ⚠️ 关键：降级 transformers（见 §6.2）
pip install "transformers==4.45.2"
```

> **LIBERO 没装**：评估 CALVIN 不需要 LIBERO（import 链路不依赖它），跳过可省事。
> 若以后要跑 LIBERO，再按官方 README 安装。

### 4.3 Florence-2-large 下载（机器无法直连 HF）

本机直连 `huggingface.co` 不通，但 **`hf-mirror.com`（HF 国内镜像）可达**，速度约 22MB/s：

```bash
export HF_ENDPOINT=https://hf-mirror.com
pip install -q "huggingface_hub[cli]"
huggingface-cli download microsoft/Florence-2-large --repo-type model
# 下到 ~/.cache/huggingface/hub/，约 3GB（含 .safetensors 与 .bin 两份权重）
```

运行评估时设 `HF_HUB_OFFLINE=1`，直接用缓存、不再联网。

---

## 5. 评估配置（conf/eval_calvin.yaml）

最终生效的配置（原文件已备份为 `conf/eval_calvin.yaml.orig`）：

```yaml
defaults:
  - annotations: new_playtable_validation
  - callbacks/rollout_lh/tasks@tasks: new_playtable_tasks

eval_cfg_overwrite:
  use_extracted_rel_actions: false        # ← 改 false，见 §3
  datamodule:
    datasets:
      lang_dataset:
        lang_folder: lang_annotations      # ← 用带 embeddings.npy 的文件夹
  model:
    num_sampling_steps: ${num_sampling_steps}

train_folder: ${oc.env:flower_calvin_ROOT}/checkpoint/ABC_D
checkpoint:   ${oc.env:flower_calvin_ROOT}/checkpoint/ABC_D/model.safetensors
device: 0

log_dir: ${oc.env:flower_calvin_ROOT}/eval_logs/
dataset_path: /home/huangyixuan/yejinxuan/ce-ais/data/task_ABC_D
num_videos: 0
debug: False
log_wandb: False                           # ← 关掉 wandb，免登录

num_sequences: 1000
ep_len: 360
num_sampling_steps: 4                       # 4 步去噪（论文设置）
multistep: 10                               # action chunk 长度
```

关键超参解释：
- `num_sequences: 1000`：CALVIN 标准评估的 1000 条任务链
- `ep_len: 360`：每个子任务 rollout 最多 360 步
- `num_sampling_steps: 4` / `multistep: 10`：复现论文用的 flow 去噪步数与动作分块

---

## 6. 我们对仓库做的改动（共 4 处）

> 这些是为了跑通而必须的最小改动，核心评估算法**没有改动**。

### 6.1 计算/路径相关

1. **`calvin_env/calvin_env/envs/play_table_env.py` 第 72 行**：注释掉
   ```python
   # log.info(f"Using calvin_env with commit {get_git_commit_hash(Path(calvin_env.__file__))}.")
   ```
   原因：`get_git_commit_hash` 返回 `None`，`Path(None)` 直接报 TypeError。
   （这正是官方 README "Common Issues" 里叫你删的那一行。）

2. **`flower/evaluation/flower_evaluate.py` 第 68 行**：打印 bug 修复
   ```python
   epoch = checkpoint.stem.split("=")[1] if "=" in checkpoint.stem else checkpoint.stem
   ```
   原因：原代码假设 checkpoint 名形如 `avg_seq_len=4.72.ckpt`，而我们的是 `model.safetensors`（无 `=`），
   原本在评估**全部跑完之后**打印结果时崩溃。

3. **`conf/eval_calvin.yaml`**：改路径、关 wandb、`use_extracted_rel_actions=false`（见 §5）。

### 6.2 ⚠️ transformers 版本（最容易踩的坑）

`requirements.txt` 没有锁定 transformers 版本，pip 会装最新版（4.57.x），导致：
```
AttributeError: 'Florence2ForConditionalGeneration' object has no attribute '_supports_sdpa'
```
原因：新版 transformers（≥4.50）重构了 attention 派发逻辑，Florence-2 的自定义 remote code
（`modeling_florence2.py`）不兼容。**解决：降级到 `transformers==4.45.2`**。

---

## 7. 运行方式

### 7.1 我们写的并行 / 快速评估壳（推荐）

为利用 2 张卡 + 支持「只测 L1」快速验证，新增了两个脚本（**只是调度壳，内部调用官方
`evaluate_sequence` / `count_success` / `get_sequences`，不改评估逻辑**）：

- `flower/evaluation/eval_shard.py`：跑指定区间 `[seq_start, seq_end)` 的链，
  支持 `max_subtasks`（=1 即只测 L1），结果存 JSON，带进度/ETA 打印。
- `flower/evaluation/merge_shards.py`：把多个分片 JSON 拼回、算总指标。

**只测 L1（两卡并行，约 35 分钟）：**
```bash
conda activate flower_cal
cd $flower_calvin_ROOT
export flower_calvin_ROOT=/home/huangyixuan/yejinxuan/flower_vla_calvin
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
mkdir -p eval_logs/L1

# GPU0 跑前 500 条
nohup python flower/evaluation/eval_shard.py device=0 \
  +seq_start=0 +seq_end=500 +max_subtasks=1 \
  +shard_out=L1/shard_0_500.json log_wandb=False > eval_logs/L1/gpu0.log 2>&1 &

# GPU1 跑后 500 条
nohup python flower/evaluation/eval_shard.py device=1 \
  +seq_start=500 +seq_end=1000 +max_subtasks=1 \
  +shard_out=L1/shard_500_1000.json log_wandb=False > eval_logs/L1/gpu1.log 2>&1 &

# 两片都跑完后合并
python flower/evaluation/merge_shards.py \
  eval_logs/L1/shard_0_500.json eval_logs/L1/shard_500_1000.json
```

**跑完整 5 子任务（复现 Avg. Len.=4.54，两卡约 5 小时）：**
把上面两条命令里的 `+max_subtasks=1` 去掉（或改成 5），`shard_out` 换个目录即可，例如：
```bash
nohup python flower/evaluation/eval_shard.py device=0 \
  +seq_start=0 +seq_end=500 +shard_out=full/shard_0_500.json log_wandb=False \
  > eval_logs/full/gpu0.log 2>&1 &
nohup python flower/evaluation/eval_shard.py device=1 \
  +seq_start=500 +seq_end=1000 +shard_out=full/shard_500_1000.json log_wandb=False \
  > eval_logs/full/gpu1.log 2>&1 &
python flower/evaluation/merge_shards.py \
  eval_logs/full/shard_0_500.json eval_logs/full/shard_500_1000.json
```

> 分片正确性说明：`get_sequences(1000)` 是**完全确定性**的（`temp_seed(0)`），每条链的物理初始状态
> 种子只依赖其自身 initial_condition、**不依赖索引**。所以把 1000 条切成 `[0:500]+[500:1000]`
> 两卡分别跑、再拼接，与单卡一次跑完**数学上完全等价**（Avg.Len. 是均值、成功率是计数，都与顺序无关）。

### 7.2 官方原版脚本（单卡，作为交叉验证）

若想完全用官方入口（不经过我们的壳）：
```bash
conda activate flower_cal
cd $flower_calvin_ROOT
export flower_calvin_ROOT=/home/huangyixuan/yejinxuan/flower_vla_calvin
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
python flower/evaluation/flower_evaluate.py num_sequences=1000 log_wandb=False
```
这会跑完整 1000 条链（单卡约 10 小时），并打印 1→5 各级成功率、Avg.Len. 及每个子任务的细分统计。

---

## 8. 评估原理（便于以后回看）

- **一次 rollout** = 给定一条语言指令，模型在仿真器里逐步操作机械臂（最多 `ep_len=360` 步），
  每步 `model.step(obs, goal)` 预测动作、`env.step(action)` 推进仿真，任务判定器检测到成功即停。
  对应 `flower_evaluate.py::rollout`。
- **一条 chain（任务链）** = 5 个连续子任务（L1→L5）。L_i 成功才继续 L_{i+1}，一旦失败立刻停止。
  这条链得分 = 连续成功的子任务数（0~5）。对应 `evaluate_sequence`。
- **L_i 成功率** = 1000 条链中「前 i 个子任务全部连续成功」的比例（`count_success`）。
- **Avg. Len.** = 1000 条链得分的平均值（论文 4.54）。
- 1000 条测试链由 `multistep_sequences.get_sequences(1000)` 确定性生成。

---

## 9. 排错清单（遇到过的坑）

| 报错 / 现象 | 原因 | 解决 |
|---|---|---|
| `TypeError: expected str... not NoneType`（play_table_env.py:72） | `get_git_commit_hash` 返回 None | 注释掉该行（§6.1-1） |
| `AttributeError: ...has no attribute '_supports_sdpa'` | transformers 太新，与 Florence-2 remote code 不兼容 | `pip install transformers==4.45.2`（§6.2） |
| `IndexError: list index out of range`（flower_evaluate.py:68） | checkpoint 名无 `=` | 修第 68 行（§6.1-2） |
| `assert os.path.exists(extracted_dir)` | 数据集没做 extract 预处理 | 配置里 `use_extracted_rel_actions=false`（§3） |
| HF 连接失败 / 下载慢 | 本机不通 huggingface.co | 用 `HF_ENDPOINT=https://hf-mirror.com`，离线跑设 `HF_HUB_OFFLINE=1`（§4.3） |
| GPU 利用率很低（10~15%） | CALVIN 是仿真/CPU 瓶颈，非 GPU 瓶颈 | 正常现象，无需处理 |

---

## 10. 本次复现的实测数据

- L1 评估：1000 条链，两卡并行，每卡 500 条约 **34 分钟**完成。
- 结果文件：
  - `eval_logs/L1/shard_0_500.json`、`eval_logs/L1/shard_500_1000.json`（原始逐条结果）
  - `eval_logs/L1/gpu0.log`、`gpu1.log`（运行日志，含每条进度）
- **L1 成功率 = 99.6%**（论文 99.3%）。

---

## 11. 迁移到其他机器

### 11.1 ⚠️ 仅复制项目文件夹**不够**

`flower_vla_calvin/`（4.7G）里**只有**：代码（含我们的改动）、官方权重 `checkpoint/ABC_D/`、
评估脚本、本文档。以下 **3 样关键依赖在项目目录之外，必须单独处理**：

| 外部依赖 | 原位置 | 大小 | 能否直接拷 |
|---|---|---|---|
| ① conda 环境 `flower_cal` | `~/miniconda3/envs/flower_cal` | 6.5G | ⚠️ 不建议（内含写死路径） |
| ② CALVIN 数据集 | `ce-ais/data/task_ABC_D` | 524G | 可，但**只需 validation（28G）** |
| ③ Florence-2-large | `~/.cache/huggingface/hub/...` | 3.0G | 可，或重下 |

> **省空间要点**：评估**只读 `validation/`（28G）**，庞大的 `training/`（497G）评估完全用不到，不用搬。

### 11.2 迁移清单（逐步）

**① 项目文件夹**（含代码改动、脚本、文档、权重）
```bash
rsync -av flower_vla_calvin/ 新机器:/新路径/flower_vla_calvin/
```

**② conda 环境**（不要直接拷文件夹——换机器路径会坏；二选一）
- **方案 A（推荐，最稳）**：在新机器按 §4.2 重装一遍（约 15 分钟，命令现成）。
- **方案 B（用 conda-pack 打包）**：
  ```bash
  # 旧机器
  conda install -n base conda-pack -y
  conda pack -n flower_cal -o flower_cal.tar.gz
  # 新机器
  mkdir -p ~/miniconda3/envs/flower_cal
  tar -xzf flower_cal.tar.gz -C ~/miniconda3/envs/flower_cal
  conda activate flower_cal && conda-unpack
  ```

**③ 数据集**（只搬 validation 的 28G）
```bash
rsync -av ce-ais/data/task_ABC_D/validation/ 新机器:/新路径/task_ABC_D/validation/
```

**④ Florence-2-large**（二选一）
- 拷缓存：
  ```bash
  rsync -av ~/.cache/huggingface/hub/models--microsoft--Florence-2-large/ \
    新机器:~/.cache/huggingface/hub/models--microsoft--Florence-2-large/
  ```
- 或新机器重下（若通 hf-mirror，约 2 分钟）：
  ```bash
  HF_ENDPOINT=https://hf-mirror.com huggingface-cli download microsoft/Florence-2-large
  ```

**⑤ 新机器上改 2 处路径**
```bash
# a) 环境变量（每次运行前都要 export，建议写进 ~/.bashrc）
export flower_calvin_ROOT=/新路径/flower_vla_calvin
# b) 改 conf/eval_calvin.yaml 第 20 行 dataset_path，指向新机器的 task_ABC_D
```

**⑥ 验证**：在新机器跑个 2 条链冒烟测试，能跑通即迁移成功：
```bash
conda activate flower_cal
cd $flower_calvin_ROOT
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1
python flower/evaluation/eval_shard.py device=0 \
  +seq_start=0 +seq_end=2 +max_subtasks=1 +shard_out=smoke.json log_wandb=False
```

### 11.3 进阶：让项目"自包含"（拷一个文件夹即可，除 conda 外）

若希望以后真的就是「拷一个文件夹」，可把外部依赖收进项目内：
1. 数据集 `validation/` 软链或复制到项目内，如 `flower_vla_calvin/dataset/task_ABC_D/validation/`，
   并把 `eval_calvin.yaml` 的 `dataset_path` 改成 `${oc.env:flower_calvin_ROOT}/dataset/task_ABC_D`。
2. Florence-2 放进项目内目录（如 `flower_vla_calvin/models/Florence-2-large/`），
   并把 `checkpoint/ABC_D/config.yaml` 里的 `vlm_path: microsoft/Florence-2-large`
   改成该本地绝对路径。
3. 这样除 conda 环境外（Python 环境天生不能随文件夹迁移，只能重装或 conda-pack），其余全部自包含。

> 注意：conda 环境**无论如何都不可能**只靠复制项目文件夹带走——这是 Python 环境的固有限制，
> 换机器只能「重装」或「conda-pack 打包」二选一。
