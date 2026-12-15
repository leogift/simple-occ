# GSDOCC Edge — 车规边缘 NPU 版占用预测

本仓库是 GSD-OCC（AAAI 2025，*Achieving Speed-Accuracy Balance in Vision-based 3D
Occupancy Prediction via Geometric Semantic Disentanglement*）的边缘 NPU 适配分支。
当前实现为 **2.5D EdgeOCC**：2D BEV 为主、深度参与提升、保留 z 局部交互，
保持 rank-4 静态图，不复现公版 5D/3D 分支。

## 目录结构

```
projects/
  configs/gsdocc_edge_regnet.py      # 唯一配置
  gsdocc_edge/
    models/{backbones,necks,modules,heads,detectors,losses}
    datasets/                        # occupancy GT + bevdet img_inputs（配置路径保留）
    utils/{bev_grid,deploy_fuse,occ_layout,occ_metrics}.py
tools/
  train_edge_mini.py                 # 训练/验证（standalone，无需 mmcv）
  build_edge_deploy.py               # 导出 + 四铁律 + parity + manifest
  export_gsdocc_edge_standalone.py   # EdgeNet 构建与导出实现
  mini_ablation.py                   # mini CV / 单变量消融 runner
  verify_report_changes.py           # 结构与行为检查
  probe_depth_weighting.py           # 深度加权归一化/方向性探针
  probe_25d_blocks.py                # zfold/feature gate/focal/camera-aware/GSDL 探针
  probe_masked_mean.py               # masked_mean 掩码一致性探针
  verify_npu_conformance.py          # ONNX 四铁律/parity 审计
scripts/run_mps_full.sh              # MPS/CUDA/CPU 一键训练 + 验证 + 导出（名称保留兼容）
progress.md                          # 当前训练/改动进度
findings.md                          # 工程发现与记录
```

## 依赖边界

当前已验证的 standalone 路径只需要：`numpy`、`Pillow`、`torch`、`torchvision`、`onnx`、
`onnxruntime`（见 `requirements.txt`）。不再包含 mmdet3d 的训练/数据管线脚本。
`scripts/run_mps_full.sh` 默认创建或复用 `.venv-mps`；CUDA 机器用 `VENV_DIR`
指定已装 CUDA torch 的环境，或用 `--no-venv PYTHON=/path/to/cuda/python` 复用现有解释器。
ONNX 导出固定在 CPU 侧完成，训练与验证使用所选设备。

## 快速开始（MPS / CUDA / CPU）

```bash
cd /Volumes/Workspace/GSDOCC

# 正式训练（自动选择 MPS > CUDA > CPU；旧图 checkpoint 不兼容）
FRESH=1 OUT_DIR=work_dirs/gsdocc_edge_mps_25d scripts/run_mps_full.sh 60

# 1-step smoke（只验证流程，不是精度）
FRESH=1 OUT_DIR=work_dirs/gsdocc_edge_mps_25d_smoke MAX_STEPS=50 scripts/run_mps_full.sh 1

# CUDA：复用现有 CUDA torch 环境，避免脚本新建 CPU venv
TRAIN_DEVICE=cuda PYTHON=/path/to/cuda/venv/bin/python \
  scripts/run_mps_full.sh --no-venv 60

# 或指定 VENV_DIR（该环境需自行安装匹配的 CUDA torch）
TRAIN_DEVICE=cuda VENV_DIR=.venv-cuda scripts/run_mps_full.sh 60

# 没有 GPU 时显式 CPU
TRAIN_DEVICE=cpu ALLOW_CPU=1 scripts/run_mps_full.sh 1

# 当前配置导出（随机权重仅验证图；正式导出用 --checkpoint + --use-ema）
python tools/build_edge_deploy.py --from-config projects/configs/gsdocc_edge_regnet.py \
  --out-dir work_dirs/deploy --allow-random-weights --target j6

# 结构与行为探针（不是精度）
python tools/verify_report_changes.py
python tools/probe_depth_weighting.py
python tools/probe_25d_blocks.py
python tools/probe_masked_mean.py
```

`TRAIN_DEVICE` 默认 `auto`：有 MPS 用 MPS，其次 CUDA，最后 CPU；无 MPS/CUDA 时
必须显式给 `TRAIN_DEVICE=cpu` 或 `ALLOW_CPU=1`，避免脚本静默跑回 CPU。

不要省略 `--from-config`：不带它时构建器会退回旧默认，导出的图与当前配置不同。

## mini CV 与单变量消融

`--cv-folds K` 按 scene 索引分折，`--cv-fold k` 指定验证折；`K=10` 即
leave-one-scene-out。`--set KEY=VALUE` 在读取 config 之后覆盖一个开关，支持
bool/int/float/str 并校验 key。也可用 `tools/mini_ablation.py`：

```bash
python tools/mini_ablation.py --list
python tools/mini_ablation.py --variant baseline --folds 5 --fold 0 --epochs 10 --seed 0
python tools/mini_ablation.py --variant gate_logit --folds 5 --fold 0 --epochs 10 --seed 0
```

mini 只有 10 个场景 / 404 帧，CV 只回答“同数据下 A 是否优于 B”，不能替代完整
Occ3D 的绝对指标；每个配置至少固定 2–3 个 seed。

## 当前状态与边界

- **结构**：2 帧图 282 节点 / 18 种算子，静态、rank ≤ 4、无 3D 卷积、无 GELU/GRN、BN 折叠；
  单帧 70.87 GFLOP（35.43 GMAC），2 帧 71.52 GFLOP（35.76 GMAC）。
  模型 `.parameters()` 约 14.458 M；manifest `initializer_elements` 约 14.73 M（含 buffer/常量）。
  四铁律与 parity PASS；5 类算子（Concat/Reshape/Resize/Slice/Transpose）及 RegNet
  groups 18/42、Abs/Clip/Sub/Div 仍需板端确认。
- **深度归一化副作用**：分母对相机 + z 求和后，均匀权重下每个 z 的幅值约为旧的
  1/Z（Z=8），改变 BEV 尺度与 BN 期望；必须从头重训，旧 14.39 checkpoint 不可迁移
  （26 missing / 9 unexpected）。
- **精度未完成**：当前 2.5D 结构（深度加权、zfold、feature gate、sigmoid focal、GSDL）
  正在跑 60-epoch mini 训练（仅同池趋势）；没有完整 Occ3D/nuScenes 训练或官方评测。
- **两条路径**：已验证的 2 帧入口是 `train_edge_mini.py` 与导出器；mmdet3d detector
  在 `temporal_frames>1` 且未显式提供 `prev_bev` 时直接报错，不会静默用零训练。
- **文档**：`progress.md` 记录当前状态与训练进度；旧的评审/对比/论文快照已移除，避免误引用旧数字。

## 下一轮候选（不要用于续训当前 run）

`projects/configs/gsdocc_edge_regnet_next.py` 只改两处训练相关开关：

- `class_weight_mode='inverse_freq'`：`counts_log` 权重只跨约 2x，rare classes 对 mIoU 影响太小；
- `depth_supervision.weight=0.5`：depth_ce 在 45 epoch 仍约 2.9-3.1，给深度分支更大损失预算。

```bash
CONFIG=projects/configs/gsdocc_edge_regnet_next.py FRESH=1 \
  OUT_DIR=work_dirs/gsdocc_edge_mps_25d_next \
  DATA_ROOT=/Users/dora/Downloads/v1.0-mini scripts/run_mps_full.sh 60
```

这两个开关尚未在 mini CV 上验证，只能作为下一轮单变量入口。`tools/mini_ablation.py`
已加入 `class_inverse`、`depth_w05` 与组合 arms。

验证路径已修复：`evaluate()` 现在把 `prev_bev` 传给模型；修复后的 2 帧 sidecar 在
iter_04444 得 mIoU 9.53 / RayIoU 6.56，同 checkpoint 的旧单帧日志为 9.70 / 6.26。
当前 60-epoch 进程启动时加载的是修复前代码，所以它的日志仍是单帧验证；本轮没有停它。

## 引用

```bibtex
@inproceedings{he2025gsdocc,
  title={Achieving Speed-Accuracy Balance in Vision-based 3D Occupancy Prediction
         via Geometric Semantic Disentanglement},
  author={He, Yulin and Chen, Wei and Wang, Siqi and Xun, Tianci and Tan, Yusong},
  booktitle={AAAI},
  year={2025}
}
```
