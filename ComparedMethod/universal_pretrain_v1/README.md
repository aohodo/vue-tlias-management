# Universal Pretraining Comparison V1（零侵入）

该目录只新增对比实验入口，不修改任何已有对比模型、旧训练脚本、旧配置、旧结果或 ColdDiffusion 模型。

## 首批模型

- DenoiseMamba：单通道、19 通道；
- Band2CleanFormer：单通道、19 通道；
- ASTI-Net：19 通道。

选择这三项是为了覆盖 Mamba/SSD、频带 Transformer、联合多通道时空网络。EEGDfus、ART、FLANNET 和 Essentia 暂不并入首批统一训练，避免同时引入扩散、序列目标和 GAN 的额外训练变量。

## 数据协议

所有实验直接读取已安装的：

```text
experiments/universal_pretrain_v1/
```

因此与 CEDAR 通用预训练使用相同的：

- EEGDenoiseNet 或 SSED/Mimetic 原始 source pool；
- source-level split；
- EOG、EMG、mixed、near-clean、identity 比例；
- SNR mixture；
- 时间包络、平移、极性和归一化；
- 固定 validation/test 合成规则。

首批配置默认 `deterministic_train: false`，直接沿用当前 CEDAR Universal V1 的在线训练抽样行为。因此 CEDAR 与对比方法使用同一个 dataset implementation、source pool、概率分布和固定 validation/test，但不同模型不会被强制逐样本看到完全相同的在线训练序列。

需要做“不同模型逐 epoch、逐 index 完全相同样本”的附加控制实验时，可在新增 YAML 内将 `deterministic_train` 改为 `true`；此时 CEDAR 也应使用同样的独立 deterministic runner 重新训练，不能与现有在线结果混称为逐样本严格对照。

## 不改变原模型训练定义

三种模型均使用其现有重建结构和 MSE 目标：

- DenoiseMamba：AdamW + ReduceLROnPlateau；
- Band2CleanFormer：Adam；
- ASTI-Net：Adam。

批大小按模型显存需求分别设置，不强制相同。统一的是数据源、划分、测试样本、指标、best-validation checkpoint 选择和输出格式。

## 运行前检查

```bash
cd .

python ComparedMethod/universal_pretrain_v1/run.py \
  --config ComparedMethod/universal_pretrain_v1/configs/denoisemamba_single.yaml \
  --check-only
```

`--check-only` 会加载真实数据协议并实例化模型，但不会训练。

## 建议运行顺序

先跑较轻的单通道：

```bash
python ComparedMethod/universal_pretrain_v1/run.py \
  --config ComparedMethod/universal_pretrain_v1/configs/denoisemamba_single.yaml

python ComparedMethod/universal_pretrain_v1/run.py \
  --config ComparedMethod/universal_pretrain_v1/configs/band2cleanformer_single.yaml
```

SSED 完成后再跑多通道：

```bash
python ComparedMethod/universal_pretrain_v1/run.py \
  --config ComparedMethod/universal_pretrain_v1/configs/denoisemamba_multi.yaml

python ComparedMethod/universal_pretrain_v1/run.py \
  --config ComparedMethod/universal_pretrain_v1/configs/band2cleanformer_multi.yaml

python ComparedMethod/universal_pretrain_v1/run.py \
  --config ComparedMethod/universal_pretrain_v1/configs/astinet_multi.yaml
```

输出只写入：

```text
output/universal_compare_v1/
```

每个实验生成 `best.pt`、`last.pt`、`history.json`、`result.json` 和配置快照。

## 显存调整

只修改新增 YAML 中的 `train.batch_size`。不要修改原模型文件。Band2CleanFormer 多通道会把 `[B,19,512]` 展开为 19 个单通道序列，默认 batch size 因此设为 4。
