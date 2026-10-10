# Universal Pretraining V1（零侵入）

该目录是独立实验。不会修改、覆盖或 monkey-patch 旧 loader、YAML、模型、扩散代码或 `main_optuna_loss_presets.py`。

运行多通道检查：

```bash
python experiments/universal_pretrain_v1/main.py --check-only
```

运行多通道训练：

```bash
python experiments/universal_pretrain_v1/main.py
```

运行单通道：

```bash
python experiments/universal_pretrain_v1/main.py \
  --config experiments/universal_pretrain_v1/universal_single_v1.yaml
```

新实验输出仅写入 `output/universal_pretrain_v1/`。旧实验入口和旧配置保持不变。

多通道使用 SSED EOG 的 54 条记录划分作为共享 manifest，并仅在新实验的内存配置中把 SSED+Mimetic 通道顺序覆盖为 SSED EOG 顺序。原 YAML 不变。

单通道先划分 EEGDenoiseNet 原始 clean/EOG/EMG epoch，再在各 split 内动态合成。原 loader 不变。
