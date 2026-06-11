# 权重下载说明

本目录的大文件权重 **未入库**（GitHub 单文件限 100MB，`model.safetensors` 约 4G）。
仓库内仅保留 `config.yaml`（评估加载必需）。请按下面方式获取权重：

## FlowerVLA ABC_D 权重（model.safetensors）
从 HuggingFace 下载，放回本目录：
```bash
export HF_ENDPOINT=https://hf-mirror.com   # 国内镜像，可选
huggingface-cli download mbreuss/flower_calvin_abc --local-dir checkpoint/ABC_D
```
来源：https://huggingface.co/mbreuss/flower_calvin_abc

## Florence-2-large 基座（评估时自动用到）
```bash
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download microsoft/Florence-2-large
```

详见 `docs/FlowerVLA_CALVIN_ABC-D_复现文档.md` 第 2、4 章。
