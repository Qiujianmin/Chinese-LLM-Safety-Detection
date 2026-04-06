#!/bin/bash
# AutoDL GPU服务器环境配置脚本
# 用法: bash scripts/setup_server.sh

set -e

echo "============================================"
echo "StreamSafe-CN GPU Server Setup"
echo "============================================"

# 1. 安装依赖
echo "[1/4] 安装Python依赖..."
pip install transformers datasets scikit-learn pandas numpy accelerate -q

# 2. 创建项目目录
echo "[2/4] 创建项目目录..."
mkdir -p /root/StreamSafe-CN/{scripts,data,checkpoints,results/v2}

# 3. 设置HuggingFace镜像
echo "[3/4] 配置HuggingFace镜像..."
export HF_ENDPOINT=https://hf-mirror.com
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc

# 4. 验证环境
echo "[4/4] 验证环境..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')

import transformers
print(f'Transformers: {transformers.__version__}')

import sklearn
print(f'sklearn: {sklearn.__version__}')
"

echo ""
echo "============================================"
echo "环境配置完成!"
echo "接下来上传数据和代码:"
echo "  scp -P 53890 data/final_dataset_v2.jsonl root@connect.bjb1.seetacloud.com:/root/StreamSafe-CN/data/"
echo "  scp -P 53890 scripts/train_eval_v2.py root@connect.bjb1.seetacloud.com:/root/StreamSafe-CN/scripts/"
echo "============================================"
