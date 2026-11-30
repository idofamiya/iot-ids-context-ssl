#!/bin/bash
# GPU PyTorch env for the GP100 (driver 470.256.02, CUDA 11.4; installed 2026-11-27).
# torch 2.5.1 + cu118: last torch line with manylinux2014 wheels (glibc 2.17 on CentOS 7) and
# CUDA 11.x, which runs on a 470 driver via minor-version compatibility; GP100 = sm_60.
# Other packages pinned to the versions of the `iot` env, binary wheels only (newer pyarrow has no glibc-2.17 wheel).
source ~/miniconda3/etc/profile.d/conda.sh
set -e
conda env list | grep -q "^torch " || conda create -y -n torch python=3.10
conda activate torch
python -c "import torch" 2>/dev/null || pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install --no-cache-dir --only-binary=:all: numpy==2.2.6 pandas==2.3.2 pyarrow==20.0.0 scikit-learn==1.7.2 xgboost==3.0.5
python - <<'EOF'
import torch, time
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
d = torch.device("cuda")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
a = torch.randn(4096, 4096, device=d)
torch.cuda.synchronize(); t = time.time()
for _ in range(20): b = a @ a
torch.cuda.synchronize(); dt = time.time() - t
print(f"20 x 4096^3 matmul: {dt:.2f}s = {20 * 2 * 4096**3 / dt / 1e12:.1f} TFLOP/s fp32")
EOF
echo TORCH_OK
