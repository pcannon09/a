#!/usr/bin/env bash
# =============================================================================
# setup_gpu.sh — Full NVIDIA + CUDA + Python setup for Ubuntu EC2 g5 (A10G)
# Run as:  bash setup_gpu.sh
# Tested on: Ubuntu 22.04 LTS (Deep Learning Base AMI or vanilla)
# =============================================================================
set -euo pipefail

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║   EC2 g5 GPU + Python Environment Setup                 ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# ─────────────────────────────────────────────────────
echo "[1/6] Updating apt packages..."
# ─────────────────────────────────────────────────────
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get upgrade -y

# ─────────────────────────────────────────────────────
echo "[2/6] Installing kernel headers + build tools..."
# ─────────────────────────────────────────────────────
sudo apt-get install -y \
    linux-headers-$(uname -r) \
    build-essential \
    dkms \
    gcc \
    make \
    git \
    curl \
    wget \
    unzip \
    htop

# ─────────────────────────────────────────────────────
echo "[3/6] Installing NVIDIA driver (580-server)..."
# ─────────────────────────────────────────────────────
sudo apt-get install -y nvidia-driver-580-server

# ─────────────────────────────────────────────────────
echo "[4/6] Installing CUDA toolkit..."
# ─────────────────────────────────────────────────────
sudo apt-get install -y nvidia-cuda-toolkit

# ─────────────────────────────────────────────────────
echo "[5/6] Installing Python 3.11 + pip + venv..."
# ─────────────────────────────────────────────────────
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt-get update -y
sudo apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip

# Make python3.11 the default python3
sudo update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1
sudo update-alternatives --set python3 /usr/bin/python3.11

# Upgrade pip
python3.11 -m pip install --upgrade pip
pip install -U "transformers>=4.41" datasets peft accelerate sentencepiece safetensors boto3 python-dotenv
# ─────────────────────────────────────────────────────
echo "[6/6] Verifying installs (post-reboot check will confirm nvidia-smi)..."
# ─────────────────────────────────────────────────────
echo "  Python  : $(python3.11 --version)"
echo "  pip     : $(python3.11 -m pip --version)"
echo "  CUDA    : $(nvcc --version 2>/dev/null | head -1 || echo 'nvcc not yet on PATH — will be after reboot')"
echo "  GPU     : $(lspci | grep -i nvidia | head -1)"

sudo ln -s /usr/bin/python3 /usr/bin/python

sleep 5
sudo reboot

