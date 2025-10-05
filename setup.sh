#!/bin/bash

conda activate swift

# Core dependencies
pip install 'ms-swift'
pip install timm -U
pip install qwen_vl_utils qwen_omni_utils
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.52.4
pip install liger_kernel math_verify
pip install vllm==0.9.2
pip install packaging
pip install ninja nltk rapidfuzz scikit-learn

# Additional dependencies for Python launcher scripts
pip install pyyaml

git clone https://github.com/Dao-AILab/flash-attention.git
cd flash-attention
python setup.py install