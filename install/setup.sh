#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
source install/install_conda.sh
conda activate base
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.4 -c pytorch -c nvidia -y
conda install -c conda-forge absl-py -y 
conda install -c conda-forge click -y
conda install -c conda-forge scipy -y
conda install -c conda-forge psutil -y
pip install diffusers["torch"] transformers
pip install ipdb
pip install huggingface_hub
pip install timm
pip install open_clip_torch
pip install hpsv2

wget -qO /root/miniconda3/lib/python3.10/site-packages/hpsv2/src/open_clip/bpe_simple_vocab_16e6.txt.gz https://raw.githubusercontent.com/mlfoundations/open_clip/main/src/open_clip/bpe_simple_vocab_16e6.txt.gz

git clone --depth 1 https://github.com/thu-ml/DPM-Solver-v3.git third_party/dpm_solver_v3
git clone --depth 1 https://github.com/NVlabs/edm.git  third_party/edm
git clone --depth 1 https://github.com/NVlabs/edm2.git  third_party/edm2

export PATH="$HOME/miniconda3/bin:$PATH"
conda init
source ~/.bashrc