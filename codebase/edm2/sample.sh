#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
. /root/miniconda3/etc/profile.d/conda.sh && conda activate base
unset PYTHONPATH
export PYTHONPATH="$PYTHONPATH:$(pwd):$(pwd)/third_party/edm2:$(pwd)/third_party/dpm_solver_v3"
NFE="10 13 15 21 25"
for nfe in $NFE
do
    # torchrun --standalone --nproc_per_node=8 codebase/edm2/sample.py gen --net=https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions/edm2-img512-xxl-0939524-0.070.pkl --ref=https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl --seed=123456789 --batch 64 --num 50000 --diz=logSNR --method=uni_pc --nfe=$nfe  --order 3  --sigma_max 80 --unipc_variant bh2 

    # torchrun --standalone --nproc_per_node=8 codebase/edm2/sample.py gen --net=https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions/edm2-img512-xxl-0939524-0.070.pkl --ref=https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl --seed=123456789 --batch 64 --num 50000 --diz=logSNR --method=dpm_solver++ --nfe=$nfe  --order 3  --sigma_max 80

    torchrun --standalone --nproc_per_node=8 codebase/edm2/sample.py gen --net=https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions/edm2-img512-xxl-0939524-0.070.pkl --ref=https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl --seed=123456789 --batch 64 --num 50000 --diz=tada_ts --method=tada --nfe=$nfe  --order 3 --nd 2  --k 1 --benchmark 1

    torchrun --standalone --nproc_per_node=8 codebase/edm2/sample.py gen --net=https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions/edm2-img512-xxl-0939524-0.070.pkl --ref=https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl --seed=123456789 --batch 64 --num 50000 --diz=tada_ts --method=tada --nfe=$nfe  --order 3 --nd 2  --k 1 --benchmark 0
done
