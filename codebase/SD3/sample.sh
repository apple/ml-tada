#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
. /root/miniconda3/etc/profile.d/conda.sh && conda activate base
unset PYTHONPATH
export PYTHONPATH="$PYTHONPATH:$(pwd)"
NFE='10 20 30 40 50 60 70'
CFG='1 2.5 3.5 5'
for nfe in $NFE
do
    for cfg in $CFG
    do
        torchrun --nproc_per_node=8 codebase/SD3/sample.py --nfe $nfe  --order 2  --seed 43 --pipeline tada --nd 2 --k 1 --cfg $cfg --benchmark 1
        torchrun --nproc_per_node=8 codebase/SD3/sample.py --nfe $nfe  --order 2  --seed 43 --pipeline tada --nd 2 --k 1 --cfg $cfg --benchmark 0
        torchrun --nproc_per_node=8 codebase/SD3/sample.py --nfe $nfe  --order 2  --seed 43 --pipeline unipc --cfg $cfg
        torchrun --nproc_per_node=8 codebase/SD3/sample.py --nfe $nfe  --order 2  --seed 43 --pipeline sa --cfg $cfg
    done
done
