#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
. /root/miniconda3/etc/profile.d/conda.sh && conda activate base
unset PYTHONPATH
export PYTHONPATH="$PYTHONPATH:$(pwd):$(pwd)/third_party/edm:$(pwd)/third_party/dpm_solver_v3"
NFE="10 13 15 21 25"
# NFE="15 21"
for nfe in $NFE
do
        torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=logSNR --method uni_pc --order 3 --unipc_variant bh2  --benchmark 0

        torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=logSNR --method dpm_solver --order 3 --unipc_variant bh2  --benchmark 0

        torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=tada_ts --method tada --order 3 --k 1 --nd 2 --benchmark 0

        torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=tada_ts --method tada --order 3 --k 1 --nd 2 --benchmark 1
done
