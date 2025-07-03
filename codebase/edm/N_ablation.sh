#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.
#
NFE="10 20 30 40 50 60 70"
# NFE="15 21"
BENCHMARK='0 1'
for benchmark in $BENCHMARK
do
    for nfe in $NFE
    do
            torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=tada_ts --method tada --order 3  --nd 8 --k 1e5 --benchmark $benchmark

            torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=tada_ts --method tada --order 3  --nd 6 --k 50000 --benchmark $benchmark

            torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=tada_ts --method tada --order 3  --nd 4 --k 100 --benchmark $benchmark

            torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=$nfe --diz=tada_ts --method tada --order 3  --nd 2 --k 1 --benchmark $benchmark
    done
done

# torchrun --standalone --nproc_per_node=8  codebase/edm/sample.py  --steps=10 --diz=tada_ts --method tada --order 3  --nd 4 --k 100 --benchmark 1