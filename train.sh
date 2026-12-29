#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
py=${PYTHON:-python}
mkdir -p models logs
exec 7>logs/train.lock
flock -n 7
for f in A47 B52 C58 D63 E54 F61 V56; do
    test -s "data/$f.npz" || { echo "Missing $f";exit 1; }
done
pids=()
modes=(plain angle joint focus)
for gpu in 0 1 2 3; do
    id=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    test "$free" -gt 15000 || exit 1
    name=${modes[$gpu]}
    test ! -s "models/$name/best.json" || continue
    echo "$(date -Is) $name GPU $gpu"
    CUDA_VISIBLE_DEVICES="$id" "$py" -Bu train.py "$name" >"logs/$name.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1; done
if [ "$rc" -ne 0 ];then tail -n5 logs/{plain,angle,joint,focus}.log;exit 1;fi
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) "$py" -Bu select_lens.py | tee logs/select.log
