#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME TESSDATA_PREFIX
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
action=${1:-help}
case "$action" in
    status|summary|pack) exec python3 -u v7/run.py "$action" ;;
    smoke|go|retry)
        if [[ -n "${2:-}" ]]; then export CUDA_VISIBLE_DEVICES="$2"; fi
        nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
        if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && (( $(nvidia-smi -L | wc -l) > 1 )); then
            echo '多卡环境请指定可用卡号，例如 bash run_v7.sh smoke 0'; exit 2
        fi
        ;;
    check|test) ;;
    *) echo 'bash run_v7.sh check|test|smoke|go|status|retry|summary|pack [GPU编号]'; exit 2 ;;
esac
[[ -f dual245/dual.py || -f run3090.py ]] || { echo '请在项目根目录运行'; exit 2; }
if [[ -z "${RENDER_MODEL:-}" && -f "$PWD/dual245/Qwen/Qwen3-VL-8B-Instruct/config.json" ]]; then
    export RENDER_MODEL="$PWD/dual245/Qwen/Qwen3-VL-8B-Instruct"
fi
envdir="$PWD/.env3090"
[[ -x "$envdir/bin/python" ]] || { echo '请先用 bash run3090.sh setup 安装环境，旧版压缩包用 bash run.sh setup'; exit 2; }
export PATH="$envdir/bin:$PATH"
if [[ "$action" == test ]]; then exec "$envdir/bin/python" -u v7/test_v7.py; fi
exec "$envdir/bin/python" -u v7/run.py "$action"
