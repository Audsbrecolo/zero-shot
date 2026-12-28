#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME TESSDATA_PREFIX
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
action=${1:-help}
case "$action" in
  check|status|summary|pack|test) ;;
  smoke|go)
    if [[ -n "${2:-}" ]]; then export CUDA_VISIBLE_DEVICES="$2"; fi
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && (( $(nvidia-smi -L | wc -l) > 1 )); then
        echo '请指定可用卡号，例如 bash run_v7_main.sh smoke 0'; exit 2
    fi ;;
  *) echo 'bash run_v7_main.sh check|test|smoke|go|status|summary|pack [卡号]'; exit 2 ;;
esac
envdir="$PWD/.env3090"
[[ -x "$envdir/bin/python" ]] || { echo '请先运行 bash run3090.sh setup'; exit 2; }
export PATH="$envdir/bin:$PATH"
for data in "$envdir/share/tessdata" "$envdir/share/tesseract-ocr/5/tessdata"; do
    if [[ -s "$data/eng.traineddata" ]]; then export TESSDATA_PREFIX="$data"; break; fi
done
if [[ -z "${RENDER_MODEL:-}" && -f "$PWD/dual245/Qwen/Qwen3-VL-8B-Instruct/config.json" ]]; then
    export RENDER_MODEL="$PWD/dual245/Qwen/Qwen3-VL-8B-Instruct"
fi
if [[ "$action" == test ]]; then exec "$envdir/bin/python" -m unittest -v test_main_agent test_evidence_judge test_evidence_pipeline; fi
exec "$envdir/bin/python" -u v7_investigate.py "$action"
