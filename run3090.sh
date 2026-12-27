#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD"
envdir="$base/.env3090"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export CONDA_PKGS_DIRS="$base/.cache/conda" PIP_CACHE_DIR="$base/.cache/pip"
export HF_HOME="$base/.cache/huggingface" HF_HUB_CACHE="$base/.cache/huggingface/hub"
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=30
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export DUAL_OUT="$base/results/agents"
if [[ "${RERUN_DINO:-0}" == 1 ]]; then export DUAL_OUT="$base/results/rerun"; fi
action=${1:-help}
case "$action" in
    go|start|check|setup|data|status|summary|pack) ;;
    *) echo "bash run3090.sh go|setup|data|check|start|status|summary|pack"; exit 2 ;;
esac
if [[ "$action" == go || "$action" == start || "$action" == check ]]; then
    nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv
    if [[ -n "${2:-}" ]]; then export CUDA_VISIBLE_DEVICES="$2"; fi
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && (( $(nvidia-smi -L | wc -l) > 1 )); then
        echo '多块 GPU，请在命令后加分配给你的卡号，如 bash run3090.sh go 1'; exit 2
    fi
fi
if [[ "$action" == setup || ( "$action" == go && ! -f "$envdir/.ready" ) ]]; then
    conda_bin=${CONDA_EXE:-$(command -v conda || true)}
    if [[ -z "$conda_bin" ]]; then
        for x in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" /opt/conda/bin/conda; do
            if [[ -x "$x" ]]; then conda_bin=$x; break; fi
        done
    fi
    [[ -x "$conda_bin" ]] || { echo '找不到 Conda，请先打开能运行 conda 的终端。'; exit 2; }
    mkdir -p "$base/.cache"
    exec 8>"$base/.cache/install.lock"
    flock -n 8 || { echo '正在安装环境，请勿重复运行'; exit 2; }
    if [[ ! -x "$envdir/bin/python" ]]; then
        "$conda_bin" create -y -p "$envdir" --override-channels -c conda-forge python=3.11 pip tesseract curl
    fi
    "$envdir/bin/python" -m pip install --retries 4 torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
    "$envdir/bin/python" -m pip install --retries 4 -r requirements-render-four.txt -r requirements-v6-probe.txt
    touch "$envdir/.ready"
    exec 8>&-
    if [[ "$action" == setup ]]; then exit 0; fi
fi
if [[ "$action" == go ]]; then action=start; fi
if [[ "$action" == status || "$action" == summary || "$action" == pack ]]; then
    exec python3 -u run3090.py "$action"
fi
[[ -x "$envdir/bin/python" ]] || { echo '请先运行 bash run3090.sh setup'; exit 2; }
export PATH="$envdir/bin:$PATH"
unset TESSDATA_PREFIX
for data in "$envdir/share/tessdata" "$envdir/share/tesseract-ocr/5/tessdata"; do
    if [[ -s "$data/eng.traineddata" ]]; then export TESSDATA_PREFIX="$data"; break; fi
done
exec "$envdir/bin/python" -u run3090.py "$action"
