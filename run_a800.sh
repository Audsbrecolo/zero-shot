#!/usr/bin/env bash
# The existing archive owns the verified manifest, sharding, locking and merge.
set -euo pipefail
cd "$(dirname "$0")"
archive=${RUN125_ZIP:-"$PWD/run125.zip"}
export RENDER_PURIFICATION=${RENDER_PURIFICATION:-active}
case "$RENDER_PURIFICATION" in
    active) default_out="$PWD/results/render125_v4" ;;
    standard) default_out="$PWD/results/render125_v4_standard" ;;
    *) echo "RENDER_PURIFICATION 仅支持 active 或 standard" >&2; exit 2 ;;
esac
out=${RENDER_OUT:-"$default_out"}
ocr=${RENDER_OCR_PREFIX:-"$HOME/.local/share/zero-shot-ocr"}
action=${1:-start}
if [[ ! -f "$archive" ]]; then
    printf '找不到 %s，请用 RUN125_ZIP 指向原来的 run125.zip。\n' "$archive" >&2
    exit 1
fi
if [[ "$action" == status ]]; then
    python "$archive" --status --output "$out"
    if [[ -f "$out/launcher.log" ]]; then tail -n 5 "$out/launcher.log"; fi
    exit 0
fi
use_local_ocr() {
    if [[ -x "$ocr/bin/tesseract" ]]; then
        export PATH="$ocr/bin:$PATH"
        for data in "$ocr/share/tessdata" "$ocr/share/tesseract-ocr/5/tessdata"; do
            if [[ -f "$data/eng.traineddata" ]]; then export TESSDATA_PREFIX="$data"; break; fi
        done
    fi
}
test_ocr() {
    python - <<'PY'
from science_image.ocr_status import identity
from science_image.views import measure_text_edges
from PIL import Image
if identity()["status"] != "ready":
    raise SystemExit("缺少 Tesseract 或 eng 英文数据。")
if measure_text_edges(Image.new("RGB",(200,80),"white"))["status"] not in ("ok","no_measurable_edge"):
    raise SystemExit("Tesseract 无法实际读取 PNG，请检查英文语言包及动态库。")
print("英文 OCR 自检通过")
PY
}
use_local_ocr
if [[ "$action" == setup ]]; then
    if test_ocr; then exit 0; fi
    conda_cmd=${CONDA_EXE:-$(command -v conda || true)}
    if [[ -z "$conda_cmd" && -x /opt/conda/bin/conda ]]; then conda_cmd=/opt/conda/bin/conda; fi
    if [[ ! -x "$conda_cmd" ]]; then
        echo '未找到 conda。请使用系统模块提供的 tesseract 和 eng，或设置 RENDER_OCR_PREFIX。' >&2
        exit 1
    fi
    if [[ -d "$ocr/conda-meta" ]]; then
        "$conda_cmd" install -y -p "$ocr" --override-channels -c conda-forge tesseract
    elif [[ ! -e "$ocr" ]]; then
        "$conda_cmd" create -y -p "$ocr" --override-channels -c conda-forge tesseract
    else
        echo "已有非 conda 目录，未改动 $ocr。请指定新的 RENDER_OCR_PREFIX。" >&2
        exit 1
    fi
    use_local_ocr
    test_ocr
    exit 0
fi
if [[ "$action" != start && "$action" != check ]]; then
    echo '用法 bash run_a800.sh setup|check|start|status' >&2
    exit 2
fi
if [[ "${ALLOW_NO_OCR:-0}" != 1 ]]; then
    test_ocr || { echo '请先运行 bash run_a800.sh setup' >&2; exit 1; }
else
    echo '已显式允许缺少英文 OCR。相应测量可能为空。' >&2
fi
python "$archive" --prepare-only --output "$out"
python - <<'PY'
import torch, torchvision, accelerate
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from science_image import rendering, instruments, notation, probes, connections, panels
if not torch.cuda.is_available():
    raise SystemExit("未检测到 CUDA。请检查 GPU 容器。")
for i in range(min(2,torch.cuda.device_count())):
    print("GPU",i,torch.cuda.get_device_name(i))
PY
if [[ "$action" == check ]]; then
    python -m unittest discover -s tests -p 'test_render*.py' -v
    exit 0
fi
args=(--output "$out")
if [[ -n "${RENDER_MODEL:-}" ]]; then args+=(--model "$RENDER_MODEL"); fi
nohup python -u "$archive" "${args[@]}" >> "$out/launcher.log" 2>&1 </dev/null &
pid=$!
printf '已提交后台进程 %s，启动日志 %s/launcher.log\n' "$pid" "$out"
echo '请用 bash run_a800.sh status 查看实际运行状态。'
