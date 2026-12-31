#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
unset PYTHONPATH PYTHONHOME
P="${V10_PYTHON:-$PWD/.env5090/bin/python}"
action="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
require_python() {
    if [ ! -x "$P" ]; then echo "请先执行 bash run5090.sh setup 或指定 V10_PYTHON 的绝对路径" >&2; exit 1; fi
}
setup() {
    if [ -n "${V10_PYTHON:-}" ]; then echo 'V10_PYTHON 指向外部环境，跳过安装并检查依赖。'; require_python
    else
        python3 -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "选择 Python 3.10–3.12 环境"'
        if [ ! -x "$P" ]; then python3 -m venv .env5090; fi
        "$P" -m pip install --upgrade pip
        "$P" -m pip install 'torch==2.8.0+cu128' 'torchvision==0.23.0+cu128' --index-url https://download.pytorch.org/whl/cu128
        "$P" -m pip install -r v10-tcf/requirements5090.txt
        "$P" -m pip check
    fi
    "$P" v10-tcf/test_agent.py
}
case "$action" in
    import) exec python3 v10-tcf/import_local.py "$@" ;;
    setup) setup ;;
    start)
        gpu="${1:-0}"
        if [[ ! "$gpu" =~ ^[0-9]+$ || $# -gt 1 ]]; then echo '用法 bash run5090.sh start 0'; exit 2; fi
        python3 v10-tcf/import_local.py
        setup
        "$P" v10-tcf/prepare.py check "$gpu"
        "$P" v10-tcf/prepare.py data
        "$P" v10-tcf/prepare.py model
        "$P" v10-tcf/run.py smoke "$gpu"
        "$P" v10-tcf/run.py go "$gpu"
        ;;
    check|data|model) require_python; exec "$P" v10-tcf/prepare.py "$action" "$@" ;;
    cpu|status|pack|smoke|go|worker) require_python; exec "$P" v10-tcf/run.py "$action" "$@" ;;
    *) echo 'bash run5090.sh start 0 | import | setup | check 0 | data | model | cpu | smoke 0 | go 0 | status | pack';;
esac
