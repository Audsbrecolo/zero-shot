"""Run a published, checksum-verified subset with resumable per-image reports."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BRANCH_COMMIT = 'd8788ca1ad993da97eaa25841729d8f922a8acb9'
BASE_URL = 'http://127.0.0.1:18257'
MODEL = 'Qwen/Qwen3-VL-8B-Instruct'
POLICY = os.environ.get("POLICY")


def assigned(shard):
    with (HERE/'inputs.csv').open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == len({r['sha256'] for r in records}) == 125
    select = ('001','017','061','114','059','086','010','098')
    return [(r,r['group'],'',r['url']) for r in records if r['id']==select[shard]]



def process(task):
    row,source,original,url = task
    key = row['id']
    output = Path('batch-output').resolve()
    report = output/(key+'.json')
    logpath = output/(key+'.log')
    image = Path(os.environ['RUNNER_TEMP'])/(row['sha256']+'.png')
    try:
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','180','--output',str(image),url],check=True)
        assert hashlib.sha256(image.read_bytes()).hexdigest() == row['sha256'], 'input SHA-256 mismatch'
        with logpath.open('a', encoding='utf-8') as log:
            rc = subprocess.run([sys.executable,'-u',str(HERE/'detect_cpu.py'),str(image),'--profile','paper','--mode','agents','--backend','api','--base-url',BASE_URL+'/v1','--decision','enhanced','--policy',POLICY,'--binary','--trace-tools','--encoding-tools','--connections-tools','--notation-tools','--panels-tools','--out',str(report)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT).returncode
        if rc == 0:
            parsed = json.loads(report.read_text())
            roles = {"encoding", "connections", "notation", "panels", "generation_trace"}
            if (parsed["image"]["sha256"] != row["sha256"] or parsed["model"] != MODEL
                    or not roles.issubset(parsed["inspections"])
                    or parsed["purification"]["settings"].get("policy","legacy") != POLICY):
                raise ValueError("Unexpected input, model or incomplete agent report")
            print('PRED',key,parsed['verdict']['label'],parsed['calls'],parsed['evidence_stats']['keep'],flush=True)
        else:
            print(key,'error',logpath.read_text()[-550:],flush=True)
        print(key, 'detector exit', rc, flush=True)
        return (key,rc)
    except Exception as e:
        with logpath.open('a', encoding='utf-8') as log:
            print(type(e).__name__,str(e),file=log)
        print(key,'input or runner error',type(e).__name__,flush=True)
        return (key,2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('shard',type=int)
    parser.add_argument('--list',action='store_true')
    args = parser.parse_args()
    if POLICY != "tool_first" or args.shard not in range(8):
        parser.error("Expected POLICY=tool_first and shard 0..7")
    tasks = assigned(args.shard)
    if args.list:
        print(' '.join(t[0]['id'] for t in tasks))
        return
    assert len(tasks)==1
    output = Path('batch-output'); output.mkdir(exist_ok=True)
    runtime = Path(os.environ['RUNNER_TEMP'])/'science-model'
    import PIL, numpy
    threads = min(8, len(os.sched_getaffinity(0)))
    meta = dict(policy=POLICY,base_commit=BRANCH_COMMIT,workflow=os.getenv('GITHUB_SHA'),run_id=os.getenv('GITHUB_RUN_ID'),run_attempt=os.getenv('GITHUB_RUN_ATTEMPT'),shard=args.shard,inputs=[r[0]['id'] for r in tasks],threads=threads,pillow=PIL.__version__,numpy=numpy.__version__)
    (output/'runner.json').write_text(json.dumps(meta,indent=2))
    cmd = [str(runtime/'llama-b8219/llama-server'),'-m',str(runtime/'qwen.gguf'),'--mmproj',str(runtime/'vision.gguf'),'--alias',MODEL,'--host','127.0.0.1','--port','18257','--ctx-size','32768','-np','1','-t',str(threads),'-tb',str(threads),'--no-repack','--cache-ram','0','-ub','128','--image-max-tokens','480','--no-warmup']
    with (output/'server.log').open('w') as log:
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if proc.poll() is not None: raise RuntimeError('model server stopped at startup')
                try:
                    with urlopen(BASE_URL+'/health',timeout=2) as response:
                        if response.status==200:break
                except (URLError,TimeoutError):pass
                time.sleep(1)
            else:raise RuntimeError('model server startup timed out')
            with ThreadPoolExecutor(1) as pool: statuses = dict(pool.map(process,tasks))
            (output/'status.json').write_text(json.dumps(statuses,indent=2))
            if any(statuses.values()): raise RuntimeError('One or more figures failed; inspect artifacts')
        finally:
            if proc.poll() is None:proc.terminate()
            proc.wait(timeout=60)

if __name__=='__main__':
    main()
