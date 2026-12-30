"""Rebuild selected PNGs from AEGIS or verify a local extraction (Python 3.9+)."""
import argparse, csv, hashlib, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = '0e5e41e347db295766d2746b011db8f2a2c8f213'
URL = 'https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS/resolve/'
ROOT = Path(__file__).resolve().parent

def safe(root, rel):
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(rel)
    return p

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('AEGIS_TCF'))
    ap.add_argument('--source', type=Path, help='Local AEGIS root containing real and text_constraint_fabrication')
    ap.add_argument('--paired', action='store_true')
    ap.add_argument('--figure', choices=['Experimental Figure','Overview','Illustration'])
    ap.add_argument('--verify-only',action='store_true')
    ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--unique',action='store_true',help='Keep first selected generated record per SHA-256')
    args=ap.parse_args()
    with (ROOT / 'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    jobs={}
    seen=set()
    for r in rows:
        if args.paired and not r['real_source']: continue
        if args.figure and r['figure_type']!=args.figure: continue
        if args.unique and r['fake_sha256'] in seen: continue
        seen.add(r['fake_sha256'])
        for k in ['fake','real']:
            if r[k+'_source']:
                jobs[r[k+'_path']]=(r[k+'_source'],r[k+'_sha256'])
    def work(rel):
        src,digest=jobs[rel]
        out=safe(args.out,rel)
        if out.exists():
            if hashlib.sha256(out.read_bytes()).hexdigest()==digest: return True
            print('Hash mismatch, existing file kept',rel)
            return False
        if args.verify_only:
            print('Missing',rel)
            return False
        for attempt in range(4):
            try:
                local=safe(args.source,src) if args.source else None
                if local and local.is_file():
                    b=local.read_bytes()
                else:
                    revision = REVISION if attempt<3 else 'main'
                    with urllib.request.urlopen(URL+revision+'/'+urllib.parse.quote(src),timeout=90) as response:
                        b=response.read()
                if hashlib.sha256(b).hexdigest()!=digest:
                    raise ValueError('SHA-256 mismatch')
                out.parent.mkdir(parents=True,exist_ok=True)
                tmp=out.with_suffix('.part')
                tmp.write_bytes(b)
                tmp.replace(out)
                return True
            except (OSError,ValueError) as e:
                if attempt==3:
                    print('Failed',src,str(e)[:110])
                    return False
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok=sum(pool.map(work,jobs))
    print(f'PNG files verified {ok}/{len(jobs)}')
    if ok!=len(jobs) or not jobs: raise SystemExit(1)

if __name__=='__main__':
    main()
