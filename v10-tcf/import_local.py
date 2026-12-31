"""Read local baseline data. Never send experiment outputs to a remote service."""
from pathlib import Path
import csv, io, json, math, os, sys, zipfile
HOME=Path(__file__).resolve().parent
DEST=HOME/'private'/'replay736.json'
KEYS=('basis','score','edge','repeat','bar_count')
def compact(row):
    record={key:float(row[key]) if row[key] not in ('',None) else None for key in KEYS[1:]}
    if not all(v is None or (math.isfinite(v) and -1<=v<=1) for v in record.values()) or record['score'] is None:
        raise ValueError('分数超出范围')
    if row['basis'] not in ('family_mean','weak_scale','weak_pixels'):raise ValueError('无法识别分支')
    return {'basis':row['basis'],**record}

def decode(path):
    if path.suffix.lower()=='.json':
        raw=json.loads(path.read_bytes())
    else:
        with zipfile.ZipFile(path) as z:
            if 'v10-tcf/replay736.json' in z.namelist():
                raw=json.loads(z.read('v10-tcf/replay736.json'))
            else:
                raw={}
                with z.open('predictions.csv') as f:
                    for row in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                        if row['arm']=='9.2' and row['common']=='1':
                            if row['sha256'] in raw:raise ValueError('重复的 V9.2 记录')
                            raw[row['sha256']]=row
    if len(raw)!=736:raise ValueError('需要正好 736 张共同样本。')
    with (HOME/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        hashes={r[k] for r in csv.DictReader(f) for k in ['fake_sha256','real_sha256'] if r[k]}
    if not set(raw)<=hashes:raise ValueError('样本与清单不匹配')
    return {h:compact(row) for h,row in raw.items()}

def main():
    if DEST.exists() and len(sys.argv)==1:
        decode(DEST)
        print('本地基线已就绪。');return
    candidates=[Path(sys.argv[1]).expanduser()] if len(sys.argv)>1 else [
        folder/name for folder in (HOME.parent,HOME.parent.parent,HOME/'private')
        for name in ('TCF-V9-compare-736.zip','V10-TCF-3090.zip')]
    src=next((p for p in candidates if p.is_file()),None)
    if not src:sys.exit('请将 TCF-V9-compare-736.zip 或 V10-TCF-3090.zip 放到仓库上一级目录，或用 bash run5090.sh import /路径/文件.zip。')
    data=decode(src)
    if DEST.exists():
        if decode(DEST)!=data:sys.exit('已有不同基线，请保留旧目录，使用新工作区。')
        return
    DEST.parent.mkdir(exist_ok=True,mode=0o700)
    with DEST.open('x',encoding='utf-8') as out:
        os.fchmod(out.fileno(),0o600)
        json.dump(data,out,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    print('已在本地导入 736 条 V9.2 基线，未解压图片或执行压缩包内的代码。')
if __name__=='__main__':main()
