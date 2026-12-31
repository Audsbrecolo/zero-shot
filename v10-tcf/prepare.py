"""Prepare only the single-image inputs selected by the replay. Never extract archives."""
from concurrent.futures import ThreadPoolExecutor
import argparse, csv, io, os, time, zipfile, tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from run import HOME, V9, file_for, sha, truth, inputs

REV='0e5e41e347db295766d2746b011db8f2a2c8f213'
MODEL='Qwen/Qwen3-VL-8B-Instruct'

def files(keys,offline=False):
    targets={h:[] for h in keys}
    if not targets or not targets.keys() <= truth().keys():
        raise ValueError('图片集合与清单不匹配')
    for row in csv.DictReader(io.StringIO((HOME/'manifest.csv').read_text(encoding='utf-8-sig'))):
        for kind in ('fake','real'):
            h=row[kind+'_sha256']
            if h in targets:
                targets[h].append((row[kind+'_path'],row[kind+'_source']))
    endpoint=os.getenv('HF_ENDPOINT','https://huggingface.co').rstrip('/')
    local=Path(os.getenv('TCF_DATA',str(V9))).expanduser().resolve()
    def fetch(h):
        dst=file_for(h)
        if dst.is_file() and sha(dst.read_bytes())==h:return True
        dst.parent.mkdir(parents=True,exist_ok=True)
        def accept(data):
            if sha(data)!=h:return False
            with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False,suffix='.part') as tmp:
                tmp.write(data)
            os.replace(tmp.name,dst)
            return True
        pairs=targets[h]
        for rel,source in pairs:
            for path in (local/(h+'.png'),local/'input_by_sha'/(h+'.png'),local/rel,local/source):
                if path.is_file() and accept(path.read_bytes()):return True
            archive=local/('AEGIS-'+rel.split('/')[0]+'.zip')
            if archive.is_file():
                try:
                    with zipfile.ZipFile(archive) as z:
                        if accept(z.read(rel)):return True
                except (zipfile.BadZipFile,KeyError):pass
        if not offline:
            for i in range(4):
                rev=REV if i<3 else 'main'
                source=pairs[i%len(pairs)][1]
                url=endpoint+'/datasets/BUPT-Reasoning-Lab/AEGIS/resolve/'+rev+'/'+quote(source)
                try:
                    with urlopen(url,timeout=75) as response:
                        if accept(response.read()):return True
                except OSError as e:
                    if i==3:print('下载失败',h[:12],type(e).__name__,getattr(e,'code',''),flush=True)
                if i<3:time.sleep(2**i)
        print('未通过校验',h,flush=True)
        return False
    ok=0
    with ThreadPoolExecutor(4) as pool:
        for i,good in enumerate(pool.map(fetch,targets),1):
            ok+=good
            if i%50==0 or i==len(targets):print('已校验图片',ok,'/',len(targets),flush=True)
    if ok!=len(targets):
        raise SystemExit('缺图或内容不符。检查网络、HF_ENDPOINT 或 TCF_DATA 后重新运行，已通过校验的图片会复用。')

def gpu_check(card):
    os.environ['CUDA_VISIBLE_DEVICES']=str(card)
    import torch, torchvision
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():raise SystemExit('CUDA 不可用，检查 nvidia-smi、容器 GPU 映射及驱动。')
    cap=torch.cuda.get_device_capability(0)
    print(torch.cuda.get_device_name(0),'SM',cap,'torch',torch.__version__,'CUDA',torch.version.cuda,flush=True)
    if cap==(12,0) and 'sm_120' not in torch.cuda.get_arch_list():
        raise SystemExit('当前 PyTorch 构建缺少 sm_120，请用 bash run5090.sh setup 重建依赖。')
    a=torch.ones((64,64),device='cuda',dtype=torch.bfloat16)
    if (a@a)[0,0].item()!=64:raise SystemExit('CUDA 实测失败')
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    print('空闲显存 %.1f / %.1f GiB'%(free/2**30,total/2**30),flush=True)
    if total<19*2**30 or free<min(21.5*2**30,total*.93):raise SystemExit('显存不足，先检查其他进程。')

def model():
    import sys
    sys.path.insert(0,str(HOME.parent))
    from v9_env import ready,model_path
    root=Path(os.environ.get('YYC_HOME',str(HOME.parent)))
    if os.environ.get('RENDER_MODEL'):
        print('本地模型',model_path(root));return
    try:
        print('复用模型',model_path(root));return
    except SystemExit:pass
    from huggingface_hub import snapshot_download
    path=root/'Qwen3-VL-8B-Instruct'
    print('下载',MODEL,'到',path,flush=True)
    snapshot_download(MODEL,local_dir=path,allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'],max_workers=3)
    if not ready(path):raise SystemExit('本地模型不完整，请重新运行 model。')
    print('模型就绪',path)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','data','model'])
    ap.add_argument('gpu',nargs='?',type=int,default=0)
    ap.add_argument('--set',choices=['736','all','live','audit'],default='736',dest='mode')
    ap.add_argument('--offline',action='store_true')
    o=ap.parse_args()
    if o.action=='data':files(truth() if o.mode=='audit' else inputs(o.mode),o.offline)
    elif o.action=='model':model()
    else:gpu_check(o.gpu)
