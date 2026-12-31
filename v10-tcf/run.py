"""V10. Run from the checkout with bash run5090.sh start 0."""
import argparse,os,sys,json,io,csv,hashlib,zipfile,fcntl,time,subprocess
from pathlib import Path
from PIL import Image
from agent import decide,investigate,AI,REAL
from probes import measure,rgb
HOME=Path(__file__).resolve().parent
V9=Path(os.getenv('V9_HOME',str(HOME.parent/'v9-tcf'))).resolve()
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False),encoding='utf8')
    os.replace(tmp,p)
def read(p):return json.loads(p.read_bytes())
def inputs(mode):
    if mode=='736':
        from import_local import DEST,decode
        if not DEST.exists():sys.exit('先运行 bash run5090.sh import /路径/TCF-V9-compare-736.zip')
        return decode(DEST)
    if mode=='all':
        if not (V9/"measurements.zip").is_file():sys.exit("--set all 需要 V9_HOME 下的 measurements.zip")
        with zipfile.ZipFile(V9/'measurements.zip') as z:return json.loads(z.read('baseline.json'))
    live=V9/'results_tcf'/'9.2'/'index'
    result={}
    for p in sorted(live.glob('*.json')):
        rec=read(p)
        if rec['sha256']!=p.stem or rec['arm']!='9.2':raise ValueError(p)
        result[p.stem]=rec
    if not result:sys.exit('没有找到 V9.2 的 index，请使用默认 736 模式或检查 V9_HOME。')
    return result
def base(rec):
    d={k:rec.get(k) for k in ('basis','score','edge','repeat','bar_count')}
    if not isinstance(d['score'],(int,float)) or not -1<=d['score']<=1:raise ValueError('score')
    return d
def truth():
    b=(HOME/'manifest.csv').read_bytes()
    if sha(b)!='f6773b1bf50119dc2196f962da184c11f4de7fb198912bf39178e915c98418ff':sys.exit('请使用对应的 V9 TCF 1378 清单。')
    out={}
    for row in csv.DictReader(io.StringIO(b.decode('utf-8-sig'))):
        for k,label in [('real',REAL),('fake',AI)]:
            h=row[k+'_sha256']
            if h:out[h]=(label,row['source_id'],row['generator'] if k=='fake' else '')
    return out
def file_for(h):
    if os.getenv('V10_IMAGES'):return Path(os.environ['V10_IMAGES']).expanduser().resolve()/(h+'.png')
    return HOME/'input_by_sha'/(h+'.png')
def open_image(h):
    b=file_for(h).read_bytes()
    if sha(b)!=h:raise ValueError('图像校验未通过 '+h)
    with Image.open(io.BytesIO(b)) as im:return rgb(im)
def csvbytes(rows):
    buf=io.StringIO()
    if rows:
        w=csv.DictWriter(buf,list(rows[0]))
        w.writeheader();w.writerows(rows)
    return buf.getvalue().encode('utf-8-sig')
def stats(rows,name,key):
    q=[r for r in rows if r[key] in (AI,REAL)]
    def count(t,p):return sum(x['truth']==t and x[key]==p for x in q)
    tp,tn,fp,fn=count(AI,AI),count(REAL,REAL),count(REAL,AI),count(AI,REAL)
    def div(a,b):return round(a/b,6) if b else ''
    return dict(method=name,total=len(rows),judged=len(q),review=len(rows)-len(q),coverage=div(len(q),len(rows)),
            TP=tp,TN=tn,FP=fp,FN=fn,accuracy=div(tp+tn,len(q)),recall=div(tp,tp+fn),specificity=div(tn,tn+fp),
            balanced_accuracy=round((tp/(tp+fn)+tn/(tn+fp))/2,6) if (tp+fn)*(tn+fp) else '',
            fixes=sum(x['truth']!=x['base'] and x[key]==x['truth'] for x in q),
            regressions=sum(x['truth']==x['base'] and x[key]!=x['truth'] for x in q))
def collect(out,src,mode):
    labels=truth()
    rows=[]; traces=[];pending=[];done=[];count=reviews=0
    for h,b in src.items():
        f=out/'cpu'/(h+'.json')
        if not f.exists():
            pending.append(dict(sha256=h,stage='cpu'));continue
        a=read(f)
        if a['input']!=base(b):raise ValueError('之前的输入记录不同，请使用新结果目录。')
        count+=a['review']
        v=out/'vision'/(h+'.json')
        ready=not a['review'] or v.exists()
        if a['review'] and ready:reviews+=1
        if not ready:pending.append(dict(sha256=h,stage='vision'))
        d=read(v) if ready and a['review'] else a
        label,source,gen=labels[h]
        row=dict(sha256=h,truth=label,source_id=source,generator=gen,base=a['base'],score=a['score_v9'],
                 flags='|'.join(a['flags']),cpu=a['decision'],proposal=a['proposal'],vision=d['decision'] if ready else 'pending',
                 forced=d['forced'] if ready else 'pending',status=d.get('status','skip' if ready else 'pending'),
                 calls=d.get('calls',0),**a['measurements']['native'])
        rows.append(row);traces.append(json.dumps(dict(sha256=h,**d),ensure_ascii=False))
        if ready:done.append(row)
    metrics=[stats(rows,'V9.0' if mode=='all' else 'V9.2','base'),
             stats(rows,'CPU automatic override (ablation only)','proposal'),stats(rows,'CPU triage (decided only)','cpu')]
    if reviews and len(done)==len(src):
        metrics.extend([stats(done,'Agent with V9 fallback','forced'),stats(done,'Agent triage (decided only)','vision')])
    print('CPU',len(rows),'/',len(src),'视觉复核',reviews,'/',count,'待复核',count-reviews,flush=True)
    return rows,traces,pending,metrics
def export(out,src,mode):
    rows,logs,pending,metrics=collect(out,src,mode)
    if not rows:return
    name=out/('V10-'+mode+'-'+str(len(rows))+'-reviewed-'+str(sum(x['status'] not in ('pending','skip') for x in rows))+'.zip')
    temp=name.with_suffix('.'+str(os.getpid())+'.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for k,data in [('predictions',rows),('metrics',metrics),('pending',pending),('review',[r for r in rows if r['vision'] in ('review','pending')])]:
            if data:z.writestr(k+'.csv',csvbytes(data))
        z.writestr('evidence.jsonl','\n'.join(logs)+'\n')
        z.write(HOME/'README.md','README.md')
        for f in ('run.json','model.json'):
            if (out/f).exists():z.write(out/f,f)
    os.replace(temp,name)
    print('已导出',name,flush=True)
def fingerprint():
    return sha(b''.join((HOME/k).read_bytes() for k in ('agent.py','probes.py','run.py','import_local.py')))
def local_model(out,gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1')
    sys.path.insert(0,str(HOME.parent))
    import torch,v9_env
    from science_image.model import LocalModel
    if not torch.cuda.is_available():sys.exit('当前无 CUDA。请使用 .env3090/bin/python 并检查 GPU 编号。')
    m=v9_env.model_path(Path(os.getenv('YYC_HOME',str(HOME.parent))))
    stamp=dict(config=sha((m/'config.json').read_bytes()),torch=str(torch.__version__),model_dir=str(m))
    if (out/'model.json').exists() and read(out/'model.json')!=stamp:sys.exit('模型配置已变化。请更换结果目录。')
    save(out/'model.json',stamp)
    free,total=torch.cuda.mem_get_info()
    if total<19*2**30 or free<min(21.5*2**30,total*.93):sys.exit('GPU 可用显存不足，暂不加载。等 V9 结束后再运行。')
    return LocalModel(str(m))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=['cpu','smoke','go','worker','status','pack'])
    ap.add_argument('gpu',nargs='?',type=int,default=0)
    ap.add_argument('--set',choices=['736','all','live'],default='736',dest='mode')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--deep',action='store_true',help='route every image to VLM in a separate results directory')
    o=ap.parse_args()
    out=(o.out or HOME/('results_'+o.mode+('_deep' if o.deep else ''))).resolve()
    if out==V9 or V9 in out.parents:sys.exit('V10 输出请使用单独目录。')
    out.mkdir(parents=True,exist_ok=True)
    src=inputs(o.mode)
    if not set(src)<=set(truth()):sys.exit('基线与清单不匹配。')
    config=dict(mode=o.mode,deep=o.deep,version=fingerprint(),base='9.0' if o.mode=='all' else '9.2')
    if o.mode=='736':
        config['input_version']=sha(json.dumps(src,sort_keys=True).encode())
    if (out/'run.json').exists() and config!=read(out/'run.json'):sys.exit('配置变化，请通过 --out 指定新的空目录。')
    if o.command=='status':
        with (out/'job.lock').open('a') as check:
            try:
                fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
                print('队列空闲')
            except BlockingIOError:print('队列运行中')
        collect(out,src,o.mode)
        log=out/'run.log'
        if log.exists():
            from collections import deque
            with log.open(encoding='utf8',errors='replace') as fh:print(''.join(deque(fh,6)),end='')
        return
    if o.command=='pack':export(out,src,o.mode);return
    lock=(out/'job.lock').open('a')
    if o.command=='worker' and 'V10_LOCK_FD' in os.environ:
        lock=os.fdopen(int(os.environ.pop('V10_LOCK_FD')),'a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit('此结果目录有任务在运行。')
    save(out/'run.json',config)
    absent=sum(not file_for(h).is_file() for h in src)
    if absent:sys.exit(f'缺少 {absent} 张图，请先执行 bash run5090.sh data 并检查运行模式。')
    if o.command=='go':
        with (out/'run.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',str(HOME/'run.py'),'worker',*sys.argv[2:]],
               env=dict(os.environ,V10_LOCK_FD=str(lock.fileno())),pass_fds=(lock.fileno(),),
               stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
        print('后台已提交',child.pid,'日志',out/'run.log');return
    model=None;checked=0;invalid=0
    for i,(h,b) in enumerate(src.items(),1):
        f=out/'cpu'/(h+'.json');v=out/'vision'/(h+'.json')
        im=None
        if f.exists():
            d=read(f)
            if d['input']!=base(b):sys.exit('旧结果与当前基线不匹配。')
        else:
            if not file_for(h).exists():
                print('缺图，跳过',h);continue
            im=open_image(h)
            d=decide(base(b),measure(im));d['input']=base(b)
            if o.deep:
                d.update(review=True,decision='review')
                d['flags'].append('all_images')
            save(f,d)
        if o.command!='cpu' and d['review'] and not v.exists():
            if model is None:model=local_model(out,o.gpu)
            doc=investigate(im or open_image(h),d,model)
            save(v,doc);checked+=1
            if doc['status']=='format_error':invalid+=1
            print(f'[{i}/{len(src)}]',h[:10],doc['status'],doc['calls'],flush=True)
            if o.command=='smoke' and checked>=2:break
        if i%100==0:print(i,'/',len(src),flush=True)
    export(out,src,o.mode)
    if o.command=='smoke' and checked and invalid==checked:
        sys.exit('试跑全部返回格式错误，请检查模型和日志后再继续。')
if __name__=='__main__':main()
