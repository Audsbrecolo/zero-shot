"""Recompute the labelled exploratory audit. Never imported by inference."""
import csv,io,sys,json
from run import HOME,V9,truth,open_image,csvbytes,measure
def write_audit(pixels):
    labels=truth()
    assert labels.keys()==pixels.keys()
    out=HOME/'audit'
    out.mkdir(exist_ok=True)
    rows=[]
    seen=set()
    for r in csv.DictReader(io.StringIO((HOME/'manifest.csv').read_text(encoding='utf-8-sig'))):
        a,b=r['real_sha256'],r['fake_sha256']
        if not a or (a,b) in seen:continue
        seen.add((a,b))
        fields=dict(source_id=r['source_id'],match=r['match'],pack=r['pack'],real_sha256=a,fake_sha256=b)
        for name,h in [('real',a),('fake',b)]:
            t=pixels[h]
            fields[name+'_square']=int(t['size'][0]==t['size'][1])
            for key in ['native','jpeg']:
                fields[name+'_'+key]=t[key].get('exact_in_flat')
        rows.append(fields)
    (out/'pairs.csv').write_bytes(csvbytes(rows))
    for key in ('native','jpeg'):
        good=[r for r in rows if r['real_'+key] is not None and r['fake_'+key] is not None]
        print(key,len(good),sum(r['real_'+key]>r['fake_'+key] for r in good))
    images=[dict(sha256=h,truth=v[0],width=pixels[h]['size'][0],height=pixels[h]['size'][1],
                 **pixels[h]['native'],jpeg_exact=pixels[h]['jpeg'].get('exact_in_flat')) for h,v in labels.items()]
    (out/'images.csv').write_bytes(csvbytes(images))
if __name__=='__main__':
    pixels={}
    for i,h in enumerate(truth(),1):
        im=open_image(h)
        pixels[h]=dict(size=im.size,**measure(im))
        if i%100==0:print(i,flush=True)
    write_audit(pixels)
