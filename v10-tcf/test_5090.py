"""Offline tests. No weights or private replay required."""
import tempfile, unittest, zipfile, json, io, csv
from pathlib import Path
from unittest.mock import patch
import run, prepare, import_local

class TestPort(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len(run.truth()),1378)

    def test_import_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            row=dict(score=0.1,basis='family_mean',edge=0.1,repeat=None,bar_count=None)
            records={h:row for h in list(run.truth())[:736]}
            pack=folder/'input.zip'
            with zipfile.ZipFile(pack,'w') as z:
                z.writestr('v10-tcf/replay736.json',json.dumps(records))
            self.assertEqual(import_local.decode(pack),records)
            output=io.StringIO()
            writer=csv.DictWriter(output,fieldnames=['arm','common','sha256',*row])
            writer.writeheader()
            for h,r in records.items():writer.writerow(dict(arm='9.2',common='1',sha256=h,**r))
            with zipfile.ZipFile(pack,'w') as z:z.writestr('predictions.csv',output.getvalue())
            self.assertEqual(import_local.decode(pack),records)
            with zipfile.ZipFile(pack,'w') as z:z.writestr('v10-tcf/replay736.json','{}')
            with self.assertRaises(ValueError):import_local.decode(pack)

    def test_reject_bad_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=next(iter(run.truth()))
            p=Path(tmp)/(h+'.png')
            p.write_bytes(b'not a valid image')
            with patch.dict('os.environ',dict(V10_IMAGES=tmp,TCF_DATA=tmp)):
                with self.assertRaises(SystemExit):prepare.files([h],True)
                with self.assertRaises(ValueError):run.open_image(h)

    def test_metrics(self):
        rows=[dict(truth=run.REAL,base=run.AI,vision='review'),dict(truth=run.AI,base=run.AI,vision=run.AI)]
        stats=run.stats(rows,'test','vision')
        self.assertEqual((stats['coverage'],stats['TP'],stats['review'],stats['specificity']),(.5,1,1,''))
if __name__=='__main__':unittest.main()
