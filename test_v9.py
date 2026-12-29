import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from PIL import Image

from science_image.decision import v9, v9_tools
from science_image.recovery import InvalidReply
import v9_run as r

CONDITIONS = dict(hypothesis="全图重采样可能改变轮廓", expected="同类线段出现相似变化",
                  falsifier="仅一条曲线变化且对照保持不变")


class Rules(unittest.TestCase):
    def test_reject_label_and_unseen_id(self):
        for obj in [dict(label="real"),dict(items=[dict(id="X",status="usable",reason="四个中文字符")]),
                    dict(items=[]),dict(items=[dict(id="E1",status="usable",reason="real")])]:
            with self.assertRaises(ValueError):
                v9.parse_judge(obj, ["E1"])
        menu={"local":["L1_edge"]}
        task=dict(role="local",id="L1_edge",**CONDITIONS)
        for tasks in [[],[task,task],[dict(task,id="bad")],[dict(task,expected=task["falsifier"])]]:
            with self.assertRaises(ValueError):
                v9.parse_plan(dict(figure="chart",reason="左上边缘不清晰",tasks=tasks),menu,False)
        with self.assertRaises(ValueError):
            v9.parse_critic(dict(id="E1",operation="unlisted",**CONDITIONS), {"E1":["blur"]})

    def test_stop_only_after_trial(self):
        stop=dict(stop="没有独立同类参照")
        self.assertEqual(v9.parse_reopen(stop,{}),stop)
        with self.assertRaises(ValueError):
            v9.parse_critic(stop,{})
        with self.assertRaises(ValueError):
            v9.parse_reopen(dict(stop="没有独立同类参照",label="real"),{})

    def test_weight_changes_only_referenced_measurement(self):
        facts = {key:dict(scope="whole",numeric=dict(kind=kind,score=score))
                 for key,kind,score in [("a","repeat",-.2),("b","edge",.3)]}
        v,log=v9.fuse(None,[],facts,{},[],[])
        self.assertEqual(v["label"],"ai_generated")
        v,log=v9.fuse(None,[],facts,{},[],[dict(id="b",proof=dict(status="unstable"))])
        self.assertEqual(v["label"],"real")
        self.assertEqual(v["evidence_ids"],["a"])
        self.assertEqual(log["counter_ids"],["b"])
        self.assertEqual(log["contributions"][0]["weight"],1.)

    def test_pixel_trials_are_real_and_bounded(self):
        im=Image.new("RGB",(64,80),"white")
        im.putpixel((15,36),(0,0,0))
        old=im.tobytes()
        for op in ("jpeg","resize","blur"):
            changed=v9_tools.perturb(im,op)
            self.assertNotEqual(changed.tobytes(),old)
            self.assertEqual(im.tobytes(),old)
        with self.assertRaises(ValueError):
            v9_tools.perturb(im,"unknown")

    def test_measures(self):
        summary=r.measures([dict(truth="partial_ai", prediction="ai_generated", correct=1,
                                 basis="family_mean", trials=1, experts=2)])
        self.assertEqual(summary["partial_ai_recall"],1)
        self.assertIsNone(summary["FPR"])


class Mock:
    model=backend="scripted"
    def __init__(self):
        self.calls=[]
    def ask(self,system,prompt,images,**kw):
        assert system==v9.SYSTEM
        assert all(s not in prompt for s in ("scifig125","022.png","sha256","ai_generated","partial_ai"))
        self.calls.append(prompt[:6])
        def data(s):
            return json.JSONDecoder().raw_decode(prompt[len(s):])[0]
        if prompt.startswith(v9.PLAN):
            q=data(v9.PLAN)
            tasks=[dict(role="render",id=q["menu"]["render"][0],**CONDITIONS)] if q["round"]==1 else []
            obj=dict(tasks=tasks,figure="chart",reason="独立比较同类型边界")
        elif prompt.startswith(v9.EXPERT):
            obj=dict(id=data(v9.EXPERT)["task"]["id"],status="unclear",observation="左上角笔画模糊",alternative="可能由压缩引起")
        elif prompt.startswith(v9.CRITIC):
            q=data(v9.CRITIC)
            key=next((k for k,v in q["menu"].items() if "jpeg" in v),next(iter(q["menu"])))
            obj=dict(id=key,operation=q["menu"][key][0],**CONDITIONS)
        elif prompt.startswith(v9.REOPEN):
            q=data(v9.REOPEN)
            assert q["first_trial"]["task"]["id"] not in q["menu"]
            key=next(iter(q["menu"]))
            obj=dict(id=key,operation=q["menu"][key][0],**CONDITIONS)
        elif prompt.startswith(v9.VERIFY):
            obj=dict(id=data(v9.VERIFY)["task"]["id"],status="inconclusive",
                     observation="图例位置有变化",alternative="缩放可能改变边界")
        elif prompt.startswith(v9.JUDGE):
            obj=dict(items=[dict(id=i,status="unclear",reason="同功能参照物不足") for i in data(v9.JUDGE)])
        else:
            raise AssertionError(prompt[:70])
        return json.dumps(obj)


class Pipeline(unittest.TestCase):
    def test_full(self):
        from v7_investigate import v7
        row=next(x for x in v7.samples() if x["file"]==r.SMOKE)
        image=v7.image_path(v7.inputs(),row)
        with TemporaryDirectory() as tmp, patch.multiple(r,OUT=Path(tmp),ACTIVE=v9.ARMS):
            r.ck.save_report({},r.OUT/"config.json")
            model=Mock()
            docs={}
            for arm in v9.ARMS:
                doc=r.investigate(row,image,{},model,arm)
                self.assertEqual(doc["binary_comparison"]["basis"],"primary")
                self.assertNotIn("实验二选一",doc["attempts"])
                if arm=="9.0":
                    self.assertFalse(model.calls)
                self.assertEqual(len(doc["image"]["routing"]["roles"]),[0,4,1,1][v9.ARMS.index(arm)])
                self.assertEqual(bool(doc["decision"]["counterfactual"]),arm=="9.3")
                docs[arm]=doc
                r.ck.save_report(doc,r.path(row,arm))
            self.assertEqual(docs["9.2"]["decision"]["investigation"],docs["9.3"]["decision"]["investigation"])
            model.calls.clear()
            for arm in v9.ARMS:
                again=r.investigate(row,image,{},model,arm)
                self.assertEqual(again["verdict"],docs[arm]["verdict"])
            self.assertEqual(model.calls,[])
            summary=r.evaluate(v7.samples(),True)
            self.assertEqual(summary["paired"],1)
            with ZipFile(next(r.OUT.glob("*.zip"))) as z:
                self.assertIn("反事实验证",z.read("comparison.html").decode())
                self.assertIsNone(z.testzip())
            r.path(row,"9.3").unlink()
            self.assertEqual(r.evaluate(v7.samples(),True)["paired"],0)
