"""Offline control-flow tests. Scripted replies are not Qwen predictions."""
from agent import *
from PIL import Image
import unittest
class Mock:
    def __init__(self,*steps):self.steps=list(steps)
    def ask(self,system,text,images,max_tokens):
        self.last=text
        return json.dumps(self.steps.pop(0),ensure_ascii=False)
class Checks(unittest.TestCase):
    def setUp(self):
        self.im=Image.new('RGB',(151,110),'white')
        self.f=dict(valid=True,flat_fraction=.6,flat_blocks=100,exact_in_flat=.8,neutral_ink=.85,horizontal=5,vertical=0)
        self.b=dict(score=.2,basis='family_mean',edge=.2)
        self.d=decide(self.b,dict(native=self.f,jpeg=self.f))
        self.plan=dict(kind='diagram',a='1',b=9,target='左上与右下')
        self.ok=dict(left='A1',right='A2',relation='consistent',reason='编号对应')
    def test_fallback(self):
        self.assertEqual(self.d['decision'],'review')
        self.assertEqual(self.d['forced'],AI)
        self.assertEqual(self.d['proposal'],REAL)
        self.assertEqual(investigate(self.im,self.d,Mock({},{}))['status'],'format_error')
    def test_checks(self):
        m=Mock(self.plan,self.ok,self.ok)
        v=investigate(self.im,self.d,m)
        self.assertNotIn('左上与右下',m.last)
        self.assertEqual(v['decision'],REAL)
        self.assertEqual(v['calls'],3)
        q=investigate(self.im,self.d,Mock(self.plan,self.ok,dict(self.ok,left='A7')))
        self.assertTrue(q['review'])
        z=investigate(self.im,self.d,Mock(self.plan,self.ok,dict(self.ok,relation='conflict')))
        self.assertEqual(z['decision'],'review')
    def test_axis(self):
        a=dict(axis='x',values=[5,10,8,20])
        v=investigate(self.im,self.d,Mock(dict(self.plan,kind='chart'),self.ok,self.ok,a,a))
        self.assertTrue(v['review'])
        self.assertEqual(v['forced'],AI)
        self.assertEqual(v['status'],'axis_recheck')
        for vals in ([5,4,3,2],[1,2,4,8]):
            q=dict(a,values=vals)
            self.assertEqual(ticks(Mock(q,q),self.im,dict(calls=0))['status'],'no_reversal')
        self.assertEqual(ticks(Mock(q,a),self.im,dict(calls=0))['status'],'uncertain')
    def test_invalid(self):
        d=decide(dict(self.b,basis='weak_pixels'),measure(self.im))
        self.assertTrue(d['review'])
        self.assertEqual(investigate(self.im,d,Mock(self.plan,dict(self.ok,relation='unknown')))['status'],'insufficient')
        with self.assertRaises(ValueError):parse(json.dumps(dict(self.plan,b=1)),'plan')
    def test_no_call(self):
        v=investigate(self.im,dict(self.d,review=False),Mock())
        self.assertEqual(v['calls'],0)
if __name__=='__main__':unittest.main()
