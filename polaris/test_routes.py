from routes import inspect,parse
from copy import deepcopy
import unittest


def fixture():
    key=dict(run='public',build='test',model_sha256='a'*64,session=3,epoch=1,request=9)
    device=dict(uuid=[1]*16,heap=0)
    layer=dict(layer=0,path='cache',slots=4,slices=[16,32,16],dependency=None,
               ids=[1,2,2,3],mapped=[0,1,1,2],fills=[[2,1],[3,2]])
    f=dict(schema='pe.routes/1',key=key,generation=7,ordinal=0,position=10,rows=2,fanout=2,
           experts=8,head=True,layers=[layer],**device)
    b=deepcopy(f)
    b.update(ordinal=1,position=12)
    b['layers'][0]['fills']=[]
    return [f,b],dict(attempted=2,lost=0,allocation=256),dict(key=key,load_plan=device,polaris=True,outcome='stop',prior_drops=0)


class Tests(unittest.TestCase):
    def test_hot_and_cold(self):
        a,b=inspect(*fixture(),7,1)['views']
        self.assertEqual((a['hits'],a['deduplicated'],a['fills'],a['fill_bytes']),(1,1,2,128))
        self.assertEqual(b['hits'],4)

    def test_mutations(self):
        for delta in [dict(ordinal=0),dict(key={}),dict(generation=8),dict(uuid=[2]*16),dict(heap=1),
                      dict(rows=0),dict(fanout=1),dict(head=1),dict(layers=[])]:
            f,e,t=fixture()
            f[1].update(delta)
            with self.subTest(delta=delta),self.assertRaises(ValueError):
                inspect(f,e,t,7,1)
        for delta in [dict(slots=1),dict(ids=[1,2,2,8]),dict(ids=[1,1,2,3]),dict(fills=[[1,0]]),
                      dict(mapped=[0,1,1,1]),dict(mapped=[1,0,0,2]),dict(path='async'),dict(slices=[16,16,16])]:
            f,e,t=fixture()
            f[1]['layers'][0].update(delta)
            with self.subTest(delta=delta),self.assertRaises(ValueError):
                inspect(f,e,t,7,1)
        for delta in [dict(lost=1),dict(allocation=64),dict(attempted=3)]:
            f,e,t=fixture()
            e.update(delta)
            with self.subTest(delta=delta),self.assertRaises(ValueError):
                inspect(f,e,t,7,1)

    def test_ring(self):
        f,e,t=fixture()
        f=f[:1]
        e['attempted']=1
        f[0]['layers']=[dict(f[0]['layers'][0],layer=i,path='async',mapped=[],fills=[],
                             dependency=[i%2,0 if i<2 else 11,30+i,11+i]) for i in range(3)]
        self.assertEqual(inspect(f,e,t,7,3)['views'][2]['staged_bytes'],512)
        f[0]['layers'][2]['dependency'][1]=0
        with self.assertRaisesRegex(ValueError,'ring'):
            inspect(f,e,t,7,3)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            parse('{"key":1,"key":2}')

    def test_baseline(self):
        from lrfu import Lrfu
        cache=Lrfu(4)
        cold=cache.step([4,3,3,4])
        self.assertEqual((cold['hits'],cold['deduplicated'],cold['mapped']), (0,2,[0,1,1,0]))
        hot=cache.step([4,4,5,6])
        self.assertEqual(hot['hits'],2)
        self.assertEqual(cache.stamps,[6,1,2,2])
        self.assertEqual(cache.step([7,3])['fills'],[[7,2]])
