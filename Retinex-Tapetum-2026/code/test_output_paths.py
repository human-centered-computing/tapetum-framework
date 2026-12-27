import unittest
from pathlib import Path
import tempfile
from output_paths import output_path, validate_destination

class OutputPathsTest(unittest.TestCase):
    def test_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            a = output_path(base,'RetinexNet-3C','LOL-v1','LOL-v1','Test','one')
            b = output_path(base,'RetinexNet-3C','LOL-v1','LOL-v1','Test','two')
            self.assertNotEqual(a,b)
            self.assertEqual(a,base/'tests'/'RetinexNet-3C'/'LOL-v1'/'one')
            self.assertEqual(output_path(base,'RetinexNet-3C','LOL-v1','LOL-v1','Result'),base/'results'/'RetinexNet-3C'/'LOL-v1')
            self.assertEqual(validate_destination(str(a),base,'Test'),a.resolve())
            with self.assertRaises(ValueError):validate_destination(str(base/'models'/'RetinexNet'),base,'Test')
            with self.assertRaises(ValueError):validate_destination(str(base/'tests'),base,'Test')
    def test_cross_dataset(self):
        p=output_path('/tmp/project','RetinexNet-3C','LIME','LOL-v1','Result')
        self.assertEqual(p,Path('/tmp/project/results/RetinexNet-3C/Cross-Dataset/LIME/trained-on-LOL-v1'))

class Widget:
    def __init__(self,value='',**kwargs):self._value=value;self.callbacks=[];self.disabled=False;self.layout=type("Layout",(),{})()
    @property
    def value(self):return self._value
    @value.setter
    def value(self,v):
        if v==self._value:return
        self._value=v
        for f in list(self.callbacks):f(None)
    def observe(self,callback,**kw):self.callbacks.append(callback)
    def on_click(self,callback):self.click=callback
class Widgets:
    Dropdown=Text=Button=HTML=VBox=Widget
    Layout=staticmethod(lambda **kw:kw)
    def test_widget(self):pass
class RoutingTest(unittest.TestCase):
    def test_full_test_run_isolated(self):
        from output_paths import Routing
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();train=Widget('LOL-v1');test=Widget('LOL-v1');save=Widget(False);ts=Widget(False)
            r=Routing(Widgets,'RetinexNet-3C',train,test,save,ts,root,root/'drive')
            self.assertIn('tests',r.weight_path().parts)
            self.assertEqual(r.weight_path().parent,r.run_root())
            self.assertIn(r.run_root(),r.result_path().parents)
            old=r.run_root();r.new();self.assertNotEqual(old,r.run_root())
            r.run.value=str(root/'tests'/'RetinexNet-3C'/'custom')
            self.assertEqual(r.weight_path(),root/'tests'/'RetinexNet-3C'/'custom'/'checkpoints')
            r.mode.value='Result'
            self.assertEqual(r.weight_path(),root/'models'/'RetinexNet-3C'/'LOL-v1'/'checkpoints')
            self.assertEqual(r.result_path(),root/'results'/'RetinexNet-3C'/'LOL-v1')
            r.results.value=str(root/'models'/'RetinexNet-3C'/'LOL-v1')
            self.assertEqual(r.result_path(),root/'results'/'RetinexNet-3C'/'LOL-v1')
            self.assertEqual(r.results.layout.display,'none')
            r.mode.value='Test';self.assertEqual(r.results.layout.display,'')

if __name__=='__main__':unittest.main()
