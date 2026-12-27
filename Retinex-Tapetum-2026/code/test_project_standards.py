import unittest,json,tempfile
from pathlib import Path
import project_standards as s
class Widget:
    def __init__(self,value,options=None):
        self.value=value
        if options is not None:self.options=options
class StandardsTest(unittest.TestCase):
    def setUp(self):
        self.old=(s._state,s._callbacks,s.PATH);self.temp=tempfile.TemporaryDirectory();s.PATH=Path(self.temp.name)/'standards.json';s._state={};s._callbacks={};s.save_local({})
    def tearDown(self):
        s._state,s._callbacks,s.PATH=self.old;self.temp.cleanup()
    def test_actual_json(self):
        d=s.validate(json.loads(self.old[2].read_text()))
        self.assertEqual(d['epochs'],100)
        self.assertEqual(d['train_dataset'],'RetinexNet-Dataset')
    def test_missing_unsupported_keys_ignored(self):
        a,b,c=Widget(120),Widget(7),Widget('LOL-v1',('LOL-v1',))
        s.bind({'epochs':100,'extra':42,'train_dataset':'LIME'},{'epochs':[a],'seed':[b],'train_dataset':[c]})
        self.assertEqual((a.value,b.value,c.value),(100,7,'LOL-v1'))
    def test_apply_existing_and_later_panels(self):
        a,b=Widget(120),Widget(120)
        s.register('A',lambda d:s.bind(d,{'epochs':[a]}))
        self.assertEqual(s.apply({'epochs':100,'unrelated':6}),{})
        self.assertEqual(a.value,100)
        s.register('B',lambda d:s.bind(d,{'epochs':[b]}))
        self.assertEqual(b.value,100)
        self.assertEqual(json.loads(s.PATH.read_text())['defaults']['epochs'],100)
        a.value=75
        self.assertEqual(b.value,100)
        s.apply({'epochs':90})
        self.assertEqual((a.value,b.value),(90,90))
    def test_local_json_preserves_control_metadata_and_boolean_metrics(self):
        doc=json.loads(self.old[2].read_text())
        s.PATH.write_text(json.dumps(doc))
        d=s.current();d['epochs']=99;d['metrics']=['psnr','performance']
        s.apply(d)
        stored=json.loads(s.PATH.read_text())
        self.assertEqual(stored['fields'],doc['fields'])
        self.assertEqual(stored['defaults']['epochs'],99)
        self.assertTrue(stored['defaults']['metrics']['psnr'])
        self.assertFalse(stored['defaults']['metrics']['ssim'])
        self.assertEqual(s.current()['metrics'],['psnr','performance'])
    def test_schema_rejects_bad_values(self):
        for d in ({'epochs':0},{'seed':-1},{'mode':'wrong'},{'save_to_drive':'yes'},{'metrics':['psnr','psnr']}):
            with self.assertRaises(ValueError):s.apply(d)
if __name__=='__main__':unittest.main()
