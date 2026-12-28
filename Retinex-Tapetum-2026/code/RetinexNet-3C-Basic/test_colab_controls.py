import ast, importlib.util, json, tempfile, unittest
from pathlib import Path
HERE=Path(__file__).parent
def load(name):
    s=importlib.util.spec_from_file_location(name,HERE/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
ui=load('colab_ui');tester=load('colab_test')
class TestControls(unittest.TestCase):
    def test_reference_switch(self):
        requested={k:True for k in ui.NAMES}
        paired=ui.metric_state(True,requested);blind=ui.metric_state(False,requested)
        self.assertTrue(all(v==(True,False) for v in paired.values()))
        for k,v in blind.items():self.assertEqual(v,(False,True) if k in ui.FULL else (True,False))
        self.assertEqual(set(tester.active_metrics(tester.OPTIONS,False)),set(tester.OPTIONS)-set(tester.FULL))
    def test_result_paths(self):
        base=Path("/tmp/project")
        self.assertEqual(ui.result_path(base,"RetinexNet-Dataset","RetinexNet-Dataset"),base/"results"/"RetinexNet-3C"/"RetinexNet-Dataset")
        self.assertEqual(ui.result_path(base,"LOL-v2 / Synthetic","RetinexNet-Dataset"),base/"results"/"RetinexNet-3C"/"Cross-Dataset"/"LOL-v2"/"Synthetic"/"trained-on-RetinexNet-Dataset")
    def test_catalog(self):
        m=ui.catalog_options({'extra':{'mode':'paired'},'extra-blind':{'mode':'unpaired'}});self.assertTrue(m['extra']);self.assertFalse(m['extra-blind']);self.assertTrue(m['RetinexNet-Dataset'])
    def test_resume_and_fresh(self):
        tree=ast.parse((HERE/'colab_train.py').read_text());f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='training_stage');ns={'json':json};exec(compile(ast.Module(body=[f],type_ignores=[]),'resume','exec'),ns);pick=ns['training_stage']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'latest';old=root/'.pending-old-model';arm='RetinexNet-3C';state=old/arm/'Resume';state.mkdir(parents=True);s={'channels':3,'seed':42};(old/arm/'protocol.json').write_text(json.dumps(s));(state/'state.json').write_text(json.dumps({'checkpoint':'full-2','phase':0,'epoch':2}));(state/'full-2.index').touch();(state/'full-2.data-00000-of-00001').touch()
            self.assertEqual(pick(model,arm,'new',True,True,s),old);self.assertEqual(pick(model,arm,'new',False,True,s),root/'.pending-new-model');self.assertEqual(pick(model,arm,'new',True,True,{'seed':99}),root/'.pending-new-model')
    def test_flat_checkpoint_publish(self):
        tree=ast.parse((HERE/'colab_train.py').read_text())
        ns={'Path':Path,'shutil':__import__('shutil')}
        funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('rebase_paths','publish_pairs')]
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'publish','exec'),ns)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);target=root/'models'/'RetinexNet-3C'/'RetinexNet-Dataset'/'checkpoints'
            stage=target.parent/'.pending-test-model'/'RetinexNet-3C';(stage/'Decom').mkdir(parents=True)
            (stage/'complete.json').write_text('{}');(stage/'Decom'/'checkpoint').write_text(str(stage/'Decom'/'model'))
            (stage/'Decom'/'model.index').write_bytes(b'checkpoint')
            ns['publish_pairs']([(stage,target)],False,'test')
            self.assertEqual((target/'Decom'/'model.index').read_bytes(),b'checkpoint')
            self.assertEqual((target/'Decom'/'checkpoint').read_text(),str(target/'Decom'/'model'))
            self.assertFalse((target/'RetinexNet-3C').exists())
if __name__=='__main__':unittest.main()
