"""Shared project-wide output routing. Test runs are self-contained."""
from datetime import datetime
from pathlib import Path
import shutil

OUTPUT_DIRS = {'Test': 'tests', 'Result': 'results'}

def stamp():
    return datetime.now().strftime('%Y%m%d-%H%M%S-%f')

def output_path(base, model, test, train, mode, run_id=None):
    dest = Path(base) / OUTPUT_DIRS[mode] / model
    if mode == 'Test':
        return dest.joinpath(*train.split(' / '), run_id or stamp())
    if test == train:
        return dest.joinpath(*test.split(' / '))
    return dest.joinpath('Cross-Dataset', *test.split(' / '), 'trained-on-' + train.replace(' / ', '-'))

def validate_destination(value, base, folder):
    root = (Path(base) / OUTPUT_DIRS.get(folder,folder)).resolve()
    if not value.strip():
        raise ValueError('Kayıt yolu boş olamaz.')
    dest = Path(value).expanduser().resolve()
    if root not in dest.parents or len(dest.relative_to(root).parts) < 2:
        raise ValueError(f'Kayıt yolu {root} altında bir model/veri seti klasörü olmalı.')
    return dest

class Routing:
    def __init__(self,W,model,train,test,save,test_save,local,drive):
        self.model=model;self.train=train;self.test=test;self.save=save;self.test_save=test_save
        self.local=Path(local);self.drive=Path(drive);self.run_id=stamp()
        self.mode=W.Dropdown(description='Çalışma türü',options=['Test','Result'],value='Test')
        layout=W.Layout(width='98%');style={'description_width':'initial'}
        self.run=W.Text(description='Deneme kökü',layout=layout,style=style)
        self.weights=W.Text(description='Ağırlık yolu',layout=layout,style=style)
        self.results=W.Text(description='Sonuç yolu',layout=layout,style=style)
        self.reset=W.Button(description='Yeni varsayılan yollar')
        self.reset.on_click(self.new)
        for widget in (self.mode,train,save,test_save):widget.observe(self.refresh,names='value')
        test.observe(self.refresh_result,names='value')
        self.run.observe(self.derive,names='value')
        self.panel=W.VBox([self.mode,self.run,self.weights,self.results,self.reset,W.HTML('Test: bütün deneme tek klasörde. Result: ağırlıklar models, temiz sonuçlar results altında.')])
        self.refresh()
    def base(self,save):
        return self.drive if save.value else self.local
    def new(self,_=None):
        self.run_id=stamp();self.refresh()
    def refresh(self,_=None):
        self.run.disabled=self.mode.value!='Test'
        for widget in (self.run,self.weights,self.results,self.reset):
            widget.layout.display = '' if self.mode.value=='Test' else 'none'
        if self.mode.value=='Test':
            self.run.value=str(output_path(self.base(self.save),self.model,self.test.value,self.train.value,'Test',self.run_id))
            self.derive()
        else:
            self.run.value=''
            self.weights.value=str(self.base(self.save)/'models'/self.model/Path(*self.train.value.split(' / '))/'checkpoints')
            self.refresh_result()
    def derive(self,_=None):
        if self.mode.value=='Test' and self.run.value:
            root=Path(self.run.value)
            self.weights.value=str(root/'checkpoints')
            self.results.value=str(root/'evaluation'/Path(*self.test.value.split(' / ')))
    def refresh_result(self,_=None):
        if self.mode.value=='Test':self.derive()
        else:self.results.value=str(output_path(self.base(self.test_save),self.model,self.test.value,self.train.value,'Result'))
    def run_root(self):
        return validate_destination(self.run.value,self.base(self.save),'Test')
    def weight_path(self):
        if self.mode.value=='Test':
            root=self.run_root();target=Path(self.weights.value).resolve()
            if root not in target.parents:raise ValueError('Test ağırlıkları deneme kökü altında kalmalı.')
            return target
        return self.base(self.save)/'models'/self.model/Path(*self.train.value.split(' / '))/'checkpoints'
    def result_path(self):
        if self.mode.value=='Test':
            root=self.run_root();target=Path(self.results.value).resolve();weights=self.weight_path()
            if root not in target.parents or target==weights or target in weights.parents or weights in target.parents:raise ValueError('Test sonuçları deneme kökü altında ve ağırlıklardan ayrı olmalı.')
            return target
        return output_path(self.base(self.test_save),self.model,self.test.value,self.train.value,'Result')
    def evaluation_weights(self,canonical):
        weights=self.weight_path()
        if self.mode.value=='Test' and not weights.exists():
            if not (canonical/'complete.json').is_file():raise FileNotFoundError(f'Complete checkpoint required: {canonical}')
            weights.parent.mkdir(parents=True,exist_ok=True)
            staging=weights.with_name(weights.name+'.copy-'+stamp())
            shutil.copytree(canonical,staging)
            # TensorFlow checkpoint indexes may contain absolute source paths.
            for metadata in [*staging.glob("*/checkpoint"), staging/"complete.json"]:
                if metadata.is_file():
                    text=metadata.read_text()
                    metadata.write_text(text.replace(str(canonical), str(weights)))
            staging.rename(weights)
        return weights
