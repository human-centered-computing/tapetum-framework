from pathlib import Path
import runpy,tempfile,json,builtins
from PIL import Image
import IPython.display,torch
root=Path(__file__).resolve().parent
names=["RetinexNet","RetinexNet-3C-Basic","RetinexNet-Refinement","RetinexNet-3C","Retinex-Tapetum-Basic","Retinex-Tapetum","Retinex-Tapetum-Basic-Sequence","Retinex-Tapetum-Sequence","Retinex-Tapetum-Basic-0-1"]
def flat(w):return [w]+[v for c in getattr(w,"children",()) for v in flat(c)]
def test_reset_resume_all():
    for name in names:
     with tempfile.TemporaryDirectory() as tmp:
      m=runpy.run_path(str(root/name/"standard_panel.py"));g=m["show"].__globals__; d=Path(tmp);g["ROOT"]=d/"local";g["DRIVE"]=d/"drive"
      for ds in ("LOL-v1","LOL-v2/Real_captured"):
       for split in ("Train","Test"):
        for kind in ("Low","Normal"):
         x=g["ROOT"]/"datasets"/ds/split/kind;x.mkdir(parents=True);Image.new("RGB",(24,24)).save(x/"1.png")
      g["mount"]=lambda:None;g["deps"]=lambda *a:None
      refined=name in ("RetinexNet-Refinement","RetinexNet-3C","Retinex-Tapetum","Retinex-Tapetum-Sequence")
      assert g["REFINE"]==refined
      w=g["checkpoint_root"]("LOL-v1",refined);w.mkdir(parents=True);(w/"complete.json").write_text("{}");(w/"old.txt").write_text("old")
      widgets=[];o=IPython.display.display;IPython.display.display=lambda *a,**k:widgets.extend(a)
      try:m["show"]({})
      finally:IPython.display.display=o
      a={v.description:v for v in flat(widgets[0]) if hasattr(v,"description")}
      assert a["Sonuçları otomatik Drive’a kaydet"].value
      assert ("Yalnız Refinement’ı eğit" in str(a["Eğitim seçimi"].options))==refined
      a["Eğitim tamamlanınca test et"].value=False
      a["Eğitim dataset"].value="LOL-v1";a["Eğitim seçimi"].value="base"
      calls=[]
      def run(cmd,*_):
       calls.append(cmd);dest=Path(cmd[cmd.index("--output")+1]);dest.mkdir(parents=True,exist_ok=True);(dest/"complete.json").write_text("{}")
      def legacy(data,weights,s,mode,visual,frozen,resume,overwrite):
       calls.append((resume,overwrite));weights.mkdir(parents=True,exist_ok=True);(weights/"complete.json").write_text("{}")
      g["run"]=run;g["legacy_train"]=legacy
      oc=torch.cuda.is_available;torch.cuda.is_available=lambda:True
      try:
       a["Eğitimi başlat / devam et"].click();a["Eğitimi resetle (yedekli)"].click()
      finally:torch.cuda.is_available=oc
      assert len(calls)==2,(name,calls)
      assert ("--resume" in calls[0] and "--overwrite" not in calls[0] and "--overwrite" in calls[1] and "--resume" not in calls[1]) if g["MODERN"] else calls==[(True,False),(False,True)]
      bk=list(w.parent.glob(w.name+"-backup-before-reset-*"));assert len(bk)==1 and (bk[0]/"old.txt").read_text()=="old",name
      assert a["Eğitimi resetle (yedekli)"].disabled==False
      print("PASS",name)

if __name__=="__main__":test_reset_resume_all()
