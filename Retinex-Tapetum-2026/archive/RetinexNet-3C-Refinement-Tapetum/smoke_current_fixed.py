"""Real isolated synthetic current native/refiner/train/test smoke (CPU, no real data)."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def main():
    here=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="current-tapetum-smoke-") as tmp:
        root=Path(tmp)
        model=root/"model"
        shutil.copytree(here,model,ignore=shutil.ignore_patterns("__pycache__",".DS_Store"))
        dataset=root/"dataset"; rng=np.random.default_rng(42)
        for split,count in (("Train",4),("Test",2)):
            for part in ("Low","Normal"):
                (dataset/split/part).mkdir(parents=True)
            for i in range(count):
                normal=rng.integers(30,240,(32,32,3),dtype=np.uint8)
                for part,im in (("Low",np.uint8(normal.astype(float)*.3)),("Normal",normal)):
                    Image.fromarray(im).save(dataset/split/part/f"{split}{i}.png")
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",TF_USE_LEGACY_KERAS="1",PYTHONDONTWRITEBYTECODE="1",
                 OMP_NUM_THREADS="2",TF_NUM_INTEROP_THREADS="2",TF_NUM_INTRAOP_THREADS="2")
        def run(script,*args):
            subprocess.run([sys.executable,str(script),*map(str,args)],cwd=model,env=env,check=True)
        native=root/"native"; ref=root/"refiner"; output=root/"output"
        run("Current/RetinexNet-3C/workflow.py","--dataset",dataset,"--model-root",native,
            "--output",root/"native-results","--upstream-cache","Current/RetinexNet/model.py",
            "--train","--channels",3,"--epochs-decom",1,"--epochs-relight",1,"--batch",1,"--crop",16,"--save-every",1)
        frozen=native/"RetinexNet-3C"
        run("Current/RetinexNet-3C-Refinement/wiener_workflow.py","--dataset",dataset,"--frozen-model",frozen,
            "--upstream-cache","Current/RetinexNet/model.py","--model-dir",ref,"--output",root/"ref-results",
            "--train","--modes","wiener-hf","--inputs","low","reflectance","illumination","relit","clean-reflectance","clean-illumination","structure",
            "--epochs",1,"--batch",1,"--crop",16,"--width",8,"--device","cpu")
        for mode in ("baseline","rgb","spatial","both"):
            run("current_fixed.py","--mode",mode,"--dataset",dataset,"--frozen",frozen,"--refiner",ref/"wiener-hf",
                "--cache",root/"cache","--models",root/"weights","--output",output,"--epochs",1,"--batch",1,"--crop",16,
                "--width",8,"--metrics","psnr","ssim","loe","enhanced-noise","performance","visual","--test",
                *(("--train",) if mode!="baseline" else ()))
            if mode!="baseline":
                for key in ("test0","test1"):
                    dest=output/mode/"Images"/key
                    t,l,lt=[np.load(dest/(k+".npy")) for k in ("TapetumRGB","Illumination","RelitIllumination")]
                    assert np.all((t>=0)&(t<=1)) and np.all(lt>=l-1e-7)
        run("current_fixed.py","--compare","--output",output)
        assert len(json.loads((output/"Comparison/complete.json").read_text()))==4
        print("Current all-seven-input staged protocol isolated train/test/compare: PASS")


if __name__=="__main__":
    main()
