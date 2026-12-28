"""Actual isolated synthetic staged train/test/compare (CPU, no external datasets)."""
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
    with tempfile.TemporaryDirectory(prefix="fresh-staged-tapetum-smoke-") as tmp:
        root=Path(tmp);model=root/"model"
        shutil.copytree(here,model,ignore=shutil.ignore_patterns("__pycache__",".DS_Store"))
        dataset=root/"dataset";rng=np.random.default_rng(42)
        for split,count in (("Train",4),("Test",2)):
            for part in ("Low","Normal"):(dataset/split/part).mkdir(parents=True)
            for i in range(count):
                normal=rng.integers(30,240,(32,32,3),dtype=np.uint8)
                for part,image in (("Low",np.uint8(normal.astype(float)*.3)),("Normal",normal)):
                    Image.fromarray(image).save(dataset/split/part/f"{split}{i}.png")
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",TF_USE_LEGACY_KERAS="1",PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="2",TF_NUM_INTEROP_THREADS="2",TF_NUM_INTRAOP_THREADS="2")
        def run(script,*args):
            subprocess.run([sys.executable,str(script),*map(str,args)],cwd=model,env=env,check=True)
        native=root/"native";output=root/"output"
        run("Current/RetinexNet-3C/workflow.py","--dataset",dataset,"--model-root",native,
            "--output",root/"native-results","--upstream-cache","Current/RetinexNet/model.py",
            "--train","--channels",3,"--epochs-decom",1,"--epochs-relight",1,"--batch",1,"--crop",16,"--save-every",1)
        frozen=native/"RetinexNet-3C"
        output.mkdir()
        (output/"rgb-tapetum.partial-interrupted").mkdir()
        for mode in ("rgb","spatial","both"):
            args=("--mode",mode,"--dataset",dataset,"--frozen",frozen,"--cache",root/"cache",
                  "--models",root/"weights","--output",output,"--epochs",1,"--batch",1,"--crop",16,
                  "--width",8,"--residual-width",8,"--metrics","psnr","ssim","loe","enhanced-noise","visual")
            run("current.py",*args,"--train","--test")
            # Re-entry must preserve exact checkpoint/result receipts.
            run("current.py",*args,"--train","--test")
            tap=json.loads((output/(mode+"-tapetum")/"protocol.json").read_text())
            ref=json.loads((output/(mode+"-refinement")/"protocol.json").read_text())
            assert ref["model_training"]["tapetum_sha"]==tap["checkpoint_sha"]
            assert set(ref["model_training"]["refiner"]["selected_inputs"])=={"low","reflectance","illumination","relit","clean-reflectance","clean-illumination","structure"}
            for key in ("test0","test1"):
                for stage in ("tapetum","refinement"):
                    dest=output/(mode+"-"+stage)/"Images"/key
                    t,l,lt=[np.load(dest/(k+".npy")) for k in ("TapetumRGB","Illumination","RelitIllumination")]
                    assert np.all((t>=0)&(t<=1)) and np.all(lt>=l-1e-7)
                    assert (dest/"Residual.npy").exists()==(stage=="refinement")
                first=output/(mode+"-tapetum")/"Images"/key
                second=output/(mode+"-refinement")/"Images"/key
                for name in ("TapetumRGB","RelitIllumination"):
                    assert np.array_equal(np.load(first/(name+".npy")),np.load(second/(name+".npy")))
        run("current.py","--compare","--output",output)
        run("current.py","--compare","--output",output)
        assert len(json.loads((output/"Comparison/complete.json").read_text()))==6
        assert (output/"Comparison/quality.csv").is_file() and (output/"Comparison/parameters.csv").is_file()
        print("Fresh staged current protocol, all six isolated train/test outputs and comparison: PASS")


if __name__=="__main__":
    main()
