"""Main 5.3 comparison: three Tapetum-only arms, refinement only for Both."""
import argparse
import json
from pathlib import Path
import tempfile

from current import ARCH, verify_result_files
from standalone import digest
from current_fixed import write_csv

NAMES=("rgb-tapetum","spatial-tapetum","both-tapetum","both-refinement")


def compare(output):
    output=Path(output)
    records=[json.loads((output/n/"protocol.json").read_text()) for n in NAMES]
    for n,r in zip(NAMES,records):verify_result_files(output/n,r)
    def shared(r):
        p=r["model_training"]
        return (r["architecture"],r["metrics"],r["frozen"],r["metric_source_sha"],r["packages"],
                p["train"],p["validation"],p["crop"],p["batch"],p["seed"],p["width"],p["lambda_max"],p["source"],
                [{k:x[k] for k in ("image","low_sha256","normal_sha256")} for x in r["test"]])
    if any(r["architecture"]!=ARCH or r["mode"]+"-"+r["stage"]!=n or shared(r)!=shared(records[0])
           for n,r in zip(NAMES,records)):
        raise ValueError("Stage comparison provenance differs")
    settings=[(r["model_training"]["epochs"],r["model_training"]["lr"]) for r in records[:3]]
    if any(x!=settings[0] for x in settings):
        raise ValueError("Tapetum training settings differ across modes")
    if records[3]["model_training"]["tapetum_sha"]!=records[2]["checkpoint_sha"]:
        raise ValueError("Combined refinement did not use the exact combined Tapetum checkpoint")
    values=[json.loads((output/n/"complete.json").read_text()) for n in NAMES]
    rows=[{"model":n,**v} for n,v in zip(NAMES,values)]
    if any("FPS" in v or "inference_ms" in v for v in values):
        raise ValueError("Speed must be reported in a separate benchmark")
    inputs={name:digest(output/name/"protocol.json") for name in NAMES}
    dest=output/"Comparison"
    if dest.exists():
        receipt=json.loads((dest/"receipt.json").read_text())
        if receipt["inputs"]!=inputs or not receipt["outputs"] or any(
                digest(dest/name)!=value for name,value in receipt["outputs"].items()):
            raise FileExistsError("Existing comparison differs; preserved")
        print("Existing verified four-case comparison preserved:",dest,flush=True)
        return
    tmp=Path(tempfile.mkdtemp(prefix="Comparison.partial-",dir=output))
    write_csv(tmp/"quality.csv",rows)
    write_csv(tmp/"parameters.csv",[{"model":n,**{k:v for k,v in
        json.loads((output/n/"parameters.json").read_text()).items() if k!="breakdown"}} for n in NAMES])
    gains=[]
    for k,b in values[2].items():
        if k=="images" or not b:continue
        v=values[3][k];sign=1 if k in ("psnr","ssim") else -1
        gains.append({"model":NAMES[3],"metric":k,"tapetum_only":b,"refinement":v,
                      "improvement_pct":100*sign*(v-b)/b})
    if gains:write_csv(tmp/"refinement_contribution.csv",gains)
    (tmp/"complete.json").write_text(json.dumps(rows,indent=2))
    files={p.name:digest(p) for p in tmp.iterdir() if p.is_file()}
    (tmp/"receipt.json").write_text(json.dumps({"inputs":inputs,"outputs":files},indent=2))
    if dest.exists():raise FileExistsError("Comparison appeared during evaluation; staging preserved")
    tmp.rename(dest)
    print(rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    compare(p.parse_args().output)
