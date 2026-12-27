"""Independent Original Default tests on one prepared Dataset Manager dataset."""
# START — Changed by Murat Delen
# Title: Local original baseline test runner and optional Drive backup
# Description: Capture published weight identity, native settings and failures
# without retraining, and keep input-only versus reference-assisted comparisons separate.
from pathlib import Path
from datetime import datetime, timezone
import argparse, json, shutil, sys
from adapters import MODEL_REGISTRY, ORIGINAL, prepare_checkout, prepare_original_checkpoint, make_plan, run_plan
from evaluate import evaluate, METRICS

MODELS=tuple(m for m in MODEL_REGISTRY if m!="RetinexTapetum")

def backup(source,local_root,drive_root):
    if drive_root is None: return
    dest=Path(drive_root)/Path(source).relative_to(local_root)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise FileExistsError(f"Preserve existing backup: {dest}")
    shutil.copytree(source,dest)
    print(f"Backed up: {dest}",flush=True)

def run_defaults(dataset,data,local_root,source_cache,weight_cache,models=MODELS,metrics=METRICS,
                 allow_author_reference=False,official_profile=None,drive_root=None,visual=3,device="cpu"):
    data=Path(data); local_root=Path(local_root); source_cache=Path(source_cache); weight_cache=Path(weight_cache)
    if not (data/"Test"/"Low").is_dir(): raise FileNotFoundError(f"Prepared test input missing: {data/'Test'/'Low'}")
    parts=dataset.split(" / ")
    if any(not p or p in (".","..") or "/" in p or chr(92) in p for p in parts): raise ValueError("Invalid dataset label")
    paired=(data/"Test"/"Normal").is_dir()
    now=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_dir=local_root.joinpath("Comparison",*parts,now);report_dir.mkdir(parents=True,exist_ok=False)
    state={};successful={"input-only":[],"reference-assisted":[]}
    def persist():
        (report_dir/"status.json").write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding="utf-8")
    for i,name in enumerate(models,1):
        if name not in MODELS: raise ValueError(f"Not an external baseline: {name}")
        m=MODEL_REGISTRY[name]; out=local_root.joinpath(m["storage_name"],*parts,now)
        out.parent.mkdir(parents=True,exist_ok=True)
        print(f"\n[{i}/{len(models)}] {name} — Original Default",flush=True)
        state[name]={"status":"preparing"};persist()
        try:
            ck=None; src=None; original_profile=None;revision=m.get("source_revision")
            if name in ("RUAS","RetinexFormer"):
                profile_map=m["original_checkpoint"].get("profiles",{})
                original_profile=dataset if dataset in profile_map else official_profile
                if original_profile not in profile_map: raise ValueError("Select an explicit author training profile for cross-dataset tests")
            if revision and m["source"].startswith("https://github.com/"):
                src=prepare_checkout(name,source_cache/m["storage_name"]/revision,ORIGINAL)
            if name in ("RetinexFormer","KinD++"):
                ck=prepare_original_checkpoint(name,original_profile or dataset,weight_cache/m["storage_name"])
            plan=make_plan(name,ORIGINAL,dataset,dataset_root=data,output_dir=out,source_dir=src,source_revision=revision,
                           checkpoint=ck,operation="test",paired=paired,allow_reference_assisted=allow_author_reference and paired,
                           original_profile=original_profile)
            state[name]={"status":plan["status"],"plan":plan};persist()
            if plan["status"]!="ready":
                print("BLOCKED:", "; ".join(plan["blocked_reasons"]),flush=True);continue
            run_plan(plan)
            record=json.loads((out/"complete.json").read_text())
            if record.get("model")!=name or record.get("dataset")!=dataset: raise RuntimeError("Model run identity mismatch")
            group="reference-assisted" if record["reference_assisted"] else "input-only"
            entry={"name":name,"mode":"original","enhanced":str(out/"Enhanced"),"reference_assisted":record["reference_assisted"],
                   "source_revision":record["source_revision"],"checkpoint_evidence":record["checkpoint_evidence"],"settings":record["settings"],
                   "original_checkpoint_profile":record.get("original_checkpoint_profile"),
                   "performance":{"parameters":record.get("parameters"),"mean_inference_ms":record.get("mean_ms"),"device":record.get("device"),
                        "measurement_protocol":record.get("timing_protocol"),"input_shape":"native per image (same dataset)",
                        "source_commit":record.get("source_revision"),"samples":len(record.get("per_image",[]))}}
            successful[group].append(entry);state[name]={"status":"inference_complete","output":str(out),"plan":plan};persist()
            backup(out,local_root,drive_root)
        except Exception as exc:
            state[name]={"status":"failed_or_blocked","error":f"{type(exc).__name__}: {exc}","output":str(out) if out.exists() else None}
            print(state[name]["error"],flush=True);persist()
    for group,entries in successful.items():
        if not entries:continue
        manifest={"dataset":dataset,"low":str(data/"Test"/"Low"),"normal":str(data/"Test"/"Normal") if paired else None,"models":entries}
        (report_dir/f"{group}-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        try: evaluate(manifest,report_dir/group,metrics,visual,device,True)
        except Exception as exc:
            state[group]={"status":"metric_failure","error":f"{type(exc).__name__}: {exc}"};print(state[group],flush=True)
        else: state[group]={"status":"evaluation_complete","models":[m["name"] for m in entries]}
        persist()
    persist();backup(report_dir,local_root,drive_root)
    print(f"Finished independent baseline attempts: {report_dir}",flush=True)
    print(json.dumps({k:v["status"] for k,v in state.items()},indent=2),flush=True)
    return state

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True);p.add_argument("--dataset-root",required=True)
    p.add_argument("--local-root",required=True);p.add_argument("--source-cache",required=True);p.add_argument("--weight-cache",required=True)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS));p.add_argument("--metrics",nargs="+",choices=METRICS,default=list(METRICS))
    p.add_argument("--official-profile");p.add_argument("--allow-author-reference",action="store_true");p.add_argument("--drive-root")
    p.add_argument("--visual",type=int,default=3);p.add_argument("--device",default="cpu")
    a=p.parse_args();run_defaults(a.dataset,a.dataset_root,a.local_root,a.source_cache,a.weight_cache,a.models,a.metrics,a.allow_author_reference,a.official_profile,a.drive_root,a.visual,a.device)
if __name__=="__main__":main()
# END — Changed by Murat Delen
