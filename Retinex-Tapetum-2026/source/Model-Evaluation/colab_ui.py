"""Colab entry: create selectors; no training, inference or downloads until Start."""
# START — Changed by Murat Delen
# Title: Model selection and separately configurable original/custom profiles
# Description: Preserve each model's native defaults and allow common protocol
# comparisons without requiring changes to the model architecture.
from pathlib import Path
from datetime import datetime, timezone
import html, importlib.util, json, re, subprocess, sys
from adapters import (MODEL_REGISTRY, MODES, ORIGINAL, CUSTOM, model_settings, make_plan, run_plan, checkpoint_directory, prepare_checkout, prepare_original_checkpoint, RETINEXFORMER_RELEASE)
from evaluate import METRICS, evaluate
from run_defaults import backup

def source_defaults(model, mode, source_root, dataset):
    m=MODEL_REGISTRY[model]
    if mode==CUSTOM and model=="RetinexNet":
        return str(Path(source_root)/"Retinex-3C"), m.get("source_revision","")
    revision=m.get("source_revision","") or ""
    url=m.get("custom_source",m.get("source","")) if mode==CUSTOM else m.get("source","")
    if not revision or not url.startswith("https://github.com/"):
        return "",revision
    folder=Path("/content/model_sources")/m["storage_name"]/revision
    return str(folder),revision

def checkpoint_default(model, mode, dataset, models_root, source, profile_name=None):
    m=MODEL_REGISTRY[model]
    if mode==ORIGINAL and source:
        if model=="RetinexFormer" and (profile_name or dataset) in RETINEXFORMER_RELEASE:
            return str(Path("/content/model_weights/RetinexFormer")/RETINEXFORMER_RELEASE[profile_name or dataset][0])
        if model=="KinD++": return "/content/model_weights/KinD_plus/checkpoint"
        profile=m.get("original_checkpoint",{})
        rel=profile.get("profiles",{}).get(profile_name or dataset) or profile.get("source_path")
        return str(Path(source)/rel) if rel else ""
    base=checkpoint_directory(models_root,model,dataset)
    if mode==CUSTOM and base.is_dir():
        # No silent cross-dataset or incomplete checkpoint selection.
        complete=[p for p in base.iterdir() if p.is_dir() and ((p/"RetinexNet-1C"/"complete.json").is_file() or (p/"complete.json").is_file())]
        if len(complete)==1: return str(complete[0])
    return ""

def reference_html(card, model):
    escape=lambda v:html.escape(str(v))
    def val(v):
        if isinstance(v,str) and v.startswith("https://"):
            return f'<a href="{escape(v)}" target="_blank" rel="noopener noreferrer">{escape(v)}</a>'
        if isinstance(v,dict): return "<ul>"+"".join(f"<li>{escape(k)}: {val(x)}</li>" for k,x in v.items())+"</ul>"
        if isinstance(v,list): return "<ul>"+"".join(f"<li>{val(x)}</li>" for x in v)+"</ul>"
        return escape(v)
    return "<details><summary><b>Ek Açıklamalar — "+escape(model)+"</b></summary>"+val(card or {"note":"No verified published result in this catalog."})+"</details>"

def show(source_root=None):
    import ipywidgets as W
    from IPython.display import display
    try:
        from google.colab import output
        output.enable_custom_widget_manager()
    except ImportError: pass
    here=Path(__file__).resolve().parent
    source_root=Path(source_root or here.parent)
    try: cards=json.loads((here/"reference_cards.json").read_text())["models"]
    except FileNotFoundError: cards={}
    def read_private_cards():
        private=Path("/content/drive/MyDrive/Retinex-Project-Reference-Cards-20261227.json")
        if private.is_file():
            raw=json.loads(private.read_text())
            for name,card in raw["models"].items():
                if name in cards: cards[name]["project_results"]=card.get("project_results",[])
            if raw.get("project_model_results"):
                cards["RetinexTapetum"]={"project_results":raw["project_model_results"]}
    read_private_cards()
    dataset=W.Dropdown(options=["LOL-v1","LOL-v2 / Real_captured","LOL-v2 / Synthetic","UHD-LL down4","Other / Unpaired"],value="UHD-LL down4",description="Dataset")
    label=W.Text(description="Custom name",placeholder="DICM, LIME, etc.")
    dataset_root=W.Text(value="/content/Retinex-Tapetum-2026/datasets/UHD-LL down4",description="Dataset path",layout=W.Layout(width="95%"))
    paired=W.Checkbox(value=True,description="Paired (normal reference exists)")
    mode=W.Dropdown(options=MODES,value=ORIGINAL,description="Mode")
    models_root=W.Text(value="/content/drive/MyDrive/Retinex-Tapetum-2026/models",description="Models root",layout=W.Layout(width="95%"))
    save=W.Checkbox(value=True,description="Save to Drive")
    base_output=W.Text(value="/content/Retinex-Tapetum-2026/Default Results",description="Local output",layout=W.Layout(width="95%"))
    selected=W.SelectMultiple(options=list(MODEL_REGISTRY),value=("RetinexNet",),description="Models",rows=8)
    operation=W.Dropdown(options=[("Review plans","plan"),("Train","train"),("Test","test"),("Evaluate existing results","evaluate")],value="test",description="Action")
    metrics={key: W.Checkbox(value=key in ("psnr","ssim"),description=key.upper()) for key in METRICS}
    visual=W.IntSlider(value=3,min=0,max=10,description="Visuals")
    performance=W.Checkbox(value=False,description="Include documented performance")
    install_metrics=W.Checkbox(value=True,description="Install missing selected metric packages in Colab")
    target_assisted=W.Checkbox(value=False,description="Allow documented author reference-assisted mode (Original only)")
    opts=W.VBox()
    log=W.Output(); start=W.Button(description="Start",button_style="primary")
    forms={}
    def dataset_name(): return label.value.strip() if dataset.value=="Other / Unpaired" else dataset.value
    def rebuild(*_):
        name=dataset_name() or "Other"
        for model in MODEL_REGISTRY:
            m=MODEL_REGISTRY[model]
            settings=model_settings(model,mode.value)
            src,rev=source_defaults(model,mode.value,source_root,name)
            profiles=list(m.get("original_checkpoint",{}).get("profiles",{})) if model in ("RUAS","RetinexFormer") and mode.value==ORIGINAL else []
            profile=W.Dropdown(options=[("Select author training profile",None)]+[(x,x) for x in profiles],value=name if name in profiles else None,description="Weight profile",disabled=not bool(profiles))
            ck=checkpoint_default(model,mode.value,name,models_root.value,src,profile.value)
            title=W.HTML(f"<h4>{html.escape(model)}</h4>"+reference_html(cards.get(model),model))
            fields={"profile":profile,"source":W.Text(value=src,description="Source",layout=W.Layout(width="95%")),
                    "revision":W.Text(value=rev,description="Commit",layout=W.Layout(width="95%")),
                    "checkpoint":W.Text(value=ck,description="Checkpoint",layout=W.Layout(width="95%")),
                    "enhanced":W.Text(description="Enhanced",placeholder="Existing exported RGB folder",layout=W.Layout(width="95%")),
                    "run_record":W.Text(description="Run record",placeholder="Optional JSON provenance / performance",layout=W.Layout(width="95%")),
                    "settings":W.Textarea(value=json.dumps(settings,indent=2),description="Settings",disabled=mode.value==ORIGINAL,layout=W.Layout(width="95%",height="190px"))}
            forms[model]=fields
            def profile_change(change, model=model,fields=fields):
                fields["checkpoint"].value=checkpoint_default(model,mode.value,dataset_name(),models_root.value,fields["source"].value,change["new"])
            profile.observe(profile_change,names="value")
            fields["widget"]=W.VBox([title,*fields.values()])
        opts.children=tuple(forms[m]["widget"] for m in selected.value)
    def dataset_change(change):
        if change["new"]!="Other / Unpaired":
            dataset_root.value=str(Path("/content/Retinex-Tapetum-2026/datasets").joinpath(*change["new"].split(" / ")))
            paired.value=True
        else:
            paired.value=False
        rebuild()
    def select_change(_):
        opts.children=tuple(forms[m]["widget"] for m in selected.value)
    dataset.observe(dataset_change,names="value")
    def mode_change(change):
        base_output.value="/content/Retinex-Tapetum-2026/"+("Default Results" if change["new"]==ORIGINAL else "Result")
        rebuild()
    mode.observe(mode_change,names="value")
    for widget in (label,models_root): widget.observe(rebuild,names="value")
    selected.observe(select_change,names="value")
    rebuild()
    def start_click(_):
        start.disabled=True
        with log:
            log.clear_output(wait=True)
            try:
                if not selected.value or not dataset_name(): raise ValueError("Select dataset and model(s).")
                if any(not x or x in (".","..") or "/" in x or chr(92) in x for x in dataset_name().split(" / ")): raise ValueError("Invalid dataset name.")
                if mode.value==CUSTOM and target_assisted.value: raise ValueError("Custom cannot use normal references at inference.")
                data=Path(dataset_root.value)
                if save.value:
                    from google.colab import drive
                    if not Path("/content/drive/MyDrive").exists(): drive.mount("/content/drive")
                root=Path(base_output.value)
                drive_root=Path("/content/drive/MyDrive/Retinex-Tapetum-2026")/("Default Results" if mode.value==ORIGINAL else "Result") if save.value else None
                run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                run=root.joinpath("Comparison",*dataset_name().split(" / "),run_id)
                print("Dataset:",dataset_name(),"Action:",operation.value,"Mode:",mode.value,flush=True)
                if operation.value=="evaluate":
                    manifest={"dataset":dataset_name(),"low":str(data/"Test"/"Low"),"normal":str(data/"Test"/"Normal") if paired.value else None,"models":[]}
                    for name in selected.value:
                        path=forms[name]["enhanced"].value.strip()
                        if not path: raise ValueError(f"Select exported Enhanced folder for {name}")
                        entry={"name":name,"mode":"original" if mode.value==ORIGINAL else "custom","enhanced":path,"reference_assisted":"unknown","provenance_status":"user-selected existing exports; verify historical run separately"}
                        record_path=forms[name]["run_record"].value.strip()
                        if record_path:
                            record=json.loads(Path(record_path).read_text())
                            if record.get("dataset")!=dataset_name() or record.get("model")!=name or record.get("mode") not in (mode.value,entry["mode"]):
                                raise ValueError("Run record identity differs from selected dataset/model/mode")
                            for k in ("reference_assisted","performance","source_revision","checkpoint_evidence","settings","limitations"):
                                if k in record: entry[k]=record[k]
                            if entry["reference_assisted"] is True and mode.value==CUSTOM:
                                raise ValueError("Reference-assisted record cannot enter Custom Comparison.")
                            entry["provenance_status"]="user-supplied matching run metadata; files hashed during evaluation"
                        manifest["models"].append(entry)
                    chosen=[k for k,v in metrics.items() if v.value]
                    dependencies=[]
                    if paired.value and "lpips" in chosen and importlib.util.find_spec("lpips") is None: dependencies.append("lpips==0.1.4")
                    if set(chosen)&{"niqe","brisque","pi"} and importlib.util.find_spec("pyiqa") is None: dependencies.append("pyiqa==0.1.17")
                    if dependencies:
                        if not install_metrics.value: raise RuntimeError("Missing selected dependencies: "+", ".join(dependencies))
                        print("Installing selected metric packages:",dependencies,flush=True)
                        subprocess.run([sys.executable,"-m","pip","install",*dependencies],check=True)
                    r=evaluate(manifest,run,chosen,visual.value,performance=performance.value)
                    display(r)
                    backup(run,root,drive_root)
                    return
                plans=[]
                for name in selected.value:
                    print(f"Preparing {name}...",flush=True)
                    f=forms[name]
                    if operation.value!="plan" and f["source"].value and f["revision"].value and not (mode.value==CUSTOM and name=="RetinexNet"):
                        if f["revision"].value==MODEL_REGISTRY[name].get("source_revision"):
                            print("Checking pinned source",flush=True)
                            prepare_checkout(name,f["source"].value,mode.value)
                    profile=f["profile"].value
                    ck=f["checkpoint"].value or checkpoint_default(name,mode.value,dataset_name(),models_root.value,f["source"].value,profile)
                    if mode.value==ORIGINAL and name=="KinD++" and operation.value=="test":
                        if not ck or ck==checkpoint_default(name,mode.value,dataset_name(),models_root.value,f["source"].value,profile):
                            print("Checking 12 author checkpoint file SHA-256 digests",flush=True)
                            ck=str(prepare_original_checkpoint(name,dataset_name(),"/content/model_weights/KinD_plus"))
                    if mode.value==ORIGINAL and name=="RetinexFormer" and operation.value=="test" and (profile or dataset_name()) in RETINEXFORMER_RELEASE:
                        if not ck or ck==checkpoint_default(name,mode.value,dataset_name(),models_root.value,f["source"].value,profile):
                            print("Checking released weight SHA-256",flush=True)
                            ck=str(prepare_original_checkpoint(name,profile or dataset_name(),"/content/model_weights/RetinexFormer"))
                    if mode.value==CUSTOM and operation.value=="train" and not ck:
                        storage="/content/Retinex-Tapetum-2026/models"
                        ck=str(checkpoint_directory(storage,name,dataset_name())/run.name)
                    plan=make_plan(name,mode.value,dataset_name(),dataset_root=data,output_dir=root.joinpath(MODEL_REGISTRY[name]["storage_name"],*dataset_name().split(" / "),run_id),
                        source_dir=f["source"].value or None,source_revision=f["revision"].value or None,checkpoint=ck or None,
                        options=json.loads(f["settings"].value),operation="test" if operation.value=="plan" else operation.value,
                        paired=paired.value,models_root=models_root.value,allow_reference_assisted=target_assisted.value,original_profile=profile)
                    print(json.dumps(plan,indent=2,ensure_ascii=False),flush=True)
                    plans.append(plan)
                if operation.value=="plan": return
                ready=[p for p in plans if p["status"]=="ready"]
                run.mkdir(parents=True,exist_ok=False)
                (run/"plans.json").write_text(json.dumps(plans,indent=2,ensure_ascii=False))
                status={}
                for plan in plans:
                    name=plan["model"]
                    if plan["status"]!="ready":
                        status[name]={"status":"blocked","reasons":plan["blocked_reasons"]};continue
                    try:
                        run_plan(plan)
                        status[name]={"status":"finished","output":plan["expected_output"]}
                        dest=Path(plan["request"]["output_dir"])
                        if dest.exists(): backup(dest,root,drive_root)
                        if operation.value=="train" and save.value:
                            ck=Path(plan["request"]["checkpoint"]) if plan["request"]["checkpoint"] else None
                            if ck and ck.exists() and Path("/content/Retinex-Tapetum-2026/models") in ck.parents:
                                backup(ck,Path("/content/Retinex-Tapetum-2026/models"),Path(models_root.value))
                    except Exception as e:
                        status[name]={"status":"error","error":str(e)}
                    print(name,status[name],flush=True)
                    (run/"status.json").write_text(json.dumps(status,indent=2))
                (run/"status.json").write_text(json.dumps(status,indent=2))
                backup(run,root,drive_root)
                print("Selected operations attempted. Completed results and blockers are recorded separately.",flush=True)
            except Exception as e:
                print(f"{type(e).__name__}: {e}",flush=True)
                raise
            finally:
                start.disabled=False
    start.on_click(start_click)
    display(W.VBox([W.HTML("<h3>4. Other models — Start</h3>"),dataset,label,dataset_root,paired,mode,models_root,save,base_output,
                    selected,operation,W.HBox(list(metrics.values())[:3]),W.HBox(list(metrics.values())[3:]),visual,performance,install_metrics,target_assisted,
                    opts,start,log]))
    return {"start":start,"mode":mode,"selected":selected,"forms":forms,"output":log}
# END — Changed by Murat Delen
