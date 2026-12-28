"""Current 5.3: frozen DecomNet -> fresh Tapetum -> fresh Wiener refiner.

The old fixed-refiner diagnostic remains current_fixed.py, the historical
signed experiment stays standalone.py. No 5.2 refinement weights are reused.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
import time
import tempfile
from types import SimpleNamespace

import current_fixed as fixed
from standalone import digest, verify_sources

HERE = Path(__file__).resolve().parent
ARCH = "staged-additive-rgb-direct-fresh-refinement-v3"
MODES = fixed.MODES
STAGES = ("tapetum", "refinement")
METRICS = tuple(m for m in fixed.METRICS if m != "performance")
FULL, BLIND, NOISE = fixed.FULL, fixed.BLIND, fixed.NOISE


def native_identity(a, w):
    items = w.full.pairs(a.dataset, "Train")
    test = w.full.pairs(a.dataset, "Test")
    fp, testfp = w.full.fingerprint(items), w.full.fingerprint(test)
    if {tuple(v) for v in fp.values()} & {tuple(v) for v in testfp.values()}:
        raise ValueError("Train/Test overlap")
    identity = w.checkpoint_identity(a.frozen, fp)
    tr, va = w.partitions(items, a.seed, .1)
    return identity, tr, va, test


def source_receipt():
    return {"current.py":digest(Path(__file__)), "current_fixed.py":digest(HERE/"current_fixed.py"),
            "current_manifest":fixed.CURRENT_MANIFEST,
            "legacy_manifest":digest(HERE/"Standalone/sources.json")}


def branch_weights(a, s):
    values = ({**(s.DEFAULT_LOSSES["rgb"] if a.mode in ("rgb","both") else {}),
              **(s.DEFAULT_LOSSES["spatial"] if a.mode in ("spatial","both") else {})}
              if a.losses is None else json.loads(a.losses))
    allowed = (set(s.DEFAULT_LOSSES["rgb"]) if a.mode in ("rgb","both") else set()) | (
               set(s.DEFAULT_LOSSES["spatial"]) if a.mode in ("spatial","both") else set())
    if not values or set(values)-allowed or any(type(v) not in (float,int) or not math.isfinite(v) or v<=0 for v in values.values()):
        raise ValueError("Invalid selected branch loss weights")
    return values


def model_settings(a,w):
    return dict(width=a.residual_width, selected_inputs=list(w.INPUT_OPTIONS),
                input_channels=22, pool=a.pool, window=a.window, strength=a.wiener_strength)


def stage_config(model, s, mode, stage, training):
    """Only the designated stage receives trainable parameters."""
    for name, active in zip(("rgb","spatial"),s.CASES[mode][:2]):
        s.freeze(getattr(model,name), bool(active and training and stage=="tapetum"))
    s.freeze(model.refine, training and stage=="refinement")
    return [p for p in model.parameters() if p.requires_grad]


def predict(model,s,mode,stage,x,r,l):
    if stage=="tapetum":
        # Never invoke refinement in stage one, not even a frozen head.
        return model(x,r,l,s.CASES[mode])
    # Only the freshly learned refinement head remains trainable.
    with __import__("torch").no_grad():
        base=model(x,r,l,s.CASES[mode])
        b=base["base"].clamp(0,1)
        aux,hf=model.fixed_aux(x,r,l,base["L_t"],b)
    result,delta=model.refine(aux,b,hf)
    return {**base,"base":b,"raw":b+delta,"enhanced":result,"residual":delta,"hf":hf}


def snapshot(model, stage):
    if stage=="tapetum":
        return {"rgb":model.rgb.state_dict(),"spatial":model.spatial.state_dict()}
    return {"refine":model.refine.state_dict()}


def restore(model, stage, state):
    expected=("rgb","spatial") if stage=="tapetum" else ("refine",)
    if set(state)!=set(expected):
        raise ValueError("Checkpoint contains wrong stage network")
    for name in expected:
        getattr(model,name).load_state_dict(state[name],strict=True)


def load_best(model,stage,protocol,folder):
    import torch
    done=json.loads((folder/"complete.json").read_text())
    path=folder/"best.pt"
    if done["protocol"]!=protocol or done["best_sha"]!=digest(path):
        raise ValueError("Stage checkpoint receipt mismatch")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["protocol"]!=protocol:
        raise ValueError("Stage checkpoint protocol mismatch")
    restore(model,stage,state["networks"])
    return done["best_sha"]


def train(a,s,w,model,stage,protocol,folder,tr,va,cache):
    import torch
    folder.mkdir(parents=True,exist_ok=True)
    pf=folder/"protocol.json"
    if pf.exists():
        if json.loads(pf.read_text())!=protocol:
            raise ValueError("Existing stage protocol differs")
    elif any(folder.iterdir()):
        raise ValueError("Unexpected stage files")
    else:
        w.atomic_json(pf,protocol)
    if (folder/"complete.json").is_file():
        load_best(model,stage,protocol,folder)
        print(f"{a.mode} {stage}: completed checkpoint preserved",flush=True)
        return
    params=stage_config(model,s,a.mode,stage,True)
    opt=torch.optim.Adam(params,lr=protocol["lr"])
    first,best,history=0,float("inf"),[]
    if (folder/"last.pt").is_file():
        state=torch.load(folder/"last.pt",map_location=a.device,weights_only=True)
        if state["protocol"]!=protocol:
            raise ValueError("Resume stage identity differs")
        restore(model,stage,state["networks"])
        opt.load_state_dict(state["optimizer"])
        first,best,history=state["epoch"],state["best"],state["history"]
    loss_opts=SimpleNamespace(w_char=1.,w_ssim=.35)
    def objective(x,r,l,y):
        out=predict(model,s,a.mode,stage,x,r,l)
        if stage=="tapetum":
            value,_=s.objective(out,x,y,protocol["losses"])
            return value
        # Identical objective to canonical 5.2: clipped output Charbonnier + SSIM.
        return w.objective(out["enhanced"],y,loss_opts)
    limit=protocol["epochs"]
    for ep in range(first,limit):
        stage_config(model,s,a.mode,stage,True)
        total,steps,begin=0.,0,time.perf_counter()
        for x,r,l,y in s.patch_batch(tr,cache,a,ep):
            loss=objective(x,r,l,y)
            opt.zero_grad(set_to_none=True);loss.backward()
            grads=[p.grad for p in params if p.grad is not None]
            if not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):
                raise RuntimeError(f"{stage}: missing/nonfinite gradient")
            if stage=="tapetum":
                if not any(torch.any(g!=0) for g in grads):
                    raise RuntimeError("Tapetum gradient is zero")
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step();total+=float(loss.detach());steps+=1
            if steps==1 or steps%25==0 or steps==len(tr)//a.batch:
                s.progress("Eğitim",f"{a.mode} {stage}: epoch {ep+1}/{limit}, batch {steps}/{len(tr)//a.batch}, loss {total/steps:.6f}")
        if not steps:raise ValueError("No training batches")
        stage_config(model,s,a.mode,stage,False)
        val=0.
        with torch.no_grad():
            for x,r,l,y in s.patch_batch(va,cache,a,ep,True):
                val+=float(objective(x,r,l,y))
        val/=len(va)
        if not math.isfinite(val):raise RuntimeError("Nonfinite validation")
        improved=val<best;best=min(best,val)
        history.append(dict(epoch=ep+1,training_loss=total/steps,validation_loss=val,seconds=time.perf_counter()-begin))
        state=dict(protocol=protocol,epoch=ep+1,best=best,history=history,optimizer=opt.state_dict(),
                   networks=snapshot(model,stage))
        if improved:s.save_pt(folder/"best.pt",state)
        s.save_pt(folder/"last.pt",state);w.atomic_json(folder/"history.json",history)
        s.progress("Doğrulama",f"{a.mode} {stage}: epoch {ep+1}/{limit}, loss {val:.6f}")
    w.atomic_json(folder/"complete.json",dict(protocol=protocol,best_sha=digest(folder/"best.pt"),history=history))


def verify_result_files(folder, receipt):
    files=receipt.get("artifact_hashes",{})
    if set(files)!={"per_image.csv","summary.csv","parameters.json","complete.json"}:
        raise ValueError("Incomplete result metric receipts")
    for name,value in files.items():
        if digest(folder/name)!=value:
            raise ValueError("Result metric integrity differs: "+name)


def evaluate(a,s,w,ev,model,stage,protocol,checkpoint,identity,items):
    import numpy as np
    import torch
    dest=a.output/(a.mode+"-"+stage)
    # Existing results are retained only if a full matching receipt exists.
    if dest.exists():
        old=json.loads((dest/"protocol.json").read_text())
        if old["model_training"]!=protocol or old["checkpoint_sha"]!=checkpoint or old["metrics"]!=list(a.metrics):
            raise FileExistsError("Existing result belongs to another stage/protocol: "+str(dest))
        expected=[{"image":k,"low_sha256":digest(p),"normal_sha256":digest(q)} for k,p,q in items]
        # Validate all stored enhanced images, not just a completion marker.
        receipts=old["test"]
        if [{k:r[k] for k in expected[0]} for r in receipts]!=expected or any(
            digest(dest/"Images"/r["image"]/"Enhanced.png")!=r["enhanced_sha256"] for r in receipts):
            raise ValueError("Stored result integrity differs")
        verify_result_files(dest,old)
        print("Existing complete matching result preserved:",dest,flush=True)
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    # A disconnected/incomplete attempt remains inspectable; a retry gets a
    # fresh unique staging directory and never overwrites completed results.
    tmp=Path(tempfile.mkdtemp(prefix=dest.name+".partial-",dir=dest.parent))
    native=fixed.FrozenDecom(w,identity,a.seed)
    engine=ev.MetricEngine([k for k in a.metrics if k in FULL+BLIND],a.device)
    params={"DecomNet":sum(int(np.prod(v.shape.as_list())) for v in native.m.var_Decom)}
    params.update({name:sum(p.numel() for p in getattr(model,name).parameters())
                   for name,active in zip(("rgb","spatial"),s.CASES[a.mode][:2]) if active})
    if stage=="refinement":params["Refinement"]=sum(p.numel() for p in model.refine.parameters())
    stage_config(model,s,a.mode,stage,False)
    rows,receipts=[],[]
    try:
        with torch.no_grad():
            for i,(key,p,q) in enumerate(items,1):
                x,y=w.full.pair_read(p,q)
                r,l=native.decom(x[None])
                xx,rr,ll=[w.as_tensor(z,a.device) for z in (x[None],r,l)]
                out=predict(model,s,a.mode,stage,xx,rr,ll)
                mapping={"Reflectance":"R","Illumination":"L","RelitIllumination":"L_t",
                         "Base":"base","Enhanced":"enhanced","TapetumRGB":"T","Darkness":"D","SpatialStrength":"strength","IlluminationHeadroom":"headroom","DarknessGatedSpatialAmplificationMap":"gated","TapetumIncrement":"increment"}
                # Do not pretend an unused refiner exists in Tapetum-only output.
                if stage=="refinement":mapping.update(Residual="residual",WienerHF="hf")
                values={"Input":x,**{name:w.as_array(out[k])[0] for name,k in mapping.items()},"Normal":y}
                if not all(np.isfinite(v).all() for v in values.values()):
                    raise ValueError("Nonfinite stage output")
                target=tmp/"Images"/key;target.mkdir(parents=True)
                for name,v in values.items():w.save_map(target,name,v,name in ("Residual","WienerHF"))
                scores=engine.score(ev.rgb(target/"Enhanced.png"),ev.rgb(target/"Input.png"),ev.rgb(target/"Normal.png"))
                if set(a.metrics)&set(NOISE):
                    mask=w.full.flat_mask(x)
                    for metric,name in zip(NOISE,("Reflectance","Illumination","RelitIllumination","Enhanced")):
                        if metric in a.metrics:scores[metric]=w.full.noise(np.clip(values[name],0,1),mask)
                rows.append({"image":key,**scores})
                receipts.append({"image":key,"low_sha256":digest(p),"normal_sha256":digest(q),"enhanced_sha256":digest(target/"Enhanced.png")})
                if "visual" in a.metrics:
                    (tmp/"Visuals").mkdir(exist_ok=True)
                    ev.montage(tmp/"Visuals"/(key+".png"),[(k,target/(k+".png")) for k in
                               ("Input","Reflectance","Illumination","Darkness","IlluminationHeadroom","TapetumRGB","SpatialStrength","DarknessGatedSpatialAmplificationMap","TapetumIncrement","RelitIllumination","Base","Enhanced","Normal")])
                s.progress("Test",f"{a.mode} {stage}: {i}/{len(items)} – {key}")
    finally:native.close()
    summary={"images":len(rows),**{k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!="image"}}
    fixed.write_csv(tmp/"per_image.csv",rows);fixed.write_csv(tmp/"summary.csv",[summary])
    w.atomic_json(tmp/"parameters.json",{"total":sum(params.values()),"breakdown":params,
                                      "trained":sum(v for k,v in params.items() if k!="DecomNet" and (stage=="tapetum" or k=="Refinement"))})
    w.atomic_json(tmp/"complete.json",summary)
    artifacts={name:digest(tmp/name) for name in ("per_image.csv","summary.csv","parameters.json","complete.json")}
    w.atomic_json(tmp/"protocol.json",{"architecture":ARCH,"mode":a.mode,"stage":stage,"metrics":list(a.metrics),
        "paired":True,"model_training":protocol,"checkpoint_sha":checkpoint,"frozen":fixed.identity_bytes(identity),
        "test":receipts,"metric_source_sha":digest(fixed.CURRENT/"evaluate.py"),"packages":{k:ev.version(k) for k in
        ("tensorflow","torch","lpips","pyiqa","scikit-image","numpy")},
        "metric_convention":"RGB 8-bit exports; common input noise mask; no target in inference",
        "parameter_breakdown":params,"artifact_hashes":artifacts})
    if dest.exists():raise FileExistsError("Completed result appeared during evaluation; staging preserved")
    tmp.rename(dest)


def compare(output):
    """Compare stage quality and parameter counts in separate tables; no FPS."""
    output=Path(output)
    names=[m+"-"+st for m in MODES for st in STAGES]
    records=[json.loads((output/n/"protocol.json").read_text()) for n in names]
    for n,r in zip(names,records):verify_result_files(output/n,r)
    def shared(r):
        p=r["model_training"]
        return (r["architecture"],r["metrics"],r["frozen"],r["metric_source_sha"],r["packages"],
                p["train"],p["validation"],p["crop"],p["batch"],p["seed"],p["width"],p["lambda_max"],p["source"],
                [{k:x[k] for k in ("image","low_sha256","normal_sha256")} for x in r["test"]])
    if any(r["mode"]+"-"+r["stage"]!=n or shared(r)!=shared(records[0]) for n,r in zip(names,records)):
        raise ValueError("Stage comparison provenance differs")
    for indices in ((0,2,4),(1,3,5)):
        signatures=[(records[i]["model_training"]["epochs"],records[i]["model_training"]["lr"],
                     records[i]["model_training"].get("refiner")) for i in indices]
        if any(x!=signatures[0] for x in signatures):
            raise ValueError("Stage training settings differ across modes")
    for i in (0,2,4):
        if records[i+1]["model_training"]["tapetum_sha"]!=records[i]["checkpoint_sha"]:
            raise ValueError("Refinement was not trained on the exact corresponding Tapetum checkpoint")
    values=[json.loads((output/n/"complete.json").read_text()) for n in names]
    rows=[{"model":n,**v} for n,v in zip(names,values)]
    dest=output/"Comparison"
    inputs={name:digest(output/name/"protocol.json") for name in names}
    if dest.exists():
        receipt=json.loads((dest/"receipt.json").read_text())
        if receipt["inputs"]!=inputs or any(digest(dest/name)!=value for name,value in receipt["outputs"].items()):
            raise FileExistsError("Existing comparison differs; preserved")
        print("Existing verified comparison preserved:",dest,flush=True)
        return
    tmp=Path(tempfile.mkdtemp(prefix="Comparison.partial-",dir=output))
    fixed.write_csv(tmp/"quality.csv",rows)
    fixed.write_csv(tmp/"parameters.csv",[{"model":n,**{k:v for k,v in
        json.loads((output/n/"parameters.json").read_text()).items() if k!="breakdown"}} for n in names])
    gains=[]
    for i in (0,2,4):
        for k,b in values[i].items():
            if k=="images" or not b:continue
            v=values[i+1][k];sign=1 if k in ("psnr","ssim") else -1
            gains.append({"model":names[i+1],"metric":k,"tapetum_only":b,"refinement":v,"improvement_pct":100*sign*(v-b)/b})
    if gains:fixed.write_csv(tmp/"refinement_contribution.csv",gains)
    (tmp/"complete.json").write_text(json.dumps(rows,indent=2))
    files={p.name:digest(p) for p in tmp.iterdir() if p.is_file()}
    (tmp/"receipt.json").write_text(json.dumps({"inputs":inputs,"outputs":files},indent=2))
    if dest.exists():raise FileExistsError("Comparison appeared during evaluation; staging preserved")
    tmp.rename(dest)
    print(rows,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--stage",choices=STAGES+("both",),default="both")
    for flag in ("train","test","compare","verify-only"):
        p.add_argument("--"+flag,action="store_true")
    for name in ("dataset","frozen","cache","models","output"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--epochs",type=int,help="Override epochs for both stages; default 100 each")
    p.add_argument("--tapetum-epochs",type=int,default=100);p.add_argument("--refinement-epochs",type=int,default=100)
    p.add_argument("--batch",type=int,default=16);p.add_argument("--crop",type=int,default=96);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--width",type=int,default=64);p.add_argument("--residual-width",type=int,default=32)
    p.add_argument("--lr",type=float,default=.0001)
    p.add_argument("--refinement-lr",type=float,default=.001)
    p.add_argument("--pool",type=int,default=15);p.add_argument("--window",type=int,default=3);p.add_argument("--wiener-strength",type=float,default=1.)
    p.add_argument("--losses",help="JSON branch loss weights")
    p.add_argument("--metrics",nargs="+",choices=METRICS,default=list(METRICS))
    a=p.parse_args(argv)
    verify_sources();fixed.verify_current()
    if a.verify_only:
        print("All staged source bundles verified");return
    if a.compare:
        if a.train or a.test or a.output is None:p.error("--compare needs --output only")
        compare(a.output);return
    if not (a.train or a.test) or any(getattr(a,k) is None for k in ("mode","dataset","frozen","cache","models","output")):
        p.error("Required: mode, dataset, frozen, cache, models, output and train/test")
    if a.epochs is not None:a.tapetum_epochs=a.refinement_epochs=a.epochs
    if min(a.tapetum_epochs,a.refinement_epochs,a.batch,a.width,a.residual_width)<1 or a.crop<12 or min(a.pool,a.window)<3 or a.pool%2!=1 or a.window%2!=1 or not all(math.isfinite(v) and v>0 for v in (a.lr,a.refinement_lr)) or not math.isfinite(a.wiener_strength) or a.wiener_strength<0:
        p.error("Invalid training settings")
    if len(set(a.metrics))!=len(a.metrics):p.error("Duplicate metrics")
    sources=[a.dataset.resolve(),a.frozen.resolve(),fixed.CURRENT.resolve(),(HERE/"Standalone").resolve()]
    for target in (a.cache,a.models,a.output):
        if any(target.resolve()==s or s in target.resolve().parents for s in sources):
            p.error("Output/cache/model paths must be separate from source artifacts")
    s,w,ev=fixed.runtime()
    import torch
    a.device="cuda" if torch.cuda.is_available() else "cpu"
    identity,tr,va,items=native_identity(a,w)
    settings=model_settings(a,w)
    model=fixed.make_positive(s,w,settings,a.mode,a.device,a.seed,a.width,1.,headroom=True)
    weights=branch_weights(a,s)
    common=dict(architecture=ARCH,mode=a.mode,native=fixed.identity_bytes(identity),
         train=w.full.fingerprint(tr),validation=w.full.fingerprint(va),crop=a.crop,batch=a.batch,
         seed=a.seed,width=a.width,lambda_max=None,illumination_update=("clip(L+T,0,1)" if a.mode=="rgb" else "L+(1-L)*T*H"),source=source_receipt(),training_cache="frozen full-image R/L; paired random crops")
    tap=dict(**common,stage="tapetum",epochs=a.tapetum_epochs,lr=a.lr,losses=weights,gradient_clip=1.,
             objective="raw R*Lt; no refinement")
    tapfolder=a.models/(a.mode+"-tapetum__"+s.canonical_id(tap)[:16])
    cache=None
    if a.stage in ("tapetum","both") and a.train and not (tapfolder/"complete.json").is_file():
        cache=fixed.cache_training(a,s,w,tr+va,identity);train(a,s,w,model,"tapetum",tap,tapfolder,tr,va,cache)
    tapsha=load_best(model,"tapetum",tap,tapfolder)
    if a.stage in ("tapetum","both") and a.test:
        evaluate(a,s,w,ev,model,"tapetum",tap,tapsha,identity,items)
    if a.stage in ("refinement","both"):
        # Independent deterministic initialization; no imported 5.2 weights.
        torch.manual_seed(a.seed)
        model.refine=w.ResidualRefiner(a.residual_width,aux_channels=18).to(a.device)
        ref=dict(**common,stage="refinement",epochs=a.refinement_epochs,lr=a.refinement_lr,
                 losses={"charbonnier":1.,"ssim":.35},tapetum_sha=tapsha,refiner=settings,
                 objective="clipped output, same 5.2 Charbonnier+SSIM; frozen Tapetum and DecomNet")
        reffolder=a.models/(a.mode+"-refinement__"+s.canonical_id(ref)[:16])
        if a.train and not (reffolder/"complete.json").is_file():
            if cache is None:cache=fixed.cache_training(a,s,w,tr+va,identity)
            train(a,s,w,model,"refinement",ref,reffolder,tr,va,cache)
        refsha=load_best(model,"refinement",ref,reffolder)
        if a.test:evaluate(a,s,w,ev,model,"refinement",ref,refsha,identity,items)


if __name__=="__main__":
    main()
