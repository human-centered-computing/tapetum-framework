"""Isolated author/model-specific inference. Called only by adapters.py.

The common output is PNG, written with input stems preserved. No metrics or
training in this entrypoint. Model-specific code is loaded from a clean pinned
checkout, never the shared evaluator's module namespace.
"""
# START — Changed by Murat Delen
# Title: Isolated native inference and output export
# Description: Preserve model-specific operations, weights, and target-access
# policy while exporting a consistent image set for later evaluation.
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path


def _prepend(path):
    path = str(Path(path).resolve())
    sys.path.insert(0, path)
    os.chdir(path)


def _state(path, *, key=None):
    import torch
    # Only tensor payloads. Do not execute arbitrary pickle from checkpoints.
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        if key is not None and key in obj:
            obj = obj[key]
        elif "model" in obj:
            obj = obj["model"]
    if not isinstance(obj, dict):
        raise ValueError("Weight file does not contain a state dictionary")
    return {k.removeprefix("module."):v for k,v in obj.items()}


def _torch_device():
    import torch
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _torch_image(rgb, device):
    import torch
    return torch.frombuffer(bytearray(rgb.tobytes()),dtype=torch.float32).reshape(rgb.shape).permute(2,0,1).unsqueeze(0).to(device)


def _torch_output(t):
    import numpy as np
    value=t.detach().float().cpu()[0].permute(1,2,0).contiguous()
    try:return value.numpy()
    except RuntimeError:return np.asarray(value.tolist(),dtype=np.float32)


def _synchronize(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _torch_runner(plan):
    import torch
    source = Path(plan["source_dir"])
    device = _torch_device()
    kind = plan["model"]
    settings = plan["settings"]
    path = plan["weights"]["weights"]
    if kind == "Zero-DCE":
        _prepend(source/"Zero-DCE_code")
        from model import enhance_net_nopool
        graph = enhance_net_nopool().to(device)
        graph.load_state_dict(_state(path), strict=True)
        def op(x):
            return graph(x)[1]
    elif kind == "RUAS":
        # Author initialization loads model/denoise.pt prior to the complete
        # state dictionary. Native implementation requires a CUDA environment.
        if device.type != "cuda":
            raise RuntimeError("Pinned RUAS implementation requires CUDA")
        _prepend(source)
        from model import Network
        graph = Network().to(device)
        graph.load_state_dict(_state(path), strict=True)
        def op(x):
            outputs, _ = graph(x)
            return outputs[settings["output_index"]]
    elif kind == "RetinexFormer":
        _prepend(source)
        import yaml
        import torch.nn.functional as F
        from basicsr.models.archs.RetinexFormer_arch import RetinexFormer
        with open(plan["weights"]["options"],encoding="utf-8") as file:
            params = dict(yaml.safe_load(file)["network_g"])
        params.pop("type",None)
        graph = RetinexFormer(**params).to(device)
        # Official inference scripts prefer params_ema if available.
        raw = torch.load(path,map_location="cpu",weights_only=True)
        key = "params_ema" if "params_ema" in raw else "params" if "params" in raw else None
        graph.load_state_dict(_state(path,key=key),strict=True)
        def op(x):
            h,w = x.shape[-2:]
            ph,pw = (4-h%4)%4,(4-w%4)%4
            if ph >= h or pw >= w:
                raise ValueError("Image too small for native reflection padding")
            out = graph(F.pad(x,(0,pw,0,ph),mode="reflect"))
            if isinstance(out,(list,tuple)):
                out = out[-1]
            return out[..., :h, :w]
    elif kind == "RetinexTapetum":
        _prepend(source/"TAPETUM/RetinexTapetum")
        from model import RetinexTapetum
        state=_state(path)
        head=state.get("decom_net.head.weight")
        if head is None:raise ValueError("Historical RetinexTapetum checkpoint lacks decomposition head")
        graph=RetinexTapetum(base=int(head.shape[0]),lambda_max=settings["lambda_max"]).to(device)
        graph.load_state_dict(state,strict=True)
        def op(x):return graph(x)["enhanced"]
    else:
        raise ValueError(f"Unsupported torch backend {kind}")
    graph.eval()
    def forward(rgb, reference=None):
        if reference is not None:
            raise ValueError("Reference must not be passed to a blind backend")
        x = _torch_image(rgb,device)
        with torch.inference_mode():
            op(x); _synchronize(device)
            start=time.perf_counter()
            y=op(x); _synchronize(device)
            elapsed=time.perf_counter()-start
        return _torch_output(y),elapsed*1000.
    count=sum(p.numel() for p in graph.parameters())
    label=torch.cuda.get_device_name(device) if device.type=="cuda" else str(device)
    return forward,count,label


def _retinexnet_runner(plan):
    os.environ.setdefault("TF_USE_LEGACY_KERAS","1")
    import tensorflow.compat.v1 as tf
    import numpy as np
    tf.disable_v2_behavior()
    # Reuse the exact pinned author graph verifier from the existing experiment.
    workflow_dir = Path(__file__).resolve().parent.parent/"Retinex-3C"
    sys.path.insert(0,str(workflow_dir))
    if hashlib.sha256((workflow_dir/"workflow.py").read_bytes()).hexdigest()!="d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890":
        raise ValueError("Canonical native graph wrapper changed")
    import workflow
    source=Path(plan["source_dir"]); original=source/("upstream_model.py" if (source/"upstream_model.py").is_file() else "model.py")
    raw=original.read_bytes()
    graph,session=workflow.graph_model(raw,1,42,tf)
    graph.saver_Decom.restore(session,plan["weights"]["decom"])
    graph.saver_Relight.restore(session,plan["weights"]["relight"])
    def forward(rgb,reference=None):
        if reference is not None:
            raise ValueError("Reference must not be passed to RetinexNet")
        feed={graph.input_low:rgb[None]}
        session.run(graph.output_S,feed)
        start=time.perf_counter()
        result=session.run(graph.output_S,feed)[0]
        return result,(time.perf_counter()-start)*1000.
    count=sum(int(np.prod(v.shape.as_list())) for v in graph.var_Decom+graph.var_Relight)
    device="; ".join(d.name+":"+d.device_type+":"+d.physical_device_desc for d in session.list_devices())
    return forward,count,device


def _kind_runner(plan):
    os.environ.setdefault("TF_USE_LEGACY_KERAS","1")
    import tensorflow.compat.v1 as tf
    import numpy as np
    from skimage import color, filters
    tf.disable_v2_behavior(); tf.reset_default_graph()
    _prepend(plan["source_dir"])
    import model as m
    decomp=tf.placeholder(tf.float32,[None,None,None,3])
    low_r=tf.placeholder(tf.float32,[None,None,None,3])
    low_i=tf.placeholder(tf.float32,[None,None,None,1])
    ratio_map=tf.placeholder(tf.float32,[None,None,None,1])
    training=tf.placeholder_with_default(False,shape=())
    r,i=m.DecomNet(decomp)
    restored=m.Restoration_net(low_r,low_i,training)
    adjusted=m.Illumination_adjust_net(low_i,ratio_map)
    decom_vars=[v for v in tf.trainable_variables() if "DecomNet" in v.name]
    adjust_vars=[v for v in tf.trainable_variables() if "I_enhance_Net" in v.name]
    restore_vars=[v for v in tf.trainable_variables() if "Denoise_Net" in v.name]
    # Exact author evaluate_LOLdataset.py restores BN moving variables too.
    restore_vars.extend(v for v in tf.global_variables() if "moving_mean" in v.name or "moving_variance" in v.name)
    config=tf.ConfigProto();config.gpu_options.allow_growth=True
    session=tf.Session(config=config)
    for vars_,key in ((decom_vars,"decom"),(adjust_vars,"adjust"),(restore_vars,"restore")):
        tf.train.Saver(var_list=vars_).restore(session,plan["weights"][key])
    target_assisted=bool(plan["reference_assisted"])
    def once(rgb,reference):
        h,w=rgb.shape[:2]
        # Do not crop images just to make metrics align. The original fixed-ratio
        # evaluate.py crops to multiples of four; explicitly fail if required.
        if h%4 or w%4:
            raise ValueError("KinD++ input dimensions must be multiples of 4; no implicit border crop")
        low=rgb[None]
        rr,ii=session.run([r,i],{decomp:low})
        rr2=session.run(restored,{low_r:rr,low_i:ii,training:False})
        if target_assisted:
            rh,ih=session.run([r,i],{decomp:reference[None]})
            ratio=float(np.mean(ih/(ii+0.0001)))
            ratio2=float(np.mean(rh/(rr2+0.0001)))
            if ratio2>=1.1:ratio+=ratio2
        else:
            ratio=plan["settings"]["illumination_ratio"]
        a=session.run(adjusted,{low_i:ii,ratio_map:np.full((1,h,w,1),ratio,np.float32)})
        if target_assisted:
            # Author paired LOL evaluation is target-assisted restoration*adjustment.
            return (rr2*a)[0]
        # General author evaluate.py's Gaussian dark-reflectance remediation.
        gray=color.rgb2gray(rr[0]); blurred=filters.gaussian(gray,3)
        denoised=rr2*np.minimum((blurred*2)**.5,1)[None,:,:,None]
        return (ii*low+(1-ii)*denoised*a)[0]
    def forward(rgb,reference=None):
        if target_assisted != (reference is not None):
            raise ValueError("Reference access policy differs from plan")
        once(rgb,reference);start=time.perf_counter();out=once(rgb,reference)
        return out,(time.perf_counter()-start)*1000.
    trainable_names={v.name for v in tf.trainable_variables()}
    count=sum(int(np.prod(v.shape.as_list())) for v in decom_vars+adjust_vars+restore_vars if v.name in trainable_names)
    device="; ".join(d.name+":"+d.device_type+":"+d.physical_device_desc for d in session.list_devices())
    return forward,count,device


def _lime_runner(plan):
    import numpy as np
    _prepend(plan["source_dir"])
    from exposure_enhancement import enhance_image_exposure
    params=plan["settings"]
    def forward(rgb,reference=None):
        if reference is not None:raise ValueError("LIME cannot use target reference")
        image=np.rint(rgb*255.).astype(np.uint8)
        start=time.perf_counter()
        out=enhance_image_exposure(image,gamma=params["gamma"],lambda_=params["lambda_"],dual=False,
                          sigma=params["sigma"],eps=params["eps"])
        return np.asarray(out,dtype=np.float32)/255.,(time.perf_counter()-start)*1000.
    return forward,0,"CPU (SciPy sparse solver)"


def _uretinex_runner(plan):
    import torch
    import numpy as np
    from argparse import Namespace
    from PIL import Image
    device=_torch_device()
    if device.type!="cuda":raise RuntimeError("Pinned URetinex-Net++ implementation requires CUDA")
    _prepend(plan["source_dir"])
    import test as author
    settings=plan["settings"];weights=plan["weights"]
    assisted=plan["reference_assisted"]
    ratio=None
    if not assisted:
        # Exact historical auto-ratio policy, from low images only, no target access.
        low=Path(plan["dataset_root"])/"Test"/"Low"
        imgs=sorted(f for f in low.iterdir() if f.is_file() and f.suffix.lower() in (".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"))
        if len(imgs)>settings["ratio_sample_limit"]:
            imgs=[imgs[i] for i in np.linspace(0,len(imgs)-1,settings["ratio_sample_limit"],dtype=int)]
        percentiles=[]
        for path in imgs:
            with Image.open(path) as im:
                im=im.convert("RGB");im.thumbnail((512,512),Image.Resampling.LANCZOS)
                rgb=np.asarray(im,dtype=np.float32)/255.
            y=.2126*rgb[...,0]+.7152*rgb[...,1]+.0722*rgb[...,2]
            percentiles.append(float(np.quantile(y,settings["ratio_percentile"])))
        if not percentiles:raise ValueError("No inputs to calibrate blind ratio")
        ratio=float(np.clip(settings["ratio_target"]/max(float(np.median(percentiles)),1e-6),
                            settings["ratio_min"],settings["ratio_max"]))
        plan["resolved_blind_ratio"]=ratio
    opts=Namespace(alg_name="URetinex-Net++",ratio=ratio,
        pretrain_unfolding_model_path=weights["unfolding"],fusion_model_A_path=weights["fusion"],
        Decom_model_low_path=weights["decom_low"],Decom_model_high_path=weights["decom_high"])
    # Author constructor otherwise overwrites the supplied checkpoint paths.
    # Keep author architecture and arithmetic intact, only remap verified assets.
    author.loading_corresponding_model=lambda name:(weights["unfolding"],weights["fusion"])
    original_decom=author.load_decom
    def load_decom(fusion_opts):
        fusion_opts.Decom_model_low_path=weights["decom_low"]
        fusion_opts.Decom_model_high_path=weights["decom_high"]
        return original_decom(fusion_opts)
    author.load_decom=load_decom
    # Official serialized options contain argparse.Namespace. Use a narrow
    # safe allowlist and refuse unsupported checkpoint globals.
    if not hasattr(torch.serialization,"safe_globals"):
        raise RuntimeError("Safe checkpoint option loading needs a newer PyTorch")
    load=torch.load
    def bounded_load(*args,**kwargs):
        kwargs["weights_only"]=True
        kwargs.setdefault("map_location","cpu")
        return load(*args,**kwargs)
    with torch.serialization.safe_globals([Namespace]):
        torch.load=bounded_load
        try:graph=author.Inference(opts).to(device).eval()
        finally:torch.load=load
    def forward(rgb,reference=None):
        if assisted != (reference is not None):raise ValueError("Reference access policy differs from plan")
        x=_torch_image(rgb,device);high=_torch_image(reference,device) if assisted else None
        with torch.inference_mode():
            graph(x,high);_synchronize(device)
            start=time.perf_counter();out,_=graph(x,high);_synchronize(device)
        return _torch_output(out),(time.perf_counter()-start)*1000.
    # Author parameter count excludes target-only high decomposition.
    count=author.getParams(graph.model_Decom_low,graph.model_R,graph.model_L,graph.adjust_model,graph.fusion_model)
    return forward,int(count),torch.cuda.get_device_name(device)

def run_native(plan):
    import numpy as np
    from PIL import Image
    if plan["model"] in ("Zero-DCE","RUAS","RetinexFormer","RetinexTapetum"):
        forward,count,device=_torch_runner(plan)
    elif plan["model"]=="RetinexNet":forward,count,device=_retinexnet_runner(plan)
    elif plan["model"]=="KinD++":forward,count,device=_kind_runner(plan)
    elif plan["model"]=="LIME":forward,count,device=_lime_runner(plan)
    elif plan["model"]=="URetinex-Net++":forward,count,device=_uretinex_runner(plan)
    else:raise ValueError("Native backend has not been verified")
    low=Path(plan["dataset_root"])/"Test"/"Low"
    files=sorted(p for p in low.iterdir() if p.is_file() and p.suffix.lower() in (".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"))
    if not files:raise ValueError("No input images")
    stems=[p.stem.casefold() for p in files]
    if len(stems)!=len(set(stems)):raise ValueError("Input filenames have duplicate stems")
    refs={}
    if plan["reference_assisted"]:
        high=low.parent/"Normal"
        for p in high.iterdir():
            if p.is_file() and p.suffix.lower() in (".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"):
                if p.stem.casefold() in refs:raise ValueError("Reference filenames have duplicate stems")
                refs[p.stem.casefold()]=p
        if set(refs)!=set(stems):raise ValueError("Reference pairs do not match inputs")
    root=Path(plan["output_dir"]); root.mkdir(parents=True,exist_ok=False)
    images=root/"Enhanced";images.mkdir()
    timing=[]
    for idx,p in enumerate(files,1):
        with Image.open(p) as image:rgb=np.asarray(image.convert("RGB"),dtype=np.float32)/255.
        ref=None
        if plan["reference_assisted"]:
            with Image.open(refs[p.stem.casefold()]) as im:ref=np.asarray(im.convert("RGB"),dtype=np.float32)/255.
            if ref.shape!=rgb.shape:raise ValueError(f"Reference dimensions mismatch: {p.name}")
        out,ms=forward(rgb,ref)
        if out.shape!=rgb.shape or not np.isfinite(out).all():
            raise ValueError(f"Output shape or finite-value check failed: {p.name}")
        dest=images/(p.stem+".png")
        Image.fromarray(np.rint(np.clip(out,0,1)*255.).astype(np.uint8)).save(dest)
        timing.append({"image":p.name,"elapsed_ms":float(ms)})
        print(f"{idx}/{len(files)}: {p.name} ({ms:.2f}ms)",flush=True)
    summary={"model":plan["model"],"mode":plan["mode"],"dataset":plan["dataset"],
             "source_revision":plan["source_revision"],"settings":plan["settings"],
             "original_checkpoint_profile":plan.get("original_checkpoint_profile"),
             "checkpoint_evidence":plan["checkpoint_evidence"],"reference_assisted":plan["reference_assisted"],
             "parameters":count,"device":device,"mean_ms":float(np.mean([r["elapsed_ms"] for r in timing])),
             "timing_protocol":"one warmup then one synchronized model call per image, no file I/O; includes necessary model-specific processing",
             "per_image":timing, "resolved_blind_ratio":plan.get("resolved_blind_ratio")}
    summary["fps"]=1000./summary["mean_ms"] if summary["mean_ms"]>0 else None
    (root/"complete.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan-json",required=True)
    args=p.parse_args();plan=json.loads(args.plan_json)
    run_native(plan)
if __name__=="__main__":main()
# END — Changed by Murat Delen
