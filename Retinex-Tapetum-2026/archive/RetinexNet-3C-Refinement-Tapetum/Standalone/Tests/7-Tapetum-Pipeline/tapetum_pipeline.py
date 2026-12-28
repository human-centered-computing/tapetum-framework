"""Staged Retinex-Tapetum experiment with frozen native DecomNet and selectable losses.

No work on import. Train one component at a time, verify dependencies, test full
first, then controlled fixed-weight inference ablations on the same Test pairs.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GUIDE_DIR = ROOT / "Tests" / "5-RetinexNet-3C-Detail"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GUIDE_DIR))
from model import LambdaMap, rgb_to_luminance
from model_signed import SignedAttention, signed_illumination
from wiener_residual import ResidualRefiner, INPUT_OPTIONS, guide
from wiener_workflow import Frozen, full, as_array, as_tensor, checkpoint_identity, partitions, atomic_json
import losses

STAGES = ("rgb", "spatial", "refine")
# Preserve same source loss scales; enabled terms are controlled separately.
LOSS_WEIGHTS = {
    "charbonnier": 1.0, "ssim": .35, "color": .06, "chroma": .12,
    "attention": .012, "edge": .04, "dark-noise": .01, "lpips": .08,
    "luminance-charbonnier": 1.0, "luminance-ssim": .35,
    "illumination-smoothness": .06,
}
DEFAULT_LOSSES = {
    "rgb": {"charbonnier": 1., "ssim": .35, "chroma": .12},
    "spatial": {"luminance-charbonnier": 1., "luminance-ssim": .35, "illumination-smoothness": .06},
    "refine": {"charbonnier": 1., "ssim": .35},
}
CASES = {
    "full": (True, True, True), "tapetum": (True, True, False),
    "rgb-only": (True, False, False), "spatial-only": (False, True, False),
    "decom-only": (False, False, False), "retinexnet-3c": None,
    "without-rgb": (False, True, True), "without-spatial": (True, False, True),
}
METRICS = ("psnr", "ssim", "lpips", "noise", "performance", "visual")


def canonical_id(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_weights(stage, values):
    if stage not in STAGES or not isinstance(values, dict) or not values:
        raise ValueError("Select at least one loss for a training stage")
    if set(values) - set(LOSS_WEIGHTS):
        raise ValueError("Unknown loss")
    if any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in values.values()):
        raise ValueError("Selected loss weights must be finite and positive")
    # Attention is an optional penalty on the actual T map. With T frozen
    # it is meaningless as the sole training objective.
    if stage != "rgb" and set(values) <= {"attention"}:
        raise ValueError("Frozen attention penalty alone cannot train this component")
    if stage == "refine" and set(values) <= {"attention", "illumination-smoothness"}:
        raise ValueError("Frozen Tapetum terms alone cannot train the refiner")
    return dict(sorted(values.items()))


def objective(output, x, target, weights, perceptual=None):
    """Selected output losses only. Train raw R*L_t; clip only for display/LPIPS."""
    pred, T, Lt = output["raw"], output["T"], output["L_t"]
    y, yt = rgb_to_luminance(pred), rgb_to_luminance(target)
    funcs = {
        "charbonnier": lambda: losses.charbonnier_loss(pred, target),
        "ssim": lambda: losses.ssim_loss(pred, target),
        "color": lambda: losses.color_consistency_loss(pred, target),
        "chroma": lambda: losses.chroma_consistency_loss(pred, target),
        "attention": lambda: losses.attention_regularization(T),
        "edge": lambda: losses.edge_detail_loss(pred, target),
        "dark-noise": lambda: losses.dark_region_chroma_noise_loss(pred, target, x),
        "lpips": lambda: losses.lpips_perceptual_loss(pred, target, perceptual),
        "luminance-charbonnier": lambda: losses.charbonnier_loss(y, yt),
        "luminance-ssim": lambda: losses.ssim_loss(y, yt),
        "illumination-smoothness": lambda: losses.illumination_smoothness_loss(Lt, x),
    }
    if "lpips" in weights and perceptual is None:
        raise ValueError("LPIPS selected but its pretrained model is unavailable")
    total = pred.new_zeros(())
    terms = {}
    for name, weight in weights.items():
        value = funcs[name]()
        if not torch.isfinite(value):
            raise ValueError("Non-finite loss: " + name)
        total = total + weight * value
        terms[name] = float(value.detach())
    return total, terms


def freeze(module, trainable):
    module.train(trainable)
    for p in module.parameters():
        p.requires_grad_(trainable)


class Pipeline(nn.Module):
    """Same signed attention and spatial networks as model_signed.py.

    RGB-only uses a documented constant spatial strength, with the fixed
    darkness gate applied to positive attention. If both learned branches
    are disabled the reconstruction is identity R*L (not implicit gain).
    """
    def __init__(self, base=128, lambda_max=1.35, fixed_gain=1., residual_width=32,
                 refiner_inputs=("low", "structure"), dark_gate=True, pool=15,
                 window=3, wiener_strength=1.):
        super().__init__()
        if min(base, residual_width) < 4 or not math.isfinite(lambda_max) or lambda_max <= 0:
            raise ValueError("Invalid network widths or amplification bound")
        if not math.isfinite(fixed_gain) or not 0 < fixed_gain <= lambda_max:
            raise ValueError("Fixed RGB-only gain must be positive and within lambda_max")
        if len(set(refiner_inputs)) != len(refiner_inputs) or set(refiner_inputs) - set(INPUT_OPTIONS):
            raise ValueError("Invalid refiner input selection")
        if pool < 3 or pool % 2 != 1 or window < 3 or window % 2 != 1 or not math.isfinite(wiener_strength) or wiener_strength < 0:
            raise ValueError("Invalid Wiener/HF settings")
        self.rgb = SignedAttention(in_ch=7, base=base)
        self.spatial = LambdaMap(in_ch=4, base=max(base // 2, 12), lambda_max=lambda_max)
        self.refine = ResidualRefiner(residual_width, aux_channels=18)
        self.lambda_max, self.fixed_gain, self.dark_gate = lambda_max, fixed_gain, bool(dark_gate)
        self.refiner_inputs = tuple(refiner_inputs)
        self.pool, self.window, self.wiener_strength = pool, window, wiener_strength

    def select_trainable(self, stage=None):
        if stage is not None and stage not in STAGES:
            raise ValueError("Unknown trainable component")
        for name in STAGES:
            freeze(getattr(self, name), name == stage)
        return list(getattr(self, stage).parameters()) if stage else []

    def fixed_aux(self, x, R, L, Lt, base):
        """Only compute the guide when selected. All refinement inputs are detached upstream."""
        selected = set(self.refiner_inputs)
        need = selected & {"structure", "clean-reflectance", "clean-illumination"}
        if need:
            vals = [guide(low, r, l, "wiener-hf", self.pool, self.window, self.wiener_strength)
                    for low, r, l in zip(as_array(x), as_array(R), as_array(L))]
            rc = as_tensor(np.stack([v["clean_reflectance"] for v in vals]), x.device)
            lc = as_tensor(np.stack([v["clean_illumination"] for v in vals]), x.device)
            hf = as_tensor(np.stack([v["selected_hf"] for v in vals]), x.device)
        else:
            rc = lc = torch.zeros_like(x)
            hf = torch.zeros_like(x[:, :1])
        inputs = [x, R, L, Lt, rc, lc]
        aux = torch.cat([v if k in selected else torch.zeros_like(v)
                         for k, v in zip(INPUT_OPTIONS[:6], inputs)], dim=1)
        if "structure" not in selected:
            hf = torch.zeros_like(hf)
        return aux, hf

    def forward(self, x, R, L, switches):
        if x.ndim != 4 or x.shape[1] != 3 or x.shape != R.shape or x.shape != L.shape:
            raise ValueError("Expected aligned NCHW RGB tensors")
        rgb, spatial, refine = switches
        D = (1 - rgb_to_luminance(L)).clamp(0, 1)
        T = self.rgb(torch.cat([x, L, D], dim=1)) if rgb else torch.ones_like(L)
        if not rgb and not spatial:
            strength = torch.zeros_like(L)
            Lt = L
        else:
            strength = (self.lambda_max * self.spatial.net(torch.cat([L, D], dim=1))
                        if spatial else torch.full_like(L, self.fixed_gain))
            Lt = signed_illumination(L, T, strength, D, self.dark_gate, self.lambda_max)
        base = R * Lt
        hf = torch.zeros_like(D)
        if refine:
            aux, hf = self.fixed_aux(x.detach(), R.detach(), L.detach(), Lt.detach(), base.detach())
            enhanced, delta = self.refine(aux, base, hf)
            raw = base + delta
        else:
            delta = torch.zeros_like(base)
            raw = base
            enhanced = raw.clamp(0, 1)
        return {"raw": raw, "enhanced": enhanced, "base": base, "T": T, "D": D,
                "strength": strength, "L_t": Lt, "R": R, "L": L, "residual": delta, "hf": hf}


class NativeDecomposition(Frozen):
    def decom(self, x):
        r, l = self.session.run([self.m.output_R_low, self.m.output_I_low], {self.m.input_low: x})
        if any(v.shape != x.shape or not np.isfinite(v).all() for v in (r, l)):
            raise ValueError("Invalid native DecomNet-3C output")
        return r, l

    def parameter_counts(self):
        variables=self.session.graph.get_collection("trainable_variables")
        result={scope:sum(int(np.prod(v.shape.as_list())) for v in variables if v.name.startswith(scope+"/")) for scope in ("DecomNet","RelightNet")}
        if not all(result.values()):raise ValueError("Native trainable parameter counts unavailable")
        return result

    def tensor_inputs(self, x, device):
        R, L = self.decom(x)
        return tuple(as_tensor(a, device) for a in (x, R, L))


def settings(a):
    return dict(base=a.base, lambda_max=a.lambda_max, fixed_gain=a.fixed_gain,
                residual_width=a.residual_width, refiner_inputs=list(a.refiner_inputs),
                dark_gate=not a.no_dark_gate, pool=a.pool, window=a.window,
                wiener_strength=a.wiener_strength)


def hashes():
    paths = (HERE / "tapetum_pipeline.py", ROOT / "model.py", ROOT / "model_signed.py",
             ROOT / "model_refinement.py", ROOT / "losses.py", ROOT / "config.py",
             GUIDE_DIR / "wiener_residual.py", GUIDE_DIR / "wiener_workflow.py",
             ROOT / "Tests" / "6-RetinexNet-Full" / "workflow.py")
    return {str(p.relative_to(ROOT)): full.sha(p) for p in paths}


def checkpoint_path(model_dir, stage, common, weights, dependencies):
    # Stage-specific identity: changing later losses does not retrain earlier stages.
    arch = common["architecture"]
    if stage == "rgb":
        arch = {k: arch[k] for k in ("base", "lambda_max", "fixed_gain", "dark_gate")}
    elif stage == "spatial":
        arch = {k: arch[k] for k in ("base", "lambda_max", "fixed_gain", "dark_gate")}
    protocol = {**common, "architecture": arch, "stage": stage,
                "losses": weights, "upstream_checkpoints": dependencies}
    return model_dir / (stage + "__" + canonical_id(protocol)[:16]), protocol


def save_pt(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    os.replace(tmp, path)


def verify_checkpoint(folder, protocol):
    meta = json.loads((folder / "complete.json").read_text())
    path = folder / "best.pt"
    if meta.get("protocol") != protocol or meta.get("best_sha") != full.sha(path):
        raise ValueError("Checkpoint provenance or digest mismatch: " + folder.name)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("protocol") != protocol or state.get("stage") != protocol["stage"]:
        raise ValueError("Checkpoint metadata mismatch")
    return state, meta["best_sha"]


def get_lpips(device):
    import lpips
    m = lpips.LPIPS(net="alex").to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def warm_sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def train_stage(a, stage, model, native, folder, protocol, tr, va, weights):
    if (folder / "complete.json").is_file():
        _, sha = verify_checkpoint(folder, protocol)
        print(stage, "already complete", sha, flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    pf = folder / "protocol.json"
    if pf.exists():
        if json.loads(pf.read_text()) != protocol:
            raise ValueError("Resume protocol mismatch")
    else:
        if any(folder.iterdir()):
            raise ValueError("Unknown checkpoint files; use a new experiment")
        atomic_json(pf, protocol)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    params = model.select_trainable(stage)
    optimizer = torch.optim.Adam(params, lr=a.lr)
    perceptual = get_lpips(a.device) if "lpips" in weights else None
    switches = {"rgb": (True, False, False), "spatial": (True, True, False),
                "refine": (True, True, True)}[stage]
    best, start, history = float("inf"), 0, []
    if (folder / "last.pt").is_file():
        old = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        if old.get("protocol") != protocol or old.get("stage") != stage:
            raise ValueError("Resume checkpoint mismatch")
        getattr(model, stage).load_state_dict(old["model"], strict=True)
        optimizer.load_state_dict(old["optimizer"])
        start, best, history = old["epoch"], old["best"], old["history"]
    for ep in range(start, a.epochs):
        begin = time.perf_counter()
        model.select_trainable(stage)
        total, steps = 0., 0
        for batch_index, (x, y) in enumerate(full.batches(tr, a.batch, a.crop, a.seed, ep), 1):
            inputs = native.tensor_inputs(x, a.device)
            output = model(*inputs, switches)
            loss, _ = objective(output, inputs[0], as_tensor(y, a.device), weights, perceptual)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p.grad for p in params if p.grad is not None]
            if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all().item():
                raise ValueError("Missing or nonfinite trainable gradient")
            optimizer.step()
            total += float(loss.detach())
            steps += 1
            if batch_index % 20 == 0:
                print(f"{stage} epoch {ep+1}/{a.epochs} batch {batch_index}", flush=True)
        if not steps:
            raise ValueError("Train split smaller than batch size")
        model.select_trainable(None)
        val = 0.
        val_terms = {}
        with torch.no_grad():
            for _, p, q in va:
                x, y = full.pair_read(p, q)
                h, w = x.shape[:2]
                n = min(a.crop, h, w)
                i, j = (h-n)//2, (w-n)//2
                xx, yy = x[None, i:i+n, j:j+n], y[None, i:i+n, j:j+n]
                inputs = native.tensor_inputs(xx, a.device)
                loss, terms = objective(model(*inputs, switches), inputs[0], as_tensor(yy, a.device), weights, perceptual)
                val += float(loss)
                for name, value in terms.items():
                    val_terms[name] = val_terms.get(name, 0.) + value / len(va)
        val /= len(va)
        improved = val < best
        best = min(best, val)
        row = dict(epoch=ep+1, training_loss=total/steps, validation_loss=val,
                   val_terms=val_terms, seconds=time.perf_counter()-begin)
        history.append(row)
        state = dict(stage=stage, protocol=protocol, epoch=ep+1, best=best,
                     history=history, model=getattr(model, stage).state_dict(),
                     optimizer=optimizer.state_dict())
        if improved:
            save_pt(folder/"best.pt", state)
        save_pt(folder/"last.pt", state)
        atomic_json(folder/"history.json", history)
        print(f"{stage} epoch {ep+1}/{a.epochs} loss={row['training_loss']:.6f} val={val:.6f}", flush=True)
    atomic_json(folder/"complete.json", dict(protocol=protocol, best_sha=full.sha(folder/"best.pt"), history=history))


def figure(path, images, names):
    h, w = images[0].shape[:2]
    gap, head = 8, 24
    cols = min(3, len(images))
    rows = (len(images)+cols-1)//cols
    out = Image.new("RGB", (cols*(w+gap)+gap, rows*(h+head+gap)+gap), "white")
    draw = ImageDraw.Draw(out)
    for i, (x, name) in enumerate(zip(images, names)):
        a, b = gap+(i%cols)*(w+gap), gap+(i//cols)*(h+head+gap)
        draw.text((a, b), name, fill="black")
        u = (x.clip(0,1)*255).astype(np.uint8)
        out.paste(Image.fromarray(u), (a,b+head))
    out.save(path)


def evaluate(a, model, native, items, checkpoints, common):
    # Full first, then other explicitly requested cases. Order is preserved.
    needed = set()
    for case in a.cases:
        switches = CASES[case]
        if switches:
            needed.update(name for name, enabled in zip(STAGES, switches) if enabled)
    if not needed <= checkpoints.keys():
        raise ValueError("Requested case requires verified checkpoints: " + str(sorted(needed - checkpoints.keys())))
    testfp = full.fingerprint(items)
    protocol = dict(common=common, checkpoints=checkpoints, test=testfp, cases=a.cases, metrics=a.metrics,
                    mode="fixed-weight inference ablation; component weights independently trained")
    out = a.output / ("test__"+canonical_id(protocol)[:16])
    if out.exists():
        meta = json.loads((out/"complete.json").read_text())
        if meta["protocol"] != protocol:
            raise ValueError("Test protocol mismatch")
        print("Test already complete", out, flush=True)
        return out
    partial = out.with_name(out.name+".partial")
    partial.mkdir(parents=True, exist_ok=True)
    meta_file = partial / "protocol.json"
    if meta_file.exists():
        if json.loads(meta_file.read_text()) != protocol:
            raise ValueError("Partial test protocol mismatch")
    elif any(partial.iterdir()):
        raise ValueError("Unidentified partial test; choose a new experiment")
    else:
        atomic_json(meta_file, protocol)
    visual_dir = partial/"Visuals"
    if "visual" in a.metrics:
        visual_dir.mkdir(exist_ok=True)
    if "ssim" in a.metrics:
        from skimage.metrics import structural_similarity
    perceptual = get_lpips(a.device) if "lpips" in a.metrics else None
    model.select_trainable(None)
    rows, means = [], []
    # Deliberately process all 150 full-model images before testing ablations.
    with torch.no_grad():
        for case in a.cases:
            case_dir = partial / "cases" / case
            case_dir.mkdir(parents=True, exist_ok=True)
            done = case_dir / "complete.json"
            records_file = case_dir / "per_image.csv"
            if done.exists():
                saved = json.loads(done.read_text())
                if saved.get("protocol_id") != canonical_id(protocol) or saved.get("csv_sha") != full.sha(records_file):
                    raise ValueError("Completed case identity mismatch")
                with records_file.open() as handle:
                    records = list(csv.DictReader(handle))
                if len(records) != len(items) or {r["image"] for r in records} != set(testfp):
                    raise ValueError("Incomplete case rows")
                records = [{k: (v if k in ("image","case") else float(v) if v else None) for k,v in r.items()} for r in records]
                rows.extend(records)
                means.append(saved["mean"])
                print("CASE ALREADY COMPLETE", case, flush=True)
                continue
            images = case_dir / "Images"
            if "visual" in a.metrics:
                images.mkdir(exist_ok=True)
            records = []
            for key, p, q in items:
                x, y = full.pair_read(p,q)
                def once():
                    if case=="retinexnet-3c":
                        return native(x[None])[2][0], None
                    outs = model(*native.tensor_inputs(x[None], a.device), CASES[case])
                    return outs["enhanced"], outs
                if "performance" in a.metrics:
                    once()
                    warm_sync(a.device)
                begin = time.perf_counter()
                value, detail = once()
                warm_sync(a.device)
                ms = 1000*(time.perf_counter()-begin)
                if detail is not None:
                    value = as_array(value)[0]
                row = {"image":key, "case":case}
                if "psnr" in a.metrics:
                    mse = float(np.mean((value-y)**2))
                    row["psnr_db"] = -10*math.log10(mse) if mse>0 else None
                if "ssim" in a.metrics:
                    row["ssim"] = float(structural_similarity(value, y, channel_axis=-1, data_range=1.))
                if "lpips" in a.metrics:
                    row["lpips"] = float(perceptual(as_tensor(value[None],a.device)*2-1,as_tensor(y[None],a.device)*2-1).item())
                if "noise" in a.metrics:
                    row["noise_proxy_pct"] = full.noise(value, full.flat_mask(x))
                if "performance" in a.metrics:
                    row["pipeline_ms"] = ms
                records.append(row)
                if "visual" in a.metrics:
                    Image.fromarray((value.clip(0,1)*255).astype(np.uint8)).save(images/(key+".png"))
                    # Save the requested illustrative board's intermediate maps.
                    if key=="741_uhd_ll" and detail is not None:
                        for name in ("R","L","T","D","strength","L_t","base","residual","hf"):
                            z=as_array(detail[name])[0]
                            if name in ("T","residual","hf"): z=.5+z/2 if name=="T" else .5+4*z
                            if name in ("L_t","strength"): z=z/(1+a.lambda_max)
                            z=(z.clip(0,1)*255).astype(np.uint8)
                            Image.fromarray(z[...,0] if z.shape[-1]==1 else z).save(case_dir/("741_"+name+".png"))
                print("test", case, key, flush=True)
            temp=records_file.with_suffix(".partial")
            with temp.open("w", newline="") as handle:
                w=csv.DictWriter(handle,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
            temp.replace(records_file)
            mean = {"case":case,"images":len(records)}
            for metric in records[0]:
                if metric in ("image","case"):continue
                vals=[r[metric] for r in records if r[metric] is not None]
                mean[metric]=sum(vals)/len(vals) if vals else None
            if "pipeline_ms" in mean:mean["fps"]=1000/mean["pipeline_ms"]
            switches=CASES[case]
            mean["additional_trainable_params"]=sum(p.numel() for name,on in zip(STAGES,switches or (False,False,False)) if on for p in getattr(model,name).parameters())
            if hasattr(native,"parameter_counts"):
                counts=native.parameter_counts()
                mean["total_parameters"]=counts["DecomNet"]+(counts["RelightNet"] if case=="retinexnet-3c" else mean["additional_trainable_params"])
            atomic_json(done,dict(protocol_id=canonical_id(protocol),csv_sha=full.sha(records_file),mean=mean))
            rows.extend(records)
            means.append(mean)
            print("CASE COMPLETE", case, json.dumps(mean), flush=True)
    # Assemble sheets from actual case PNGs only after all requested tests.
    if "visual" in a.metrics:
        for key,p,q in items:
            x,y=full.pair_read(p,q)
            predictions=[full.load(partial/"cases"/case/"Images"/(key+".png")) for case in a.cases]
            figure(visual_dir/(key+".png"),[x,*predictions,y],["Low",*a.cases,"Normal"])
    with (partial/"per_image.csv").open("w", newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (partial/"mean_metrics.csv").open("w", newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
    for baseline_name,filename in (("decom-only","mean_improvement.csv"),("retinexnet-3c","mean_improvement_vs_retinexnet_3c.csv")):
        gains=[]
        baseline=next((r for r in means if r["case"]==baseline_name),None)
        if baseline:
            for row in means:
                if row is baseline: continue
                for metric in row:
                    if metric in ("case","images") or row[metric] is None or baseline[metric] is None: continue
                    direction=1 if metric in ("psnr_db","ssim","fps") else -1
                    delta=direction*(row[metric]-baseline[metric])
                    gains.append(dict(case=row["case"],metric=metric,baseline=baseline[metric],value=row[metric],
                                      improvement=delta,improvement_pct=100*delta/baseline[metric] if baseline[metric] else None,n=row["images"]))
        if gains:
            with (partial/filename).open("w",newline="") as handle:
                w=csv.DictWriter(handle,fieldnames=list(gains[0]));w.writeheader();w.writerows(gains)
    atomic_json(partial/"complete.json", {"protocol":protocol,"means":means})
    partial.rename(out)
    print("TEST COMPLETE", out, json.dumps(means, indent=2), flush=True)
    return out


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","frozen-model","upstream-cache","model-dir","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--train",nargs="*",choices=STAGES,default=[])
    p.add_argument("--test",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--cases",nargs="+",choices=tuple(CASES),default=["full","tapetum","rgb-only","spatial-only","decom-only","retinexnet-3c"])
    p.add_argument("--metrics",nargs="+",choices=METRICS,default=list(METRICS))
    for stage in STAGES:
        p.add_argument("--"+stage+"-losses",default=json.dumps(DEFAULT_LOSSES[stage]))
    for key,d in (("epochs",120),("batch",16),("crop",48),("base",128),("residual-width",32),("pool",15),("window",3),("seed",42)):
        p.add_argument("--"+key,type=int,default=d)
    for key,d in (("lr",.001),("val-ratio",.1),("lambda-max",1.35),("fixed-gain",1.),("wiener-strength",1.)):
        p.add_argument("--"+key,type=float,default=d)
    p.add_argument("--no-dark-gate",action="store_true")
    p.add_argument("--refiner-inputs",choices=INPUT_OPTIONS,nargs="*",default=["low","structure"])
    p.add_argument("--device",default="cuda")
    a=p.parse_args(argv)
    if not(a.train or a.test or a.smoke):
        raise ValueError("Choose train, test or smoke")
    if any(len(set(x))!=len(x) for x in (a.train,a.cases,a.metrics)):
        raise ValueError("Duplicate stage, case or metric")
    if a.epochs<1 or a.batch<1 or a.crop<16 or not math.isfinite(a.lr) or a.lr<=0 or not 0<a.val_ratio<.5:
        raise ValueError("Invalid training settings")
    a.losses={s:validate_weights(s,json.loads(getattr(a,s+"_losses"))) for s in STAGES}
    return a


def main(argv=None):
    a=parse_args(argv)
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("GPU was requested but not available")
    items=full.pairs(a.dataset,"Train")
    tr,va=partitions(items,a.seed,a.val_ratio)
    trainfp=full.fingerprint(items)
    identity=checkpoint_identity(a.frozen_model,trainfp)
    common=dict(frozen=identity, architecture=settings(a), training=full.fingerprint(tr), validation=full.fingerprint(va),
                epochs=a.epochs,batch=a.batch,crop=a.crop,lr=a.lr,seed=a.seed,source_hashes=hashes())
    a.model_dir.mkdir(parents=True,exist_ok=True)
    a.output.mkdir(parents=True,exist_ok=True)
    native=NativeDecomposition(identity,a.upstream_cache,a.seed)
    try:
        torch.manual_seed(a.seed)
        model=Pipeline(**settings(a)).to(a.device)
        if a.smoke:
            xx, yy=next(full.batches(tr,a.batch,a.crop,a.seed,0))
            inputs=native.tensor_inputs(xx,a.device)
            for stage,switches in (("rgb",(True,False,False)),("spatial",(True,True,False)),("refine",(True,True,True))):
                selected=model.select_trainable(stage)
                perceptual=get_lpips(a.device) if "lpips" in a.losses[stage] else None
                loss,_=objective(model(*inputs,switches),inputs[0],as_tensor(yy,a.device),a.losses[stage],perceptual)
                loss.backward()
                if not any(p.grad is not None and torch.isfinite(p.grad).all() for p in selected):
                    raise RuntimeError("Smoke backward failed: "+stage)
                model.zero_grad(set_to_none=True)
                print("REAL CHECKPOINT SMOKE PASSED", stage, float(loss.detach()), flush=True)
        checkpoints={}
        wanted=set(a.train)
        if a.test:
            for case in a.cases:
                if CASES[case]:wanted.update(s for s,on in zip(STAGES,CASES[case]) if on)
        # Any later component is trained against fixed, verified preceding components.
        needed=set()
        for stage in wanted:needed.update(STAGES[:STAGES.index(stage)+1])
        for stage in STAGES:
            if stage not in needed:continue
            upstream={s:checkpoints[s] for s in STAGES[:STAGES.index(stage)]}
            folder,proto=checkpoint_path(a.model_dir,stage,common,a.losses[stage],upstream)
            print("CHECKPOINT",stage,folder,flush=True)
            if stage in a.train:train_stage(a,stage,model,native,folder,proto,tr,va,a.losses[stage])
            state,sha=verify_checkpoint(folder,proto)
            getattr(model,stage).load_state_dict(state["model"],strict=True)
            checkpoints[stage]=sha
            model.select_trainable(None)
        if a.test:
            te=full.pairs(a.dataset,"Test")
            testfp=full.fingerprint(te)
            if {tuple(v) for v in trainfp.values()} & {tuple(v) for v in testfp.values()}:
                raise ValueError("Train/Test byte-identical paired samples overlap")
            evaluate(a,model,native,te,checkpoints,common)
    finally:
        native.close()


if __name__=="__main__":
    main()
