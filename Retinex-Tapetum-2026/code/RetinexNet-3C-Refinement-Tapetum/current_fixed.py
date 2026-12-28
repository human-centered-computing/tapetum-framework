"""5.3 current positive-only, frozen native 3C and Wiener refiner protocol."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

from standalone import verify_sources, digest

HERE = Path(__file__).resolve().parent
CURRENT = HERE / "Current"
CURRENT_MANIFEST = "5d1c2c0e1bfa152b7c48123ccb6e05e073afeca6ee3eb2d87f2de803b5c38c3b"
ARCH = "staged-positive-only-v1"
MODES = ("rgb", "spatial", "both")
FULL = ("psnr", "ssim", "lpips")
BLIND = ("niqe", "brisque", "pi", "loe")
NOISE = ("reflectance-noise", "illumination-noise", "relit-noise", "enhanced-noise")
METRICS = FULL + BLIND + NOISE + ("performance", "visual")


def verify_current():
    p = CURRENT / "manifest.json"
    if digest(p) != CURRENT_MANIFEST:
        raise ValueError("Current source manifest differs")
    for name, expected in json.loads(p.read_text()).items():
        target = CURRENT / name
        if CURRENT.resolve() not in target.resolve().parents or digest(target) != expected:
            raise ValueError("Current bundled source differs: " + name)


def load_module(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime():
    """Import verified byte-exact current sources and established stage helpers."""
    engine = verify_sources()
    verify_current()
    sys.dont_write_bytecode = True
    s = load_module("swap_stable", engine)
    # The imported historical Wiener guide and loss bytes exactly match current.
    w = load_module("current_wiener", CURRENT / "RetinexNet-3C-Refinement/wiener_workflow.py")
    ev = load_module("current_eval", CURRENT / "evaluate.py")
    return s, w, ev


def identity_bytes(x):
    """A relocated prefix is allowed; protocol and all shard hashes must agree."""
    return {"protocol": x["protocol"], "files": {k: v["hashes"] for k, v in x["files"].items()}}


def validated_checkpoint(a, w):
    import torch
    done = json.loads((a.refiner / "complete.json").read_text())
    proto = done["protocol"]
    if done["mode"] != "wiener-hf" or done["best_sha"] != digest(a.refiner / "best.pt"):
        raise ValueError("Refiner checkpoint integrity failed")
    if (proto["source_sha"] != digest(CURRENT / "RetinexNet-3C-Refinement/wiener_workflow.py") or
            proto["guide_sha"] != digest(CURRENT / "RetinexNet-3C-Refinement/wiener_residual.py") or
            proto["loss"]["loss_sha"] != digest(CURRENT / "RetinexNet-3C-Refinement-Tapetum/Common/Reference/losses.py")):
        raise ValueError("Current refiner source provenance differs")
    selected = proto["selected_inputs"]
    if (proto["input_channels"] != 22 or len(set(selected)) != len(selected) or
            set(selected) - set(w.INPUT_OPTIONS)):
        raise ValueError("Expected explicit 22-channel 5.2 refiner inputs")
    items = w.full.pairs(a.dataset, "Train")
    fp = w.full.fingerprint(items)
    identity = w.checkpoint_identity(a.frozen, fp)
    if identity_bytes(identity) != identity_bytes(proto["frozen"]):
        raise ValueError("Frozen 3C checkpoint provenance differs")
    tr, va = w.partitions(items, proto["seed"], .1)
    if w.full.fingerprint(tr) != proto["train"] or w.full.fingerprint(va) != proto["validation"]:
        raise ValueError("Refinement training split differs")
    if (a.seed, a.crop, a.batch) != (proto["seed"], proto["crop"], proto["batch"]):
        raise ValueError("Crop, batch and seed must match the frozen 5.2 experiment")
    test = w.full.pairs(a.dataset, "Test")
    if {tuple(v) for v in fp.values()} & {tuple(v) for v in w.full.fingerprint(test).values()}:
        raise ValueError("Train/Test overlap")
    state = torch.load(a.refiner / "best.pt", map_location="cpu", weights_only=True)
    if state["protocol"] != proto or state["mode"] != "wiener-hf":
        raise ValueError("Refiner checkpoint contents differ")
    return identity, proto, state["model"], tr, va, test


def make_positive(s, w, proto, mode, device, seed, width, lambda_max, headroom=False):
    import torch
    from model import TapetumAttention, rgb_to_luminance
    from tapetum_pipeline import Pipeline

    class PositivePipeline(Pipeline):
        def __init__(self):
            super().__init__(base=width, lambda_max=lambda_max, fixed_gain=1.,
                residual_width=proto["width"], refiner_inputs=tuple(proto["selected_inputs"]),
                pool=proto["pool"], window=proto["window"], wiener_strength=proto["strength"])
            self.rgb = TapetumAttention(in_ch=7, base=width)
            self.refine = w.ResidualRefiner(proto["width"], aux_channels=18)

        def forward(self, x, R, L, switches):
            rgb, spatial, _ = switches
            D = (1 - rgb_to_luminance(L)).clamp(0, 1)
            T = self.rgb(torch.cat([x, L, D], 1)) if rgb else torch.ones_like(L)
            if headroom:
                # Each RGB channel has an independent remaining illumination budget.
                # D remains the original one-channel network input; only the
                # multiplicative gate is replaced, so the branch widths are unchanged.
                budget = (1 - L).clamp(0, 1)
                strength = self.spatial.net(torch.cat([L, D], 1)) if spatial else torch.ones_like(L)
                gated = budget * strength
                if rgb and not spatial:
                    # RGB-only ablation: no multiplicative darkness or spatial gate.
                    gated = torch.ones_like(L)
                    increment = T
                    Lt = (L + increment).clamp(0, 1)
                else:
                    increment = gated * T if spatial else torch.zeros_like(L)
                    Lt = L + increment
            else:
                strength = (self.lambda_max * self.spatial.net(torch.cat([L, D], 1))
                            if spatial else torch.full_like(L, self.fixed_gain))
                Lt = L * (1 + D * strength * T)
            base = R * Lt
            return dict(raw=base, enhanced=base.clamp(0, 1), base=base, T=T, D=D,
                        strength=strength, L_t=Lt, R=R, L=L, residual=torch.zeros_like(base),
                        hf=torch.zeros_like(D), **(dict(headroom=budget, gated=gated, increment=increment) if headroom else {}))

    torch.manual_seed(seed)
    model = PositivePipeline().to(device)
    for head in (model.rgb.fuse[-1], model.spatial.net[-2]):
        torch.nn.init.normal_(head.weight, std=.001)
        torch.nn.init.zeros_(head.bias)
    return model


class FrozenDecom:
    """Restore ONLY DecomNet; preserve validated graph and no Relight inference."""
    def __init__(self, w, identity, seed):
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        import tensorflow.compat.v1 as tf
        tf.disable_v2_behavior()
        self.m, self.session = w.full.graph_model(
            (CURRENT / "RetinexNet/model.py").read_bytes(), 3, seed, tf)
        self.m.saver_Decom.restore(self.session, identity["files"]["Decom"]["prefix"])

    def decom(self, x):
        import numpy as np
        r, l = self.session.run([self.m.output_R_low, self.m.output_I_low], {self.m.input_low: x})
        if any(v.shape != x.shape or not np.isfinite(v).all() for v in (r, l)):
            raise ValueError("Invalid frozen 3C decomposition")
        return r, l

    def close(self):
        self.session.close()


def cache_training(a, s, w, items, identity):
    import numpy as np
    from PIL import Image
    import shutil
    fp = w.full.fingerprint(items)
    uid = s.canonical_id({"native": identity_bytes(identity), "train": fp, "arch": ARCH})
    folder = a.cache / uid[:16]
    folder.mkdir(parents=True, exist_ok=True)
    dims = []
    for k, p, q in items:
        with Image.open(p) as im:
            width, height = im.size
        dims.append((k, p, q, height, width))
    missing = sum(h * width * 24 for k, p, q, h, width in dims
                  if not all((folder / k / (n + ".npy")).is_file() for n in ("R", "L")))
    if missing > shutil.disk_usage(folder).free * .9:
        raise RuntimeError("R/L önbelleği için yeterli disk alanı yok")
    native = None
    try:
        for i, (k, p, q, height, width) in enumerate(dims, 1):
            sub = folder / k
            sub.mkdir(exist_ok=True)
            paths = [sub / (name + ".npy") for name in ("R", "L")]
            if all(p.is_file() for p in paths):
                for path in paths:
                    s.check_array(np.load(path, mmap_mode="r", allow_pickle=False), (height, width, 3))
            else:
                if native is None:
                    native = FrozenDecom(w, identity, a.seed)
                x, _ = w.full.pair_read(p, q)
                r, l = native.decom(x[None])
                for path, val in zip(paths, (r[0], l[0])):
                    s.array_save(path, val)
            if i == 1 or i % 25 == 0 or i == len(dims):
                s.progress("R/L önbelleği", f"{i}/{len(dims)} çift")
    finally:
        if native is not None:
            native.close()
    return folder


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(a, s, w, ev, model, items, identity, proto, mode, protocol, checkpoint_sha):
    import numpy as np
    import torch
    from types import SimpleNamespace
    out = a.output / mode
    if out.exists():
        raise FileExistsError("Sonuç zaten var; farklı çıktı klasörü seçin: " + str(out))
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=False)
    if mode == "baseline":
        native = w.Frozen(identity, CURRENT / "RetinexNet/model.py", a.seed)
    else:
        native = FrozenDecom(w, identity, a.seed)
    opts = SimpleNamespace(device=a.device, inputs=proto["selected_inputs"], pool=proto["pool"],
                           window=proto["window"], strength=proto["strength"])
    engine = ev.MetricEngine([k for k in a.metrics if k in FULL + BLIND], a.device)
    params = {"DecomNet": sum(int(np.prod(v.shape.as_list())) for v in native.m.var_Decom),
              "Refinement": sum(p.numel() for p in model.refine.parameters())}
    if mode == "baseline":
        params["RelightNet"] = sum(int(np.prod(v.shape.as_list())) for v in native.m.var_Relight)
    else:
        params.update({name: sum(p.numel() for p in getattr(model, name).parameters())
                       for name, active in zip(("rgb", "spatial"), s.CASES[mode][:2]) if active})
    rows, receipts = [], []
    def infer(x):
        if mode == "baseline":
            r, l, b, lt = native(x[None])
            aux, base, hf, *_ = w.make_inputs(x[None], lambda _: (r, l, b, lt), opts, "wiener-hf")
            z, delta = model.refine(aux, base, hf)
            return dict(Reflectance=r[0], Illumination=l[0], RelitIllumination=lt[0], Base=b[0],
                        Enhanced=w.as_array(z)[0], Residual=w.as_array(delta)[0])
        r, l = native.decom(x[None])
        xx, rr, ll = [w.as_tensor(z, a.device) for z in (x[None], r, l)]
        v = s.predict(model, mode, xx, rr, ll)
        return {name: w.as_array(v[key])[0] for name, key in
            (("Reflectance","R"),("Illumination","L"),("RelitIllumination","L_t"),
             ("Base","base"),("Enhanced","enhanced"),("Residual","residual"),
             ("TapetumRGB","T"),("Darkness","D"),("SpatialStrength","strength"))}
    try:
        with torch.no_grad():
            for i, (key, p, q) in enumerate(items, 1):
                x, y = w.full.pair_read(p, q)
                infer(x); s.warm_sync(a.device)
                t = time.perf_counter()
                values = infer(x); s.warm_sync(a.device)
                ms = (time.perf_counter() - t) * 1000
                if not all(np.isfinite(v).all() for v in values.values()):
                    raise ValueError("Nonfinite output")
                target = tmp / "Images" / key
                target.mkdir(parents=True)
                values = {"Input": x, **values, "Normal": y}
                for name, v in values.items():
                    w.save_map(target, name, v, name == "Residual")
                scores = engine.score(ev.rgb(target/"Enhanced.png"), ev.rgb(target/"Input.png"), ev.rgb(target/"Normal.png"))
                if set(a.metrics) & set(NOISE):
                    mask = w.full.flat_mask(x)
                    for metric, name in zip(NOISE, ("Reflectance","Illumination","RelitIllumination","Enhanced")):
                        if metric in a.metrics:
                            scores[metric] = w.full.noise(np.clip(values[name], 0, 1), mask)
                if "performance" in a.metrics:
                    scores["inference_ms"] = ms
                rows.append({"image": key, **scores})
                receipts.append({"image": key, "low_sha256": digest(p), "normal_sha256": digest(q),
                                 "enhanced_sha256": digest(target/"Enhanced.png")})
                if "visual" in a.metrics:
                    (tmp/"Visuals").mkdir(exist_ok=True)
                    ev.montage(tmp/"Visuals"/(key+".png"), [(k,target/(k+".png")) for k in
                        ("Input","Reflectance","Illumination","RelitIllumination","Base","Enhanced","Normal")])
                s.progress("Test", f"{mode}: {i}/{len(items)} — {key}")
    finally:
        native.close()
    summary = {"images": len(rows), **{k: statistics.mean(r[k] for r in rows) for k in rows[0] if k != "image"}}
    if "performance" in a.metrics:
        summary.update(parameters=sum(params.values()), FPS=1000/summary["inference_ms"])
    write_csv(tmp/"per_image.csv", rows); write_csv(tmp/"summary.csv", [summary])
    w.atomic_json(tmp/"protocol.json", {"architecture": ARCH, "mode": mode, "metrics": list(a.metrics),
        "paired": True, "model_training": protocol, "checkpoint_sha": checkpoint_sha,
        "refiner_sha": digest(a.refiner/"best.pt"), "frozen": identity_bytes(identity),
        "test": receipts, "metric_source_sha": digest(CURRENT/"evaluate.py"),
        "metric_convention": "RGB 8-bit exports; common input noise mask; no target in inference",
        "timing_protocol": "One warmup, full DecomNet+enhancement+Wiener forward, batch 1; CUDA synchronized; includes tensor conversion, excludes file IO",
        "parameter_breakdown": params, "packages": {k:ev.version(k) for k in ("tensorflow","torch","lpips","pyiqa","scikit-image","numpy")}})
    w.atomic_json(tmp/"complete.json", summary)
    tmp.rename(out)
    return summary


def compare(output):
    """Only compare current protocol records with exact same input and weights."""
    output = Path(output)
    names = ("baseline", *MODES)
    records = [json.loads((output/n/"protocol.json").read_text()) for n in names]
    def shared(r):
        return (r["architecture"], r["metrics"], r["refiner_sha"], r["frozen"], r["metric_source_sha"],
                [{k:x[k] for k in ("image","low_sha256","normal_sha256")} for x in r["test"]])
    if any(r["mode"] != n or shared(r) != shared(records[0]) for n,r in zip(names,records)):
        raise ValueError("Comparable test inputs, checkpoint weights, or metrics differ")
    values = [json.loads((output/n/"complete.json").read_text()) for n in names]
    rows = [{"model":n, **v} for n,v in zip(names,values)]
    dest = output/"Comparison"
    dest.mkdir(exist_ok=False)
    write_csv(dest/"summary.csv", rows)
    gains = []
    for name,row in zip(names[1:],values[1:]):
        for k,v in values[0].items():
            if k not in row or k == "images" or not v:
                continue
            sign = 1 if k in ("psnr","ssim","FPS") else -1
            gains.append({"model":name,"metric":k,"baseline":v,"value":row[k],
                          "improvement_pct":100*sign*(row[k]-v)/v})
    if gains:
        write_csv(dest/"improvement_vs_baseline.csv", gains)
    (dest/"complete.json").write_text(json.dumps(rows,indent=2))
    print(rows, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES+("baseline",))
    for flag in ("train","test","compare","verify-only"):
        p.add_argument("--"+flag, action="store_true")
    for name in ("dataset","frozen","refiner","cache","models","output"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--epochs",type=int,default=100); p.add_argument("--batch",type=int,default=16)
    p.add_argument("--crop",type=int,default=96);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--width",type=int,default=64);p.add_argument("--lambda-max",type=float,default=1.35)
    p.add_argument("--lr",type=float,default=.0001)
    p.add_argument("--losses",help="JSON weights; default established per-branch losses")
    p.add_argument("--metrics",nargs="+",choices=METRICS,default=list(FULL+BLIND+NOISE+("visual",)))
    a = p.parse_args(argv)
    verify_current(); verify_sources()
    if a.verify_only:
        print("Current and historical source bundles verified");return
    if a.compare:
        if a.train or a.test or a.output is None:
            p.error("--compare needs --output only")
        compare(a.output);return
    if not (a.train or a.test) or any(getattr(a,k) is None for k in ("mode","dataset","frozen","refiner","cache","models","output")):
        p.error("Explicit mode, dataset, frozen, refiner, cache, models and output paths are required")
    if a.mode == "baseline" and a.train:
        p.error("Baseline uses already trained refiner; test only")
    if min(a.epochs,a.batch,a.crop,a.width)<1 or a.crop<12 or not math.isfinite(a.lr) or a.lr<=0 or not math.isfinite(a.lambda_max) or a.lambda_max<1:
        p.error("Invalid training settings")
    sources = [a.dataset.resolve(),a.frozen.resolve(),a.refiner.resolve(),CURRENT.resolve(),(HERE/"Standalone").resolve()]
    for target in (a.cache,a.models,a.output):
        if any(target.resolve()==s or s in target.resolve().parents for s in sources):
            p.error("Output/cache/model paths must be separate from source artifacts")
    s,w,ev=runtime()
    import torch
    a.device="cuda" if torch.cuda.is_available() else "cpu"
    identity,proto,refstate,tr,va,test=validated_checkpoint(a,w)
    model=make_positive(s,w,proto,a.mode,a.device,a.seed,a.width,a.lambda_max)
    model.refine.load_state_dict(refstate,strict=True);s.freeze(model.refine,False)
    weights = ({**(s.DEFAULT_LOSSES["rgb"] if a.mode in ("rgb","both") else {}),
                **(s.DEFAULT_LOSSES["spatial"] if a.mode in ("spatial","both") else {})}
               if a.losses is None else json.loads(a.losses))
    if a.mode!="baseline":
        if not weights or set(weights)-set(s.DEFAULT_LOSSES["rgb"])-set(s.DEFAULT_LOSSES["spatial"]) or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in weights.values()):
            raise ValueError("Invalid selected loss weights")
    protocol=dict(architecture=ARCH,mode=a.mode,refine_sha=digest(a.refiner/"best.pt"),
                  native=identity_bytes(identity),train=proto["train"],validation=proto["validation"],
                  refiner_protocol=proto,epochs=a.epochs,lr=a.lr,crop=a.crop,batch=a.batch,seed=a.seed,
                  width=a.width,lambda_max=a.lambda_max,losses=weights,source=digest(Path(__file__)),
                  training_cache="frozen full-image R/L; random crops",refine="fixed 5.2; all selected inputs; pre-clamp output loss",
                  gradient_clip=1.0)
    folder=a.models/(a.mode+"__"+s.canonical_id(protocol)[:16])
    if a.train:
        if not (folder/"complete.json").is_file():
            cache=cache_training(a,s,w,tr+va,identity)
            s.train(a,model,a.mode,cache,tr,va,protocol,folder,weights)
        else:
            print("Existing completed checkpoint preserved",flush=True)
    if a.test:
        ck = digest(a.refiner/"best.pt") if a.mode=="baseline" else s.load_best(model,a.mode,protocol,folder)
        evaluate(a,s,w,ev,model,test,identity,proto,a.mode,protocol,ck)


if __name__ == "__main__":
    main()
