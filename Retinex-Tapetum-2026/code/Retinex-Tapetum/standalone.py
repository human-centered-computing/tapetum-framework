"""Portable runner for the historical Retinex-Tapetum thesis model.

Uses only this folder and explicit dataset/output paths. The original training
loop, model, objective and profile modules are unchanged. The test runner
replaces historical hard-coded paths with explicit paths and uses the pinned
common evaluator on exported PNGs.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

HERE = Path(__file__).resolve().parent
ORIGIN = "682aa97988998a94ab1fa223bd5b1cea2d076a34"
METRIC_SOURCE = "c7cdef4a1ab0e470a675980b31d868dcb7a24aa6"
METRIC_SHA = "9b96a4c00db7519d968179529e7427c34b3f90a9d250e0ddd5920d54b628c023"
CORE = ("model.py", "losses.py", "config.py", "dataset.py", "train.py", "utils.py")
FULL = ("psnr", "ssim", "lpips")
BLIND = ("niqe", "brisque", "pi", "loe")
NOISE = ("reflectance-noise", "illumination-noise", "relit-noise", "enhanced-noise")
METRICS = FULL + BLIND + NOISE + ("performance", "visual")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def index(path):
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = {}
    for p in sorted(path.iterdir()):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            key = p.stem.casefold()
            if key in files:
                raise ValueError("Duplicate image stem: " + key)
            files[key] = p
    if not files:
        raise ValueError("No images in " + str(path))
    return files


def paired_paths(path, split, exact_names=False):
    low, normal = index(path / split / "Low"), index(path / split / "Normal")
    if low.keys() != normal.keys():
        raise ValueError(split + " Low/Normal image stems differ")
    if exact_names and any(low[k].name != normal[k].name for k in low):
        raise ValueError("Historical training requires exact paired filenames, including extensions")
    return [(k, low[k], normal[k]) for k in low]


def load_settings(args):
    # Set selection before import so only the selected historical profile is used.
    name, variant = args.profile, args.variant
    os.environ.update(RETINEX_DATA_NAME=name, RETINEX_DATA_VARIANT=variant,
                      RETINEX_PROFILE_DATA_NAME=name, RETINEX_PROFILE_DATA_VARIANT=variant,
                      RETINEX_TAPETUM_RESUME="0")
    # A portable run must not mirror its checkpoint implicitly to an inherited path.
    os.environ.pop("DRIVE_CKPT_MIRROR_DIR", None)
    import config as c
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    c.DEVICE = device
    c.DATA_ROOT = str(args.dataset.resolve())
    for split, role, attribute in (
        ("Train", "Low", "TRAIN_LOW_DIR"), ("Train", "Normal", "TRAIN_HIGH_DIR"),
        ("Val", "Low", "VAL_LOW_DIR"), ("Val", "Normal", "VAL_HIGH_DIR"),
        ("Test", "Low", "TEST_LOW_DIR"), ("Test", "Normal", "TEST_HIGH_DIR"),
    ):
        setattr(c, attribute, str(args.dataset.resolve() / split / role))
    return c


def train(args):
    c = load_settings(args)
    output = args.output.resolve()
    if output == args.dataset.resolve() or args.dataset.resolve() in output.parents:
        raise ValueError("Checkpoint output must be outside the input dataset.")
    train_pairs = paired_paths(args.dataset, "Train", exact_names=True)
    if len(train_pairs) < 2:
        raise ValueError("At least two paired Train images are required")
    c.CKPT_DIR = str(output)
    c.RUN_ROOT = str(output)
    c.RESUME_TRAINING = args.resume
    c.RESUME_CKPT_NAME = "last.pth"
    for flag, field in (("epochs", "EPOCHS"), ("batch_size", "BATCH_SIZE"),
                        ("crop", "CROP_SIZE"), ("base", "BASE_CHANNELS"),
                        ("workers", "NUM_WORKERS"), ("seed", "SEED")):
        value = getattr(args, flag)
        if value is not None:
            setattr(c, field, value)
    if min(c.EPOCHS, c.BATCH_SIZE, c.BASE_CHANNELS) < 1 or c.CROP_SIZE < 16 or c.NUM_WORKERS < 0:
        raise ValueError("Invalid training settings")
    if args.without_lpips:
        c.USE_LPIPS_LOSS = False
        c.W_LPIPS = 0.0
        print("EXPLICIT NON-THESIS OBJECTIVE: LPIPS disabled (smoke/ablation only).")
    if c.USE_LPIPS_LOSS:
        # The historical train.py installs lpips if missing. Portable mode requires
        # explicit package setup instead of installing anything during execution.
        import lpips  # noqa: F401
    protocol = dict(model="Retinex-Tapetum (historical thesis)",
                    origin=ORIGIN, sources={name: sha(HERE / name) for name in CORE},
                    adapter_sha=sha(HERE / "standalone.py"),
                    profile=[args.profile, args.variant],
                    active_profile=c.ACTIVE_PROFILE,
                    settings={name: getattr(c, name) for name in (
                        "EPOCHS", "BATCH_SIZE", "CROP_SIZE", "BASE_CHANNELS", "NUM_WORKERS", "SEED",
                        "USE_LPIPS_LOSS", "W_LPIPS", "LR", "MIN_LR", "VAL_RATIO", "SPLIT_SEED")},
                    dataset={key: [sha(a), sha(b)] for key, a, b in train_pairs})
    record = output / "portable-protocol.json"
    if args.resume:
        if not record.is_file() or json.loads(record.read_text()) != protocol or not (output / "last.pth").is_file():
            raise ValueError("Resume requires the exact portable protocol and last.pth; existing data preserved.")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(record, protocol)
    import train as legacy
    legacy.main()
    if not (output / "best.pth").is_file() or not (output / "last.pth").is_file():
        raise RuntimeError("Training did not produce both checkpoint files")
    write_json(output / "portable-complete.json", dict(protocol=protocol,
        best_sha256=sha(output / "best.pth"), last_sha256=sha(output / "last.pth")))


# Common relative luminance noise convention, copied from RetinexTapetum
# workflow.py revision 5c4c86db5533889de90a601a2d6f08d605462b64.
def flat_mask(x):
    import numpy as np
    from scipy.ndimage import gaussian_filter
    s=gaussian_filter(x.astype('float64'),sigma=(3,3,0))
    gy,gx=np.gradient(s,axis=(0,1));g=np.sqrt(np.mean(gx**2+gy**2,axis=2))/np.maximum(s.mean(axis=2),.05)
    e=np.ones(g.shape,bool);e[:7]=False;e[-7:]=False;e[:,:7]=False;e[:,-7:]=False
    if not e.any():raise ValueError('Noise needs >14px')
    return e&(g<=np.quantile(g[e],.2))


def noise(x,mask):
    import numpy as np
    from scipy.ndimage import uniform_filter
    y=x@np.array([.299,.587,.114],dtype=np.float32) if x.shape[-1]==3 else x[...,0]
    local=uniform_filter(y,15,mode='constant')
    return float(100*np.sqrt(np.mean(((y-local)/np.maximum(local,.05))[mask]**2)))


def test(args):
    if sha(HERE / "standard_evaluate.py") != METRIC_SHA:
        raise ValueError("Pinned evaluator hash differs")
    import numpy as np
    from PIL import Image
    import torch
    from torchvision.transforms import ToTensor, ToPILImage
    import standard_evaluate as ev
    from model import RetinexTapetum
    c = load_settings(args)
    metrics = tuple(dict.fromkeys(m for m in args.metrics if args.paired or m not in FULL))
    if not metrics:
        raise ValueError("Select applicable metrics")
    if c.COLOR_RESTORE:
        raise ValueError("Portable test uses the historical default COLOR_RESTORE=False.")
    weights = args.weights.resolve()
    if weights.is_dir():
        weights = weights / "best.pth"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output = args.output.resolve()
    if output.exists() or output == args.dataset.resolve() or args.dataset.resolve() in output.parents:
        raise FileExistsError("Choose a new result directory outside the input dataset")
    if args.paired:
        items = paired_paths(args.dataset, "Test")
    else:
        low = args.dataset / "Test" / "Low"
        if not low.is_dir():
            low = args.dataset / "Low" if (args.dataset / "Low").is_dir() else args.dataset
        items = [(k, p, None) for k, p in index(low).items()]
    checkpoint_hash = sha(weights)
    marker = weights.parent / "portable-complete.json"
    if marker.is_file() and weights.name == "best.pth":
        p = json.loads(marker.read_text())
        if p["best_sha256"] != checkpoint_hash:
            raise ValueError("Checkpoint SHA-256 differs")
        if p["protocol"]["sources"] != {name: sha(HERE / name) for name in CORE}:
            raise ValueError("Checkpoint training source differs")
        if p["protocol"]["profile"] != [args.profile, args.variant]:
            raise ValueError("Checkpoint historical profile differs")
    saved = torch.load(weights, map_location=c.DEVICE, weights_only=True)
    state = saved["model"]
    base_channels = int(state["decom_net.head.weight"].shape[0])
    model = RetinexTapetum(base=base_channels, lambda_init=c.LAMBDA_INIT, lambda_max=c.LAMBDA_MAX).to(c.DEVICE)
    model.load_state_dict(state, strict=True)
    model.eval()
    engine = ev.MetricEngine([m for m in metrics if m in FULL + BLIND], c.DEVICE)
    output.mkdir(parents=True, exist_ok=False)
    rows, receipts, timings = [], [], []
    tt, pil = ToTensor(), ToPILImage()
    def sync():
        if c.DEVICE == "cuda":
            torch.cuda.synchronize()
    def convert_tensor(value):
        return value.detach().cpu().squeeze(0).permute(1,2,0).numpy()
    with torch.inference_mode():
        for k, low_path, normal_path in items:
            with Image.open(low_path) as im:
                low_im = im.convert("RGB")
            if normal_path:
                with Image.open(normal_path) as im:
                    normal_im = im.convert("RGB")
                if normal_im.size != low_im.size:
                    raise ValueError("Pair shape differs: " + k)
            else:
                normal_im = None
            x = tt(low_im).unsqueeze(0).to(c.DEVICE)
            model(x); sync()
            start = time.perf_counter()
            result = model(x); sync()
            elapsed = (time.perf_counter() - start) * 1000
            timings.append(elapsed)
            target = output / "Images" / k
            target.mkdir(parents=True)
            low_im.save(target / "Input.png")
            if normal_im is not None:
                normal_im.save(target / "Normal.png")
            # Original test.py's exact default RGB export method.
            enhanced = pil(result["enhanced"].squeeze(0).cpu().clamp(0,1)).convert("RGB")
            enhanced.save(target / "Enhanced.png", format="PNG", optimize=False, compress_level=6)
            names = ["Input", "Enhanced"] + (["Normal"] if normal_im else [])
            if args.png:
                maps = {"Reflectance":"reflectance_low", "Illumination":"illumination_low",
                        "RelitIllumination":"illumination_t", "Base":"base_enhanced",
                        "RGBAttentionMap":"tapetum_attention", "DarknessPrior":"dark_prior",
                        "DarknessGatedSpatialAmplificationMap":"lambda_map",
                        "HighFrequency":"frequency_high", "Residual":"residual"}
                for name, key in maps.items():
                    value = result[key].squeeze(0).cpu()
                    if name == "DarknessGatedSpatialAmplificationMap":
                        value = value / c.LAMBDA_MAX
                    elif name == "HighFrequency":
                        value = .5 + value / 2
                    elif name == "Residual":
                        value = .5 + value / .16
                    pil(value.clamp(0,1)).save(target/(name+".png"))
                    names.append(name)
            e, low = ev.rgb(target/"Enhanced.png"), ev.rgb(target/"Input.png")
            normal = ev.rgb(target/"Normal.png") if normal_im else None
            row = {"image":k, **engine.score(e,low,normal)}
            if set(metrics) & set(NOISE):
                mask = flat_mask(low)
                for n,key in zip(NOISE,("reflectance_low","illumination_low","illumination_t","enhanced")):
                    if n in metrics:
                        row[n] = noise(np.clip(convert_tensor(result[key]),0,1),mask)
            if "performance" in metrics:
                row["inference_ms"] = elapsed
            rows.append(row)
            receipts.append(dict(image=k,low_sha256=sha(low_path),
                normal_sha256=sha(normal_path) if normal_path else None, enhanced_sha256=sha(target/"Enhanced.png")))
            if "visual" in metrics:
                (output/"Visuals").mkdir(exist_ok=True)
                ev.montage(output/"Visuals"/(k+".png"),[(n,target/(n+".png")) for n in names])
            print("Test:",k,flush=True)
    summary = {"images":len(rows),**{k:statistics.mean(r[k] for r in rows) for k in rows[0] if k!="image"}}
    if "performance" in metrics:
        summary.update(parameters=sum(p.numel() for p in model.parameters()), FPS=1000*len(timings)/sum(timings))
    for name, records in (("per_image.csv",rows),("summary.csv",[summary])):
        with (output/name).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    write_json(output/"protocol.json",dict(model="Retinex-Tapetum (historical thesis)", origin=ORIGIN,
        source={n:sha(HERE/n) for n in CORE},
        metric_source=METRIC_SOURCE,metric_sha256=METRIC_SHA,
        adapter_sha256=sha(HERE/"standalone.py"),checkpoint_sha256=checkpoint_hash,
        profile=[args.profile,args.variant],base=base_channels,lambda_max=c.LAMBDA_MAX,
        paired=args.paired,metrics=metrics,test=receipts,
        timing_protocol="warmup then full inference; batch=1; CUDA synchronized; no IO",
        metric_convention="RGB 8-bit exports; no normal reference used in model; relative luminance RMS noise proxy"))
    write_json(output/"complete.json",summary)


def main(argv=None):
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="action", required=True)
    t, q = sub.add_parser("train"), sub.add_parser("test")
    for parser in (t,q):
        parser.add_argument("--dataset", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--profile", default="LOL-v2")
        parser.add_argument("--variant", default=None)
        parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    for name in ("epochs","batch-size","crop","base","workers","seed"):
        t.add_argument("--"+name,type=int)
    t.add_argument("--resume",action="store_true")
    t.add_argument("--without-lpips",action="store_true",help="Explicit non-thesis ablation/smoke objective only")
    q.add_argument("--weights",type=Path,required=True)
    q.add_argument("--paired",action="store_true")
    q.add_argument("--metrics",nargs="+", choices=METRICS,default=["psnr","ssim","loe","performance","visual"])
    q.add_argument("--png",action="store_true",help="Save intermediate visual maps")
    args = root.parse_args(argv)
    if args.variant is None:
        args.variant = "Real_captured" if args.profile == "LOL-v2" else "None"
    (train if args.action=="train" else test)(args)


if __name__ == "__main__":
    main()
