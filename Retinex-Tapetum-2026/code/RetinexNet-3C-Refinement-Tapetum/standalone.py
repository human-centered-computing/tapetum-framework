"""RetinexNet-3C-Refinement-Tapetum: independent, verified local source runner.

This launcher preserves the original signed RGB/spatial ablation graph,
losses, checkpoint format and evaluation protocol. It never downloads
model source. Data and previously trained frozen checkpoints are explicit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "Standalone"
ENGINE = "Tests/8-Tapetum-Swap/swap_stable.py"
UPSTREAM = "upstream_model.py"
METRICS = ("psnr", "ssim", "lpips", "noise", "performance", "visual")
MODES = ("rgb", "spatial", "both")
MANIFEST_SHA256 = "b941a3ffb462f3e3c688cc40a0528358656998d46942e1aa36068da9580f9139"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources(bundle=BUNDLE):
    """Fail closed upon missing or mismatched packaged code; no network fallback."""
    bundle = Path(bundle).resolve()
    manifest = bundle / "sources.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("Modified standalone source manifest")
    entries = json.loads(manifest.read_text())
    if ENGINE not in entries or UPSTREAM not in entries or len(entries) != 12:
        raise ValueError("Unexpected standalone source manifest")
    for relative, row in entries.items():
        target = (bundle / relative).resolve()
        if bundle not in target.parents:
            raise ValueError("Invalid source path: " + relative)
        if not target.is_file() or digest(target) != row["sha256"]:
            raise ValueError("Missing or modified bundled source: " + relative)
    return bundle / ENGINE


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--train", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--compare", action="store_true",
                   help="Compare completed RGB, Spatial and RGB-Spatial results; reads no weights")
    for name in ("dataset", "frozen", "refiner", "native-test", "baseline",
                 "cache", "models", "output"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=.0001)
    p.add_argument("--losses", help="Explicit JSON loss weights, identical to the established 5.3 protocol")
    p.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    engine = verify_sources()
    if a.verify_only:
        print("RetinexNet-3C-Refinement-Tapetum: 12 bundled source files verified.")
        return
    if a.compare:
        if a.train or a.test:
            p.error("--compare is a separate read-only comparison operation")
        if a.baseline is None or a.output is None:
            p.error("--compare needs --baseline and --output")
        target = a.output.resolve()
        if target == BUNDLE.resolve() or BUNDLE.resolve() in target.parents:
            p.error("--output may not write into the verified source bundle")
        # The comparison only reads existing result metadata and writes a new
        # comparison. Import the verified local engine without a training run.
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(engine.parent))
        from swap_stable import comparison
        comparison(a)
        return
    if not (a.train or a.test):
        p.error("Select --train, --test or --compare")
    required = ("mode", "dataset", "frozen", "refiner", "native_test", "baseline",
                "cache", "models", "output", "losses")
    missing = [name for name in required if getattr(a, name) is None]
    if missing:
        p.error("Missing explicit inputs: " + ", ".join("--" + n.replace("_", "-") for n in missing))
    for name in ("cache", "models", "output"):
        target = getattr(a, name).resolve()
        if target == BUNDLE.resolve() or BUNDLE.resolve() in target.parents:
            p.error("--" + name + " may not write into the verified source bundle")
    for name in ("dataset", "frozen", "refiner", "native_test", "baseline"):
        source = getattr(a, name).resolve()
        for dst in ("cache", "models", "output"):
            target = getattr(a, dst).resolve()
            if target == source or source in target.parents:
                p.error("--" + dst + " must be separate from --" + name.replace("_", "-"))
    # Source provenance is fixed; upstream is bundled, never accepted from a
    # caller or fetched from a remote repository.
    command = [sys.executable, "-u", str(engine), "--mode", a.mode,
               "--upstream", str(BUNDLE / UPSTREAM)]
    for name in required[1:]:
        command += ["--" + name.replace("_", "-"), str(getattr(a, name))]
    command += ["--epochs", str(a.epochs), "--lr", str(a.lr),
                "--metrics", *a.metrics]
    for name in ("train", "test"):
        if getattr(a, name):
            command.append("--" + name)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
