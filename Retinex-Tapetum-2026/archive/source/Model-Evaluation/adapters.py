"""Model-specific launch registry for the common, input-only evaluation protocol.

This module does not fetch, install, train, or run a model at import time.
Original Default and Custom Comparison are distinct provenance modes.
The shared evaluator measures saved outputs; it never changes model architecture.
"""
# START — Changed by Murat Delen
# Title: Explicit model-specific settings and auditable launch plans
# Description: Separate each author's model settings from common result measurement.
# No old evaluation module existed. Historical model defaults are preserved below,
# with their provenance and with unsupported launches blocked rather than guessed.
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ORIGINAL = "Original Default"
CUSTOM = "Custom Comparison"
MODES = (ORIGINAL, CUSTOM)
PRIMARY_DATASETS = ("LOL-v1", "LOL-v2 / Real_captured", "LOL-v2 / Synthetic", "UHD-LL down4")
OLD_SOURCE = "TAPETUM/RetinexTapetum/retinextapetum_v1_all_models.py"
UPSTREAM_1C = "fdc15ebc179209d17c77371a825df351a5be3ff5"

# Unknown values are deliberately omitted, not inferred or silently borrowed.
MODEL_REGISTRY = {
    "RetinexNet": {
        "storage_name": "RetinexNet", "framework": "TensorFlow 1.x compatibility",
        "source": "https://github.com/weichen582/RetinexNet",
        "source_revision": UPSTREAM_1C,
        "original_settings": {"epochs_decom": 100, "epochs_relight": 100, "batch": 16, "crop": 48, "lr": .001},
        "original_settings_note": "Official repository training example; paper training differs. Inference uses the author graph and both author checkpoints.",
        "original_checkpoint": {"type": "tensorflow", "required": ["decom", "relight"], "source_path": "model/"},
        "custom_settings": {"epochs_decom": 120, "epochs_relight": 120, "batch": 16, "crop": 48, "lr": .001, "seed": 42, "save_every": 20},
        "custom_settings_source": "source/Retinex-3C/workflow.py, channel=1",
        "limitations": ["The common training wrapper requires paired Train and Test splits; it is not an exact replay of the paper's training optimizer and schedule."],
    },
    "KinD++": {
        "storage_name": "KinD_plus", "framework": "TensorFlow",
        "source": "https://github.com/zhangyhuaee/KinD_plus",
        "original_settings": {"inference_profile": "author_evaluate_script"},
        "original_settings_note": "Author paired LOL script uses reference-derived ratios. General evaluate.py uses a user-defined ratio. Reference-assisted results must not be pooled with blind metrics.",
        "original_checkpoint": {"type": "tensorflow", "required": ["decom", "adjust", "restore"], "url": "https://drive.google.com/file/d/1RuW6fgkDEQ6v9GMlcWgtWiGglew6jplO/view", "archive_sha256":"d78047145772c8b45d014eb9618c6769da521ca5181a461b7af5ec4dbcebdd3b", "archive_size":30900141},
        "custom_settings": {"epochs": 120, "seed": 42, "illumination_ratio": 5., "max_full_frame_pixels": 1000000, "tile_size": 512, "tile_overlap": 64},
        "custom_settings_source": OLD_SOURCE + ":19744",
        "limitations": ["Custom evaluation must use a fixed low-only ratio; the original reference-assisted LOL inference is a distinct protocol.", "New unified training launcher not validated."],
    },
    "URetinex-Net++": {
        "storage_name": "URetinex-Net-PLUS", "framework": "PyTorch",
        "source": "https://github.com/AndersonYong/URetinex-Net-PLUS",
        "original_settings": {"ratio": None},
        "original_settings_note": "Author default ratio=None uses the target high reference at inference; do not silently treat that as no-reference inference.",
        "original_checkpoint": {"type": "pytorch-multistage", "required": ["decom_low", "decom_high", "unfolding", "fusion"], "source_path": "pretrained_model/"},
        "custom_settings": {"decom_low_epochs": 120, "decom_high_epochs": 120, "unfolding_epochs": 120, "adjust_epochs": 120, "batch": 4, "crop": 48, "adjust_crop": 96, "eval_every": 10, "blind_ratio_mode": "auto", "ratio_percentile": .90, "ratio_target": .75, "ratio_min": 1., "ratio_max": 3., "ratio_sample_limit": 64},
        "custom_settings_source": OLD_SOURCE + ":15156",
        "limitations": ["Original target-assisted ratio must be flagged and excluded from the blind table.", "Custom blind ratio requires a validated low-only implementation and pinned multistage checkpoints."],
    },
    "RetinexFormer": {
        "storage_name": "RetinexFormer", "framework": "PyTorch/BasicSR",
        "source": "https://github.com/caiyuanhao1998/Retinexformer",
        "original_settings": {"gt_mean": False, "options_source": "dataset-specific Options YAML"},
        "original_settings_note": "Matching author YAML is mandatory. Do not convert author training iterations to common epochs.",
        "original_checkpoint": {"type": "pytorch", "required": ["weights"], "url": "https://huggingface.co/CaiYuanhao/Retinexformer", "profiles": {"LOL-v1":"LOL_v1.pth","LOL-v2 / Real_captured":"LOL_v2_real.pth","LOL-v2 / Synthetic":"LOL_v2_synthetic.pth"}},
        "custom_settings": {"epochs": 120, "batch": 4, "crop": 256, "num_workers": 2, "validate_every": 5, "amp": True},
        "custom_settings_source": OLD_SOURCE + ":18439",
        "limitations": ["Native model padding and its options remain model-specific. Ground-truth mean adjustment is not blind evaluation.", "Official and custom checkpoints must use the matching architecture options."],
    },
    "Zero-DCE": {
        "storage_name": "Zero-DCE", "framework": "PyTorch",
        "source": "https://github.com/Li-Chongyi/Zero-DCE",
        "original_settings": {"epochs": 200, "batch": 8, "image_size": 256, "lr": .0001, "weight_decay": .0001, "grad_clip": .1},
        "original_settings_note": "Official training defaults; native-size input at inference.",
        "original_checkpoint": {"type":"pytorch","required":["weights"],"source_path":"Zero-DCE_code/snapshots/Epoch99.pth"},
        "custom_settings": {"epochs": 200, "batch": 8, "image_size": 256, "num_workers": 2, "lr": .0001, "weight_decay": .0001, "grad_clip": .1},
        "custom_settings_source": OLD_SOURCE + ":22504",
        "limitations": ["Zero-reference losses must not access paired references for training. Historical custom and paper training profiles are not automatically equivalent."],
    },
    "RUAS": {
        "storage_name": "RUAS", "framework": "PyTorch",
        "source": "https://github.com/KarelZhang/RUAS",
        "original_settings": {"checkpoint_profile": "LOL", "output_index": -1},
        "original_settings_note": "Official checkpoints depend on dataset (LOL/UPE/dark). Original environment is old PyTorch; compatibility is not presumed.",
        "original_checkpoint": {"type":"pytorch","required":["weights"],"profiles":{"LOL-v1":"ckpt/lol.pt","UPE":"ckpt/upe.pt","dark":"ckpt/dark.pt"}},
        "custom_settings": {"steps": 800, "batch": 1, "crop": 256, "num_workers": 2, "save_every_steps": 50, "output_index": -1},
        "custom_settings_source": OLD_SOURCE + ":21081",
        "limitations": ["The official SmoothLoss expects batch size one. Zero-reference training uses low-light inputs only.", "Official dataset/architecture-specific output selection requires verification."],
    },
    "LIME": {
        "storage_name": "LIME", "framework": "Classical CPU optimization",
        "source": "https://sites.google.com/view/xjguo/lime",
        "custom_source": "https://github.com/pvnieo/Low-light-Image-Enhancement",
        "original_settings": {"lambda_":.15,"sigma":2,"gamma":.7,"solver":1,"strategy":3,"post":False},
        "original_settings_note": "Author MATLAB enhanceDemo.m exact default read from verified RAR. No checkpoint or training. MATLAB runtime required for protected .p solvers; Python reimplementation is not official MATLAB output.",
        "original_source_archive":{"url":"https://drive.google.com/file/d/0BwVzAzXoqrSXb3prWUV1YzBjZzg/view?resourcekey=0-VZXvwdwr7QbH3FoX10yPXg","sha256":"16683aac77742334427ef60be0ce5a280882186b1755a50bf139817d1c5b23ed","size_bytes":6921587,"entrypoint":"enhanceDemo.m","runtime":"MATLAB with protected .p code (not executable in Octave)" },
        "original_checkpoint": {"type":"none","required":[]},
        "custom_settings": {"gamma": .6, "lambda_": .15, "sigma": 3., "eps": .001, "dual": False},
        "custom_settings_source": OLD_SOURCE + ":23974",
        "limitations": ["Classical deterministic method without learned weights; no train action. CPU performance must not be ranked as if measured on the same GPU.", "Python reimplementation is labeled explicitly."],
    },
    "RetinexTapetum": {
        "storage_name": "RetinexTapetum", "framework": "PyTorch",
        "source": "https://github.com/human-centered-computing/tapetum-framework",
        "original_settings": {},
        "original_settings_note": "Proposed method; use the exact published/released profile if one is identified. Historical HPO checkpoints are not automatically equivalent to a single official checkpoint.",
        "original_checkpoint": {"type":"pytorch","required":["weights"]},
        "custom_settings": {"epochs": 120, "batch": 2, "crop": 256, "base": 128, "lr": .00046948014087030786, "min_lr": 2.12826357198832e-05, "lpips_weight": .08, "objective": "full", "variant": "full", "seed": 42, "lambda_max": 1.35, "historical_profile": True},
        "custom_settings_source": "TAPETUM/RetinexTapetum/config.py legacy test settings (lambda_max), source/config.py provisional training settings; only historical test is wired",
        "limitations": ["Historical .pth checkpoint must be used with historical TAPETUM/RetinexTapetum/model.py and its verified dataset/HPO lambda profile; not a new trainer checkpoint."],
    },
}

# Verified author code revisions (not necessarily the historical paper run revision).
SOURCE_PINS = {
    "RetinexNet": UPSTREAM_1C,
    "KinD++": "6e50ecdbf092420276bf4cf18f7343110b20e17f",
    "URetinex-Net++": "94926c252a1d077504b12160ef7fb66ea1c10476",
    "RetinexFormer": "3b985f9be3e5c0204fd83f559e4aea7b643237c1",
    "Zero-DCE": "e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd",
    "RUAS": "f621bb19ceffbe27b2d9625bb806bc7cc60aea7b",
    "LIME": "a5ce883268b97d1dac09b82cadc6668fb4db9bc2",
    "RetinexTapetum": "483646c3e12de56ce9bc3df1c1745a11b039d1f5",
}
for _name, _revision in SOURCE_PINS.items():
    MODEL_REGISTRY[_name]["source_revision"] = _revision

def prepare_checkout(model: str, destination, mode=ORIGINAL):
    """Explicitly fetch only the catalogued author revision, not a moving branch."""
    meta=MODEL_REGISTRY[model]
    revision=SOURCE_PINS.get(model)
    url=meta.get("custom_source",meta["source"]) if mode==CUSTOM else meta["source"]
    if not revision or (model=="LIME" and mode==ORIGINAL):
        raise ValueError("No pinned checkout configured for this implementation")
    dest=_absolute(destination)
    if dest.exists():
        _validate_checkout(dest,revision,url)
        return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["git","clone","--filter=blob:none","--no-checkout",url,str(dest)],check=True)
    if model=="RetinexTapetum":
        # Only the historical model module; it imports torch alone. No weights,
        # unrelated source branches or model blobs are checked out.
        subprocess.run(["git","-C",str(dest),"sparse-checkout","init","--no-cone"],check=True)
        subprocess.run(["git","-C",str(dest),"sparse-checkout","set","--no-cone","/TAPETUM/RetinexTapetum/model.py"],check=True)
    subprocess.run(["git","-C",str(dest),"checkout","--detach",revision],check=True)
    _validate_checkout(dest,revision,url)
    return dest

RETINEXFORMER_RELEASE = {
    "LOL-v1": ("LOL_v1.pth", "9b4810dc51322fab70be8658ee0ad1df64a54aa814497b7849767baa2ff32cd1", "RetinexFormer_LOL_v1.yml"),
    "LOL-v2 / Real_captured": ("LOL_v2_real.pth", "539bd16c4da6179e45616329f249c4672951b1045193428e1d042c50d4b65a0b", "RetinexFormer_LOL_v2_real.yml"),
    "LOL-v2 / Synthetic": ("LOL_v2_synthetic.pth", "2f793853c6b1ba0b4a3ff12b7b10f0f2c851eaefda1006437eb3f35229838c4a", "RetinexFormer_LOL_v2_synthetic.yml"),
}

# START — Changed by Murat Delen
# Title: Verify and prepare the author-released KinD++ checkpoint archive
# Description: The published author archive is external to the Git repository.
# Preserve its exact byte hash and validate every expected stage file without
# mixing custom weights, unpacking arbitrary files, or mutating pinned sources.
KIND_RELEASE_URL = "https://drive.google.com/open?id=1RuW6fgkDEQ6v9GMlcWgtWiGglew6jplO"
KIND_RELEASE_DOWNLOAD = "https://drive.usercontent.google.com/download?id=1RuW6fgkDEQ6v9GMlcWgtWiGglew6jplO&export=download&confirm=t"
KIND_RELEASE_SHA256 = "d78047145772c8b45d014eb9618c6769da521ca5181a461b7af5ec4dbcebdd3b"
KIND_RELEASE_SIZE = 30900141
KIND_RELEASE_FILES = {
    "checkpoint/decom_model/checkpoint": "dd1b025d2e155283f5e300ce95bf6d5b6bc0f7fe010db73daa6975eb896ab9cb",
    "checkpoint/decom_model/model.ckpt.data-00000-of-00001": "ca727ad95f4e8ef1878cb23707da1a230039306a9912e38dc94c9d4b76732c9f",
    "checkpoint/decom_model/model.ckpt.index": "d540179de4e8460467997d39c2ea18a7f7f0e874673f7a53a9eebc4fad4fd92c",
    "checkpoint/decom_model/model.ckpt.meta": "1f1df5a7b93a21ee6684b832b32f191af72314d811bdb404d55b3bc71b4695dc",
    "checkpoint/illu_model/checkpoint": "dd1b025d2e155283f5e300ce95bf6d5b6bc0f7fe010db73daa6975eb896ab9cb",
    "checkpoint/illu_model/model.ckpt.data-00000-of-00001": "6e485e5f34506809843b3f1d01d95c5b1722cd062e944b68e36a26130fc38ce1",
    "checkpoint/illu_model/model.ckpt.index": "ef0a2a775855d87575fd0b008d81c090a388b2eb09f7aa4d6edc65e7f85576d0",
    "checkpoint/illu_model/model.ckpt.meta": "ec4b930b0d7c77012dc059606354426b003b6a073211e2f977486e1fcd00e92d",
    "checkpoint/restoration_model/checkpoint": "3b671fce9716cac6826f468520a733b896e934bec494f790869fcba9c2cc8b35",
    "checkpoint/restoration_model/model.ckpt.data-00000-of-00001": "abe42004a52ad9227adc4b7871d9671eda923cc9375c3e4c3f4eb97eeb254370",
    "checkpoint/restoration_model/model.ckpt.index": "48770e774e96e9d47a1d5e856373a9be1dab91a745de1972a17c4328d19631b9",
    "checkpoint/restoration_model/model.ckpt.meta": "5c4b42f43fbba8ee8d7a9bd025d634c85c9c6f672bbdcf1012ff610c5aa518be",
}

def verify_kind_checkpoint(folder):
    """Return exact author checkpoint evidence from a folder (no downloads)."""
    folder=_absolute(folder)
    if folder is None or not folder.is_dir():raise ValueError("No KinD++ author checkpoint folder")
    expected={name.removeprefix("checkpoint/"):digest for name,digest in KIND_RELEASE_FILES.items()}
    actual={p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if actual!=set(expected):raise ValueError("KinD++ checkpoint file set differs from author release")
    evidence=[]
    for relative,digest in expected.items():
        path=folder/relative
        if path.is_symlink() or not _is_within(path.resolve(),folder):
            raise ValueError("KinD++ checkpoint path escapes extraction folder")
        record=_file_evidence(path)
        if record["sha256"]!=digest:raise ValueError("KinD++ author checkpoint hash differs: "+relative)
        evidence.append(record)
    return evidence

def prepare_kind_checkpoint(cache_dir, archive_path=None):
    """Explicitly get exact author weights; return separate verified checkpoint directory.

    If the public direct download fails, an exact copy of author checkpoint.zip
    can be passed as archive_path. No arbitrary archive format or member is unpacked.
    """
    import tempfile, zipfile, urllib.request, shutil
    cache=_absolute(cache_dir)
    cache.mkdir(parents=True,exist_ok=True)
    dest=cache/"checkpoint"
    if dest.exists():
        verify_kind_checkpoint(dest)
        return dest
    source=_absolute(archive_path)
    if source is None:
        source=cache/"checkpoint.zip"
        if not source.exists():
            with tempfile.NamedTemporaryFile(prefix="kind-",suffix=".partial",dir=cache,delete=False) as temporary:
                partial=Path(temporary.name)
            try:
                with urllib.request.urlopen(KIND_RELEASE_DOWNLOAD,timeout=120) as response,partial.open("wb") as out:
                    size=0
                    for block in iter(lambda:response.read(1024*1024),b""):
                        size+=len(block)
                        if size>KIND_RELEASE_SIZE:raise ValueError("KinD++ author archive exceeds expected size")
                        out.write(block)
                if partial.stat().st_size!=KIND_RELEASE_SIZE or _sha(partial)!=KIND_RELEASE_SHA256:
                    raise ValueError("KinD++ download is not exact author archive; provide original checkpoint.zip")
                if source.exists():raise FileExistsError(str(source))
                partial.replace(source)
            finally:partial.unlink(missing_ok=True)
    if not source.is_file() or source.stat().st_size!=KIND_RELEASE_SIZE or _sha(source)!=KIND_RELEASE_SHA256:
        raise ValueError("KinD++ author archive size or SHA-256 differs")
    with tempfile.TemporaryDirectory(prefix="kind-extract-",dir=cache) as tmp:
        work=Path(tmp)
        with zipfile.ZipFile(source) as archive:
            file_names=[member.filename for member in archive.infolist() if not member.is_dir()]
            if len(file_names)!=len(KIND_RELEASE_FILES) or set(file_names)!=set(KIND_RELEASE_FILES):
                raise ValueError("KinD++ archive members differ from expected author release")
            for name,digest in KIND_RELEASE_FILES.items():
                target=work/name
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(name) as src,target.open("xb") as out:
                    shutil.copyfileobj(src,out)
                if _sha(target)!=digest:raise ValueError("KinD++ extracted file hash differs: "+name)
        verify_kind_checkpoint(work/"checkpoint")
        if dest.exists():raise FileExistsError(str(dest))
        (work/"checkpoint").rename(dest)
    verify_kind_checkpoint(dest)
    return dest
# END — Changed by Murat Delen


def prepare_original_checkpoint(model, dataset, cache_dir):
    """Explicit author-release download, byte hash verified; no alternate fallback."""
    if model=="KinD++":
        return prepare_kind_checkpoint(cache_dir)
    if model!="RetinexFormer" or dataset not in RETINEXFORMER_RELEASE:
        raise ValueError("No external hash-verified automatic release mapping for this profile")
    import urllib.request
    filename,expected,_=RETINEXFORMER_RELEASE[dataset]
    cache=_absolute(cache_dir);cache.mkdir(parents=True,exist_ok=True);dest=cache/filename
    if dest.exists():
        if _sha(dest)!=expected:raise ValueError("Existing official checkpoint hash differs")
        return dest
    import tempfile
    fd,name=tempfile.mkstemp(prefix=filename+".",suffix=".partial",dir=cache)
    import os
    os.close(fd)
    tmp=Path(name)
    try:
        url="https://huggingface.co/CaiYuanhao/Retinexformer/resolve/main/"+filename
        with urllib.request.urlopen(url,timeout=120) as response,tmp.open("wb") as file:
            for block in iter(lambda:response.read(1024*1024),b""):file.write(block)
        if _sha(tmp)!=expected:raise ValueError("Downloaded official checkpoint hash differs")
        if dest.exists():raise FileExistsError(str(dest))
        tmp.replace(dest)
    finally:tmp.unlink(missing_ok=True)
    return dest

def _tracked(source, path):
    relative=path.resolve().relative_to(source.resolve()).as_posix()
    result=subprocess.run(["git","-C",str(source),"ls-files","--error-unmatch","--",relative],
                          capture_output=True,text=True)
    if result.returncode or result.stdout.strip()!=relative:
        raise ValueError("Released asset is not tracked in the pinned author checkout: "+str(path))

def _tf_prefix(folder):
    # TensorFlow checkpoint metadata can contain an absolute historical path.
    # Resolve only its basename inside the explicitly selected folder.
    state=folder/"checkpoint"
    if not state.is_file():raise FileNotFoundError(str(state))
    match=re.search(r'model_checkpoint_path:\s*"([^"]+)"',state.read_text())
    if not match:raise ValueError("Invalid TensorFlow pointer")
    name=Path(match.group(1).replace("\\","/")).name
    if not name or name in (".",".."):raise ValueError("Invalid TensorFlow prefix")
    prefix=folder/name
    artifacts=[state,Path(str(prefix)+".index")]
    artifacts.extend(sorted(folder.glob(name+".data-*")))
    if len(artifacts)<3:raise FileNotFoundError("TensorFlow data shards missing")
    if Path(str(prefix)+".meta").is_file():artifacts.append(Path(str(prefix)+".meta"))
    if any(not p.is_file() for p in artifacts):raise FileNotFoundError("Incomplete TensorFlow checkpoint")
    return prefix,artifacts

def _native_plan(model,mode,dataset,root,output,source,revision,ckpt,settings,allow_reference_assisted,python,plan,original_profile=None):
    """Prepare an isolated native inference candidate from exact assets."""
    if source is None:raise ValueError("Select a clean pinned author checkout")
    expected=SOURCE_PINS.get(model)
    if not expected:raise ValueError("No pinned native source for this model")
    if revision and revision!=expected:raise ValueError("Source revision differs from the verified author pin")
    expected_url=MODEL_REGISTRY[model].get("custom_source",MODEL_REGISTRY[model]["source"]) if mode==CUSTOM else MODEL_REGISTRY[model]["source"]
    canonical_custom=model=="RetinexNet" and mode==CUSTOM and (source/"upstream_model.py").is_file()
    if canonical_custom:
        original=source/"upstream_model.py";wf=source/"workflow.py"
        if not wf.is_file() or _sha(wf)!="d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890":
            raise ValueError("Canonical RetinexNet wrapper hash differs")
        if hashlib.sha1(b"blob "+str(original.stat().st_size).encode()+b"\0"+original.read_bytes()).hexdigest()!="ad784fbd80cc1eea6cd36fe6ced4944c77fd4af0":
            raise ValueError("Pinned author graph hash differs")
    else:_validate_checkout(source,expected,expected_url)
    weights={};files=[];author=mode==ORIGINAL
    custom_assets={}
    if not author and ckpt is not None and ckpt.is_file() and ckpt.suffix.lower()==".json":
        metadata=json.loads(ckpt.read_text())
        if metadata.get("model")!=model:raise ValueError("Explicit checkpoint manifest model differs")
        assets=metadata.get("assets")
        if not isinstance(assets,dict):raise ValueError("Expected assets mapping in checkpoint manifest")
        for k,v in assets.items():
            if not isinstance(v,str) or not v:raise ValueError("Invalid asset path in checkpoint manifest")
            path=(ckpt.parent/v).resolve() if not Path(v).is_absolute() else Path(v).resolve()
            custom_assets[k]=path
        files.append(ckpt)
    profile=original_profile
    if author and model in ("RUAS","RetinexFormer"):
        names=MODEL_REGISTRY[model]["original_checkpoint"]["profiles"]
        if profile is None:
            if dataset not in names:raise ValueError("No exact released checkpoint for test dataset; explicitly select an author checkpoint profile for cross-dataset evaluation")
            profile=dataset
        if profile not in names:raise ValueError("Unknown author checkpoint profile")
    elif author:
        publisher_profiles={"RetinexNet":"LOL (author)", "Zero-DCE":"SICE training (author)", "KinD++":"LOL (author)","URetinex-Net++":"LOL (author)"}
        if original_profile is not None and original_profile!=publisher_profiles.get(model):
            raise ValueError("Only the verified published checkpoint profile is available")
        profile=publisher_profiles.get(model)
    elif original_profile is not None:
        raise ValueError("Author checkpoint profile cannot be used with Custom Comparison")
    assisted=bool(author and model in ("KinD++","URetinex-Net++"))
    if assisted and not allow_reference_assisted:
        raise ValueError("Author default is target-assisted; explicitly allow separately labeled reference-assisted results")
    if assisted and not (root/"Test"/"Normal").is_dir():
        raise ValueError("Author default requires matching normal reference images")
    if model=="RetinexNet":
        folder=source/"model" if author else ckpt
        if folder is not None and (folder/"RetinexNet-1C").is_dir():folder=folder/"RetinexNet-1C"
        if folder is None:raise ValueError("Select both TensorFlow model stages")
        if not author:
            done=folder/"complete.json"
            if not done.is_file():raise ValueError("Custom RetinexNet needs a complete canonical training record")
            protocol=json.loads(done.read_text())["protocol"]
            if protocol.get("channels")!=1 or protocol.get("upstream")!=UPSTREAM_1C or protocol.get("workflow_sha256")!="d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890":
                raise ValueError("Custom RetinexNet checkpoint architecture/provenance mismatch")
            files.append(done)
        for key,name in (("decom","Decom"),("relight","Relight")):
            prefix,parts=_tf_prefix(folder/name)
            weights[key]=str(prefix);files.extend(parts)
    elif model=="KinD++":
        folder=ckpt
        if author:
            if folder is None:
                raise ValueError("Run prepare_original_checkpoint('KinD++',dataset,cache_dir) to prepare verified official checkpoint.zip")
            verify_kind_checkpoint(folder)
        if folder is None:raise ValueError("Select complete three-stage KinD++ checkpoint directory")
        for key,name in (("decom","decom_model"),("adjust","illu_model"),("restore","restoration_model")):
            directory=custom_assets.get(key) if custom_assets else folder/name
            if directory is None:raise ValueError("Explicit checkpoint manifest missing "+key)
            prefix,parts=_tf_prefix(directory)
            weights[key]=str(prefix);files.extend(parts)
    elif model=="Zero-DCE":
        path=(source/"Zero-DCE_code/snapshots/Epoch99.pth") if author else custom_assets.get("weights",ckpt)
        if path is None:raise ValueError("Select the dataset-specific checkpoint file")
        weights["weights"]=str(path);files.append(path)
    elif model=="RUAS":
        profiles=MODEL_REGISTRY[model]["original_checkpoint"]["profiles"]
        if author:
            relative=profiles.get(profile)
            if not relative:raise ValueError("Selected RUAS checkpoint profile not verified")
            settings=copy.deepcopy(settings)
            settings["output_index"]=-1 if profile=="LOL-v1" else -2
            path=source/relative
        else:path=custom_assets.get("weights",ckpt)
        if path is None:raise ValueError("Select the dataset-specific checkpoint file")
        weights["weights"]=str(path);files.extend([path,source/"model/denoise.pt"])
    elif model=="RetinexFormer":
        if author:
            if profile not in RETINEXFORMER_RELEASE:raise ValueError("Selected RetinexFormer checkpoint profile not verified")
            if ckpt is None:raise ValueError("Prepare official release with prepare_original_checkpoint(model,dataset,cache_dir)")
            name,expected,yaml_name=RETINEXFORMER_RELEASE[profile]
            path=ckpt/name if ckpt.is_dir() else ckpt
            if not path.is_file() or _sha(path)!=expected:raise ValueError("Official RetinexFormer checkpoint hash differs")
            opts=source/"Options"/yaml_name
        else:
            if custom_assets:
                path=custom_assets.get("weights");opts=custom_assets.get("options")
                if path is None or opts is None:raise ValueError("Manifest requires weights and matching options YAML")
            else:
                if ckpt is None or not ckpt.is_dir():raise ValueError("Select explicit best.pth plus matching options.yml directory, or checkpoint manifest JSON")
                path=ckpt/"best.pth";opts=ckpt/"options.yml"
        weights.update({"weights":str(path),"options":str(opts)});files.extend([path,opts])
    elif model=="URetinex-Net++":
        folder=source/"pretrained_model" if author else ckpt
        if folder is None:raise ValueError("Select complete URetinex-Net++ multistage checkpoint root")
        for k,relative in (("decom_low","decom/decom_low_light.pth"),("decom_high","decom/decom_high_light.pth"),
                           ("unfolding","unfolding/unfolding_model.pth"),("fusion","fusion_enhance/fusion.pth")):
            path=custom_assets.get(k) if custom_assets else folder/relative
            if path is None:raise ValueError("Explicit checkpoint manifest missing "+k)
            weights[k]=str(path);files.append(path)
    elif model=="RetinexTapetum":
        if author:raise ValueError("Published release and dataset checkpoint mapping has not been verified")
        if not settings["historical_profile"]:raise ValueError("Only the historical checkpoint adapter is wired")
        path=custom_assets.get("weights",ckpt)
        if path is None or not path.is_file():raise ValueError("Select exact historical checkpoint .pth file")
        weights["weights"]=str(path);files.append(path)
        original=source/"TAPETUM/RetinexTapetum/model.py"
        if not original.is_file() or hashlib.sha1(b"blob "+str(original.stat().st_size).encode()+b"\0"+original.read_bytes()).hexdigest()!="cf79b3279c787decaea29a64a359d07ba57041db":
            raise ValueError("Historical model file hash differs")
    elif model=="LIME":
        if author:raise ValueError("Author MATLAB runner is not verified")
        if ckpt:raise ValueError("LIME has no checkpoint")
    else:raise ValueError("Native backend not verified")
    if author:
        for f in files:
            if model=="RetinexFormer" and f==Path(weights["weights"]):continue # publisher SHA-256 verified above
            if model=="KinD++":continue # publisher archive and each exact extracted file SHA-256 verified above
            _tracked(source,f)
        if model not in ("RetinexFormer","KinD++") and ckpt is not None and ckpt not in files and ckpt!=source and ckpt!=source/"model" and ckpt!=source/"checkpoint" and ckpt!=source/"pretrained_model":
            raise ValueError("Original Default ignores no custom checkpoints; remove the custom checkpoint path")
    evidence=[_file_evidence(f) for f in files]
    native={"model":model,"mode":mode,"dataset":dataset,"dataset_root":str(root),"output_dir":str(output),
            "source_dir":str(source),"source_revision":expected,"settings":settings,"weights":weights,
            "reference_assisted":assisted,"checkpoint_evidence":evidence,"original_checkpoint_profile":profile}
    plan["source_revision"]=expected;plan["checkpoint_evidence"]=evidence
    if author and model=="KinD++":
        plan["author_archive"]={"url":KIND_RELEASE_URL,"sha256":KIND_RELEASE_SHA256,"size":KIND_RELEASE_SIZE,
                                "verification":"All 12 author checkpoint files match exact archive digests"}
    plan["original_checkpoint_profile"]=profile;plan["effective_settings"]=settings
    plan["reference_assisted"]=assisted
    plan["expected_output"]=str(output/"Enhanced")
    plan["runtime_verification"]="Source/API reviewed; real checkpoint runtime test not yet completed."
    plan["command"]=[str(python),"-u",str(Path(__file__).with_name("native_inference.py")),
                      "--plan-json",json.dumps(native,sort_keys=True)]

def model_settings(model: str, mode: str = CUSTOM) -> dict:
    """Return a fresh settings object; modifying it cannot mutate another model."""
    if model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model}")
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    return copy.deepcopy(MODEL_REGISTRY[model]["original_settings" if mode == ORIGINAL else "custom_settings"])

def registry() -> dict:
    return copy.deepcopy(MODEL_REGISTRY)

def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _file_evidence(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return {"path": str(path), "sha256": _sha(path), "size": path.stat().st_size}

def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents

def _absolute(path):
    return Path(path).expanduser().resolve() if path else None

def _safe_dataset(dataset: str):
    parts = dataset.split(" / ")
    if not dataset or any(not x or x in (".", "..") or "/" in x or "\\" in x for x in parts):
        raise ValueError("Invalid dataset label")
    return parts

def checkpoint_directory(root, model: str, dataset: str) -> Path:
    """Common output location; caller supplies project models directory."""
    return _absolute(root).joinpath("5", MODEL_REGISTRY[model]["storage_name"], *_safe_dataset(dataset), "checkpoints")

def _validate_options(defaults, overrides, mode):
    values = copy.deepcopy(defaults)
    if not overrides:
        return values
    if set(overrides) - set(values):
        raise ValueError("Unknown model-specific option(s): " + str(sorted(set(overrides) - set(values))))
    if mode == ORIGINAL and any(overrides[k] != values[k] for k in overrides):
        raise ValueError("Original Default options are immutable; use Custom Comparison")
    for key, value in overrides.items():
        old = values[key]
        if old is not None and type(old) is not type(value):
            if not (type(old) is float and type(value) is int):
                raise ValueError(f"Incorrect type for {key}")
        if type(value) is int and key not in ("seed", "num_workers", "output_index") and value <= 0:
            raise ValueError(f"Option {key} must be positive")
        if type(value) is float and (not __import__("math").isfinite(value)):
            raise ValueError(f"Option {key} must be finite")
        values[key] = value
    return values

def _validate_checkout(source: Path, revision: str, expected_url: str) -> None:
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("A full pinned source commit SHA is required")
    result = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], check=True, text=True, capture_output=True)
    if result.stdout.strip() != revision:
        raise ValueError("Source checkout revision differs")
    url = subprocess.run(["git", "-C", str(source), "remote", "get-url", "origin"], check=True, text=True, capture_output=True).stdout.strip()
    def normalized(value):
        return value.rstrip("/").removesuffix(".git").replace("git@github.com:", "https://github.com/").casefold()
    if normalized(url) != normalized(expected_url):
        raise ValueError("Source repository differs")
    # Do not execute editable or untracked code under an allegedly pinned checkout.
    changes = subprocess.run(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"], check=True, capture_output=True, text=True).stdout
    if changes.strip():
        raise ValueError("Source checkout must be clean")
    # Ignored Python files could shadow tracked modules.
    ignored_python = subprocess.run(["git", "-C", str(source), "ls-files", "--others", "--ignored", "--exclude-standard", "--", "*.py"], check=True, capture_output=True, text=True).stdout
    if ignored_python.strip():
        raise ValueError("Source contains ignored Python files")

def make_plan(model: str, mode: str, dataset: str, *, dataset_root=None, output_dir=None,
              source_dir=None, source_revision=None, checkpoint=None, options=None,
              operation="test", paired=True, python=sys.executable, models_root=None,
              allow_reference_assisted=False, original_profile=None):
    """Return an auditable, JSON-compatible plan. No execution or download here.

    Missing or unverified source/weights yield an explicit blocked status.
    An already exported output directory can always be evaluated independently.
    """
    _safe_dataset(dataset)
    settings = _validate_options(model_settings(model, mode), options, mode)
    meta = MODEL_REGISTRY[model]
    if operation not in ("train", "test"):
        raise ValueError("operation must be train or test")
    args = {"model": model, "mode": mode, "dataset": dataset, "operation": operation, "paired": bool(paired),
            "dataset_root": str(_absolute(dataset_root)) if dataset_root else None,
            "output_dir": str(_absolute(output_dir)) if output_dir else None,
            "source_dir": str(_absolute(source_dir)) if source_dir else None,
            "source_revision": source_revision, "checkpoint": str(_absolute(checkpoint)) if checkpoint else None,
            "options": options, "python": str(python), "models_root": str(_absolute(models_root)) if models_root else None,
            "allow_reference_assisted": bool(allow_reference_assisted), "original_profile": original_profile}
    blockers = []
    plan = {"model": model, "mode": mode, "dataset": dataset, "operation": operation, "settings": settings,
            "settings_source": meta["original_settings_note"] if mode == ORIGINAL else meta["custom_settings_source"],
            "source": meta.get("custom_source", meta["source"]) if mode == CUSTOM else meta["source"],
            "source_revision": source_revision, "limitations": copy.deepcopy(meta["limitations"]),
            "checkpoint_directory": str(checkpoint_directory(models_root,model,dataset)) if models_root else None,
            "checkpoint_evidence": [], "expected_output": str(_absolute(output_dir)) if output_dir else None,
            "blocked_reasons": blockers, "command": None, "request": args}
    root = _absolute(dataset_root)
    output = _absolute(output_dir)
    source = _absolute(source_dir)
    ckpt = _absolute(checkpoint)
    if root is None or not root.is_dir():
        blockers.append("Select a prepared Dataset Manager directory")
    elif not (root/("Train" if operation == "train" else "Test")/"Low").is_dir():
        blockers.append("The selected input split is absent")
    if output is None:
        blockers.append("Select a new, separate output directory")
    elif root and (_is_within(output, root) or _is_within(root, output)):
        blockers.append("Output and dataset directories must be separate")
    elif output.exists():
        blockers.append("Output already exists; select a fresh output directory")
    if source and output and (_is_within(output,source) or _is_within(source,output)):
        blockers.append("Output must be separate from source checkout")
    if ckpt and output and (_is_within(output,ckpt) or _is_within(ckpt,output)):
        blockers.append("Output must be separate from the checkpoint location")

    # Until authors' code paths are independently verified, do not pretend they run.
    if operation == "train" and model == "LIME":
        blockers.append("LIME has no training or learned checkpoint")
    elif operation == "train" and mode == ORIGINAL:
        blockers.append("Original Default loads released weights, not a new training run")
    elif model=="URetinex-Net++" and mode==CUSTOM and settings["blind_ratio_mode"]!="auto":
        blockers.append("Only historical low-only auto ratio is wired; train-derived calibration must be independently verified")
    elif mode == ORIGINAL and model == "LIME":
        blockers.append("Official MATLAB implementation is not validated in this Colab environment")
    elif mode == ORIGINAL and model == "RetinexTapetum":
        blockers.append("No verified published release/checkpoint mapping is configured")
    elif operation == "train" and model=="RetinexNet" and not paired:
        blockers.append("RetinexNet training requires matched normal references")
    elif operation == "train" and model != "RetinexNet":
        blockers.append("A new unified training launcher for this model is not verified; retain the existing independent runner")
    elif operation == "test" and model not in ("RetinexNet","RetinexTapetum","LIME","Zero-DCE","RUAS","RetinexFormer","KinD++","URetinex-Net++"):
        blockers.append("No verified adapter")
    elif model == "RetinexNet" and mode == CUSTOM and operation=="train":
        # The actual existing 4.1 canonical paired training workflow is reused unchanged.
        if not paired or (root and not all((root/split/"Normal").is_dir() and (root/split/"Low").is_dir() for split in ("Train","Test"))):
            blockers.append("Current canonical RetinexNet workflow requires paired Train and Test directories")
        if source is None:
            blockers.append("Select the pinned Retinex-3C canonical source directory")
        else:
            wf = source/"workflow.py"
            original = source/"upstream_model.py"
            if not wf.is_file() or _sha(wf) != "d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890":
                blockers.append("Canonical historical workflow hash differs")
            elif not original.is_file() or hashlib.sha1(b"blob "+str(original.stat().st_size).encode()+b"\0"+original.read_bytes()).hexdigest() != "ad784fbd80cc1eea6cd36fe6ced4944c77fd4af0":
                blockers.append("Upstream author graph hash differs")
            else:
                plan["source_revision"] = UPSTREAM_1C
                if ckpt is None:
                    blockers.append("Select experiment checkpoint parent (containing RetinexNet-1C)")
                elif operation == "test" and not (ckpt/"RetinexNet-1C"/"complete.json").is_file():
                    blockers.append("Verified complete Decom and Relight record required")
                elif operation == "train" and (ckpt/"RetinexNet-1C").exists():
                    blockers.append("Existing experiment is preserved; choose a new checkpoint parent")
                if not blockers:
                    plan["command"] = [str(python), "-u", str(wf), "--dataset", str(root), "--model-root", str(ckpt),
                        "--output", str(output), "--upstream-cache", str(original), "--channels", "1",
                        "--epochs-decom", str(settings["epochs_decom"]), "--epochs-relight", str(settings["epochs_relight"]),
                        "--batch", str(settings["batch"]), "--crop", str(settings["crop"]), "--lr", str(settings["lr"]),
                        "--seed", str(settings["seed"]), "--save-every", str(settings["save_every"]), "--"+operation]
                    plan["expected_output"] = str(output/"RetinexNet-1C")
                    if operation=="test":
                        plan["checkpoint_evidence"].append(_file_evidence(ckpt/"RetinexNet-1C"/"complete.json"))
    else:
        if mode == ORIGINAL and meta["original_checkpoint"]["type"] != "none":
            plan["original_checkpoint_source"] = copy.deepcopy(meta["original_checkpoint"])
        if not blockers:
            try:
                _native_plan(model,mode,dataset,root,output,source,source_revision,ckpt,settings,allow_reference_assisted,python,plan,original_profile)
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                blockers.append(str(exc))

    plan["status"] = "blocked" if blockers or plan["command"] is None else "ready"
    return plan

def run_plan(plan: dict):
    """Reconstruct and check the launch plan before executing, without a shell."""
    verified = make_plan(**plan["request"])
    if verified["status"] != "ready":
        raise RuntimeError("; ".join(verified["blocked_reasons"]))
    if plan.get("command") != verified["command"] or plan.get("settings") != verified["settings"]:
        raise ValueError("Plan changed since validation")
    print(f"Running {verified['model']} ({verified['mode']}) on {verified['dataset']}", flush=True)
    subprocess.run(verified["command"], check=True)
    return verified

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", action="store_true")
    parser.add_argument("--model", choices=tuple(MODEL_REGISTRY))
    parser.add_argument("--mode", choices=MODES, default=CUSTOM)
    parser.add_argument("--dataset", default="LOL-v1")
    parser.add_argument("--dataset-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--source-dir")
    parser.add_argument("--source-revision")
    parser.add_argument("--checkpoint")
    parser.add_argument("--original-profile")
    parser.add_argument("--models-root")
    parser.add_argument("--options", default="{}")
    parser.add_argument("--operation", choices=("train","test"), default="test")
    parser.add_argument("--unpaired", action="store_true")
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    if args.registry:
        print(json.dumps(registry(),indent=2))
        return
    if not args.model:
        parser.error("--model or --registry required")
    plan = make_plan(args.model,args.mode,args.dataset,dataset_root=args.dataset_root,output_dir=args.output_dir,
                     source_dir=args.source_dir,source_revision=args.source_revision,checkpoint=args.checkpoint,
                     models_root=args.models_root,options=json.loads(args.options),operation=args.operation,paired=not args.unpaired,original_profile=args.original_profile)
    print(json.dumps(plan,indent=2),flush=True)
    if args.start:
        run_plan(plan)

if __name__ == "__main__":
    main()
# END — Changed by Murat Delen
