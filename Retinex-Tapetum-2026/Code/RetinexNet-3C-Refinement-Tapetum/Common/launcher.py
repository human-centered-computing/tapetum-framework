"""Run one independent Tapetum experiment from canonical source folders."""
# START — Changed by Murat Delen
# Title: Independent experiment launcher
# Description: Materialize a verified legacy-shaped runtime from the canonical GitHub layout, allowing every experiment to reuse the same immutable baseline without retraining any other experiment.
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[3]
SOURCE = PROJECT
COMMON = "Code/RetinexNet-3C-Refinement-Tapetum/Common"
MAPPING = {
    "Code/RetinexNet-3C/workflow.py": "Tests/6-RetinexNet-Full/workflow.py",
    "Code/RetinexNet-3C-Refinement/wiener_workflow.py": "Tests/5-RetinexNet-3C-Detail/wiener_workflow.py",
    "Code/RetinexNet-3C-Refinement/wiener_residual.py": "Tests/5-RetinexNet-3C-Detail/wiener_residual.py",
    COMMON + "/tapetum_pipeline.py": "Tests/7-Tapetum-Pipeline/tapetum_pipeline.py",
    COMMON + "/swap_stable.py": "Tests/8-Tapetum-Swap/swap_stable.py",
    COMMON + "/Reference/model.py": "model.py",
    COMMON + "/Reference/model_signed.py": "model_signed.py",
    COMMON + "/Reference/model_refinement.py": "model_refinement.py",
    COMMON + "/Reference/losses.py": "losses.py",
    COMMON + "/Reference/config.py": "config.py",
}
EXPECTED = {
    "Code/RetinexNet-3C/workflow.py": "d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890",
    "Code/RetinexNet-3C-Refinement/wiener_workflow.py": "218cb52bc2105d1bd88059689414f2f34ae48207f2f2e01d7f657a72e66014a9",
    "Code/RetinexNet-3C-Refinement/wiener_residual.py": "9365cbd6fe72919b06a8a0b4b1922452742fc6257ee84dbd44423c8448d9090d",
    COMMON + "/tapetum_pipeline.py": "b7d1d155cecde3c0c8e414bfa596ced494a0494639c25f2a2794410dfb4446db",
    COMMON + "/swap_stable.py": "44f2ae2cd7d8bb777b00e713fa1aa00ef4f3ca980e814d1a04b230cd248d0e41",
    COMMON + "/Reference/model.py": "fa185998e38499d9470cd91b4858842e38b65fd6d44b6a7e501e0c6964ef3815",
    COMMON + "/Reference/model_signed.py": "69b82572c6d1ff9784b7e1f2d06732902af1c8bc13ef673ef016749f915763f4",
    COMMON + "/Reference/model_refinement.py": "2d3054a81de3bc17f851984b8de9ad1d6cead07a6de9d8ddababc42776234b41",
    COMMON + "/Reference/losses.py": "50d810b5f99de0f3a0e44d15510b53e5c7fe6e4eee9c337c938a65be24252bd6",
    COMMON + "/Reference/config.py": "d9dfabf0be599ba647637e33d54672aeb0a128a7ceb6c09780121d43f4447fc2",
}

def prepare(runtime):
    runtime = Path(runtime).resolve()
    if any(runtime == protected or protected in runtime.parents for protected in (PROJECT/'Code', PROJECT/'source')):
        raise ValueError("Choose a separate runtime directory, not the source tree.")
    for rel, dest in MAPPING.items():
        data = (SOURCE / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != EXPECTED[rel]:
            raise ValueError("Reference source SHA mismatch: " + rel)
        target = runtime / dest
        if target.exists() and target.read_bytes() != data:
            raise ValueError("Existing runtime source differs: " + str(target))
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print("Verified source:", rel, flush=True)
    return runtime / MAPPING[COMMON + "/swap_stable.py"]

def main(mode, argv=None, compare=False):
    if mode not in ("rgb", "spatial", "both"):
        raise ValueError("Unknown fixed experiment mode")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--runtime-root", type=Path, required=True)
    a, args = parser.parse_known_args(argv)
    if any(x == "--mode" or x.startswith("--mode=") for x in args):
        raise ValueError("Each experiment has a fixed mode.")
    if "--compare" in args:
        raise ValueError("Use the dedicated comparison entry point.")
    script = prepare(a.runtime_root)
    command = [sys.executable, "-u", str(script), "--mode", mode, *args]
    if compare:
        command.append("--compare")
    subprocess.run(command, check=True)
# END — Changed by Murat Delen
