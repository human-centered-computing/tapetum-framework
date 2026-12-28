"""Portable command-line entry point; no parent project or notebook required.

The actual architecture, loss, training and evaluation remain in the bundled
workflow. This adapter selects a local execution device and otherwise preserves
its argument values, defaults and checkpoint provenance.
"""
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    # Only select a device for actual commands (not help). Explicit --device wins.
    if args and args[0] in ("train", "test") and not any(
        a == "--help" or a == "-h" for a in args
    ):
        if not any(a == "--device" or a.startswith("--device=") for a in args):
            import torch
            args.extend(("--device", "cuda" if torch.cuda.is_available() else "cpu"))
    from workflow import main as run_workflow
    run_workflow(args)


if __name__ == "__main__":
    main()
