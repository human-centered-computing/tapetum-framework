"""Run the exact bundled native prerequisite with TF device metadata compatibility.

The historical workflow's source hash is used in checkpoint provenance. Do not
modify it: only provide the optional physical_device_desc attribute on TF builds
where the public session device record does not expose it.
"""
import os
import runpy
import sys
from types import SimpleNamespace

from standalone import BUNDLE, verify_sources


def main():
    verify_sources()
    path = BUNDLE / "Tests" / "6-RetinexNet-Full" / "workflow.py"
    # Keep --help independent of the installed TensorFlow package.
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        runpy.run_path(str(path), run_name="__main__")
        return
    if any(arg == "--upstream-cache" or arg.startswith("--upstream-cache=")
           for arg in sys.argv[1:]):
        raise SystemExit("The verified bundled model is selected automatically; omit --upstream-cache.")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    import tensorflow.compat.v1 as tf

    original = tf.Session.list_devices

    def compatible_devices(session):
        return [
            device if hasattr(device, "physical_device_desc") else
            SimpleNamespace(name=device.name, device_type=device.device_type,
                            physical_device_desc="")
            for device in original(session)
        ]

    tf.Session.list_devices = compatible_devices
    sys.argv.extend(["--upstream-cache", str(BUNDLE / "upstream_model.py")])
    try:
        runpy.run_path(str(path), run_name="__main__")
    finally:
        tf.Session.list_devices = original


if __name__ == "__main__":
    main()
