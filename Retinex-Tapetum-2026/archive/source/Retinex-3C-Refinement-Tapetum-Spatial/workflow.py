"""Independent Spatial amplification experiment; no training on import."""
# START — Changed by Murat Delen
# Title: Spatial amplification experiment
# Description: Replace RelightNet with darkness-gated spatial amplification. RGB attention is fixed to one; RGB weights are not trained. Keep 3C DecomNet and Wiener refinement fixed.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Retinex-3C-Refinement-Tapetum-Common"))
from launcher import main

if __name__ == "__main__":
    main("spatial")
# END — Changed by Murat Delen
