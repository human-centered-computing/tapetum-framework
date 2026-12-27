"""Independent Joint RGB and spatial experiment; no training on import."""
# START — Changed by Murat Delen
# Title: Joint RGB and spatial experiment
# Description: Replace RelightNet with both signed RGB attention and darkness-gated spatial amplification. Train both independent Tapetum branches together from fresh initial weights. Keep 3C DecomNet and Wiener refinement fixed.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Retinex-3C-Refinement-Tapetum-Common"))
from launcher import main

if __name__ == "__main__":
    main("both")
# END — Changed by Murat Delen
