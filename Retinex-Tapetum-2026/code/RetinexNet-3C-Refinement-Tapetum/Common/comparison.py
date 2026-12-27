"""Compare only recorded results: baseline and three independent Tapetum modes."""
# START — Changed by Murat Delen
# Title: Four-model comparison
# Description: Read saved test results and check common provenance instead of retraining the fixed baseline or any Tapetum experiment.
from launcher import main
if __name__ == "__main__":
    main("rgb", compare=True)
# END — Changed by Murat Delen
