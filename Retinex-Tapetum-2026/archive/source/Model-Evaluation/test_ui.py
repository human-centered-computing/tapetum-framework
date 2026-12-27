"""Widget integration tests (no training/weights; evaluate separately)."""
import sys, types, unittest, importlib.util, json
from unittest.mock import patch
if importlib.util.find_spec("ipywidgets") is None:
    raise unittest.SkipTest("ipywidgets unavailable")
# UI is tested independently of metrics dependencies in the notebook environment.
stub=types.ModuleType("evaluate")
stub.METRICS=("psnr","ssim","lpips","niqe","brisque","pi","loe")
def no_execute(*args,**kwargs): raise AssertionError("Showing UI must not evaluate")
stub.evaluate=no_execute

class UITest(unittest.TestCase):
    def test_selection_and_defaults(self):
        import adapters
        with patch.dict(sys.modules,{"evaluate":stub}), patch("IPython.display.display"):
            import colab_ui
            state=colab_ui.show()
            self.assertEqual(state["mode"].value, adapters.ORIGINAL)
            self.assertTrue(state["forms"]["RetinexNet"]["settings"].disabled)
            state["selected"].value=("RetinexNet","Zero-DCE")
            state["mode"].value=adapters.ORIGINAL
            self.assertTrue(state["forms"]["RetinexNet"]["settings"].disabled)
            self.assertEqual(json.loads(state["forms"]["Zero-DCE"]["settings"].value),adapters.model_settings("Zero-DCE",adapters.ORIGINAL))
            state["mode"].value=adapters.CUSTOM
            self.assertFalse(state["forms"]["Zero-DCE"]["settings"].disabled)
            self.assertEqual(json.loads(state["forms"]["Zero-DCE"]["settings"].value),adapters.model_settings("Zero-DCE",adapters.CUSTOM))
if __name__=="__main__": unittest.main()
