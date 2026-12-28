"""Four-arm main compare needs neither RGB-refined nor Spatial-refined records."""
import json
from pathlib import Path
import tempfile
import unittest

from compare_primary import NAMES,compare
from standalone import digest
from current import ARCH


class PrimaryComparisonTest(unittest.TestCase):
    def test_four_case_and_integrity(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for i,n in enumerate(NAMES):
                d=root/n;d.mkdir()
                mode,stage=n.split("-")
                v={"images":1,"psnr":20+i,"ssim":.8+i*.01,"loe":.1}
                (d/"complete.json").write_text(json.dumps(v))
                (d/"summary.csv").write_text("images,psnr\n1,20\n")
                (d/"per_image.csv").write_text("image,psnr\ntest0,20\n")
                (d/"parameters.json").write_text(json.dumps({"total":100+i,"trained":10}))
                training={**dict(train={"a":"x"},validation={"b":"y"},crop=96,batch=16,seed=42,width=64,
                    lambda_max=1.35,source={"hash":"x"},epochs=100,lr=.0001),**({"tapetum_sha":"both-tapetum"} if stage=="refinement" else {})}
                receipt=dict(architecture=ARCH,mode=mode,stage=stage,metrics=["psnr","ssim","loe"],frozen={"native":"x"},
                    metric_source_sha="a",packages={},model_training=training,checkpoint_sha=n,
                    test=[{"image":"test0","low_sha256":"x","normal_sha256":"y"}],
                    artifact_hashes={p.name:digest(p) for p in d.iterdir()})
                (d/"protocol.json").write_text(json.dumps(receipt))
            compare(root);compare(root)
            self.assertEqual(len(json.loads((root/"Comparison/complete.json").read_text())),4)
            self.assertEqual(len((root/"Comparison/refinement_contribution.csv").read_text().splitlines()),4)
            (root/"both-refinement"/"summary.csv").write_text("tampered")
            with self.assertRaises(ValueError):compare(root)


if __name__=="__main__":unittest.main()
