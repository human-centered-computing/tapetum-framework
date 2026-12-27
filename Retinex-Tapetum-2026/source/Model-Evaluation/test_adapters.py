"""Model registry and launch-plan tests, using temporary test fixtures."""
# START — Changed by Murat Delen
# Title: Validate comparison mode separation and model launch fail-closed behavior
# Description: Ensure unavailable checkpoints, reference access and unsupported
# training cannot be silently replaced by another model or default.
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import adapters as a


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.base=Path(self.tmp.name).resolve()
        self.root=self.base/"dataset"
        for name in ("Train","Test"):
            for role in ("Low","Normal"):
                (self.root/name/role).mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_model_count_settings_are_independent(self):
        self.assertEqual(len(a.MODEL_REGISTRY),8)
        x=a.model_settings("RetinexNet",a.CUSTOM)
        x["batch"]=999
        self.assertEqual(a.model_settings("RetinexNet",a.CUSTOM)["batch"],16)
        self.assertIn("RetinexTapetum",a.registry())
        self.assertNotEqual(a.model_settings("RetinexNet",a.CUSTOM),a.model_settings("RetinexNet",a.ORIGINAL))

    def test_original_is_immutable(self):
        with self.assertRaises(ValueError):
            a.make_plan("Zero-DCE",a.ORIGINAL,"LOL-v1",options={"batch":7})

    def test_lime_no_training(self):
        result=a.make_plan("LIME",a.CUSTOM,"LOL-v1",operation="train")
        self.assertEqual(result["status"],"blocked")
        self.assertTrue(any("no training" in reason for reason in result["blocked_reasons"]))

    def test_unverified_missing_weights_are_blocked(self):
        for model in a.MODEL_REGISTRY:
            for mode in a.MODES:
                with self.subTest(model=model,mode=mode):
                    result=a.make_plan(model,mode,"LOL-v1",dataset_root=self.root,output_dir=self.base/"results")
                    self.assertEqual(result["status"],"blocked")
                    self.assertIsNone(result["command"])

    def test_storage_hierarchy(self):
        self.assertEqual(a.checkpoint_directory(self.base,"KinD++","LOL-v2 / Synthetic"),
            self.base/"5"/"KinD_plus"/"LOL-v2"/"Synthetic"/"checkpoints")
        with self.assertRaises(ValueError):
            a.checkpoint_directory(self.base,"KinD++","../Escape")

    def test_native_source_verification_and_original_asset(self):
        source=self.base/"zero"
        weights=source/"Zero-DCE_code"/"snapshots"/"Epoch99.pth"
        weights.parent.mkdir(parents=True);weights.write_bytes(b"synthetic weight payload")
        subprocess.run(["git","init",str(source)],check=True,capture_output=True)
        subprocess.run(["git","-C",str(source),"add","."],check=True)
        subprocess.run(["git","-C",str(source),"-c","user.name=Test","-c","user.email=test@example.invalid",
                        "commit","-m","synthetic fixture"],check=True,capture_output=True)
        subprocess.run(["git","-C",str(source),"remote","add","origin",a.MODEL_REGISTRY["Zero-DCE"]["source"]],check=True)
        rev=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
        with patch.dict(a.SOURCE_PINS,{"Zero-DCE":rev}):
            plan=a.make_plan("Zero-DCE",a.ORIGINAL,"LOL-v1",dataset_root=self.root,
                             output_dir=self.base/"out",source_dir=source)
            self.assertEqual(plan["status"],"ready",plan["blocked_reasons"])
            self.assertTrue(plan["checkpoint_evidence"])
            self.assertFalse(plan["reference_assisted"])
            self.assertEqual(plan["expected_output"],str(self.base/"out"/"Enhanced"))
            payload=json.loads(plan["command"][-1])
            self.assertEqual(payload["weights"]["weights"],str(weights))
            tampered=dict(plan,command=["echo","not authorized"])
            with self.assertRaises(ValueError):a.run_plan(tampered)
            weights.write_bytes(b"changed")
            after=a.make_plan(**plan["request"])
            self.assertEqual(after["status"],"blocked")
            self.assertIn("Source checkout must be clean",after["blocked_reasons"])

    def test_tensorflow_manifest_prefix_no_absolute_path_escape(self):
        folder=self.base/"ckpt";folder.mkdir()
        (folder/"checkpoint").write_text('model_checkpoint_path: "/historical/absolute/x"\n')
        (folder/"x.index").write_bytes(b"index")
        (folder/"x.data-00000-of-00001").write_bytes(b"data")
        prefix,files=a._tf_prefix(folder)
        self.assertEqual(prefix,folder/"x")
        self.assertEqual(len(files),3)

    def test_canonical_existing_retinexnet_plan(self):
        source=Path(a.__file__).resolve().parent.parent/"Retinex-3C"
        checkpoint=self.base/"checkpoint"
        result=a.make_plan("RetinexNet",a.CUSTOM,"LOL-v1",operation="train",dataset_root=self.root,
                           output_dir=self.base/"new",source_dir=source,checkpoint=checkpoint)
        self.assertEqual(result["status"],"ready",result["blocked_reasons"])
        self.assertIn("--channels",result["command"])
        self.assertIn("1",result["command"])
        self.assertIn("--train",result["command"])
        self.assertFalse(checkpoint.exists(),"Plan should not create checkpoint dir")

    def test_cross_dataset_author_checkpoint_requires_explicit_profile(self):
        source=self.base/"ruas";(source/"ckpt").mkdir(parents=True);(source/"model").mkdir()
        (source/"ckpt"/"lol.pt").write_bytes(b"synthetic")
        (source/"model"/"denoise.pt").write_bytes(b"synthetic denoise")
        common=dict(dataset_root=self.root,output_dir=self.base/"out",source_dir=source)
        with patch.object(a,"_validate_checkout"),patch.object(a,"_tracked"):
            no=a.make_plan("RUAS",a.ORIGINAL,"UHD-LL down4",**common)
            self.assertEqual(no["status"],"blocked")
            yes=a.make_plan("RUAS",a.ORIGINAL,"UHD-LL down4",original_profile="LOL-v1",**common)
            self.assertEqual(yes["status"],"ready",yes["blocked_reasons"])
            self.assertEqual(yes["original_checkpoint_profile"],"LOL-v1")
            self.assertEqual(yes["dataset"],"UHD-LL down4")

    def test_kind_author_archive_hash_and_safe_file_set(self):
        import zipfile,hashlib
        archive=self.base/"author.zip"
        contents={}
        for stage in ("decom_model","illu_model","restoration_model"):
            contents[f"checkpoint/{stage}/checkpoint"]=b'model_checkpoint_path: "model.ckpt"'
            for ext in (".index",".data-00000-of-00001",".meta"):
                contents[f"checkpoint/{stage}/model.ckpt{ext}"]=b"synthetic-"+stage.encode()+ext.encode()
        with zipfile.ZipFile(archive,"w") as z:
            for name,data in contents.items():z.writestr(name,data)
        digests={k:hashlib.sha256(v).hexdigest() for k,v in contents.items()}
        overrides={"KIND_RELEASE_FILES":digests,"KIND_RELEASE_SHA256":a._sha(archive),
                   "KIND_RELEASE_SIZE":archive.stat().st_size}
        with patch.multiple(a,**overrides):
            folder=a.prepare_kind_checkpoint(self.base/"cache",archive)
            self.assertEqual(len(a.verify_kind_checkpoint(folder)),12)
            self.assertEqual(a.prepare_kind_checkpoint(self.base/"cache",archive),folder)
            self.assertFalse((self.base/"cache/evil").exists())
            source=self.base/"kind";source.mkdir()
            with patch.object(a,"_validate_checkout"):
                plan=a.make_plan("KinD++",a.ORIGINAL,"LOL-v1",dataset_root=self.root,
                     output_dir=self.base/"out",source_dir=source,checkpoint=folder,allow_reference_assisted=True)
                self.assertEqual(plan["status"],"ready",plan["blocked_reasons"])
                self.assertTrue(plan["reference_assisted"])
                self.assertEqual(len(plan["checkpoint_evidence"]),12)
                self.assertEqual(plan["author_archive"]["sha256"],a._sha(archive))
            (folder/"illu_model/model.ckpt.index").write_bytes(b"tampered")
            with self.assertRaises(ValueError):a.verify_kind_checkpoint(folder)

    def test_target_assisted_never_implicit(self):
        source=self.base/"uretinex";source.mkdir()
        with patch.object(a,"_validate_checkout"):
            plan=a.make_plan("URetinex-Net++",a.ORIGINAL,"LOL-v1",dataset_root=self.root,output_dir=self.base/"out",source_dir=source)
            self.assertEqual(plan["status"],"blocked")
            self.assertTrue(any("target-assisted" in reason for reason in plan["blocked_reasons"]))

    def test_custom_native_complete_record_and_unpaired_test(self):
        source=Path(a.__file__).resolve().parent.parent/"Retinex-3C"
        ck=self.base/"checkpoint"
        protocol={"protocol":{"channels":1,"upstream":a.UPSTREAM_1C,
                    "workflow_sha256":"d7ce600517b4e7d1d66dbe04915eeddc933515b7f88a0d69ddb1b88c2dab2890"}}
        ck.mkdir()
        (ck/"complete.json").write_text(json.dumps(protocol))
        for stage in ("Decom","Relight"):
            d=ck/stage;d.mkdir()
            (d/"checkpoint").write_text('model_checkpoint_path: "x"')
            (d/"x.index").write_bytes(b"index")
            (d/"x.data-00000-of-00001").write_bytes(b"data")
        plan=a.make_plan("RetinexNet",a.CUSTOM,"DICM",dataset_root=self.root,output_dir=self.base/"out",source_dir=source,
                         checkpoint=ck,paired=False)
        self.assertEqual(plan["status"],"ready",plan["blocked_reasons"])
        self.assertFalse(plan["reference_assisted"])
        self.assertEqual(len(plan["checkpoint_evidence"]),7)

    def test_existing_result_and_checkpoint_protected(self):
        output=self.base/"previous";output.mkdir()
        plan=a.make_plan("RetinexNet",a.CUSTOM,"LOL-v1",dataset_root=self.root,output_dir=output)
        self.assertIn("Output already exists; select a fresh output directory",plan["blocked_reasons"])

if __name__=="__main__":unittest.main()
# END — Changed by Murat Delen
