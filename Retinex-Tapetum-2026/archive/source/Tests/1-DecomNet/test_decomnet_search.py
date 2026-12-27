import unittest,tempfile
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from PIL import Image
import torch
from model import DecomNet
from search_decomnet import DecomSearchConfig,components,objective,search_decomnet,LOSS_KEYS
from train import latest_checkpoint,load_checkpoint
torch.set_num_threads(1)
class DecomSearchTests(unittest.TestCase):
    def test_five_losses_only_and_gradient(self):
        c=DecomSearchConfig("x","y",base=8,architecture="legacy",loss_profile="tapetum-five",w_cross_low=0,w_cross_high=0)
        m=DecomNet(base=8);x=torch.rand(1,3,12,12);y=torch.rand_like(x)
        losses,il,ih=components(m,x,y)
        self.assertEqual(tuple(losses),LOSS_KEYS)
        self.assertEqual(il.shape,ih.shape)
        objective(losses,c).backward()
        self.assertTrue(any(p.grad is not None for p in m.parameters()))
    def test_independent_train_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data";run=Path(tmp)/"runs"
            for role,color in (("Low",(10,20,30)),("Normal",(100,120,140))):
                p=root/"Train"/role;p.mkdir(parents=True)
                for i in range(3):Image.new("RGB",(12,12),color).save(p/f"{i}.png")
            c=DecomSearchConfig(str(root),str(run),base=64,epochs=1,batch_size=1,crop_size=12,device="cpu")
            with self.assertRaises(ValueError):search_decomnet(c,[{}])
            with self.assertRaises(ValueError):search_decomnet(c,[{"lambda_max":2}],start=True)
            r=search_decomnet(c,[{},{"w_reflect":.01}],start=True)
            self.assertEqual(len(r["records"]),2);self.assertFalse((root/"Test").exists())
            a,b=[load_checkpoint(latest_checkpoint(run/f"candidate-{i:03d}")) for i in (1,2)]
            self.assertEqual(a["compatibility"]["manifest"],b["compatibility"]["manifest"])
            self.assertTrue(all(not k.startswith("tapetum") for k in a["model"]))
            self.assertEqual(r["reference_weights"]["w_reflect"],.06)
            self.assertEqual(search_decomnet(c,[{},{"w_reflect":.01}],start=True),r)

    def test_retinexnet_cross_terms_and_source_profile_defaults(self):
        from search_decomnet import profile_config
        c=DecomSearchConfig("x","y",base=8,architecture="legacy",loss_profile="tapetum-five",w_cross_low=0,w_cross_high=0)
        p=profile_config(c,"retinexnet-paper");k=profile_config(c,"retinexnet-code")
        self.assertEqual(p.w_reflect,.001);self.assertEqual(k.w_reflect,.01)
        self.assertEqual((p.w_cross_low,p.w_cross_high),(.001,.001))
        self.assertEqual((p.w_recon_low,p.w_recon_high),(1.,1.))
        m=DecomNet(base=8);x=torch.rand(1,3,12,12);y=torch.rand_like(x)
        rl,ll=m(x);rh,lh=m(y)
        for cfg in (p,k):
            losses,_,_=components(m,x,y,cfg.loss_profile)
            self.assertTrue(torch.allclose(losses["cross_low"],(rh*ll-x).abs().mean()))
            self.assertTrue(torch.allclose(losses["cross_high"],(rl*lh-y).abs().mean()))
            self.assertNotIn("smooth_enh",losses)
            self.assertTrue(torch.isfinite(objective(losses,cfg)))

    def test_retinexnet_rgb_architecture_exact_width_and_six_outputs(self):
        from model_decomnet_rgb import RetinexNetRGBDecom
        import torch.nn as nn
        m=RetinexNetRGBDecom()
        convs=[c for c in m.modules() if isinstance(c,nn.Conv2d)]
        self.assertEqual(len(convs),7)
        self.assertEqual((convs[0].in_channels,convs[0].out_channels,convs[0].kernel_size),(4,64,(9,9)))
        self.assertTrue(all(c.in_channels==c.out_channels==64 and c.kernel_size==(3,3) for c in convs[1:6]))
        self.assertEqual(convs[-1].out_channels,6)
        x=torch.rand(1,3,13,15);r,l=m(x)
        self.assertEqual(r.shape,x.shape);self.assertEqual(l.shape,x.shape)
        self.assertTrue(((r>=0)&(r<=1)&(l>=0)&(l<=1)).all())
        c=DecomSearchConfig("x","y").validate()
        self.assertEqual(c.loss_profile,"retinexnet-code")
        self.assertEqual((c.w_recon_low,c.w_recon_high,c.w_reflect,c.w_smooth_low,c.w_smooth_high,c.w_cross_low,c.w_cross_high),(1.,1.,.01,.1,.1,.001,.001))

    def test_controlled_single_vs_rgb_pair(self):
        from model_decomnet_rgb import RetinexNetRGBDecom
        from search_decomnet import search_retinex_pair
        torch.manual_seed(99);mono=RetinexNetRGBDecom(1)
        torch.manual_seed(99);rgb=RetinexNetRGBDecom(3)
        x=torch.rand(1,3,11,13)
        r,l=mono(x);r2,l2=rgb(x)
        self.assertEqual(l.shape,(1,1,11,13));self.assertEqual(l2.shape,(1,3,11,13))
        for name,value in mono.state_dict().items():
            if not name.startswith("projection"):self.assertTrue(torch.equal(value,rgb.state_dict()[name]),name)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data";run=Path(tmp)/"pair"
            for role,color in (("Low",(10,20,30)),("Normal",(100,120,140))):
                p=root/"Train"/role;p.mkdir(parents=True)
                for i in range(2):Image.new("RGB",(12,12),color).save(p/f"{i}.png")
            c=DecomSearchConfig(str(root),str(run),epochs=1,batch_size=1,crop_size=12,device="cpu")
            with self.assertRaises(ValueError):search_retinex_pair(c,start=False)
            rep=search_retinex_pair(c,start=True)
            self.assertEqual([r["illumination_channels"] for r in rep["records"]],[1,3])
            states=[load_checkpoint(latest_checkpoint(run/"candidate-001"/name)) for name in ("retinexnet-single","retinexnet-rgb")]
            self.assertEqual(states[0]["compatibility"]["manifest"],states[1]["compatibility"]["manifest"])
            settings=[dict(s["compatibility"]["settings"]) for s in states]
            settings[0].pop("architecture");settings[1].pop("architecture")
            self.assertEqual(settings[0],settings[1])
            self.assertFalse((root/"Test").exists())

    def test_validation_visual_maps_native_channels(self):
        from search_decomnet import search_retinex_pair,export_validation_maps,comparison_contact_sheets
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data";run=Path(tmp)/"pair"
            for role,color in (("Low",(10,20,30)),("Normal",(100,120,140))):
                p=root/"Train"/role;p.mkdir(parents=True)
                for i in range(2):Image.new("RGB",(12,12),color).save(p/f"{i}.png")
            cfg=DecomSearchConfig(str(root),str(run),epochs=1,batch_size=1,crop_size=12,device="cpu")
            search_retinex_pair(cfg,start=True)
            for arch,mode in (("retinexnet-single","L"),("retinexnet-rgb","RGB")):
                dest=run/arch
                result=export_validation_maps(cfg,run/"candidate-001"/arch,dest)
                name=result["samples"][0]+".png"
                with Image.open(dest/"Low"/"Illumination"/name) as im:self.assertEqual(im.mode,mode)
                with Image.open(dest/"Low"/"Reflectance"/name) as im:self.assertEqual(im.mode,"RGB")
                self.assertEqual(result["dataset_split"],"Train-held-out validation")
                self.assertTrue((dest/"Low"/"Reconstruction"/name).is_file())
            report=comparison_contact_sheets(run/"retinexnet-single",run/"retinexnet-rgb",run/"compare")
            self.assertEqual(report["sample_count"],1)
            self.assertTrue((run/"compare"/"Low"/name).is_file())
            self.assertFalse((root/"Test").exists())
