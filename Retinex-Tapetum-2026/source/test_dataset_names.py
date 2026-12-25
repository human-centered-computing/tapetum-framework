"""Dosya adı eşlemeleri; gerçek veri setlerine dokunmaz."""
import unittest
from dataset_names import normalized_stem

class DatasetNameTests(unittest.TestCase):
    def test_role_suffix(self):
        self.assertEqual(normalized_stem("scene_001_low-light.PNG"), "scene_001")
        self.assertEqual(normalized_stem("scene_001_normal.png"), "scene_001")
    def test_role_prefix(self):
        self.assertEqual(normalized_stem("Input-001.png"), normalized_stem("Normal_001.png"))
    def test_numeric_attached_role(self):
        self.assertEqual(normalized_stem("low0007.png"), normalized_stem("normal0007.png"))
    def test_inner_identifiers_remain(self):
        self.assertEqual(normalized_stem("scene_normal_bridge_2.png"), "scene_normal_bridge_2")
        self.assertNotEqual(normalized_stem("001.png"), normalized_stem("002.png"))
    def test_role_only_not_empty(self):
        self.assertEqual(normalized_stem("normal.png"),"normal")
    def test_multiple_labels(self):
        self.assertEqual(normalized_stem("input_scene-42_low_light.png"), normalized_stem("scene_42_ground_truth.png"))

if __name__ == "__main__":
    unittest.main()
