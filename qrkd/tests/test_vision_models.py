"""Checks for the TRAIN-001 compact vision classifier interface."""

import importlib.util
import unittest

if importlib.util.find_spec("torch"):
    import torch
    from qrkd.vision_models import build_vision_model


@unittest.skipUnless(importlib.util.find_spec("torch"), "vision models require PyTorch")
class VisionModelTest(unittest.TestCase):
    def test_descriptors_counts_and_tap(self):
        fixtures = [
            ("mnist", (1, 28, 28), (12, 4, 4), (6690, 1725)),
            ("cifar10", (3, 32, 32), (32, 8, 8), (277610, 79946)),
        ]
        for dataset, image_shape, shape, counts in fixtures:
            ids, grids = set(), set()
            for role, count in zip(("teacher", "student"), counts):
                with self.subTest(dataset=dataset, role=role):
                    torch.manual_seed(20261122)
                    model = build_vision_model(dataset, role)
                    images = torch.ones(2, *image_shape)
                    logits, features = model.forward_features(images)
                    self.assertEqual(model.feature_shape, shape)
                    self.assertEqual(tuple(features.shape), (2, *shape))
                    self.assertEqual(tuple(logits.shape), (2, 10))
                    self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)
                    torch.testing.assert_close(model(images), logits, rtol=0, atol=0)
                    torch.manual_seed(20261122)
                    twin = build_vision_model(dataset, role)
                    torch.testing.assert_close(twin(images), logits, rtol=0, atol=0)
                    self.assertIsInstance(model.get_submodule(model.feature_layer), torch.nn.ReLU)
                    ids.add(model.architecture_id)
                    grids.add(model.grid_id)
            self.assertEqual(len(ids), 2)
            self.assertEqual(len(grids), 1)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            build_vision_model("cifar100", "student")
        with self.assertRaises(ValueError):
            build_vision_model("mnist", "teacher2")
        with self.assertRaises(ValueError):
            build_vision_model("mnist", "student")(torch.zeros(1, 1, 32, 32))
