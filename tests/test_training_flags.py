# Copyright 2026 CNRS
# Authors: Stefan Barbu, Kazem Ardaneh, Esteban Carlin
#
# This work is licensed under the Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# To view a copy of this license, visit
# http://creativecommons.org/licenses/by-nc-sa/4.0/

"""Training-flag tests: the plateau scheduler."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

from phenonn.training.train_full_ram import create_optimizer_and_scheduler


def _args(**kwargs):
    base = dict(
        learning_rate=3e-4,
        weight_decay=1e-5,
        fused_adam=False,
        lr_patience=5,
        lr_factor=0.5,
        patience=11,
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


class TestScheduler(unittest.TestCase):
    def test_patience_and_factor_are_honoured(self):
        logger = mock.Mock()
        model = nn.Linear(2, 3)
        _, scheduler = create_optimizer_and_scheduler(
            _args(lr_patience=2, lr_factor=0.25), model, torch.device("cpu"), logger
        )
        self.assertEqual(scheduler.patience, 2)
        self.assertAlmostEqual(scheduler.factor, 0.25)

    def test_collision_warns(self):
        logger = mock.Mock()
        model = nn.Linear(2, 3)
        create_optimizer_and_scheduler(
            _args(lr_patience=5, patience=5), model, torch.device("cpu"), logger
        )
        logger.warning.assert_called_once()

    def test_default_reproduces_the_old_scheduler(self):
        logger = mock.Mock()
        model = nn.Linear(2, 3)
        _, scheduler = create_optimizer_and_scheduler(
            _args(), model, torch.device("cpu"), logger
        )
        self.assertEqual(scheduler.patience, 5)
        self.assertAlmostEqual(scheduler.factor, 0.5)
        logger.warning.assert_not_called()


if __name__ == "__main__":
    unittest.main()
