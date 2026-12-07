"""Regression checks for the UCI data loader."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from benchmark import load_cleveland


class ClevelandDataTest(TestCase):
    """Exercise the actual CSV parser without downloading patient data."""

    def test_maps_labels_and_keeps_missing_values_outside_target(self) -> None:
        """Keep unknown measurements missing and map a severity of four to one."""
        with TemporaryDirectory() as directory:
            data = Path(directory) / "cleveland.data"
            data.write_text(
                "63,1,1,145,233,1,2,150,0,2.3,3,?,6,0\n"
                "67,1,4,160,286,0,2,108,1,1.5,2,3,3,4\n",
                encoding="utf-8",
            )
            features, target = load_cleveland(data)

        self.assertEqual(features.shape, (2, 13))
        self.assertEqual(target.tolist(), [0, 1])
        self.assertTrue(features["ca"].isna().iloc[0])
