import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from unittest.mock import patch

from scripts import coordinate_mapper


class CoordinateMapperOutputTests(unittest.TestCase):
    def test_empty_results_replace_stale_csv_and_json(self):
        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory)
            csv_path = results_dir / "world_coordinates.csv"
            json_path = results_dir / "world_coordinates.json"
            csv_path.write_text("stale,data\nold,coordinate\n", encoding="utf-8")
            json_path.write_text('[{"stale": true}]', encoding="utf-8")

            with patch.object(coordinate_mapper, "RESULTS_DIR", results_dir):
                coordinate_mapper.write_world_coordinates([])

            with csv_path.open(newline="", encoding="utf-8") as output_file:
                rows = list(csv.reader(output_file))

            self.assertEqual(
                rows,
                [[
                    "Image",
                    "Ball ID",
                    "Class",
                    "Pixel X",
                    "Pixel Y",
                    "World X (mm)",
                    "World Y (mm)",
                ]],
            )
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), [])


    def test_visualization_creates_missing_mapping_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            mapping_dir = Path(directory) / "mapping"
            image_path = Path(directory) / "input.jpg"
            image = np.zeros((480, 640, 3), dtype=np.uint8)

            with (
                patch.object(coordinate_mapper, "MAPPING_DIR", mapping_dir),
                patch.object(cv2, "imread", return_value=image),
            ):
                coordinate_mapper.draw_grid_and_points(
                    image_path,
                    [],
                    np.eye(3, dtype=np.float32),
                    np.zeros((5, 1), dtype=np.float32),
                    np.eye(3, dtype=np.float32),
                )

            self.assertTrue(mapping_dir.is_dir())
            self.assertTrue((mapping_dir / image_path.name).is_file())


if __name__ == "__main__":
    unittest.main()
