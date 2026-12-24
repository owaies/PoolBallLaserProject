import csv
import json
import tempfile
import unittest
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
