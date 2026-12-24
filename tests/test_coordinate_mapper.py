import unittest

import numpy as np
import cv2

from scripts.coordinate_mapper import (
    TABLE_HEIGHT_MM,
    TABLE_WIDTH_MM,
    compute_homography,
)
from laser_calibration.table_geometry import TABLE


class CoordinateMapperGeometryTests(unittest.TestCase):
    def test_mapping_dimensions_match_shared_table_geometry(self):
        self.assertEqual(TABLE_WIDTH_MM, TABLE.INNER_LENGTH_MM)
        self.assertEqual(TABLE_HEIGHT_MM, TABLE.INNER_BREADTH_MM)

    def test_homography_maps_source_corners_to_table_bounds(self):
        homography = compute_homography()
        source_corners = np.array(
            [[[100, 100]], [[700, 100]], [[700, 500]], [[100, 500]]],
            dtype=np.float32,
        )

        mapped_corners = cv2.perspectiveTransform(source_corners, homography)

        expected_corners = np.array(
            [
                [[0, 0]],
                [[TABLE.INNER_LENGTH_MM, 0]],
                [[TABLE.INNER_LENGTH_MM, TABLE.INNER_BREADTH_MM]],
                [[0, TABLE.INNER_BREADTH_MM]],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(mapped_corners, expected_corners, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
