# -*- coding: utf-8 -*-
#
# test_cv_data.py

import unittest

import arbor as A

"""
tests for cv_data and intersect_region
"""


class TestIntersectRegion(unittest.TestCase):
    def test_integration_axis(self):
        # One CV over two cylinders: length 10 um, radius 1 um (lateral area 20 pi um^2)
        # and length 30 um, radius 3 um (lateral area 180 pi um^2).
        tree = A.segment_tree()
        s = tree.append(A.mnpos, A.mpoint(0, 0, 0, 1), A.mpoint(10, 0, 0, 1), tag=1)
        tree.append(s, A.mpoint(10, 0, 0, 3), A.mpoint(40, 0, 0, 3), tag=2)
        cell = A.cable_cell(
            A.morphology(tree), A.decor(), A.label_dict(), A.cv_policy_single()
        )
        cvs = A.cv_data(cell)
        self.assertEqual(cvs.num_cv, 1)

        # (tag 1) is 1/4 of the CV by length and 1/10 by area.
        by_length = A.intersect_region("(tag 1)", cvs, "length")
        by_area = A.intersect_region("(tag 1)", cvs, "area")
        self.assertEqual(len(by_length), 1)
        self.assertEqual(len(by_area), 1)
        self.assertAlmostEqual(by_length[0][1], 0.25)
        self.assertAlmostEqual(by_area[0][1], 0.1)
