# -*- coding: utf-8 -*-

import copy
import unittest
import arbor as A
from arbor import units as U

"""
Tests for decor and decoration wrappers.
TODO: Coverage for more than just i_clamp.
"""


class TestDecorClasses(unittest.TestCase):
    def test_decor_copy(self):
        decor = A.decor()
        decor.paint("(all)", A.density("pas"))

        for copier in (copy.copy, copy.deepcopy, A.decor):
            with self.subTest(copier=copier):
                clone = copier(decor)
                self.assertIsNot(clone, decor)
                self.assertEqual(len(clone.paintings()), 1)
                region, mechanism = clone.paintings()[0]
                self.assertEqual(region, "(all)")
                self.assertEqual(mechanism.mech.name, "pas")
                clone.paint("(all)", A.density("hh"))
                self.assertEqual(len(clone.paintings()), 2)
                self.assertEqual(len(decor.paintings()), 1)

    def test_i_clamp(self):
        # Constant amplitude i_clamp:
        clamp = A.i_clamp(10 * U.nA)
        self.assertEqual(0, clamp.frequency)
        self.assertEqual([(0, 10)], clamp.envelope)

        clamp = A.i_clamp(current=10 * U.nA, frequency=20 * U.kHz)
        self.assertEqual(20, clamp.frequency)
        self.assertEqual([(0, 10)], clamp.envelope)

        # Square pulse:
        clamp = A.i_clamp(100 * U.ms, 20 * U.ms, 3 * U.nA)
        self.assertEqual(0, clamp.frequency)
        self.assertEqual([(100, 3), (120, 3), (120, 0)], clamp.envelope)

        clamp = A.i_clamp(100 * U.ms, 20 * U.ms, 3 * U.nA, frequency=7 * U.kHz)
        self.assertEqual(7, clamp.frequency)
        self.assertEqual([(100, 3), (120, 3), (120, 0)], clamp.envelope)

        # Explicit envelope:
        envelope = [(1, 10), (3, 30), (5, 50), (7, 0)]
        clamp = A.i_clamp([(t * U.ms, i * U.nA) for t, i in envelope])
        self.assertEqual(0, clamp.frequency)
        self.assertEqual(envelope, clamp.envelope)

        clamp = A.i_clamp(
            [(t * U.ms, i * U.nA) for t, i in envelope], frequency=7 * U.kHz
        )
        self.assertEqual(7, clamp.frequency)
        self.assertEqual(envelope, clamp.envelope)
