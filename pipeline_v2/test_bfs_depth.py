"""Unit tests for variable BFS depth (K) and unbounded BFS in step5c_align_match.py.

Usage:
  python3 pipeline_v2/test_bfs_depth.py
"""
import unittest
import sys
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step5c_align_match import bfs_path


class TestBFSDepth(unittest.TestCase):
    def setUp(self):
        # Build a synthetic linear chain: A -> B -> C -> D -> E -> F -> G -> H (7 hops)
        # and a shortcut: A -> F (1 hop)
        # and an isolated node X
        self.adj = {
            "A": {"B", "F"},
            "B": {"C"},
            "C": {"D"},
            "D": {"E"},
            "E": {"F"},
            "F": {"G"},
            "G": {"H"},
            "X": set()
        }

    def test_same_node(self):
        self.assertTrue(bfs_path(self.adj, "A", "A", max_d=1))
        self.assertTrue(bfs_path(self.adj, "A", "A", max_d=0))

    def test_direct_edge_k1(self):
        self.assertTrue(bfs_path(self.adj, "A", "B", max_d=1))
        self.assertFalse(bfs_path(self.adj, "A", "C", max_d=1))

    def test_multi_hop_k(self):
        # A -> B -> C is 2 hops
        self.assertTrue(bfs_path(self.adj, "A", "C", max_d=2))
        self.assertFalse(bfs_path(self.adj, "A", "D", max_d=2))

        # A -> B -> C -> D is 3 hops
        self.assertTrue(bfs_path(self.adj, "A", "D", max_d=3))
        self.assertFalse(bfs_path(self.adj, "A", "E", max_d=3))

        # A -> H is 7 hops via linear chain, or 3 hops via A -> F -> G -> H
        self.assertTrue(bfs_path(self.adj, "A", "H", max_d=3))
        self.assertFalse(bfs_path(self.adj, "A", "H", max_d=2))

    def test_unbounded_bfs(self):
        # When max_d <= 0, BFS should be unbounded
        # B -> H is 6 hops (B -> C -> D -> E -> F -> G -> H)
        self.assertFalse(bfs_path(self.adj, "B", "H", max_d=3))
        self.assertFalse(bfs_path(self.adj, "B", "H", max_d=5))
        self.assertTrue(bfs_path(self.adj, "B", "H", max_d=6))
        self.assertTrue(bfs_path(self.adj, "B", "H", max_d=0))   # Unbounded
        self.assertTrue(bfs_path(self.adj, "B", "H", max_d=-1))  # Unbounded

    def test_unreachable(self):
        self.assertFalse(bfs_path(self.adj, "A", "X", max_d=3))
        self.assertFalse(bfs_path(self.adj, "A", "X", max_d=0))
        self.assertFalse(bfs_path(self.adj, "X", "A", max_d=0))


if __name__ == "__main__":
    unittest.main()
