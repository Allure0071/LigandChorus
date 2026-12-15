"""Exact checks of the joint quota solver using small categorical data."""
from collections import Counter
from itertools import combinations
from random import Random
from unittest import TestCase

from reproduction.enzyme_v4.scripts.repair_v4_quotas import select


class TestQuotas(TestCase):
    def test_cross_family_conflict(self):
        # Taking the first record greedily would block both remaining records.
        pairs = [("a", "x"), ("b", "x"), ("a", "y")]
        self.assertEqual(select(pairs, 1, [(1, i) for i in range(3)], (1, 1)), [1, 2])

    def test_parallel_edges_old_slots_and_repeated_run(self):
        pairs = [("a", "x")] * 3 + [("b", "x"), ("b", "y")]
        ranks = [(2, 1), (1, 0), (1, 1), (1, 2), (1, 3)]
        for _ in range(2):
            self.assertEqual(select(pairs, 2, ranks), [0, 1, 4])
        self.assertEqual(select(pairs[:2], 0, ranks[:2]), [0, 1])

    def test_exhaustive_objectives(self):
        rng = Random(17)
        for _ in range(32):
            pairs = [(rng.randrange(4), rng.randrange(5)) for _ in range(9)]
            priorities = [(rng.choice([1, 2]), i) for i in range(9)]
            keep = select(pairs, 4, priorities, (2, 2))

            def score(ids):
                left = Counter(pairs[i][0] for i in ids)
                right = Counter(pairs[i][1] for i in ids)
                if max((*left.values(), *right.values()), default=0) > 2:
                    return (-1,)
                return (len(ids), len(left), sum(i < 4 for i in ids), len(right),
                        sum(priorities[i][0] == 1 for i in ids))

            expected = max(score(ids) for n in range(10) for ids in combinations(range(9), n))
            self.assertEqual(score(keep), expected)
