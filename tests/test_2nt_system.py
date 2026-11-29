from __future__ import annotations

from itertools import product
from pathlib import Path
import unittest

from bridge_sim import (
    AuctionEntry,
    Bid,
    Call,
    DecisionContext,
    Denomination,
    HandProfile,
    PassCall,
    Seat,
    Vulnerability,
    load_system,
)
from bridge_sim.systems import _parse_condition


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PATH = ROOT / "systems" / "2nt-system.toml"
AUCTION = (
    AuctionEntry(Seat.NORTH, Bid(2, Denomination.NOTRUMP)),
    AuctionEntry(Seat.EAST, PassCall.PASS),
)
LEGAL_CALLS: frozenset[Call] = frozenset(
    {
        PassCall.PASS,
        *(
            Bid(level, denomination)
            for level in range(3, 8)
            for denomination in Denomination
        ),
    }
)


def _context(hand: HandProfile) -> DecisionContext:
    return DecisionContext(
        hand=hand,
        auction=AUCTION,
        legal_calls=LEGAL_CALLS,
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def _hcp_capacity(suit_length: int) -> int:
    return (0, 4, 7, 9, 10)[min(suit_length, 4)]


class TwoNTSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(SYSTEM_PATH)
        cls.module = cls.system.modules[0]

    def choose(self, hand: HandProfile) -> Call | None:
        decision = self.module.choose(_context(hand))
        return None if decision is None else decision.call

    def test_priority_and_strength_thresholds(self) -> None:
        expectations = (
            (HandProfile(2, (3, 3, 3, 4)), PassCall.PASS),
            (HandProfile(3, (3, 1, 5, 4)), Bid(3, Denomination.SPADES)),
            (HandProfile(9, (3, 3, 4, 3)), Bid(3, Denomination.NOTRUMP)),
            (HandProfile(10, (3, 3, 4, 3)), Bid(4, Denomination.NOTRUMP)),
            (HandProfile(0, (3, 3, 7, 0)), Bid(4, Denomination.SPADES)),
            (HandProfile(0, (3, 3, 0, 7)), Bid(4, Denomination.HEARTS)),
            (HandProfile(3, (3, 3, 7, 0)), Bid(4, Denomination.SPADES)),
            (HandProfile(10, (2, 2, 7, 2)), Bid(4, Denomination.NOTRUMP)),
            (HandProfile(5, (3, 1, 5, 4)), Bid(3, Denomination.SPADES)),
            (HandProfile(3, (6, 3, 2, 2)), Bid(4, Denomination.DIAMONDS)),
            (HandProfile(3, (3, 6, 2, 2)), Bid(4, Denomination.CLUBS)),
            (HandProfile(3, (5, 5, 2, 1)), Bid(3, Denomination.HEARTS)),
        )
        for hand, expected in expectations:
            with self.subTest(hand=hand):
                self.assertEqual(self.choose(hand), expected)

    def test_balanced_four_card_major_notrump_and_empty_doubleton(self) -> None:
        expectations = (
            (
                HandProfile(10, (4, 3, 3, 3), (3, 2, 2, 3)),
                Bid(4, Denomination.NOTRUMP),
            ),
            (
                HandProfile(9, (4, 3, 3, 3), (3, 2, 2, 2)),
                Bid(3, Denomination.NOTRUMP),
            ),
            (
                HandProfile(10, (4, 3, 2, 4), (3, 3, 0, 4)),
                Bid(3, Denomination.CLUBS),
            ),
            (
                HandProfile(10, (4, 3, 2, 4), (3, 3, 1, 3)),
                Bid(4, Denomination.NOTRUMP),
            ),
            (
                HandProfile(10, (5, 3, 2, 3), (5, 2, 1, 2)),
                Bid(3, Denomination.HEARTS),
            ),
        )
        for hand, expected in expectations:
            with self.subTest(hand=hand):
                self.assertEqual(self.choose(hand), expected)

    def test_max_suit_hcp_condition_requires_suit_profile(self) -> None:
        condition = _parse_condition(
            {
                "suit": "diamonds",
                "min_suit_length": 2,
                "max_suit_length": 2,
                "max_suit_hcp": 0,
            },
            0,
            {},
        )
        self.assertTrue(condition.matches(_context(HandProfile(0, (3, 4, 2, 4), (0, 0, 0, 0)))))
        self.assertFalse(condition.matches(_context(HandProfile(1, (3, 4, 2, 4), (0, 0, 1, 0)))))
        self.assertIn(
            "(hcp(south, diamonds) <= 0)",
            condition.dealer_expression(Seat.SOUTH) or "",
        )
        with self.assertRaisesRegex(ValueError, "per-suit HCP"):
            condition.matches(_context(HandProfile(0, (3, 4, 2, 4))))

    def test_every_shape_strength_and_zero_hcp_class_has_a_bid(self) -> None:
        uncovered: list[
            tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
        ] = []
        for shape in (
            (spades, hearts, diamonds, clubs)
            for spades in range(14)
            for hearts in range(14)
            for diamonds in range(14)
            for clubs in range(14)
            if spades + hearts + diamonds + clubs == 13
        ):
            hcp_classes: dict[
                tuple[str, tuple[bool, ...]], tuple[int, int, int, int]
            ] = {}
            capacities = (
                _hcp_capacity(shape[0]),
                _hcp_capacity(shape[1]),
                _hcp_capacity(shape[2]),
                _hcp_capacity(shape[3]),
            )
            for spades_hcp, hearts_hcp, diamonds_hcp, clubs_hcp in product(
                range(capacities[0] + 1),
                range(capacities[1] + 1),
                range(capacities[2] + 1),
                range(capacities[3] + 1),
            ):
                suit_hcp = (spades_hcp, hearts_hcp, diamonds_hcp, clubs_hcp)
                total_hcp = sum(suit_hcp)
                if total_hcp > 37:
                    continue
                strength = (
                    "weak" if total_hcp <= 2 else "game" if total_hcp <= 9 else "slam"
                )
                zero_suits = tuple(points == 0 for points in suit_hcp)
                hcp_classes.setdefault((strength, zero_suits), suit_hcp)

            for suit_hcp in hcp_classes.values():
                hand = HandProfile(sum(suit_hcp), shape, suit_hcp)
                if self.choose(hand) is None:
                    uncovered.append((shape, suit_hcp))

        self.assertFalse(uncovered, uncovered[:10])


if __name__ == "__main__":
    unittest.main()
