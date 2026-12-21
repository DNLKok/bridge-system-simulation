import unittest
from pathlib import Path

from bridge_sim import (
    AuctionEntry,
    Bid,
    DecisionContext,
    Denomination,
    HandProfile,
    PassCall,
    Seat,
    Vulnerability,
)
from bridge_sim.auction import _legal_calls
from bridge_sim.systems import load_module


ROOT = Path(__file__).resolve().parents[1]
MODULE = load_module(ROOT / "systems/modules/fourth-seat-interference.toml")

_SUITS = {
    "C": Denomination.CLUBS,
    "D": Denomination.DIAMONDS,
    "H": Denomination.HEARTS,
    "S": Denomination.SPADES,
    "NT": Denomination.NOTRUMP,
}


def _bid(value: str) -> Bid:
    return Bid(int(value[0]), _SUITS[value[1:]])


def _fourth_seat_context(
    hand: HandProfile,
    opening: str,
    response: str,
) -> DecisionContext:
    opening_bid = _bid(opening)
    response_bid = _bid(response)
    return DecisionContext(
        hand=hand,
        auction=(
            AuctionEntry(Seat.NORTH, opening_bid),
            AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, response_bid),
        ),
        legal_calls=_legal_calls(response_bid, Seat.SOUTH, 1, Seat.WEST),
        seat=Seat.WEST,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class FourthSeatInterferenceTests(unittest.TestCase):
    def test_two_level_new_suit_response_length_and_suit_hcp_alternatives(self) -> None:
        cases = (
            (
                HandProfile(8, (3, 6, 3, 1), (0, 4, 4, 0)),
                "2H",
            ),
            (
                HandProfile(8, (3, 7, 2, 1), (5, 0, 3, 0)),
                "2H",
            ),
        )
        for hand, expected in cases:
            with self.subTest(shape=hand.shape, hcp=hand.hcp):
                decision = MODULE.choose(
                    _fourth_seat_context(hand, "1C", "2D")
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, _bid(expected))

        forcing_two_over_one = HandProfile(8, (1, 6, 3, 3), (0, 4, 4, 0))
        decision = MODULE.choose(
            _fourth_seat_context(forcing_two_over_one, "1S", "2C")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, _bid("2H"))

        weak_suit = HandProfile(8, (3, 6, 3, 1), (3, 3, 2, 0))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(weak_suit, "1C", "2D"))
        )

    def test_raised_opening_suit_uses_shortness_and_either_strength_route(self) -> None:
        cases = (
            (
                HandProfile(10, (3, 5, 4, 1), (0, 0, 10, 0)),
                "2H",
            ),
            (
                HandProfile(6, (3, 6, 3, 1), (6, 0, 0, 0)),
                "2H",
            ),
        )
        for hand, expected in cases:
            with self.subTest(shape=hand.shape, hcp=hand.hcp):
                decision = MODULE.choose(
                    _fourth_seat_context(hand, "1C", "2C")
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, _bid(expected))

        too_long_in_opened_suit = HandProfile(10, (3, 5, 3, 2), (0, 0, 9, 1))
        self.assertIsNone(
            MODULE.choose(
                _fourth_seat_context(too_long_in_opened_suit, "1C", "2C")
            )
        )

        two_level_new_suit = HandProfile(6, (3, 6, 3, 1), (6, 0, 0, 0))
        self.assertIsNone(
            MODULE.choose(
                _fourth_seat_context(two_level_new_suit, "1D", "2C")
            )
        )

    def test_longest_suit_then_major_then_cheapest_selection(self) -> None:
        both_majors = HandProfile(8, (6, 6, 0, 1), (4, 4, 0, 0))
        decision = MODULE.choose(
            _fourth_seat_context(both_majors, "1C", "2D")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, _bid("2H"))

        major_over_minor = HandProfile(8, (0, 6, 6, 1), (0, 4, 4, 0))
        decision = MODULE.choose(
            _fourth_seat_context(major_over_minor, "1C", "2S")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, _bid("3H"))

        both_minors = HandProfile(8, (0, 1, 6, 6), (0, 0, 4, 4))
        decision = MODULE.choose(
            _fourth_seat_context(both_minors, "1H", "2S")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, _bid("3C"))

    def test_one_level_response_uses_long_suit_rule_or_standard_overcall(self) -> None:
        long_weak_hand = HandProfile(5, (3, 6, 3, 1), (0, 5, 0, 0))
        decision = MODULE.choose(
            _fourth_seat_context(long_weak_hand, "1C", "1D")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, _bid("1H"))

        standard_overcall = HandProfile(8, (5, 3, 3, 2), (3, 2, 3, 0))
        decision = MODULE.choose(
            _fourth_seat_context(standard_overcall, "1C", "1D")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, _bid("1S"))

    def test_already_bid_suits_and_notrump_response_are_excluded(self) -> None:
        opponent_suit = HandProfile(5, (3, 3, 6, 1), (0, 0, 5, 0))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(opponent_suit, "1C", "1D"))
        )

        notrump_response = HandProfile(10, (3, 6, 3, 1), (0, 10, 0, 0))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(notrump_response, "1C", "1NT"))
        )

    def test_tier_specific_suit_hcp_is_available_to_dealer_constraints(self) -> None:
        hand = HandProfile(8, (3, 6, 3, 1), (0, 4, 4, 0))
        context = _fourth_seat_context(hand, "1C", "2D")
        condition = MODULE.dealer_call_condition(context, _bid("2H"))
        self.assertIn(
            "hcp(west, hearts) >= 4",
            " ".join(condition.expressions),
        )


if __name__ == "__main__":
    unittest.main()
