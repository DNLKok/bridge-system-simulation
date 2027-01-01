import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bridge_sim import (
    AuctionEntry,
    Bid,
    DecisionContext,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
    Vulnerability,
)
from bridge_sim.auction import _legal_calls
from bridge_sim.auction_assistant import _auction_conditions
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import load_module, load_system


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
    def test_balanced_fourth_seat_one_notrump_over_suit_responses(self) -> None:
        auctions = (
            ("1C", "1D"), ("1C", "1H"), ("1C", "1S"),
            ("1D", "1H"), ("1D", "1S"), ("1H", "1S"),
        )
        for system_path in ("simple-overcalls.toml", "standard-test.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_path)
            for opening, response in auctions:
                for hcp, shape, expected in (
                    (14, (4, 3, 3, 3), False),
                    (15, (4, 3, 3, 3), True),
                    (18, (5, 3, 3, 2), True),
                    (19, (4, 3, 3, 3), False),
                    (16, (5, 4, 2, 2), False),
                ):
                    with self.subTest(system=system_path, opening=opening, response=response, hcp=hcp, shape=shape):
                        hand = HandProfile(hcp, shape, suit_honors=("", "", "", ""))
                        bid = system.choose_call(_fourth_seat_context(hand, opening, response))
                        self.assertEqual(bid == _bid("1NT"), expected)

    def test_fourth_seat_one_notrump_dealer_constraints(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        hand = HandProfile(17, (4, 3, 3, 3), suit_honors=("AKQJ", "AK", "", ""))
        turn = _fourth_seat_context(hand, "1C", "1D")
        condition = system.dealer_call_condition(turn, _bid("1NT"))
        self.assertTrue(condition.selects_call)
        for cards, expected in (
            ("SAKQJ, HAKT, D432, C432", True),
            ("SAKQT, HKQ9, D432, C432", False),
            ("SAKQJ, HAKQ, D432, C432", False),
            ("SAKQJ9, HAKT8, D43, C42", False),
        ):
            with self.subTest(cards=cards), TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.WEST, Vulnerability.NONE, condition.expressions, generate=1000,
                ).replace("vulnerable none", f"vulnerable none\npredeal west {cards}")
                path = Path(directory) / "fourth-seat-1nt.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

        auction = turn.auction + (
            AuctionEntry(Seat.WEST, _bid("1NT")),
            AuctionEntry(Seat.NORTH, _bid("2C")),
            AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        conditions = dict(_auction_conditions(
            Seat.SOUTH, auction, Seat.NORTH, system, system, Vulnerability.NONE, frozenset(),
        ))
        self.assertIn("hcp(west) >= 15", conditions["west 1NT"])
        self.assertIn("hcp(west) <= 18", conditions["west 1NT"])
        self.assertIn("shape(west", conditions["west 1NT"])

    def test_dutch_doubleton_enables_fourth_seat_after_preempt_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        takeout = HandProfile(12, (4, 2, 5, 2), (4, 0, 8, 0))
        self.assertIs(
            system.choose_call(_fourth_seat_context(takeout, "1C", "1H")),
            DoubleCall.DOUBLE,
        )

        preempt = HandProfile(
            8, (6, 3, 2, 2), (8, 0, 0, 0),
            suit_honors=("AKJ", "", "", ""),
            suit_intermediates=("T9", "", "", ""),
        )
        self.assertEqual(
            system.choose_call(_fourth_seat_context(preempt, "1C", "1H")),
            _bid("2S"),
        )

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

    def test_one_notrump_response_uses_two_level_overcall_thresholds(self) -> None:
        cases = (
            HandProfile(8, (3, 6, 3, 1), (0, 4, 4, 0)),
            HandProfile(8, (3, 7, 2, 1), (5, 0, 3, 0)),
        )
        for hand in cases:
            with self.subTest(shape=hand.shape, hcp=hand.hcp):
                decision = MODULE.choose(
                    _fourth_seat_context(hand, "1C", "1NT")
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, _bid("2H"))

        weak_suit = HandProfile(8, (3, 6, 3, 1), (3, 3, 2, 0))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(weak_suit, "1C", "1NT"))
        )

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

    def test_raise_doubles_mirror_direct_takeout_shapes(self) -> None:
        cases = (
            (HandProfile(12, (4, 3, 3, 3)), "1C", "2C"),
            (HandProfile(10, (4, 4, 4, 1), (4, 3, 3, 0)), "1C", "2C"),
            (HandProfile(12, (4, 3, 3, 3)), "1D", "2D"),
            (HandProfile(10, (4, 4, 1, 4), (4, 3, 0, 3)), "1D", "2D"),
            (HandProfile(12, (4, 2, 4, 3)), "1H", "2H"),
            (HandProfile(10, (4, 1, 4, 4), (4, 1, 3, 2)), "1H", "2H"),
            (HandProfile(12, (2, 4, 4, 3)), "1S", "2S"),
            (HandProfile(10, (1, 4, 4, 4), (0, 4, 3, 3)), "1S", "2S"),
            (HandProfile(19, (4, 3, 3, 3)), "1S", "2S"),
        )
        for hand, opening, response in cases:
            with self.subTest(opening=opening, shape=hand.shape, hcp=hand.hcp):
                decision = MODULE.choose(
                    _fourth_seat_context(hand, opening, response)
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertIs(decision.call, DoubleCall.DOUBLE)

        too_weak = HandProfile(9, (4, 2, 4, 3))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(too_weak, "1H", "2H"))
        )

    def test_one_notrump_response_uses_regular_takeout_double(self) -> None:
        cases = (
            (HandProfile(12, (4, 3, 3, 3)), "1C"),
            (HandProfile(10, (4, 4, 1, 4), (4, 3, 0, 3)), "1D"),
            (HandProfile(12, (4, 2, 4, 3)), "1H"),
            (HandProfile(12, (2, 4, 4, 3)), "1S"),
            (HandProfile(19, (4, 3, 3, 3)), "1S"),
        )
        for hand, opening in cases:
            with self.subTest(opening=opening, shape=hand.shape, hcp=hand.hcp):
                decision = MODULE.choose(
                    _fourth_seat_context(hand, opening, "1NT")
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertIs(decision.call, DoubleCall.DOUBLE)

        overcall_and_double = HandProfile(
            12, (4, 3, 6, 0), (4, 3, 4, 1)
        )
        decision = MODULE.choose(
            _fourth_seat_context(overcall_and_double, "1C", "1NT")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, _bid("2D"))

    def test_one_major_response_takeout_doubles(self) -> None:
        minor_takeout = HandProfile(11, (2, 2, 5, 4), (1, 1, 6, 3))
        decision = MODULE.choose(
            _fourth_seat_context(minor_takeout, "1H", "1S")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        stronger_minor_hand = HandProfile(12, (2, 2, 5, 4), (1, 1, 7, 3))
        decision = MODULE.choose(
            _fourth_seat_context(stronger_minor_hand, "1H", "1S")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        four_four_minors = HandProfile(11, (2, 3, 4, 4), (2, 2, 4, 3))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(four_four_minors, "1H", "1S"))
        )

        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for hand, expected in (
            (HandProfile(15, (1, 3, 4, 5), (0, 7, 6, 2)), DoubleCall.DOUBLE),
            (HandProfile(12, (1, 2, 6, 4), (0, 1, 6, 5)), DoubleCall.DOUBLE),
            (HandProfile(10, (1, 2, 6, 4), (0, 1, 6, 3)), _bid("2D")),
            (HandProfile(12, (3, 2, 3, 5), (1, 1, 3, 7)), _bid("2C")),
        ):
            with self.subTest(hand=hand):
                turn = _fourth_seat_context(hand, "1H", "1S")
                self.assertEqual(system.choose_call(turn), expected)

        major_takeout = HandProfile(11, (4, 4, 3, 2), (4, 4, 3, 0))
        decision = MODULE.choose(
            _fourth_seat_context(major_takeout, "1C", "1D")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

    def test_minor_takeout_priority_is_reflected_in_dealer_conditions(self) -> None:
        hand = HandProfile(15, (1, 3, 4, 5), (0, 7, 6, 2))
        turn = _fourth_seat_context(hand, "1H", "1S")
        for call, possible in ((DoubleCall.DOUBLE, True), (_bid("2C"), False)):
            with self.subTest(call=call), TemporaryDirectory() as directory:
                condition = MODULE.dealer_call_condition(turn, call)
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(
                    Seat.WEST, Vulnerability.NONE, condition.expressions, generate=1000,
                ).replace("vulnerable none", "vulnerable none\npredeal west S7, HAKT, DKQJ7, CQ9873")
                path = Path(directory) / "minor-takeout.dealer"
                path.write_text(script, encoding="utf-8")
                if possible:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_minor_response_takeout_double_preempts_other_minor_overcall(self) -> None:
        hand = HandProfile(12, (4, 2, 5, 2), (4, 0, 8, 0))
        decision = MODULE.choose(_fourth_seat_context(hand, "1C", "1H"))
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        short_response_suit = HandProfile(11, (4, 1, 4, 4), (4, 1, 3, 3))
        decision = MODULE.choose(
            _fourth_seat_context(short_response_suit, "1C", "1H")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        one_spade_and_four_hearts = HandProfile(
            11, (1, 4, 4, 4), (0, 4, 4, 3)
        )
        decision = MODULE.choose(
            _fourth_seat_context(one_spade_and_four_hearts, "1D", "1S")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        long_clubs = HandProfile(11, (4, 2, 2, 5), (4, 0, 0, 7))
        decision = MODULE.choose(
            _fourth_seat_context(long_clubs, "1D", "1H")
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

    def test_already_bid_suits_and_other_notrump_auctions_are_excluded(self) -> None:
        opponent_suit = HandProfile(5, (3, 3, 6, 1), (0, 0, 5, 0))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(opponent_suit, "1C", "1D"))
        )

        notrump_response = HandProfile(10, (3, 6, 3, 1), (0, 10, 0, 0))
        self.assertIsNone(
            MODULE.choose(_fourth_seat_context(notrump_response, "1C", "2NT"))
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
