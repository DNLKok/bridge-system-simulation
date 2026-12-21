import unittest
from pathlib import Path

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
from bridge_sim.systems import load_module


ROOT = Path(__file__).resolve().parents[1]
MODULE = load_module(ROOT / "systems/modules/multi-landy.toml")

_SUITS = {
    "C": Denomination.CLUBS,
    "D": Denomination.DIAMONDS,
    "H": Denomination.HEARTS,
    "S": Denomination.SPADES,
    "NT": Denomination.NOTRUMP,
}
_SEATS = (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST)


def _call(value: str) -> Bid | DoubleCall | PassCall:
    if value == "PASS":
        return PassCall.PASS
    if value == "X":
        return DoubleCall.DOUBLE
    return Bid(int(value[0]), _SUITS[value[1:]])


def _context(hand: HandProfile, calls: tuple[str, ...]) -> DecisionContext:
    auction = tuple(
        AuctionEntry(_SEATS[index % 4], _call(value))
        for index, value in enumerate(calls)
    )
    seat = _SEATS[len(calls) % 4]
    last_bid = next(
        entry for entry in reversed(auction) if isinstance(entry.call, Bid)
    )
    legal_calls = _legal_calls(
        last_bid.call,
        last_bid.seat,
        1,
        seat,
    )
    return DecisionContext(
        hand=hand,
        auction=auction,
        legal_calls=legal_calls,
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def _choose(hand: HandProfile, calls: tuple[str, ...]):
    return MODULE.choose(_context(hand, calls))


def _expected_call(hand: HandProfile, calls: tuple[str, ...], expected: str) -> None:
    decision = _choose(hand, calls)
    assert decision is not None
    if expected == "X":
        assert decision.call is DoubleCall.DOUBLE
    elif expected == "PASS":
        assert decision.call is PassCall.PASS
    else:
        assert decision.call == _call(expected)


class MultiLandyTests(unittest.TestCase):
    def test_second_seat_overcalls_and_strength_limits(self) -> None:
        _expected_call(HandProfile(0, (5, 4, 2, 2)), ("1NT",), "2C")
        _expected_call(HandProfile(16, (5, 4, 2, 2)), ("1NT",), "2C")
        _expected_call(HandProfile(12, (6, 5, 1, 1)), ("1NT",), "2C")

        _expected_call(HandProfile(6, (6, 2, 3, 2)), ("1NT",), "2D")
        _expected_call(HandProfile(16, (2, 6, 3, 2)), ("1NT",), "2D")
        _expected_call(HandProfile(17, (6, 2, 3, 2)), ("1NT",), "X")

        _expected_call(HandProfile(4, (2, 5, 5, 1)), ("1NT",), "2H")
        _expected_call(HandProfile(6, (2, 5, 4, 2)), ("1NT",), "2H")
        self.assertIsNone(_choose(HandProfile(5, (2, 5, 4, 2)), ("1NT",)))

        _expected_call(HandProfile(15, (4, 3, 3, 3)), ("1NT",), "X")
        self.assertIsNone(_choose(HandProfile(14, (4, 3, 3, 3)), ("1NT",)))

    def test_both_major_call_precedes_overlapping_major_calls(self) -> None:
        _expected_call(HandProfile(10, (6, 5, 2, 0)), ("1NT",), "2C")

    def test_two_clubs_responses_and_major_selection_after_relay(self) -> None:
        opening = ("1NT", "2C", "PASS")
        cases = (
            (HandProfile(0, (5, 4, 2, 2)), "2S"),
            (HandProfile(0, (4, 4, 3, 2)), "2D"),
            (HandProfile(0, (3, 4, 3, 3)), "2D"),
            (HandProfile(0, (3, 5, 3, 2)), "2H"),
        )
        for hand, expected in cases:
            with self.subTest(shape=hand.shape):
                _expected_call(hand, opening, expected)

        relay = ("1NT", "2C", "PASS", "2D", "PASS")
        _expected_call(HandProfile(0, (6, 4, 2, 1)), relay, "2S")
        _expected_call(HandProfile(0, (4, 4, 2, 3)), relay, "2H")

    def test_two_diamonds_responses_follow_spades_hearts_priority(self) -> None:
        auction = ("1NT", "2D", "PASS")
        cases = (
            (HandProfile(0, (3, 4, 3, 3)), "3S"),
            (HandProfile(0, (4, 3, 3, 3)), "3H"),
            (HandProfile(0, (2, 4, 4, 3)), "2S"),
            (HandProfile(0, (2, 3, 4, 4)), "2H"),
        )
        for hand, expected in cases:
            with self.subTest(shape=hand.shape):
                _expected_call(hand, auction, expected)

    def test_two_major_minor_overcall_asks_only_with_minor_length_advantage(self) -> None:
        auction = ("1NT", "2H", "PASS")
        _expected_call(HandProfile(0, (2, 4, 1, 6)), auction, "3C")
        _expected_call(HandProfile(0, (2, 4, 6, 1)), auction, "3C")
        _expected_call(HandProfile(0, (2, 4, 4, 3)), auction, "PASS")

    def test_fourth_seat_calls_and_longest_suit_priority(self) -> None:
        fourth_seat = ("1NT", "PASS", "PASS")
        _expected_call(HandProfile(0, (5, 4, 2, 2)), fourth_seat, "2C")
        _expected_call(HandProfile(10, (6, 5, 2, 0)), fourth_seat, "2C")
        _expected_call(HandProfile(6, (2, 2, 6, 3)), fourth_seat, "2D")
        _expected_call(HandProfile(6, (6, 2, 3, 2)), fourth_seat, "2S")
        _expected_call(HandProfile(8, (2, 5, 6, 0)), fourth_seat, "2D")
        _expected_call(HandProfile(8, (1, 6, 6, 0)), fourth_seat, "2H")

        _expected_call(HandProfile(15, (4, 3, 3, 3)), fourth_seat, "X")
        self.assertIsNone(
            _choose(HandProfile(12, (4, 3, 3, 3)), fourth_seat)
        )

    def test_fourth_seat_major_strength_and_partner_pass(self) -> None:
        fourth_seat = ("1NT", "PASS", "PASS")
        _expected_call(HandProfile(6, (6, 2, 3, 2)), fourth_seat, "2S")
        self.assertIsNone(
            _choose(HandProfile(17, (6, 2, 3, 2)), fourth_seat)
        )

        partner_turn = ("1NT", "PASS", "PASS", "2H", "PASS")
        _expected_call(HandProfile(0, (2, 4, 1, 6)), partner_turn, "PASS")

    def test_fourth_seat_two_clubs_keeps_the_same_responses(self) -> None:
        partner_turn = ("1NT", "PASS", "PASS", "2C", "PASS")
        _expected_call(HandProfile(0, (5, 4, 2, 2)), partner_turn, "2S")

    def test_rules_do_not_apply_to_other_openings_or_when_lho_competes(self) -> None:
        self.assertIsNone(_choose(HandProfile(8, (5, 4, 2, 2)), ("1H",)))
        self.assertIsNone(
            _choose(
                HandProfile(0, (5, 4, 2, 2)),
                ("1NT", "2C", "2D"),
            )
        )


if __name__ == "__main__":
    unittest.main()
