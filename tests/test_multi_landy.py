import unittest
import tempfile
from dataclasses import replace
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
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import PublicFitState, _context_with_public_signals, load_module, load_system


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

    def test_two_diamonds_overcaller_corrects_to_own_major(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        hands = (
            (HandProfile(10, (2, 6, 3, 2)), ("PASS", "3H", "PASS", "4H")),
            (HandProfile(10, (6, 2, 3, 2)), ("2S", "PASS", "3S", "PASS")),
        )
        for hand, expected_calls in hands:
            for response, expected in zip(("2H", "2S", "3H", "3S"), expected_calls):
                with self.subTest(shape=hand.shape, response=response):
                    auction = ("1NT", "2D", "PASS", response, "PASS")
                    _expected_call(hand, auction, expected)
                    self.assertEqual(system.choose_call(_context(hand, auction)), _call(expected))

        self.assertIsNone(_choose(
            HandProfile(10, (6, 2, 3, 2)), ("1NT", "2D", "PASS", "3H", "3S"),
        ))
        self.assertIsNone(_choose(
            HandProfile(10, (2, 2, 6, 3)),
            ("1NT", "PASS", "PASS", "2D", "PASS", "3H", "PASS"),
        ))

    def test_direct_major_fit_uses_pass_blast_invite(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for major, hand in (("H", HandProfile(8, (2, 3, 4, 4))), ("S", HandProfile(8, (3, 2, 4, 4)))):
            for minimum, maximum, expected in (("PASS", "PASS", "PASS"), ("PASS", f"4{major}", f"3{major}"), (f"4{major}", f"4{major}", f"4{major}")):
                calls_seen = []

                def evaluate(calls, suit, hcp_range):
                    calls_seen.append((tuple(calls), suit, hcp_range))
                    return _call(minimum), _call(maximum)

                initial = replace(
                    _context(hand, ("1NT", f"2{major}", "PASS")),
                    pass_blast_invite_evaluator=evaluate,
                )
                with self.subTest(major=major, minimum=minimum, maximum=maximum):
                    self.assertEqual(system.choose_call(initial), _call(expected))
                    self.assertEqual(calls_seen[0][:2], ((PassCall.PASS, _call(f"4{major}")), _SUITS[major]))
                    if expected != "PASS":
                        state = _context_with_public_signals(
                            _context(HandProfile(8, (2, 5, 4, 2)), ("1NT", f"2{major}", "PASS", expected, "PASS")),
                            system.modules, system.fallback,
                        )
                        self.assertEqual(state.fit_states[_SUITS[major]].public, PublicFitState.FIT_ESTABLISHED)
                        self.assertEqual(state.invitation, expected.startswith("3"))

            for winner in ("PASS", f"4{major}"):
                seen = []

                def evaluate_invitation(calls, _bounds):
                    seen.append(tuple(calls))
                    return _call(winner)

                initial = replace(
                    _context(
                        HandProfile(8, (2, 5, 4, 2) if major == "H" else (5, 2, 4, 2)),
                        ("1NT", f"2{major}", "PASS", f"3{major}", "PASS"),
                    ),
                    opposite_hcp_simulation_evaluator=evaluate_invitation,
                )
                with self.subTest(major=major, invitation_winner=winner):
                    self.assertEqual(system.choose_call(initial), _call(winner))
                    self.assertEqual(seen, [(PassCall.PASS, _call("3NT"), _call(f"4{major}"))])

    def test_direct_major_new_suits_simulate_against_pass(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cases = (
            ("H", (5, 1, 6, 1), ("PASS", "2S", "3D")),
            ("H", (5, 2, 3, 3), ("PASS", "2S")),
            ("H", (2, 2, 6, 3), ("PASS", "3D")),
            ("S", (1, 6, 6, 0), ("PASS", "3D", "3H")),
            ("S", (2, 2, 6, 3), ("PASS", "3D")),
            ("S", (2, 6, 2, 3), ("PASS", "3H")),
        )
        for major, shape, candidates in cases:
            for winner in candidates:
                seen = []

                def evaluate(calls):
                    seen.append(tuple(calls))
                    return _call(winner)

                initial = replace(
                    _context(HandProfile(8, shape), ("1NT", f"2{major}", "PASS")),
                    simulation_evaluator=evaluate,
                )
                with self.subTest(major=major, shape=shape, winner=winner):
                    self.assertEqual(system.choose_call(initial), _call(winner))
                    self.assertEqual(seen, [tuple(_call(call) for call in candidates)])

    def test_direct_major_minor_enquiry_and_continuations(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for major, good_shape, bad_shape in (
            ("H", (3, 2, 4, 4), (3, 2, 3, 5)),
            ("S", (2, 3, 4, 4), (2, 3, 3, 5)),
        ):
            auction = ("1NT", f"2{major}", "PASS")
            with self.subTest(major=major):
                self.assertEqual(system.choose_call(_context(HandProfile(8, good_shape), auction)), _call("3C"))
                self.assertEqual(system.choose_call(_context(HandProfile(8, bad_shape), auction)), PassCall.PASS)
                for clubs, expected in ((4, "PASS"), (2, "3D")):
                    shape = (2, 5, 2, 4) if major == "H" and clubs == 4 else (
                        (2, 5, 4, 2) if major == "H" else
                        (5, 2, 2, 4) if clubs == 4 else (5, 2, 4, 2)
                    )
                    continuation = (*auction, "3C", "PASS")
                    self.assertEqual(system.choose_call(_context(HandProfile(8, shape), continuation)), _call(expected))
                self.assertEqual(system.choose_call(_context(
                    HandProfile(8, good_shape), (*auction, "3C", "PASS", "3D", "PASS"),
                )), PassCall.PASS)

        self.assertEqual(system.choose_call(_context(
            HandProfile(8, (4, 1, 2, 6)), ("1NT", "2H", "PASS"),
        )), PassCall.PASS)
        self.assertEqual(system.choose_call(_context(
            HandProfile(8, (2, 1, 4, 6)), ("1NT", "2H", "PASS"),
        )), _call("3C"))

        for major, natural in (("H", "2S"), ("H", "3D"), ("S", "3H"), ("S", "3D")):
            with self.subTest(major=major, natural=natural):
                initial = _context(
                    HandProfile(8, (2, 5, 4, 2) if major == "H" else (5, 2, 4, 2)),
                    ("1NT", f"2{major}", "PASS", natural, "PASS"),
                )
                self.assertEqual(system.choose_call(initial), PassCall.PASS)
                state = _context_with_public_signals(initial, system.modules, system.fallback)
                self.assertNotEqual(state.fit_states[_SUITS[natural[-1]]].public, PublicFitState.FIT_ESTABLISHED)

    def test_direct_major_response_sampling_respects_priorities(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        initial = _context(HandProfile(8, (3, 2, 4, 4)), ("1NT", "2H", "PASS"))
        cases = (
            ("PASS", "S987, H987, D987, C9876", True),
            ("3C", "S987, H98, D9876, C9876", True),
            ("3C", "S987, H98, D987, C98765", False),
            ("2S", "S98765, H98, D987, C987", True),
            ("2S", "S9876, H98, D9876, C987", False),
        )
        for call, cards, accepted in cases:
            condition = system.dealer_call_condition(initial, _call(call))
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal west {cards}",
            )
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "multi-landy.dealer"
                path.write_text(script, encoding="utf-8")
                if accepted:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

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
