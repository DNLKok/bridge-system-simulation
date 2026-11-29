import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/gf-inverted-minor.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: Sequence[Call], hand: HandProfile) -> DecisionContext:
    seat = Seat.NORTH
    auction = []
    current_bid = None
    current_bidder = None
    for call in calls:
        auction.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            current_bid = call
            current_bidder = seat
        seat = seat.next
    return DecisionContext(
        hand=hand,
        auction=tuple(auction),
        legal_calls=_legal_calls(current_bid, current_bidder, 1, seat),
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def prefix(opening: str, *, passed: bool = False) -> tuple[Call, ...]:
    earlier = (PassCall.PASS, PassCall.PASS) if passed else ()
    response = "2C" if opening == "1C" else "2D"
    return (*earlier, bid(opening), PassCall.PASS, bid(response), PassCall.PASS)


class InvertedMinorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_opener_rebids_and_strength_boundaries(self) -> None:
        cases = (
            ("1C", True, 12, (2, 2, 4, 5), "PASS"),
            ("1D", True, 12, (2, 3, 5, 3), "PASS"),
            ("1C", True, 13, (2, 2, 4, 5), "2D"),
            ("1D", True, 13, (2, 3, 5, 3), "2NT"),
            ("1C", False, 0, (2, 3, 3, 5), "2NT"),
            ("1D", False, 0, (2, 3, 5, 3), "2NT"),
            ("1C", False, 12, (4, 4, 4, 1), "2D"),
            ("1C", False, 12, (4, 4, 1, 4), "2H"),
            ("1C", False, 12, (4, 2, 1, 6), "2S"),
            ("1C", False, 12, (2, 2, 2, 7), "3C"),
            ("1D", False, 12, (4, 4, 1, 4), "2H"),
            ("1D", False, 12, (4, 2, 2, 5), "2S"),
            ("1D", False, 12, (2, 2, 4, 5), "3C"),
            ("1D", False, 12, (2, 2, 7, 2), "3D"),
        )
        for opening, passed, hcp, shape, expected in cases:
            with self.subTest(opening=opening, passed=passed, hcp=hcp, shape=shape):
                decision = self.module.choose(context(prefix(opening, passed=passed), HandProfile(hcp, shape)))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_every_shape_and_strength_has_a_rebid(self) -> None:
        for opening in ("1C", "1D"):
            for passed in (False, True):
                calls = prefix(opening, passed=passed)
                for spades in range(14):
                    for hearts in range(14 - spades):
                        for diamonds in range(14 - spades - hearts):
                            shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                            for hcp in range(38):
                                decision = self.module.choose(context(calls, HandProfile(hcp, shape)))
                                self.assertIsNotNone(decision, (opening, passed, hcp, shape))
                                assert decision is not None
                                self.assertEqual(
                                    decision.call is PassCall.PASS,
                                    passed and hcp <= 12,
                                    (opening, passed, hcp, shape),
                                )

    def test_passed_and_unpassed_game_force_signals(self) -> None:
        for opening in ("1C", "1D"):
            for passed in (False, True):
                initial = prefix(opening, passed=passed)
                state = _context_with_public_signals(
                    context(initial, HandProfile(12, (2, 3, 4, 4))), (self.module,),
                )
                expected = (
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
                    if passed else AuctionStrength.GAME_FORCING
                )
                with self.subTest(opening=opening, passed=passed, phase="response"):
                    self.assertEqual(state.auction_strength, expected)
                for call, strong in ((PassCall.PASS, False), (bid("2NT"), True)):
                    state = _context_with_public_signals(
                        context((*initial, call, PassCall.PASS), HandProfile(10, (3, 3, 4, 3))),
                        (self.module,),
                    )
                    expected = (
                        AuctionStrength.GAME_FORCING
                        if not passed or strong
                        else AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
                    )
                    with self.subTest(opening=opening, passed=passed, call=call):
                        self.assertEqual(state.auction_strength, expected)

    def test_only_same_minor_uncontested_auctions_activate(self) -> None:
        hand = HandProfile(14, (2, 3, 4, 4))
        for calls in (
            (bid("1D"), PassCall.PASS, bid("2C"), PassCall.PASS),
            (bid("1C"), PassCall.PASS, bid("2D"), PassCall.PASS),
            (bid("1H"), PassCall.PASS, bid("2C"), PassCall.PASS),
            (bid("1C"), DoubleCall.DOUBLE, bid("2C"), PassCall.PASS),
            (*prefix("1C"), bid("2NT"), PassCall.PASS),
        ):
            with self.subTest(calls=calls):
                self.assertIsNone(self.module.choose(context(calls, hand)))

    def test_passed_opener_dealer_constraint_includes_strength(self) -> None:
        opener = context(prefix("1C", passed=True), HandProfile(0, (3, 3, 3, 4)))
        for call, cards, expected in (
            ("PASS", "SAK2, HKQ3, D987, C9876", True),
            ("2NT", "SAK2, HKQ3, D987, C9876", False),
            ("2NT", "SAK2, HKQ3, DJ98, C9876", True),
            ("PASS", "SAK2, HKQ3, DJ98, C9876", False),
        ):
            condition = self.module.dealer_call_condition(opener, PassCall.PASS if call == "PASS" else bid(call))
            self.assertTrue(condition.selects_call)
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "inverted-minor.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_composed_system_hands_off_to_generic_game_force(self) -> None:
        system = CompositeBiddingSystem(
            "inverted-test", "1.0.0", "Inverted minor test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/dutch-doubleton.toml"),
                self.module,
                load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml"),
            ),
            PassCall.PASS,
        )
        opener = context(prefix("1C"), HandProfile(12, (2, 3, 3, 5)))
        self.assertEqual(system.choose_call(opener), bid("2NT"))
        responder = context((*prefix("1C"), bid("2NT"), PassCall.PASS), HandProfile(12, (3, 3, 2, 5)))
        self.assertEqual(system.choose_call(responder), bid("3NT"))

    def test_passed_dutch_responder_complete_auctions(self) -> None:
        system = CompositeBiddingSystem(
            "inverted-passed-test", "1.0.0", "Passed inverted minor test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/dutch-doubleton.toml"),
                self.module,
                load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml"),
            ),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        for opener_hcp, expected in (
            (12, ("PASS", "PASS", "1C", "PASS", "2C", "PASS", "PASS", "PASS")),
            (13, ("PASS", "PASS", "1C", "PASS", "2C", "PASS", "2NT",
                  "PASS", "3NT", "PASS", "PASS", "PASS")),
        ):
            deal = Deal({
                Seat.NORTH: HandProfile(10, (3, 3, 2, 5)),
                Seat.EAST: HandProfile(9, (4, 3, 4, 2)),
                Seat.SOUTH: HandProfile(opener_hcp, (2, 3, 3, 5)),
                Seat.WEST: HandProfile(21 - opener_hcp, (4, 4, 4, 1)),
            })
            with self.subTest(opener_hcp=opener_hcp):
                result = run_auction(deal, system, opponents)
                self.assertEqual(tuple(str(entry.call) for entry in result.entries), expected)

    def test_standard_two_over_one_system_uses_diamond_rebid(self) -> None:
        system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        for passed, hcp, expected in ((False, 12, "2NT"), (True, 12, "PASS"), (True, 13, "2NT")):
            with self.subTest(passed=passed, hcp=hcp):
                self.assertEqual(
                    str(system.choose_call(context(prefix("1D", passed=passed), HandProfile(hcp, (2, 3, 5, 3))))),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
