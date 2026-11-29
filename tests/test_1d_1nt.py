import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import AuctionStrength, DecisionContext, _context_with_public_signals, load_module, load_system


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/1D-1NT.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: Sequence[Call], hand: HandProfile) -> DecisionContext:
    auction = []
    seat = Seat.NORTH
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


def prefix(passed: bool = False) -> tuple[Call, ...]:
    earlier = (PassCall.PASS, PassCall.PASS) if passed else ()
    return (*earlier, bid("1D"), PassCall.PASS, bid("1NT"), PassCall.PASS)


class OneDiamondOneNotrumpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def assert_call(self, calls: Sequence[Call], hand: HandProfile, expected: str | None) -> None:
        decision = self.module.choose(context(calls, hand))
        self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_opener_priorities_and_boundaries(self) -> None:
        cases = (
            (14, (2, 2, 5, 4), "2C"),
            (15, (2, 2, 5, 4), "3C"),
            (17, (2, 2, 5, 4), "3C"),
            (15, (2, 2, 6, 3), "2C"),
            (14, (3, 2, 6, 2), "2D"),
            (15, (3, 2, 6, 2), "3D"),
            (17, (1, 4, 6, 2), "3D"),
            (16, (4, 4, 4, 1), "2H"),
            (16, (5, 4, 4, 0), "2S"),
            (16, (4, 5, 4, 0), "2H"),
            (18, (1, 4, 6, 2), "2H"),
            (15, (3, 3, 5, 2), "PASS"),
            (16, (3, 3, 5, 2), None),
            (18, (2, 3, 5, 3), "2NT"),
            (19, (3, 2, 5, 3), "2NT"),
            (18, (2, 3, 6, 2), "3NT"),
            (21, (2, 3, 6, 2), "3NT"),
        )
        for passed in (False, True):
            for hcp, shape, expected in cases:
                with self.subTest(passed=passed, hcp=hcp, shape=shape):
                    self.assert_call(prefix(passed), HandProfile(hcp, shape), expected)

    def test_responder_rebids(self) -> None:
        cases = (
            ("3C", 8, 3, "3D"), ("3C", 8, 2, "PASS"), ("3C", 9, 3, "3NT"),
            ("2C", 6, 3, "3D"), ("2C", 9, 3, "3D"), ("2C", 10, 3, "3D"),
            ("2C", 11, 3, "3D"), ("2C", 9, 2, "PASS"), ("2C", 10, 2, "3C"),
            ("2C", 5, 3, None), ("2C", 12, 2, None),
            ("2D", 9, 3, "PASS"), ("2D", 10, 2, "3D"), ("2D", 11, 1, "2NT"),
            ("2D", 5, 2, None), ("2D", 12, 2, None),
            ("3D", 8, 3, "PASS"), ("3D", 9, 2, "3NT"),
            ("2H", 8, 3, "3D"), ("2H", 8, 2, "2NT"), ("2H", 9, 2, "3NT"),
            ("2S", 8, 3, "3D"), ("2S", 8, 2, "2NT"), ("2S", 9, 2, "3NT"),
        )
        for passed in (False, True):
            for opener_rebid, hcp, diamonds, expected in cases:
                shape = (3, 3, diamonds, 7 - diamonds)
                calls = (*prefix(passed), bid(opener_rebid), PassCall.PASS)
                with self.subTest(passed=passed, rebid=opener_rebid, hcp=hcp, diamonds=diamonds):
                    self.assert_call(calls, HandProfile(hcp, shape), expected)

    def test_game_force_signal(self) -> None:
        for call, game_force in (("2NT", True), ("2C", False), ("3C", False), ("3NT", False)):
            calls = (*prefix(), bid(call), PassCall.PASS)
            state = _context_with_public_signals(context(calls, HandProfile(8, (3, 3, 3, 4))), (self.module,))
            with self.subTest(call=call):
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, game_force)

    def test_all_standard_diamond_openers_have_a_rebid(self) -> None:
        opening = load_module(ROOT / "systems/modules/standard-openings.toml")
        for spades in range(14):
            for hearts in range(14 - spades):
                for diamonds in range(14 - spades - hearts):
                    shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                    for hcp in range(22):
                        hand = HandProfile(hcp, shape)
                        first = opening.choose(context((), hand))
                        if first is not None and first.call == bid("1D"):
                            with self.subTest(hcp=hcp, shape=shape):
                                self.assertIsNotNone(self.module.choose(context(prefix(), hand)))

    def test_standard_system_game_force_and_undefined_followups(self) -> None:
        system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        responder = HandProfile(8, (3, 3, 3, 4))
        after_two_notrump = context((*prefix(), bid("2NT"), PassCall.PASS), responder)
        self.assertEqual(system.choose_call(after_two_notrump), bid("3NT"))

        opener = HandProfile(14, (2, 3, 5, 3))
        for first, second in (
            ("2C", "3C"), ("2C", "3D"), ("2D", "2NT"), ("2D", "3D"),
            ("3C", "3D"), ("2H", "2NT"), ("2H", "3D"),
            ("2S", "2NT"), ("2S", "3D"),
        ):
            calls = (*prefix(), bid(first), PassCall.PASS, bid(second), PassCall.PASS)
            state = _context_with_public_signals(context(calls, opener), system.modules)
            with self.subTest(first=first, second=second):
                self.assertTrue(all(module.choose(state) is None for module in system.modules))
                self.assertEqual(system.choose_call(state), PassCall.PASS)

    def test_dealer_respects_overlapping_priorities(self) -> None:
        opener = context(prefix(), HandProfile(0, (3, 3, 3, 4)))
        for call, cards, expected in (
            ("3C", "SKQ, HQJ, DKJ987, CK987", True),
            ("2C", "SKQ, HQJ, DKJ987, CK987", False),
            ("2C", "SKQ, HQJ, DAJ9876, CQ98", True),
            ("3D", "SKQ, HQJ, DAJ9876, CQ98", False),
            ("2D", "SKQ9, HQJ, DAQ9876, C98", True),
            ("3D", "SKQ9, HQJ, DAQ9876, C98", False),
        ):
            condition = self.module.dealer_call_condition(opener, bid(call))
            self.assertTrue(condition.selects_call)
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "diamond-notrump.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_scope_and_standard_auction(self) -> None:
        hand = HandProfile(14, (2, 3, 5, 3))
        for calls in (
            (bid("1C"), PassCall.PASS, bid("1NT"), PassCall.PASS),
            (bid("1D"), DoubleCall.DOUBLE, bid("1NT"), PassCall.PASS),
            (bid("1D"), PassCall.PASS, bid("1S"), PassCall.PASS),
        ):
            with self.subTest(calls=calls):
                self.assertIsNone(self.module.choose(context(calls, hand)))

        system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        deal = Deal({
            Seat.NORTH: hand,
            Seat.EAST: HandProfile(10, (4, 3, 2, 4)),
            Seat.SOUTH: HandProfile(8, (3, 3, 3, 4)),
            Seat.WEST: HandProfile(8, (4, 4, 3, 2)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1D", "PASS", "1NT", "PASS", "2C", "PASS", "3D",
             "PASS", "PASS", "PASS"),
        )


if __name__ == "__main__":
    unittest.main()
