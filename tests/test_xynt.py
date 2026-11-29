import unittest
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.systems import (
    CompositeBiddingSystem,
    DecisionContext,
    _context_with_public_signals,
    load_module,
    load_system,
)
from bridge_sim.standard_test import _conditional_dealer_script


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems" / "modules" / "XYNT.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(
    calls: tuple[Call, ...],
    hand: HandProfile,
    evaluator: Callable[[Sequence[Call]], Call] | None = None,
) -> DecisionContext:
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
        simulation_evaluator=evaluator,
    )


def prefix(opening: str, response: str) -> tuple[Call, ...]:
    return (bid(opening), PassCall.PASS, bid(response), PassCall.PASS,
            bid("1NT"), PassCall.PASS)


class XYNTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def assert_call(self, calls: tuple[Call, ...], hand: HandProfile, expected: str | None) -> None:
        decision = self.module.choose(context(calls, hand))
        self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_weak_responder_priorities_and_strength_boundaries(self) -> None:
        cases = (
            ("1H", "1S", 9, (5, 4, 2, 2), "2H"),
            ("1C", "1H", 9, (5, 6, 1, 1), "2H"),
            ("1C", "1H", 10, (3, 5, 3, 2), "2H"),
            ("1C", "1S", 10, (5, 3, 3, 2), "2S"),
            ("1C", "1S", 9, (4, 2, 5, 2), "2C"),
            ("1D", "1S", 9, (4, 3, 3, 3), "2C"),
            ("1C", "1S", 9, (4, 3, 3, 3), "PASS"),
            ("1C", "1S", 9, (4, 2, 1, 6), "2NT"),
            ("1D", "1S", 9, (4, 0, 3, 6), "2C"),
            ("1D", "1S", 10, (4, 3, 3, 3), "2C"),
            ("1D", "1S", 11, (4, 3, 3, 3), "2C"),
            ("1C", "1S", 10, (4, 2, 1, 6), "2C"),
            ("1C", "1H", 12, (3, 5, 3, 2), None),
            ("1C", "1H", 18, (3, 5, 3, 2), None),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                self.assert_call(prefix(opening, response), HandProfile(hcp, shape), expected)

    def test_relay_and_invitational_continuations(self) -> None:
        cases = (
            ("1H", "1S", 10, (5, 4, 2, 2), "2H"),
            ("1C", "1H", 10, (5, 6, 1, 1), "2H"),
            ("1C", "1H", 11, (3, 5, 3, 2), "2H"),
            ("1C", "1S", 11, (5, 3, 3, 2), "2S"),
            ("1C", "1S", 10, (4, 2, 1, 6), "3C"),
            ("1C", "1S", 10, (4, 2, 6, 1), "3D"),
            ("1D", "1S", 11, (4, 3, 3, 3), "3D"),
            ("1C", "1S", 11, (4, 3, 3, 3), "2NT"),
            ("1C", "1S", 10, (4, 3, 3, 3), "PASS"),
            ("1C", "1S", 12, (4, 3, 3, 3), None),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                auction = (*prefix(opening, response), bid("2C"), PassCall.PASS,
                           bid("2D"), PassCall.PASS)
                self.assert_call(auction, HandProfile(hcp, shape), expected)

        for response in ("1H", "1S"):
            initial = prefix("1D", response)
            self.assert_call((*initial, bid("2C"), PassCall.PASS),
                             HandProfile(12, (3, 2, 5, 3)), "2D")
            self.assert_call((*initial, bid("2NT"), PassCall.PASS),
                             HandProfile(12, (3, 2, 5, 3)), "3C")
            self.assert_call((*initial, bid("2NT"), PassCall.PASS,
                              bid("3C"), PassCall.PASS),
                             HandProfile(8, (4, 2, 1, 6)), "PASS")

    def test_opener_compares_two_major_contracts(self) -> None:
        auction = (*prefix("1H", "1S"), bid("2H"), PassCall.PASS)
        for selected in (PassCall.PASS, bid("2S")):
            seen = []

            def evaluate(candidates: Sequence[Call]) -> Call:
                seen.append(tuple(candidates))
                return selected

            with self.subTest(winner=selected):
                decision = self.module.choose(context(auction, HandProfile(12, (2, 5, 3, 3)), evaluate))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, selected)
                self.assertEqual(seen, [(PassCall.PASS, bid("2S"))])
        self.assert_call((*auction, bid("2S"), PassCall.PASS),
                         HandProfile(9, (5, 4, 2, 2)), "PASS")
        for response, rebid in (("1H", "2H"), ("1H", "2S"), ("1S", "2S")):
            with self.subTest(response=response, rebid=rebid):
                self.assert_call((*prefix("1C", response), bid(rebid), PassCall.PASS),
                                 HandProfile(12, (3, 3, 4, 3)), "PASS")

    def test_public_heart_length_and_invitation(self) -> None:
        auction = (*prefix("1H", "1S"), bid("2H"), PassCall.PASS)
        state = _context_with_public_signals(
            context(auction, HandProfile(12, (2, 5, 3, 3))), (self.module,),
        )
        self.assertGreaterEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, 4)
        self.assertFalse(state.invitation)
        for response in ("1H", "1S"):
            for invitation in ("2H", "2S", "2NT", "3C", "3D"):
                with self.subTest(response=response, invitation=invitation):
                    auction = (*prefix("1D", response), bid("2C"), PassCall.PASS,
                               bid("2D"), PassCall.PASS, bid(invitation), PassCall.PASS)
                    state = _context_with_public_signals(
                        context(auction, HandProfile(12, (3, 2, 5, 3))), (self.module,),
                    )
                    self.assertTrue(state.invitation)
                    self.assertIsNone(self.module.choose(context(auction, HandProfile(12, (3, 2, 5, 3)))))

    def test_other_or_competitive_auctions_do_not_activate(self) -> None:
        original = context(prefix("1H", "1S"), HandProfile(9, (5, 4, 2, 2)))
        contested = list(original.auction)
        contested[1] = AuctionEntry(Seat.EAST, DoubleCall.DOUBLE)
        self.assertIsNone(self.module.choose(replace(original, auction=tuple(contested))))
        self.assert_call((bid("1D"), PassCall.PASS, bid("1S"), PassCall.PASS,
                          bid("2NT"), PassCall.PASS),
                         HandProfile(9, (5, 4, 2, 2)), None)
        self.assert_call((bid("1S"), PassCall.PASS, bid("1NT"), PassCall.PASS),
                         HandProfile(9, (5, 4, 2, 2)), None)

    def test_dealer_constraints_preserve_shape_dependent_ranges(self) -> None:
        initial = context(prefix("1C", "1S"), HandProfile(0, (4, 3, 3, 3)))
        condition = self.module.dealer_call_condition(initial, bid("2C"))
        self.assertTrue(condition.selects_call)
        for cards, expected in (
            ("SAKJ3, HQ82, D987, C765", False),
            ("SAKQ3, HQ82, D987, C765", True),
            ("SAKJ3, H82, D98, CQ7654", True),
            ("SAKQ3, H82, D98, C76543", False),
        ):
            with self.subTest(cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "xyn.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_composed_system_runs_weak_major_signoff(self) -> None:
        system = CompositeBiddingSystem(
            "xyn-test", "1.0.0", "XYNT test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/2-1-gf.toml"),
                load_module(ROOT / "systems/modules/1M-1X.toml"),
                self.module,
            ),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(12, (2, 5, 3, 3)),
            Seat.EAST: HandProfile(10, (3, 3, 4, 3)),
            Seat.SOUTH: HandProfile(6, (5, 2, 3, 3)),
            Seat.WEST: HandProfile(12, (3, 3, 3, 4)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1H", "PASS", "1S", "PASS", "1NT", "PASS", "2S",
             "PASS", "PASS", "PASS"),
        )


if __name__ == "__main__":
    unittest.main()
