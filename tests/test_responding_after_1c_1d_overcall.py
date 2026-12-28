import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import (
    AuctionEntry,
    Bid,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
)
from bridge_sim.systems import DecisionContext, load_module, load_system


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/responding-after-1C-1D-overcall.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def respond(
    opening: str,
    overcall: str,
    hcp: int,
    shape: tuple[int, int, int, int],
    diamond_honors: str = "",
) -> DecisionContext:
    return DecisionContext(
        hand=HandProfile(
            hcp,
            shape,
            suit_honors=("", "", diamond_honors, ""),
            suit_intermediates=("", "", "", ""),
        ),
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)),
            AuctionEntry(Seat.EAST, bid(overcall)),
        ),
        legal_calls=_legal_calls(bid(overcall), Seat.EAST, 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class RespondingAfterOneClubOneDiamondTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_module_is_enabled_before_general_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertLess(
            module_ids.index("responding-after-1C-1D-overcall"),
            module_ids.index("simple-overcalls"),
        )

    def test_only_one_club_one_diamond_activates(self) -> None:
        for opening, overcall in (("1D", "1H"), ("1C", "1H"), ("1C", "2D")):
            with self.subTest(opening=opening, overcall=overcall):
                self.assertIsNone(
                    self.module.choose(respond(opening, overcall, 10, (4, 4, 3, 2)))
                )

    def test_calls_and_priorities(self) -> None:
        cases = (
            (6, (4, 4, 3, 2), "", "X"),
            (13, (4, 4, 1, 4), "", "X"),
            (5, (4, 4, 3, 2), "", "PASS"),
            (4, (1, 6, 3, 3), "", "2H"),
            (8, (6, 2, 3, 2), "", "2S"),
            (6, (6, 2, 3, 2), "", "2S"),
            (3, (1, 6, 3, 3), "", "PASS"),
            (9, (6, 2, 3, 2), "", "1S"),
            (9, (4, 2, 3, 4), "", "1S"),
            (10, (2, 4, 2, 5), "", "1H"),
            (6, (5, 2, 2, 4), "", "1S"),
            (7, (3, 3, 3, 4), "K", "1NT"),
            (9, (3, 3, 3, 4), "Q", "1NT"),
            (7, (3, 3, 3, 4), "", "PASS"),
            (7, (3, 3, 2, 5), "K", "1NT"),
            (7, (3, 2, 3, 5), "", "2C"),
            (9, (2, 2, 3, 6), "K", "2C"),
            (10, (3, 3, 3, 4), "K", "PASS"),
            (10, (3, 2, 3, 5), "", "2D"),
            (5, (3, 2, 3, 5), "", "2NT"),
            (0, (3, 3, 1, 6), "", "2NT"),
        )
        for hcp, shape, honors, expected in cases:
            with self.subTest(hcp=hcp, shape=shape, honors=honors):
                decision = self.module.choose(respond("1C", "1D", hcp, shape, honors))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def opener_context(
        self, responder_call, hcp: int, shape: tuple[int, int, int, int], multiplier: int
    ) -> DecisionContext:
        return DecisionContext(
            hand=HandProfile(
                hcp,
                shape,
                suit_honors=("", "", "", ""),
                suit_intermediates=("", "", "", ""),
            ),
            auction=(
                AuctionEntry(Seat.NORTH, bid("1C")),
                AuctionEntry(Seat.EAST, bid("1D")),
                AuctionEntry(Seat.SOUTH, responder_call),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
            legal_calls=_legal_calls(
                bid("1D") if multiplier == 2 else responder_call,
                Seat.EAST if multiplier == 2 else Seat.SOUTH,
                multiplier,
                Seat.NORTH,
            ),
            seat=Seat.NORTH,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )

    def test_opener_over_two_notrump_compares_contracts(self) -> None:
        def evaluate(candidates):
            self.assertEqual(tuple(map(str, candidates)), ("3C", "5C", "3NT"))
            return bid("5C")

        for hcp in (11, 17):
            context = self.opener_context(bid("2NT"), hcp, (3, 3, 3, 4), 1)
            decision = self.module.choose(replace(context, simulation_evaluator=evaluate))
            assert decision is not None
            self.assertEqual(str(decision.call), "5C")

    def test_opener_over_double(self) -> None:
        cases = (
            (14, (3, 4, 2, 4), "2H"),
            (11, (3, 4, 2, 4), "2H"),
            (16, (3, 4, 2, 4), "3H"),
            (18, (3, 4, 2, 4), "4H"),
            (13, (4, 4, 1, 4), "2H"),
            (13, (5, 4, 1, 3), "2S"),
            (13, (4, 3, 2, 4), "2S"),
            (17, (4, 3, 2, 4), "3S"),
            (19, (4, 3, 2, 4), "4S"),
            (13, (3, 3, 3, 4), "1NT"),
            (19, (3, 3, 3, 4), "2NT"),
            (16, (3, 3, 3, 4), "PASS"),
            (13, (3, 2, 2, 6), "2C"),
            (16, (3, 2, 2, 6), "3C"),
            (18, (3, 2, 2, 6), "3NT"),
            (13, (3, 1, 4, 5), "1NT"),
            (16, (3, 1, 4, 5), "PASS"),
            (13, (3, 2, 1, 7), "2C"),
        )
        for hcp, shape, expected in cases:
            with self.subTest(hcp=hcp, shape=shape):
                decision = self.module.choose(
                    self.opener_context(DoubleCall.DOUBLE, hcp, shape, 2)
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_opener_over_one_major_reuses_uncontested_rebids(self) -> None:
        for responder_call, shape, hcp, expected in (
            (bid("1H"), (3, 4, 2, 4), 13, "2H"),
            (bid("1H"), (3, 4, 2, 4), 16, "3H"),
            (bid("1S"), (4, 3, 2, 4), 13, "2S"),
        ):
            with self.subTest(call=str(responder_call), hcp=hcp):
                decision = self.module.choose(
                    self.opener_context(responder_call, hcp, shape, 1)
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)
