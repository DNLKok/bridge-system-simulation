from collections.abc import Sequence
from dataclasses import replace
import unittest
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import (
    AuctionEntry,
    Bid,
    Call,
    Denomination,
    HandProfile,
    PassCall,
    Seat,
)
from bridge_sim.systems import (
    DecisionContext,
    PrivateFitState,
    PublicFitState,
    SuitFitAssessment,
    SuitLengthRange,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/advancing-1C-1D-overcall.toml"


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
            AuctionEntry(Seat.SOUTH, PassCall.PASS),
        ),
        legal_calls=_legal_calls(bid(overcall), Seat.EAST, 1, Seat.WEST),
        seat=Seat.WEST,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class AdvancingAfterOneClubOneDiamondTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_module_is_enabled_before_general_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertLess(
            module_ids.index("advancing-1C-1D-overcall"),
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
            (4, (2, 6, 2, 3), "", "2H"),
            (8, (6, 2, 2, 3), "", "2S"),
            (4, (2, 6, 4, 1), "", "2H"),
            (9, (2, 6, 2, 3), "", "1H"),
            (6, (4, 2, 3, 4), "", "1S"),
            (10, (2, 4, 3, 4), "", "1H"),
            (5, (2, 2, 4, 5), "", "3D"),
            (6, (2, 2, 4, 5), "", "3C"),
            (9, (2, 2, 4, 5), "", "3C"),
            (6, (2, 3, 3, 5), "", "2D"),
            (9, (2, 3, 3, 5), "", "2D"),
            (10, (2, 2, 3, 6), "", "2C"),
            (10, (2, 2, 4, 5), "", "2C"),
            (9, (3, 3, 2, 5), "", "1NT"),
            (11, (3, 3, 2, 5), "", "1NT"),
            (12, (3, 3, 2, 5), "", "3NT"),
            (8, (3, 3, 2, 5), "", "PASS"),
            (5, (2, 4, 3, 4), "", "PASS"),
        )
        for hcp, shape, honors, expected in cases:
            with self.subTest(hcp=hcp, shape=shape, honors=honors):
                decision = self.module.choose(respond("1C", "1D", hcp, shape, honors))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def opener_context(
        self, responder_call: Call, hcp: int, shape: tuple[int, int, int, int]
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
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
                AuctionEntry(Seat.WEST, responder_call),
                AuctionEntry(Seat.NORTH, PassCall.PASS),
            ),
            legal_calls=_legal_calls(responder_call, Seat.WEST, 1, Seat.EAST),
            seat=Seat.EAST,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )

    def test_minimum_opener_rebids_two_diamonds_over_forcing_two_clubs(self) -> None:
        decision = self.module.choose(
            self.opener_context(bid("2C"), 11, (3, 3, 3, 4))
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "2D")

    def test_opener_simulates_after_three_club_diamond_raise(self) -> None:
        evaluated_calls = []

        def evaluate(calls: Sequence[Call]) -> Call:
            evaluated_calls.extend(str(call) for call in calls)
            return bid("3NT")

        context = self.opener_context(bid("3C"), 13, (3, 3, 3, 4))
        context = replace(context, simulation_evaluator=evaluate)
        decision = self.module.choose(context)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "3NT")
        self.assertEqual(set(evaluated_calls), {"3D", "3NT", "5D"})

    def test_opener_uses_diamond_fit_pass_blast_invite_after_two_diamonds(self) -> None:
        context = self.opener_context(bid("2D"), 13, (3, 3, 3, 4))
        fits = dict(context.fit_states)
        fits[Denomination.DIAMONDS] = SuitFitAssessment(
            private=PrivateFitState.FIT,
            public=PublicFitState.FIT_ESTABLISHED,
            partner_length=SuitLengthRange(3, 5),
        )

        def evaluate(
            calls: Sequence[Call],
            fit_suit: Denomination,
            hcp_range: tuple[int, int] | None,
        ) -> tuple[Call, Call]:
            self.assertEqual(tuple(str(call) for call in calls), ("PASS", "3NT", "5D"))
            self.assertIs(fit_suit, Denomination.DIAMONDS)
            self.assertEqual(hcp_range, (6, 9))
            return PassCall.PASS, bid("5D")

        context = replace(
            context,
            fit_states=fits,
            partner_hcp_range=(6, 9),
            pass_blast_invite_evaluator=evaluate,
        )
        decision = self.module.choose(context)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "3D")

