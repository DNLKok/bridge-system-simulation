from dataclasses import replace
import unittest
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
from bridge_sim.systems import (
    AuctionStrength,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/responding-after-1M-NT-overcall.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def response_context(
    opening: str,
    hcp: int,
    shape: tuple[int, int, int, int],
    overcall: str = "1NT",
) -> DecisionContext:
    overcall_call = bid(overcall)
    return DecisionContext(
        hand=HandProfile(hcp, shape),
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)),
            AuctionEntry(Seat.EAST, overcall_call),
        ),
        legal_calls=_legal_calls(overcall_call, Seat.EAST, 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class RespondingAfterMajor1NTOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_module_is_enabled_before_general_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertIn("responding-after-1M-NT-overcall", module_ids)
        self.assertLess(
            module_ids.index("responding-after-1M-NT-overcall"),
            module_ids.index("simple-overcalls"),
        )

    def test_only_major_opening_and_direct_one_notrump_overcall_activate(self) -> None:
        for opening in ("1H", "1S"):
            context = response_context(opening, 0, (3, 3, 4, 3))
            decision = self.module.choose(context)
            self.assertIsNotNone(decision)
            assert decision is not None
            self.assertIs(decision.call, PassCall.PASS)

        for opening, overcall in (("1H", "1S"), ("1H", "2C"), ("1D", "1NT")):
            context = response_context(opening, 10, (3, 3, 4, 3), overcall)
            with self.subTest(opening=opening, overcall=overcall):
                self.assertIsNone(self.module.choose(context))

    def test_major_raise_ranges_and_priority(self) -> None:
        cases = (
            ("1H", 5, (3, 5, 3, 2), "4H"),
            ("1H", 5, (3, 4, 3, 3), "3H"),
            ("1H", 5, (3, 3, 4, 3), "2H"),
            ("1H", 8, (3, 3, 4, 3), "2H"),
            ("1H", 9, (3, 3, 4, 3), "2NT"),
            ("1S", 5, (5, 3, 3, 2), "4S"),
            ("1S", 5, (4, 3, 3, 3), "3S"),
            ("1S", 5, (3, 3, 4, 3), "2S"),
            ("1S", 9, (3, 3, 4, 3), "2NT"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = self.module.choose(response_context(opening, hcp, shape))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, bid(expected))

    def test_jump_changes_are_splinters(self) -> None:
        cases = (
            ("1H", 8, (1, 4, 4, 4), "3S"),
            ("1H", 8, (3, 4, 1, 5), "3D"),
            ("1H", 8, (3, 4, 5, 1), "3C"),
            ("1S", 8, (4, 1, 4, 4), "3H"),
            ("1S", 8, (4, 3, 1, 5), "3D"),
            ("1S", 8, (4, 3, 5, 1), "3C"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, shape=shape):
                decision = self.module.choose(response_context(opening, hcp, shape))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, bid(expected))

        below_threshold = response_context("1H", 7, (3, 4, 5, 1))
        decision = self.module.choose(below_threshold)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("2H"))

        splinter_auction = (
            AuctionEntry(Seat.NORTH, bid("1H")),
            AuctionEntry(Seat.EAST, bid("1NT")),
            AuctionEntry(Seat.SOUTH, bid("3C")),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        opener = DecisionContext(
            hand=HandProfile(13, (5, 3, 3, 2)),
            auction=splinter_auction,
            legal_calls=frozenset({PassCall.PASS}),
            seat=Seat.NORTH,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )
        state = _context_with_public_signals(opener, (self.module,))
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIs(
            state.fit_states[Denomination.HEARTS].public,
            PublicFitState.FIT_ESTABLISHED,
        )

    def test_double_and_two_level_new_suits(self) -> None:
        double_cases = (
            ("1H", 9, (6, 0, 4, 3)),
            ("1H", 9, (4, 2, 4, 3)),
            ("1S", 9, (2, 4, 4, 3)),
        )
        for opening, hcp, shape in double_cases:
            with self.subTest(opening=opening, shape=shape):
                decision = self.module.choose(response_context(opening, hcp, shape))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertIs(decision.call, DoubleCall.DOUBLE)

        new_suit_cases = (
            ("1H", 0, (2, 2, 3, 6), "2C"),
            ("1H", 8, (2, 2, 6, 3), "2D"),
            ("1H", 8, (6, 2, 3, 2), "2S"),
            ("1S", 8, (2, 6, 3, 2), "2H"),
            ("1S", 8, (2, 3, 6, 2), "2D"),
            ("1S", 8, (2, 4, 1, 6), "2C"),
        )
        for opening, hcp, shape, expected in new_suit_cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = self.module.choose(response_context(opening, hcp, shape))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, bid(expected))

        nine_hcp_long_suit = self.module.choose(
            response_context("1H", 9, (2, 2, 3, 6)),
        )
        self.assertIsNotNone(nine_hcp_long_suit)
        assert nine_hcp_long_suit is not None
        self.assertIs(nine_hcp_long_suit.call, DoubleCall.DOUBLE)

        five_card_suit = self.module.choose(
            response_context("1H", 8, (3, 2, 3, 5)),
        )
        self.assertIsNotNone(five_card_suit)
        assert five_card_suit is not None
        self.assertIs(five_card_suit.call, PassCall.PASS)

    def test_two_notrump_signal_and_opener_continuation(self) -> None:
        auction = (
            AuctionEntry(Seat.NORTH, bid("1H")),
            AuctionEntry(Seat.EAST, bid("1NT")),
            AuctionEntry(Seat.SOUTH, bid("2NT")),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        opener = DecisionContext(
            hand=HandProfile(13, (5, 3, 3, 2)),
            auction=auction,
            legal_calls=frozenset({PassCall.PASS}),
            seat=Seat.NORTH,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )
        state = _context_with_public_signals(opener, (self.module,))
        self.assertIs(
            state.fit_states[Denomination.HEARTS].public,
            PublicFitState.FIT_ESTABLISHED,
        )
        self.assertTrue(state.one_round_forcing)
        self.assertEqual(state.partner_hcp_range, (9, 37))

        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        candidates_seen = []

        def evaluate(candidates):
            candidates_seen.append(tuple(candidates))
            return bid("4H")

        opener = replace(
            opener,
            legal_calls=_legal_calls(bid("2NT"), Seat.SOUTH, 1, Seat.NORTH),
            simulation_evaluator=evaluate,
        )
        self.assertEqual(system.choose_call(opener), bid("4H"))
        self.assertEqual(candidates_seen, [(bid("3H"), bid("4H"))])


if __name__ == "__main__":
    unittest.main()
