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
MODULE_PATH = ROOT / "systems/modules/responding-after-1M-overcall.toml"
OVERCALLS = {
    "1H": ("1S", "2C", "2D"),
    "1S": ("2C", "2D", "2H"),
}


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def response_context(
    opening: str,
    overcall: str,
    hcp: int,
    shape: tuple[int, int, int, int],
    suit_honors: tuple[str, str, str, str] | None = None,
) -> DecisionContext:
    overcall_call = DoubleCall.DOUBLE if overcall == "X" else bid(overcall)
    last_bid = overcall_call if isinstance(overcall_call, Bid) else bid(opening)
    multiplier = 1 if isinstance(overcall_call, Bid) else 2
    return DecisionContext(
        hand=HandProfile(
            hcp,
            shape,
            suit_honors=(
                suit_honors if suit_honors is not None else ("", "", "", "")
            ),
        ),
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)),
            AuctionEntry(Seat.EAST, overcall_call),
        ),
        legal_calls=_legal_calls(last_bid, Seat.EAST, multiplier, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class RespondingAfterOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_dutch_system_includes_module_before_general_modules(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertIn("responding-after-1M-overcall", module_ids)
        self.assertLess(
            module_ids.index("responding-after-1M-overcall"),
            module_ids.index("simple-overcalls"),
        )

    def test_only_direct_nonjump_suit_overcalls_activate(self) -> None:
        for opening, overcalls in OVERCALLS.items():
            for overcall in overcalls:
                context = response_context(opening, overcall, 11, (3, 2, 4, 4))
                with self.subTest(opening=opening, overcall=overcall):
                    self.assertIsNotNone(self.module.choose(context))

        for opening, overcall in (
            ("1H", "1NT"),
            ("1H", "2S"),
            ("1H", "X"),
            ("1S", "2S"),
        ):
            context = response_context(opening, overcall, 11, (3, 2, 4, 4))
            with self.subTest(opening=opening, overcall=overcall):
                self.assertIsNone(self.module.choose(context))

    def test_raise_ranges_and_overlap_priority(self) -> None:
        cases = (
            (5, (3, 5, 3, 2), "4H"),
            (5, (3, 4, 3, 3), "3H"),
            (5, (3, 3, 4, 3), "2H"),
            (8, (1, 4, 7, 1), "4C"),
            (9, (3, 4, 3, 3), "2NT"),
            (9, (3, 3, 4, 3), "3C"),
            (9, (1, 4, 7, 1), "4C"),
        )
        for hcp, shape, expected in cases:
            context = response_context("1H", "2C", hcp, shape)
            with self.subTest(hcp=hcp, shape=shape):
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, bid(expected))

    def test_double_precedes_new_suit_and_new_suit_strength_thresholds(self) -> None:
        double_over_new_suit = response_context("1H", "2C", 10, (4, 2, 5, 2))
        decision = self.module.choose(double_over_new_suit)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        minors_after_heart_spade = response_context("1H", "1S", 6, (3, 1, 4, 5))
        decision = self.module.choose(minors_after_heart_spade)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        minors_after_spade_heart = response_context("1S", "2H", 10, (2, 3, 4, 4))
        decision = self.module.choose(minors_after_spade_heart)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIs(decision.call, DoubleCall.DOUBLE)

        two_level_new_suit = response_context(
            "1H", "1S", 9, (3, 2, 5, 3), ("", "", "", ""),
        )
        decision = self.module.choose(two_level_new_suit)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("2D"))

        three_level_new_suit = response_context(
            "1S", "2H", 11, (2, 3, 3, 5),
        )
        decision = self.module.choose(three_level_new_suit)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("3C"))

    def test_one_notrump_response_requires_stopper_and_has_hcp_cap(self) -> None:
        stopped_hand = response_context(
            "1H", "1S", 9, (3, 2, 4, 4), ("A", "", "", ""),
        )
        decision = self.module.choose(stopped_hand)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("1NT"))

        no_stopper = response_context(
            "1H", "1S", 9, (3, 2, 4, 4), ("", "", "", ""),
        )
        self.assertIsNone(self.module.choose(no_stopper))

        over_limit = response_context(
            "1H", "1S", 12, (3, 2, 4, 4), ("A", "", "", ""),
        )
        decision = self.module.choose(over_limit)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertNotEqual(decision.call, bid("1NT"))

    def test_three_notrump_is_negative_inference_fallback(self) -> None:
        no_other_definition = response_context("1H", "2C", 11, (3, 2, 4, 4))
        decision = self.module.choose(no_other_definition)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("3NT"))

        known_fit = response_context("1H", "2C", 11, (3, 3, 4, 3))
        decision = self.module.choose(known_fit)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertNotEqual(decision.call, bid("3NT"))

    def test_fit_and_forcing_calls_are_publicly_signaled(self) -> None:
        initial = response_context("1H", "2C", 10, (3, 4, 3, 3))
        auction = (
            *initial.auction,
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
        self.assertIsNotNone(state.partner_hcp_range)
        assert state.partner_hcp_range is not None
        self.assertGreaterEqual(state.partner_hcp_range[0], 9)

        game_force_auction = (
            AuctionEntry(Seat.NORTH, bid("1S")),
            AuctionEntry(Seat.EAST, bid("2H")),
            AuctionEntry(Seat.SOUTH, bid("3C")),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        opener = DecisionContext(
            hand=HandProfile(13, (5, 3, 3, 2)),
            auction=game_force_auction,
            legal_calls=frozenset({PassCall.PASS}),
            seat=Seat.NORTH,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )
        state = _context_with_public_signals(opener, (self.module,))
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_forcing_new_suit_uses_passed_two_over_one_opener_logic(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        auction = (
            AuctionEntry(Seat.NORTH, bid("1H")),
            AuctionEntry(Seat.EAST, bid("2C")),
            AuctionEntry(Seat.SOUTH, bid("2D")),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        candidates_seen = []

        def evaluate(candidates):
            candidates_seen.append(tuple(candidates))
            return bid("2H")

        opener = DecisionContext(
            hand=HandProfile(14, (5, 3, 3, 2)),
            auction=auction,
            legal_calls=_legal_calls(bid("2D"), Seat.SOUTH, 1, Seat.NORTH),
            seat=Seat.NORTH,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            simulation_evaluator=evaluate,
        )
        self.assertEqual(system.choose_call(opener), bid("2H"))
        self.assertEqual(len(candidates_seen), 1)
        self.assertEqual(candidates_seen[0][0], bid("2H"))
        self.assertNotIn(PassCall.PASS, candidates_seen[0])

    def test_forcing_fitbid_simulates_three_or_four_major(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        auction = (
            AuctionEntry(Seat.NORTH, bid("1H")),
            AuctionEntry(Seat.EAST, bid("2C")),
            AuctionEntry(Seat.SOUTH, bid("2NT")),
            AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        candidates_seen = []

        def evaluate(candidates):
            candidates_seen.append(tuple(candidates))
            return bid("4H")

        opener = DecisionContext(
            hand=HandProfile(14, (5, 3, 3, 2)),
            auction=auction,
            legal_calls=_legal_calls(bid("2NT"), Seat.SOUTH, 1, Seat.NORTH),
            seat=Seat.NORTH,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            simulation_evaluator=evaluate,
        )
        self.assertEqual(system.choose_call(opener), bid("4H"))
        self.assertEqual(candidates_seen, [(bid("3H"), bid("4H"))])

    def test_game_forcing_responses_handoff_to_generic_game_force(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cases = (
            (bid("4C"), bid("4H")),
            (bid("3C"), bid("3NT")),
        )
        auctions = (
            (
                AuctionEntry(Seat.NORTH, bid("1H")),
                AuctionEntry(Seat.EAST, bid("2C")),
                AuctionEntry(Seat.SOUTH, bid("4C")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
            (
                AuctionEntry(Seat.NORTH, bid("1H")),
                AuctionEntry(Seat.EAST, bid("2D")),
                AuctionEntry(Seat.SOUTH, bid("3C")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
        )
        for (response, expected), auction in zip(cases, auctions, strict=True):
            opener = DecisionContext(
                hand=HandProfile(14, (5, 3, 3, 2)),
                auction=auction,
                legal_calls=_legal_calls(response, Seat.SOUTH, 1, Seat.NORTH),
                seat=Seat.NORTH,
                dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE,
            )
            with self.subTest(response=response):
                self.assertEqual(system.choose_call(opener), expected)

    def test_every_configured_overcall_keeps_selected_calls_legal(self) -> None:
        for opening, overcalls in OVERCALLS.items():
            for overcall in overcalls:
                for hcp in (0, 5, 8, 9, 11, 17, 37):
                    for spades in range(14):
                        for hearts in range(14 - spades):
                            for diamonds in range(14 - spades - hearts):
                                shape = (
                                    spades,
                                    hearts,
                                    diamonds,
                                    13 - spades - hearts - diamonds,
                                )
                                context = response_context(
                                    opening, overcall, hcp, shape,
                                )
                                decision = self.module.choose(context)
                                if decision is not None:
                                    self.assertIn(
                                        decision.call,
                                        context.legal_calls,
                                        (opening, overcall, hcp, shape),
                                    )


if __name__ == "__main__":
    unittest.main()
