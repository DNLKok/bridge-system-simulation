import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.systems import (
    AuctionStrength, DecisionContext, PublicFitState, _context_with_public_signals,
    _has_stopper, load_module, load_system,
)
from tests.test_responding_after_overcall import bid, response_context


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/responding-after-1M-jump-overcall.toml"

# (opening, overcall, hcp, shape as S/H/D/C, honors, expected call)
CASES = (
    ("1H", "2S", 8, (1, 4, 4, 4), None, "3S"),
    ("1H", "2S", 4, (2, 4, 4, 3), None, "4H"),
    ("1H", "2S", 10, (3, 3, 4, 3), None, "2NT"),
    ("1H", "2S", 7, (3, 3, 4, 3), None, "3H"),
    ("1H", "2S", 11, (2, 2, 4, 5), None, "3C"),
    ("1H", "2S", 12, (4, 2, 4, 3), ("K", "", "", ""), "3NT"),
    ("1H", "2S", 10, (2, 2, 5, 4), None, "X"),
    ("1H", "2S", 11, (2, 2, 5, 4), None, "3D"),
    ("1H", "3C", 12, (3, 3, 4, 3), None, "4H"),
    ("1H", "3C", 15, (3, 3, 3, 4), None, "4C"),
    ("1H", "3C", 8, (3, 3, 3, 4), None, "3H"),
    ("1H", "3C", 9, (3, 3, 3, 4), None, "3H"),
    ("1H", "3C", 10, (3, 3, 3, 4), None, "4H"),
    ("1S", "3H", 9, (3, 3, 3, 4), None, "3S"),
    ("1S", "3H", 10, (3, 3, 3, 4), None, "4S"),
    ("1H", "3C", 3, (2, 4, 4, 3), None, "4H"),
    ("1H", "3C", 11, (5, 2, 3, 3), None, "3S"),
    ("1H", "3D", 12, (5, 2, 3, 3), ("K", "", "K", ""), "3S"),
    ("1H", "3D", 12, (4, 2, 3, 4), ("", "", "K", ""), "3NT"),
    ("1H", "3S", 9, (2, 3, 4, 4), None, "4H"),
    ("1H", "3S", 7, (2, 4, 4, 3), None, "4H"),
    ("1H", "3S", 7, (2, 3, 4, 4), None, "PASS"),
    ("1H", "3S", 15, (2, 3, 4, 4), None, "4H"),
    ("1H", "3S", 11, (2, 2, 3, 6), None, "4C"),
    ("1H", "3S", 11, (2, 2, 3, 6), ("Q", "", "", ""), "3NT"),
    ("1H", "3S", 11, (3, 2, 2, 6), None, "4C"),
    ("1H", "3S", 11, (3, 2, 4, 4), None, "X"),
    ("1H", "3D", 11, (2, 2, 3, 6), None, "4C"),
    ("1H", "4C", 11, (2, 2, 6, 3), None, "4D"),
    ("1S", "3H", 11, (2, 3, 2, 6), None, "4C"),
    ("1S", "4C", 11, (2, 2, 6, 3), None, "4D"),
    ("1H", "4C", 11, (5, 2, 3, 3), None, "4S"),
    ("1H", "4D", 10, (5, 2, 1, 5), None, "X"),
    ("1H", "4D", 10, (6, 2, 1, 4), None, "PASS"),
    ("1H", "4D", 10, (4, 2, 1, 6), None, "PASS"),
    ("1H", "4D", 11, (6, 2, 1, 4), None, "4S"),
    ("1S", "3H", 8, (3, 3, 3, 4), None, "3S"),
    ("1S", "3H", 12, (3, 3, 3, 4), None, "4S"),
    ("1S", "3H", 15, (3, 3, 3, 4), None, "4H"),
    ("1S", "3C", 11, (2, 5, 3, 3), None, "3H"),
    ("1S", "3C", 12, (2, 4, 3, 4), ("", "", "", "K"), "3NT"),
    ("1S", "3D", 10, (2, 3, 2, 6), None, "PASS"),
    ("1S", "3D", 9, (2, 3, 2, 6), None, "PASS"),
    ("1S", "3D", 9, (2, 4, 1, 6), None, "PASS"),
    ("1S", "3D", 10, (2, 3, 3, 5), None, "PASS"),
    ("1S", "3D", 11, (2, 3, 3, 5), None, "X"),
    ("1H", "2S", 9, (1, 2, 5, 5), None, "X"),
    ("1H", "2S", 9, (2, 2, 5, 4), None, "PASS"),
    ("1S", "3D", 11, (2, 4, 2, 5), None, "X"),
    ("1S", "4H", 9, (3, 3, 3, 4), None, "4S"),
    ("1S", "4H", 7, (4, 3, 3, 3), None, "4S"),
    ("1S", "4C", 11, (2, 5, 3, 3), None, "4H"),
    ("1S", "4D", 11, (2, 4, 2, 5), None, "X"),
)


class RespondingAfterJumpOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_dutch_system_includes_module(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        self.assertIn(
            "responding-after-1M-jump-overcall",
            [module.module_id for module in system.modules],
        )

    def test_responder_actions(self) -> None:
        for opening, overcall, hcp, shape, honors, expected in CASES:
            with self.subTest(opening=opening, overcall=overcall, hcp=hcp, shape=shape):
                context = response_context(opening, overcall, hcp, shape, honors)
                context = replace(
                    context,
                    hand=replace(
                        context.hand, suit_intermediates=("", "", "", "")
                    ),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                if expected == "X":
                    self.assertEqual(str(decision.call), "X")
                elif expected == "PASS":
                    self.assertEqual(str(decision.call), "PASS")
                else:
                    self.assertEqual(decision.call, bid(expected))

    def test_simple_overcalls_do_not_activate(self) -> None:
        self.assertIsNone(
            self.module.choose(response_context("1H", "1S", 12, (3, 3, 4, 3)))
        )

    def test_gf_continuation_considers_pass_only_when_defending_doubled_contract(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        seen: list[tuple[str, ...]] = []

        def evaluator(candidates):
            seen.append(tuple(str(call) for call in candidates))
            return candidates[0]

        def decide(auction, last_bid, multiplier):
            context = DecisionContext(
                hand=HandProfile(
                    15, (1, 6, 3, 3), suit_honors=("", "AK", "", ""),
                    suit_intermediates=("", "", "", ""),
                ),
                auction=auction,
                legal_calls=_legal_calls(last_bid, Seat.SOUTH, multiplier, Seat.SOUTH),
                seat=Seat.SOUTH,
                dealer=Seat.SOUTH,
                vulnerability=Vulnerability.NONE,
                simulation_evaluator=evaluator,
            )
            system.choose_call(context)

        doubled = (
            AuctionEntry(Seat.SOUTH, bid("1H")),
            AuctionEntry(Seat.WEST, bid("3S")),
            AuctionEntry(Seat.NORTH, DoubleCall.DOUBLE),
            AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        decide(doubled, bid("3S"), 2)
        self.assertEqual(seen[-1][0], "PASS")
        self.assertGreater(len(seen[-1]), 1)

        over_four_diamonds = (
            AuctionEntry(Seat.SOUTH, bid("1H")),
            AuctionEntry(Seat.WEST, bid("4D")),
            AuctionEntry(Seat.NORTH, DoubleCall.DOUBLE),
            AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        seen.clear()
        context = DecisionContext(
            hand=HandProfile(
                17, (5, 6, 1, 1), suit_honors=("AKQJ", "AK", "", ""),
                suit_intermediates=("", "", "", ""),
            ),
            auction=over_four_diamonds,
            legal_calls=_legal_calls(bid("4D"), Seat.SOUTH, 2, Seat.SOUTH),
            seat=Seat.SOUTH,
            dealer=Seat.SOUTH,
            vulnerability=Vulnerability.ALL,
            simulation_evaluator=evaluator,
        )
        system.choose_call(context)
        self.assertEqual(seen[-1], ("PASS", "4S"))

        game_force = (
            AuctionEntry(Seat.EAST, bid("1H")),
            AuctionEntry(Seat.SOUTH, bid("2S")),
            AuctionEntry(Seat.WEST, bid("3C")),
            AuctionEntry(Seat.NORTH, PassCall.PASS),
        )
        seen.clear()
        context = DecisionContext(
            hand=HandProfile(
                13, (2, 7, 0, 4), suit_honors=("", "AQ", "", "AK"),
                suit_intermediates=("", "", "", ""),
            ),
            auction=game_force,
            legal_calls=_legal_calls(bid("3C"), Seat.EAST, 1, Seat.EAST),
            seat=Seat.EAST,
            dealer=Seat.EAST,
            vulnerability=Vulnerability.NORTH_SOUTH,
            simulation_evaluator=evaluator,
        )
        self.assertEqual(system.choose_call(context), bid("3H"))
        self.assertEqual(seen, [])

    def test_half_stopper_accepts_k_qx_jxx_txxx(self) -> None:
        self.assertTrue(_has_stopper("K", 1, half=True))
        self.assertTrue(_has_stopper("Q", 2, half=True))
        self.assertFalse(_has_stopper("Q", 1, half=True))
        self.assertTrue(_has_stopper("J", 3, half=True))
        self.assertFalse(_has_stopper("J", 2, half=True))
        self.assertTrue(_has_stopper("", 4, half=True, intermediates="T"))
        self.assertFalse(_has_stopper("", 3, half=True, intermediates="T"))
        self.assertFalse(_has_stopper("K", 1))


class RespondingAfterClubJumpOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(
            ROOT / "systems/modules/responding-after-1C-jump-overcall.toml"
        )
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def assert_response(self, overcall, hcp, shape, expected, honors=None) -> None:
        context = response_context("1C", overcall, hcp, shape, honors)
        decision = self.module.choose(context)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), expected)
        self.assertEqual(str(self.system.choose_call(context)), expected)

    def opener_context(self, overcall, response) -> DecisionContext:
        initial = response_context("1C", overcall, 13, (3, 3, 1, 6))
        call = DoubleCall.DOUBLE if response == "X" else bid(response)
        last_bid = bid(overcall) if call is DoubleCall.DOUBLE else bid(response)
        return replace(
            initial,
            auction=(*initial.auction, AuctionEntry(Seat.SOUTH, call),
                     AuctionEntry(Seat.WEST, PassCall.PASS)),
            seat=Seat.NORTH,
            legal_calls=_legal_calls(
                last_bid, Seat.EAST if call is DoubleCall.DOUBLE else Seat.SOUTH,
                2 if call is DoubleCall.DOUBLE else 1, Seat.NORTH,
            ),
        )

    def test_suit_thresholds_lengths_and_suit_first_priority(self) -> None:
        for overcall, hcp, shape, expected in (
            ("2D", 8, (2, 5, 2, 4), "PASS"),
            ("2D", 9, (2, 5, 2, 4), "2H"),
            ("2D", 20, (2, 5, 2, 4), "2H"),
            ("2D", 9, (5, 2, 2, 4), "2S"),
            ("2D", 12, (5, 5, 2, 1), "2S"),
            ("2H", 9, (5, 2, 3, 3), "2S"),
            ("2S", 11, (2, 5, 3, 3), "X"),
            ("2S", 12, (2, 5, 3, 3), "3H"),
            ("3D", 11, (5, 2, 2, 4), "PASS"),
            ("3D", 12, (5, 2, 2, 4), "3S"),
            ("3D", 20, (2, 5, 2, 4), "3H"),
            ("3H", 12, (5, 2, 3, 3), "3S"),
            ("3S", 11, (3, 5, 3, 2), "X"),
            ("3S", 12, (3, 5, 3, 2), "4H"),
            ("4D", 11, (5, 3, 2, 3), "X"),
            ("4D", 12, (5, 3, 2, 3), "4S"),
            ("4D", 12, (3, 5, 2, 3), "4H"),
            ("4D", 12, (5, 3, 3, 2), "X"),
            ("4D", 12, (6, 2, 3, 2), "4S"),
            ("4H", 11, (5, 2, 3, 3), "X"),
            ("4H", 12, (5, 2, 3, 3), "4S"),
            ("4H", 12, (5, 3, 3, 2), "X"),
            ("4H", 12, (6, 3, 2, 2), "4S"),
            ("2D", 11, (3, 3, 2, 5), "X"),
            ("2D", 12, (3, 3, 2, 5), "3C"),
            ("2H", 11, (3, 2, 2, 6), "PASS"),
            ("2H", 12, (3, 2, 3, 5), "3C"),
            ("2S", 12, (2, 3, 3, 5), "3C"),
            ("2H", 12, (2, 2, 5, 4), "3D"),
            ("2H", 12, (2, 1, 5, 5), "3D"),
            ("3D", 11, (2, 2, 3, 6), "PASS"),
            ("3D", 12, (2, 2, 3, 6), "4C"),
            ("3D", 20, (2, 2, 3, 6), "4C"),
            ("3H", 12, (2, 3, 2, 6), "4C"),
            ("3H", 12, (2, 3, 6, 2), "4D"),
            ("3S", 12, (3, 2, 2, 6), "4C"),
            ("3S", 12, (3, 2, 6, 2), "4D"),
            ("4D", 12, (2, 2, 3, 6), "5C"),
            ("4H", 12, (3, 2, 2, 6), "5C"),
            ("4H", 12, (3, 2, 6, 2), "5D"),
        ):
            with self.subTest(overcall=overcall, hcp=hcp, shape=shape):
                self.assert_response(overcall, hcp, shape, expected)

    def test_notrump_ranges_stoppers_shapes_and_priority(self) -> None:
        for overcall in ("2D", "2H", "2S", "3D", "3H", "3S"):
            honors = tuple("A" if suit == overcall[1:] else "" for suit in "SHDC")
            cases = (
                ((9, "PASS"), (10, "2NT"), (11, "2NT"), (12, "3NT"), (23, "3NT"))
                if overcall.startswith("2")
                else ((10, "PASS"), (11, "3NT"), (12, "3NT"), (23, "3NT"))
            )
            for hcp, expected in cases:
                with self.subTest(overcall=overcall, hcp=hcp):
                    self.assert_response(overcall, hcp, (3, 3, 3, 4), expected, honors)
            for hcp, expected in ((10, "PASS"), (11, "X"), (12, "X")):
                with self.subTest(overcall=overcall, hcp=hcp, stopper=False):
                    self.assert_response(overcall, hcp, (3, 3, 3, 4), expected)
        for hcp, expected in ((10, "2NT"), (12, "3NT")):
            self.assert_response("2H", hcp, (5, 3, 3, 2), expected, ("", "A", "", ""))
        self.assert_response("2H", 11, (3, 1, 4, 5), "PASS", ("", "A", "", ""))
        self.assert_response("3H", 11, (3, 1, 4, 5), "X", ("", "A", "", ""))

    def test_adjusted_strong_balanced_and_shortage_double_thresholds(self) -> None:
        for overcall, shape in (
            ("2D", (3, 3, 6, 1)), ("3H", (3, 6, 3, 1)),
            ("4D", (2, 2, 7, 2)), ("4H", (2, 7, 2, 2)),
        ):
            for hcp, expected in ((11, "PASS"), (12, "X")):
                with self.subTest(overcall=overcall, hcp=hcp, shape=shape):
                    self.assert_response(overcall, hcp, shape, expected)
        for overcall in ("2D", "2H", "2S", "3D", "3H", "3S", "4D", "4H"):
            for hcp, expected in ((10, "PASS"), (11, "X")):
                with self.subTest(overcall=overcall, hcp=hcp, balanced=True):
                    self.assert_response(overcall, hcp, (3, 3, 3, 4), expected)
            shape = {
                "D": (4, 4, 1, 4), "H": (4, 1, 4, 4), "S": (1, 4, 4, 4),
            }[overcall[1:]]
            for hcp, expected in ((9, "PASS"), (10, "X")):
                with self.subTest(overcall=overcall, hcp=hcp, shortage=True):
                    self.assert_response(overcall, hcp, shape, expected)
        for overcall, shape in (("4D", (3, 3, 4, 3)), ("4H", (3, 4, 3, 3))):
            self.assert_response(overcall, 20, shape, "PASS")

    def test_adjusted_other_takeout_double_thresholds_and_shapes(self) -> None:
        for overcall, shape in (
            ("2D", (4, 3, 1, 5)), ("3D", (3, 4, 1, 5)), ("4D", (4, 3, 1, 5)),
            ("2H", (4, 2, 2, 5)), ("2S", (2, 4, 2, 5)),
            ("3H", (4, 2, 1, 6)), ("3S", (2, 4, 1, 6)), ("4H", (4, 2, 1, 6)),
        ):
            for hcp, expected in ((9, "PASS"), (10, "X")):
                with self.subTest(overcall=overcall, hcp=hcp, shape=shape):
                    self.assert_response(overcall, hcp, shape, expected)
        self.assert_response("2H", 10, (4, 2, 1, 6), "PASS")
        self.assert_response("2S", 10, (2, 4, 1, 6), "PASS")
        for overcall, shape in (
            ("3H", (3, 1, 5, 4)), ("3H", (3, 1, 4, 5)),
            ("3S", (1, 3, 5, 4)), ("3S", (1, 3, 4, 5)),
            ("4H", (3, 1, 5, 4)), ("4H", (3, 1, 4, 5)),
        ):
            for hcp, expected in ((10, "PASS"), (11, "X")):
                with self.subTest(overcall=overcall, hcp=hcp, shape=shape):
                    self.assert_response(overcall, hcp, shape, expected)
        self.assert_response("3H", 11, (2, 1, 5, 5), "PASS")
        self.assert_response("3H", 11, (3, 4, 1, 5), "PASS")

    def test_public_forcing_ranges_and_limited_notrump(self) -> None:
        for overcall, response, minimum, suit_minimum in (
            ("2D", "2H", 9, 5), ("2D", "2S", 9, 5), ("2H", "2S", 9, 5),
            ("2D", "3C", 12, 5), ("2H", "3D", 12, 5), ("2S", "3H", 12, 5),
            ("3D", "4C", 12, 6), ("3H", "4D", 12, 6), ("3S", "4H", 12, 5),
            ("4D", "5C", 12, 6), ("4H", "4S", 12, 5),
        ):
            with self.subTest(overcall=overcall, response=response):
                context = self.opener_context(overcall, response)
                state = _context_with_public_signals(
                    context, self.system.modules, self.system.fallback,
                )
                game_forcing = bid(response).level >= 3
                self.assertEqual(state.one_round_forcing, not game_forcing)
                self.assertEqual(
                    state.auction_strength is AuctionStrength.GAME_FORCING, game_forcing,
                )
                self.assertIsNotNone(state.partner_hcp_range)
                assert state.partner_hcp_range is not None
                self.assertEqual(state.partner_hcp_range[0], minimum)
                self.assertGreaterEqual(
                    state.fit_states[bid(response).denomination].partner_length.minimum,
                    suit_minimum,
                )
                self.assertFalse(state.has_tag(Seat.SOUTH, "limited_hand"))
        for overcall in ("2D", "2H", "2S"):
            state = _context_with_public_signals(
                self.opener_context(overcall, "2NT"), self.system.modules, self.system.fallback,
            )
            self.assertEqual(state.partner_hcp_range, (10, 11))
            self.assertTrue(state.has_tag(Seat.SOUTH, "limited_hand"))
            self.assertFalse(state.one_round_forcing)
            self.assertIsNot(state.auction_strength, AuctionStrength.GAME_FORCING)
        for overcall, minimum in (("2H", 12), ("3H", 11)):
            state = _context_with_public_signals(
                self.opener_context(overcall, "3NT"), self.system.modules, self.system.fallback,
            )
            self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
            self.assertTrue(state.game_reached)
            assert state.partner_hcp_range is not None
            self.assertEqual(state.partner_hcp_range[0], minimum)

    def test_dealer_constraints_and_shared_game_force_continuation(self) -> None:
        for overcall, response, expressions in (
            ("2D", "2H", ("hcp(south) >= 9", "hearts(south) >= 5")),
            ("2H", "2NT", ("hcp(south) >= 10", "hcp(south) <= 11")),
            ("3H", "4C", ("hcp(south) >= 12", "clubs(south) >= 6")),
            ("3H", "3NT", ("hcp(south) >= 11",)),
        ):
            with self.subTest(overcall=overcall, response=response):
                context = self.opener_context(overcall, response)
                script = generate_dealer_script(
                    perspective=context.seat, hand=None, auction=context.auction,
                    partner_system=self.system, opponent_system=self.system,
                    dealer=context.dealer, vulnerability=context.vulnerability,
                )
                for expression in expressions:
                    self.assertIn(expression, script)
        def evaluate(candidates):
            self.assertIn(bid("5C"), candidates)
            return bid("5C")

        self.assertEqual(self.system.choose_call(replace(
            self.opener_context("2H", "3C"), simulation_evaluator=evaluate,
        )), bid("5C"))

    def test_unrelated_openings_overcalls_and_later_rounds_do_not_activate(self) -> None:
        for opening, overcall in (
            ("1D", "2H"), ("1D", "3C"), ("1H", "3D"), ("1S", "3H"),
            ("1C", "1D"), ("1C", "1H"), ("1C", "1S"), ("1C", "1NT"),
            ("1C", "2C"), ("1C", "3C"), ("1C", "4C"),
            ("1C", "4S"), ("1C", "5C"), ("1C", "5D"),
        ):
            with self.subTest(opening=opening, overcall=overcall):
                self.assertIsNone(self.module.choose(
                    response_context(opening, overcall, 20, (3, 3, 3, 4))
                ))
        self.assertIsNone(self.module.choose(self.opener_context("2H", "3C")))


class RespondingAfterDiamondJumpOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(
            ROOT / "systems/modules/responding-after-1D-jump-overcall.toml"
        )
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def assert_response(self, overcall, hcp, shape, expected, honors=None, winner=None) -> None:
        seen = []

        def evaluate(candidates):
            seen.append(tuple(str(call) for call in candidates))
            self.assertEqual(seen[-1], ("3NT", "5D"))
            self.assertIsNotNone(winner, "Unexpected game-choice simulation")
            assert winner is not None
            return bid(winner)

        context = replace(
            response_context("1D", overcall, hcp, shape, honors),
            simulation_evaluator=evaluate,
        )
        choice = self.module.choose(context)
        self.assertIsNotNone(choice)
        assert choice is not None
        self.assertEqual(str(choice.call), expected)
        self.assertEqual(str(self.system.choose_call(context)), expected)
        self.assertEqual(len(seen), 2 if winner else 0)

    def public_context(self, overcall, response) -> DecisionContext:
        initial = response_context("1D", overcall, 13, (4, 4, 4, 1))
        return replace(
            initial, seat=Seat.NORTH,
            auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(response)),
                     AuctionEntry(Seat.WEST, PassCall.PASS)),
            legal_calls=_legal_calls(bid(response), Seat.SOUTH, 1, Seat.NORTH),
        )

    def test_major_and_shape_double_priority_and_strong_fallback(self) -> None:
        for overcall, hcp, shape, honors, expected in (
            ("2H", 9, (5, 2, 3, 3), None, "2S"),
            ("2H", 12, (5, 2, 3, 3), ("", "A", "", ""), "2S"),
            ("2S", 12, (2, 5, 3, 3), ("A", "", "", ""), "3H"),
            ("3C", 12, (5, 2, 3, 3), ("", "", "", "A"), "3S"),
            ("3C", 12, (2, 5, 3, 3), None, "3H"),
            ("3C", 12, (5, 5, 2, 1), None, "3S"),
            ("3H", 12, (5, 3, 3, 2), None, "3S"),
            ("3S", 12, (3, 5, 3, 2), None, "4H"),
            ("4C", 12, (5, 3, 3, 2), None, "4S"),
            ("4C", 12, (3, 5, 3, 2), None, "4H"),
            ("4C", 12, (6, 1, 3, 3), None, "4S"),
            ("4H", 12, (5, 2, 3, 3), None, "4S"),
            ("2H", 10, (4, 2, 4, 3), ("", "A", "", ""), "X"),
            ("2S", 10, (2, 4, 4, 3), ("A", "", "", ""), "X"),
            ("3C", 10, (4, 4, 4, 1), None, "X"),
            ("3C", 11, (4, 4, 3, 2), ("", "", "", "A"), "X"),
            ("3H", 11, (3, 1, 5, 4), None, "X"),
            ("3H", 10, (4, 1, 2, 6), None, "PASS"),
            ("3S", 11, (1, 3, 5, 4), None, "X"),
            ("4C", 11, (5, 3, 3, 2), None, "X"),
            ("4H", 11, (5, 2, 3, 3), None, "X"),
            ("2H", 12, (2, 3, 6, 2), None, "X"),
            ("3C", 12, (2, 2, 7, 2), None, "X"),
            ("3H", 12, (2, 7, 2, 2), None, "X"),
            ("4H", 12, (2, 7, 2, 2), None, "X"),
            ("2H", 12, (3, 1, 2, 7), None, "3C"),
            ("2S", 12, (1, 3, 2, 7), None, "3C"),
            ("3H", 12, (2, 3, 2, 6), None, "4C"),
            ("3S", 12, (3, 2, 2, 6), None, "4C"),
            ("4H", 12, (3, 2, 2, 6), None, "5C"),
        ):
            with self.subTest(overcall=overcall, hcp=hcp, shape=shape):
                self.assert_response(overcall, hcp, shape, expected, honors)

    def test_weak_diamond_raise_ranges_and_support(self) -> None:
        for overcall, minimum, maximum in (("2H", 6, 9), ("2S", 6, 9), ("3C", 7, 10)):
            for hcp, expected in (
                (minimum - 1, "PASS"), (minimum, "3D"), (maximum, "3D"),
                (maximum + 1, "X"),
            ):
                with self.subTest(overcall=overcall, hcp=hcp):
                    self.assert_response(overcall, hcp, (3, 3, 3, 4), expected)
            self.assert_response(overcall, maximum, (3, 3, 2, 5), "PASS")

    def test_stopped_notrump_limits_and_no_stopper_doubles(self) -> None:
        for overcall, honors in (("2H", ("", "A", "", "")), ("2S", ("A", "", "", ""))):
            for hcp in (10, 11):
                self.assert_response(overcall, hcp, (3, 3, 3, 4), "2NT", honors)
                self.assert_response(overcall, hcp, (3, 3, 3, 4), "X")
            self.assert_response(overcall, 12, (3, 3, 3, 4), "X")
            self.assert_response(overcall, 12, (3, 3, 2, 5), "3NT", honors)
        self.assert_response("3C", 11, (3, 3, 2, 5), "3NT", ("", "", "", "A"))
        self.assert_response("3C", 11, (3, 3, 3, 4), "X")
        self.assert_response("2H", 12, (2, 1, 5, 5), "X", ("", "A", "", ""))
        self.assert_response("3H", 11, (3, 5, 2, 3), "3NT", ("", "A", "", ""))
        self.assert_response("3S", 11, (5, 3, 2, 3), "3NT", ("A", "", "", ""))

    def test_all_game_comparisons_map_only_a_winning_five_diamonds(self) -> None:
        for overcall, minimum, shape, honors in (
            ("2H", 12, (3, 3, 3, 4), ("", "A", "", "")),
            ("2S", 12, (3, 3, 3, 4), ("A", "", "", "")),
            ("3C", 11, (3, 3, 3, 4), ("", "", "", "A")),
            ("3H", 11, (2, 1, 5, 5), None),
            ("3S", 11, (1, 2, 5, 5), None),
        ):
            for winner, expected in (("3NT", "3NT"), ("5D", "4D")):
                for hcp in (minimum, 20):
                    with self.subTest(overcall=overcall, hcp=hcp, winner=winner):
                        self.assert_response(overcall, hcp, shape, expected, honors, winner)
        for overcall in ("3H", "3S"):
            self.assert_response(overcall, 10, (2, 2, 4, 5), "PASS")

    def test_four_level_raises_are_game_forcing_and_five_diamonds_is_legal_over_four_hearts(self) -> None:
        for overcall, shape, response in (
            ("4C", (2, 3, 3, 5), "4D"), ("4H", (3, 5, 3, 2), "5D"),
        ):
            for hcp, expected in ((10, "PASS"), (11, response), (20, response)):
                with self.subTest(overcall=overcall, hcp=hcp):
                    self.assert_response(overcall, hcp, shape, expected)

    def test_public_strength_fit_and_limited_meanings(self) -> None:
        for overcall, response, hcp_range, forcing, fit in (
            ("2H", "3D", (6, 9), False, True),
            ("2S", "3D", (6, 9), False, True),
            ("3C", "3D", (7, 10), False, True),
            ("2H", "2NT", (10, 11), False, False),
            ("2S", "2NT", (10, 11), False, False),
            ("2H", "4D", (12, 37), True, True),
            ("2S", "4D", (12, 37), True, True),
            ("3C", "4D", (11, 37), True, True),
            ("3H", "4D", (11, 37), True, True),
            ("3S", "4D", (11, 37), True, True),
            ("4C", "4D", (11, 37), True, True),
            ("4H", "5D", (11, 37), True, True),
            ("2H", "3NT", (12, 37), True, False),
            ("3C", "3NT", (11, 37), True, False),
            ("3H", "3NT", (11, 37), True, False),
        ):
            with self.subTest(overcall=overcall, response=response):
                state = _context_with_public_signals(
                    self.public_context(overcall, response),
                    self.system.modules, self.system.fallback,
                )
                self.assertEqual(state.partner_hcp_range, hcp_range)
                self.assertEqual(
                    state.auction_strength is AuctionStrength.GAME_FORCING, forcing,
                )
                self.assertEqual(
                    state.fit_states[Denomination.DIAMONDS].public
                    is PublicFitState.FIT_ESTABLISHED, fit,
                )
                if fit:
                    self.assertGreaterEqual(
                        state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 3,
                    )
                if response == "2NT":
                    self.assertTrue(state.has_tag(Seat.SOUTH, "limited_hand"))
                    self.assertFalse(state.one_round_forcing)

    def test_simulated_notrump_does_not_infer_balanced_shape_over_three_major(self) -> None:
        for overcall, suit in (("3H", Denomination.HEARTS), ("3S", Denomination.SPADES)):
            state = _context_with_public_signals(
                self.public_context(overcall, "3NT"), self.system.modules, self.system.fallback,
            )
            with self.subTest(overcall=overcall):
                self.assertEqual(state.fit_states[suit].partner_length.minimum, 0)
                self.assertGreaterEqual(
                    state.fit_states[Denomination.DIAMONDS].partner_length.maximum, 6,
                )

    def test_dealer_constraints_preserve_simulated_hand_requirements(self) -> None:
        for overcall, minimum, balanced in (
            ("2H", 12, True), ("2S", 12, True), ("3C", 11, True),
            ("3H", 11, False), ("3S", 11, False),
        ):
            with self.subTest(overcall=overcall):
                context = response_context("1D", overcall, 0, (3, 3, 3, 4))
                condition = self.system.dealer_call_condition(context, bid("4D"))
                self.assertTrue(condition.selects_call)
                self.assertFalse(condition.impossible)
                expression = condition.expressions[-1]
                self.assertIn(f"hcp(south) >= {minimum}", expression)
                self.assertIn("diamonds(south) >= 3", expression)
                self.assertEqual("shape(south" in expression, balanced)
                if balanced:
                    self.assertIn("4333", expression)

    def test_unrelated_prefixes_do_not_activate(self) -> None:
        for opening, overcall in (
            ("1C", "2H"), ("1H", "3C"), ("1S", "3H"),
            ("1D", "1H"), ("1D", "1S"), ("1D", "2C"),
            ("1D", "2D"), ("1D", "3D"), ("1D", "4D"),
            ("1D", "4S"), ("1D", "5C"), ("1D", "5D"),
        ):
            with self.subTest(opening=opening, overcall=overcall):
                self.assertIsNone(self.module.choose(
                    response_context(opening, overcall, 20, (3, 3, 3, 4))
                ))
        self.assertIsNone(self.module.choose(self.public_context("3C", "4D")))


if __name__ == "__main__":
    unittest.main()
