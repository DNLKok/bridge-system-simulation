import unittest
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, Vulnerability
from bridge_sim.model import (
    AuctionEntry,
    Bid,
    Call,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
)
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems" / "modules" / "maas.toml"
SYSTEM_PATH = ROOT / "systems" / "standard-2-1-gf.toml"
LEGAL_CALLS = frozenset(
    {
        PassCall.PASS,
        *(
            Bid(level, denomination)
            for level in range(1, 8)
            for denomination in Denomination
        ),
    }
)


def _bid(value: str) -> Bid:
    denomination = next(
        denomination
        for denomination in Denomination
        if denomination.value == value[1:]
    )
    return Bid(int(value[0]), denomination)


def _call(value: str) -> Call:
    return PassCall.PASS if value.upper() == "PASS" else _bid(value)


def _context(
    calls: tuple[Call, ...],
    hand: HandProfile,
    *,
    dealer: Seat = Seat.NORTH,
    opposite_hcp_results: dict[int, str] | None = None,
    simulation_call: str | None = None,
) -> DecisionContext:
    seat = dealer
    auction: list[AuctionEntry] = []
    for call in calls:
        auction.append(AuctionEntry(seat, call))
        seat = seat.next

    def simulate_opposite_hcp(
        candidates: Sequence[Call],
        opposite_hcp_range: tuple[int, int],
    ) -> Call:
        if opposite_hcp_results is None:
            raise AssertionError("This context does not define simulation results.")
        minimum_hcp, maximum_hcp = opposite_hcp_range
        if minimum_hcp != maximum_hcp:
            raise AssertionError("Maas simulations should use a single-point range.")
        selected = _call(opposite_hcp_results[minimum_hcp])
        if selected not in candidates:
            raise AssertionError(f"{selected!s} is not a configured simulation call.")
        return selected

    def simulate(candidates: Sequence[Call]) -> Call:
        if simulation_call is None:
            raise AssertionError("This context does not define simulation results.")
        selected = _call(simulation_call)
        if selected not in candidates:
            raise AssertionError(f"{selected!s} is not a configured simulation call.")
        return selected

    return DecisionContext(
        hand=hand,
        auction=tuple(auction),
        legal_calls=LEGAL_CALLS,
        seat=seat,
        dealer=dealer,
        vulnerability=Vulnerability.NONE,
        simulation_evaluator=simulate if simulation_call is not None else None,
        opposite_hcp_simulation_evaluator=(
            simulate_opposite_hcp if opposite_hcp_results is not None else None
        ),
    )


class MaasTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_module(MODULE_PATH)
        self.system = load_system(SYSTEM_PATH)

    def test_doubled_raise_uses_maas_opener_continuations(self) -> None:
        competitive = load_module(ROOT / "systems/modules/responding-after-double.toml")
        for system_path in (SYSTEM_PATH, ROOT / "systems/dutch-doubleton.toml"):
            base = load_system(system_path)
            system = base if any(module.module_id == competitive.module_id for module in base.modules) else replace(
                base, modules=(*base.modules, competitive),
            )
            for opening, shape in (("1H", (3, 5, 3, 2)), ("1S", (5, 3, 3, 2))):
                major = opening[1:]
                cases = (
                    ({10: f"3{major}", 11: f"3{major}"}, f"3{major}"),
                    ({10: f"3{major}", 11: f"4{major}"}, "3D"),
                    ({10: f"4{major}", 13: f"4{major}"}, f"4{major}"),
                    ({10: f"4{major}", 13: f"6{major}"}, "3C"),
                )
                for outcomes, expected in cases:
                    context = _context(
                        (_bid(opening), DoubleCall.DOUBLE, _bid("2NT"), PassCall.PASS),
                        HandProfile(14, shape), opposite_hcp_results=outcomes,
                    )
                    with self.subTest(system=system_path.name, opening=opening, outcomes=outcomes):
                        self.assertEqual(system.choose_call(context), _bid(expected))

    def test_doubled_raise_remaps_responder_continuations_and_signals(self) -> None:
        competitive = load_module(ROOT / "systems/modules/responding-after-double.toml")
        system = CompositeBiddingSystem("test", "1", "test", (competitive,), PassCall.PASS)
        cases = (
            ("1H", "3C", HandProfile(16, (3, 4, 3, 3)), None, None, "3D"),
            ("1S", "3C", HandProfile(16, (4, 1, 4, 4)), None, None, "4H"),
            ("1H", "3H", HandProfile(15, (3, 3, 4, 3)), {12: "PASS"}, None, "PASS"),
            ("1S", "3D", HandProfile(15, (3, 3, 4, 3)), None, "3S", "3S"),
            ("1H", "3S", HandProfile(15, (4, 3, 3, 3)), None, "4S", "4S"),
        )
        for opening, rebid, hand, results, simulation, expected in cases:
            calls = (_bid(opening), DoubleCall.DOUBLE, _bid("2NT"),
                     PassCall.PASS, _bid(rebid), PassCall.PASS)
            context = _context(
                calls, hand, opposite_hcp_results=results, simulation_call=simulation,
            )
            with self.subTest(opening=opening, rebid=rebid, hand=hand):
                self.assertEqual(system.choose_call(context), _call(expected))
                state = _context_with_public_signals(context, system.modules)
                if rebid == "3C":
                    self.assertIs(state.auction_strength, AuctionStrength.SLAM_INTEREST)
                if rebid == "3D":
                    self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                    self.assertEqual(state.partner_hcp_range, (13, 13))
                if rebid == "3S" and opening == "1H":
                    self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
                    self.assertGreaterEqual(
                        state.fit_states[Denomination.SPADES].partner_length.minimum, 4,
                    )

    def test_doubled_raise_dealer_preserves_unbounded_strength(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        script = generate_dealer_script(
            perspective=Seat.NORTH,
            hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
            auction=(
                AuctionEntry(Seat.NORTH, _bid("1H")),
                AuctionEntry(Seat.EAST, DoubleCall.DOUBLE),
                AuctionEntry(Seat.SOUTH, _bid("2NT")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
            partner_system=system,
            opponent_system=load_system(ROOT / "systems/always-pass.toml"),
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            opposite_hcp_range=(13, 13),
            unconstrained_entries=(1,),
        )
        self.assertIn("hcp(south) >= 10", script)
        self.assertNotIn("hcp(south) <= 14", script)
        self.assertIn("hearts(south) >= 3", script)

    def test_maas_precedes_two_over_one_and_1m_2nt_applies_to_passed_hands(self) -> None:
        module_ids = tuple(module.module_id for module in self.system.modules)
        self.assertLess(module_ids.index("maas"), module_ids.index("2/1-gf"))

        cases = (
            (
                (_bid("1H"), PassCall.PASS),
                Seat.NORTH,
                HandProfile(10, (4, 3, 3, 3)),
            ),
            (
                (PassCall.PASS, PassCall.PASS, _bid("1H"), PassCall.PASS),
                Seat.WEST,
                HandProfile(14, (4, 3, 3, 3)),
            ),
            (
                (_bid("1S"), PassCall.PASS),
                Seat.NORTH,
                HandProfile(12, (3, 4, 3, 3)),
            ),
        )
        for calls, dealer, hand in cases:
            with self.subTest(calls=calls, hand=hand):
                context = _context(calls, hand, dealer=dealer)
                self.assertEqual(self.system.choose_call(context), _bid("2NT"))

    def test_two_notrump_response_requires_strength_support_and_uncontested_auction(self) -> None:
        cases = (
            ((_bid("1H"), PassCall.PASS), HandProfile(9, (4, 3, 3, 3))),
            ((_bid("1H"), PassCall.PASS), HandProfile(15, (4, 3, 3, 3))),
            ((_bid("1H"), PassCall.PASS), HandProfile(12, (4, 2, 4, 3))),
            (
                (_bid("1H"), _bid("2C")),
                HandProfile(12, (4, 3, 3, 3)),
            ),
        )
        for calls, hand in cases:
            with self.subTest(calls=calls, hand=hand):
                self.assertNotEqual(
                    self.system.choose_call(_context(calls, hand)),
                    _bid("2NT"),
                )

    def test_splinters_take_priority_over_maas_in_both_systems(self) -> None:
        cases = (
            ("1H", (4, 4, 4, 1), "4C"),
            ("1H", (4, 4, 1, 4), "4D"),
            ("1H", (1, 4, 4, 4), "3S"),
            ("1S", (4, 4, 4, 1), "4C"),
            ("1S", (4, 4, 1, 4), "4D"),
            ("1S", (4, 1, 4, 4), "4H"),
            ("1H", (5, 3, 4, 1), "2NT"),
            ("1S", (3, 5, 4, 1), "2NT"),
            ("1H", (3, 4, 3, 3), "2NT"),
            ("1S", (4, 3, 3, 3), "2NT"),
        )
        for system_path in (SYSTEM_PATH, ROOT / "systems/dutch-doubleton.toml"):
            system = load_system(system_path)
            for opening, shape, expected in cases:
                for passed in (False, True):
                    calls = (
                        (PassCall.PASS, PassCall.PASS, _bid(opening), PassCall.PASS)
                        if passed else (_bid(opening), PassCall.PASS)
                    )
                    decision_context = _context(
                        calls, HandProfile(11, shape),
                        dealer=Seat.WEST if passed else Seat.NORTH,
                    )
                    with self.subTest(system=system_path.name, opening=opening, shape=shape, passed=passed):
                        self.assertEqual(system.choose_call(decision_context), _bid(expected))
                        condition = system.dealer_call_condition(decision_context, _bid(expected))
                        self.assertTrue(condition.selects_call)

    def test_opposite_hcp_constraint_is_added_to_dealer_simulations(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.NORTH,
            hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
            auction=(
                AuctionEntry(Seat.NORTH, _bid("1H")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, _bid("2NT")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
            partner_system=self.system,
            opponent_system=self.system,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            opposite_hcp_range=(10, 12),
        )
        self.assertIn("hcp(south) >= 10", script)
        self.assertIn("hcp(south) <= 12", script)
        self.assertIn("hcp(south) <= 14", script)

    def test_spade_3h_signal_constrains_opener_in_responder_simulations(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
            auction=(
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, _bid("1S")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, _bid("2NT")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, _bid("3H")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            ),
            partner_system=self.system,
            opponent_system=load_system(ROOT / "systems" / "always-pass.toml"),
            dealer=Seat.SOUTH,
            vulnerability=Vulnerability.NONE,
        )
        self.assertIn("hcp(north) >= 14", script)
        self.assertIn("hearts(north) >= 4", script)

    def test_spade_3d_signal_constrains_opener_to_exactly_13_hcp(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
            auction=(
                AuctionEntry(Seat.NORTH, _bid("1S")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, _bid("2NT")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, _bid("3D")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            ),
            partner_system=self.system,
            opponent_system=load_system(ROOT / "systems" / "always-pass.toml"),
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )
        self.assertIn("hcp(north) >= 13", script)
        self.assertIn("hcp(north) <= 13", script)

    def test_spade_3s_signal_constrains_opener_to_exactly_12_hcp(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
            auction=(
                AuctionEntry(Seat.NORTH, _bid("1S")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, _bid("2NT")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, _bid("3S")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            ),
            partner_system=self.system,
            opponent_system=load_system(ROOT / "systems" / "always-pass.toml"),
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )
        self.assertIn("hcp(north) >= 12", script)
        self.assertIn("hcp(north) <= 12", script)

    def test_heart_continuation_signals_constrain_opener_as_declared(self) -> None:
        cases = (
            ("3S", ("hcp(north) >= 14", "spades(north) >= 4")),
            ("3D", ("hcp(north) >= 13", "hcp(north) <= 13")),
            ("3H", ("hcp(north) >= 12", "hcp(north) <= 12")),
        )
        for call, expressions in cases:
            with self.subTest(call=call):
                script = generate_dealer_script(
                    perspective=Seat.SOUTH,
                    hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
                    auction=(
                        AuctionEntry(Seat.NORTH, _bid("1H")),
                        AuctionEntry(Seat.EAST, PassCall.PASS),
                        AuctionEntry(Seat.SOUTH, _bid("2NT")),
                        AuctionEntry(Seat.WEST, PassCall.PASS),
                        AuctionEntry(Seat.NORTH, _bid(call)),
                        AuctionEntry(Seat.EAST, PassCall.PASS),
                    ),
                    partner_system=self.system,
                    opponent_system=load_system(
                        ROOT / "systems" / "always-pass.toml"
                    ),
                    dealer=Seat.NORTH,
                    vulnerability=Vulnerability.NONE,
                )
                for expression in expressions:
                    self.assertIn(expression, script)

    def test_heart_slam_interest_signal_accepts_dynamic_continuation(self) -> None:
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
            auction=(
                AuctionEntry(Seat.NORTH, _bid("1H")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, _bid("2NT")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, _bid("3C")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            ),
            partner_system=self.system,
            opponent_system=load_system(ROOT / "systems" / "always-pass.toml"),
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )
        self.assertIn("north 1H:", script)

    def test_10_hcp_game_choice_then_13_hcp_slam_try_shows_shortage(self) -> None:
        cases = (
            ("1H", (3, 4, 1, 5), "4D"),
            ("1H", (3, 4, 5, 1), "4C"),
            ("1S", (4, 1, 4, 4), "4H"),
            ("1S", (4, 3, 1, 5), "4D"),
            ("1S", (4, 3, 5, 1), "4C"),
        )
        for opening, shape, expected in cases:
            major = opening[1:]
            with self.subTest(opening=opening, shape=shape):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                    ),
                    HandProfile(14, shape),
                    opposite_hcp_results={10: f"4{major}", 13: f"6{major}"},
                )
                self.assertEqual(
                    self.system.choose_call(context),
                    _bid(expected),
                )

    def test_failed_slam_test_returns_to_10_hcp_game_choice(self) -> None:
        context = _context(
            (_bid("1H"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(12, (3, 4, 3, 3)),
            opposite_hcp_results={10: "4H", 13: "4H"},
        )
        self.assertEqual(self.system.choose_call(context), _bid("4H"))

    def test_slam_win_without_shortage_uses_three_clubs(self) -> None:
        context = _context(
            (_bid("1H"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(12, (3, 4, 3, 3)),
            opposite_hcp_results={10: "4H", 13: "6H"},
        )
        self.assertEqual(self.system.choose_call(context), _bid("3C"))

    def test_4m_game_choice_uses_three_other_major_with_four_cards(self) -> None:
        context = _context(
            (_bid("1H"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(12, (4, 4, 2, 3)),
            opposite_hcp_results={10: "4H", 13: "4H"},
        )
        self.assertEqual(self.system.choose_call(context), _bid("3S"))

    def test_spade_opener_uses_three_hearts_from_simulation_not_public_hcp(self) -> None:
        cases = (
            (13, "4S", "3H"),
            (14, "4S", "3H"),
            (14, "3NT", "3NT"),
        )
        for hcp, simulated_call, expected in cases:
            with self.subTest(hcp=hcp, simulated_call=simulated_call):
                context = _context(
                    (_bid("1S"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
                    HandProfile(hcp, (4, 4, 2, 3)),
                    opposite_hcp_results={10: simulated_call, 13: "4S"},
                )
                self.assertEqual(self.system.choose_call(context), _bid(expected))

    def test_3nt_game_choice_is_kept_when_slam_test_fails(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(12, (5, 3, 2, 3)),
            opposite_hcp_results={10: "3NT", 13: "4S"},
        )
        self.assertEqual(self.system.choose_call(context), _bid("3NT"))

    def test_passed_responder_skips_slam_test_and_slam_interest_calls(self) -> None:
        cases = (("4H", "4H"), ("3NT", "3NT"))
        for simulated_call, expected_call in cases:
            with self.subTest(simulated_call=simulated_call):
                context = _context(
                    (
                        PassCall.PASS,
                        PassCall.PASS,
                        PassCall.PASS,
                        _bid("1H"),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                    ),
                    HandProfile(12, (3, 4, 3, 3)),
                    opposite_hcp_results={10: simulated_call},
                )
                self.assertEqual(
                    self.system.choose_call(context),
                    _bid(expected_call),
                )

    def test_splinter_slam_interest_forces_game_in_the_major_fit(self) -> None:
        cases = (
            ("1S", "4C", "4S"),
            ("1S", "4D", "4S"),
            ("1S", "4H", "4S"),
            ("1H", "4C", "4H"),
            ("1H", "4D", "4H"),
        )
        for opening, splinter, expected in cases:
            with self.subTest(opening=opening, splinter=splinter):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                        _bid(splinter),
                        PassCall.PASS,
                    ),
                    HandProfile(12, (3, 3, 4, 3)),
                )
                self.assertEqual(self.system.choose_call(context), _bid(expected))

    def test_3m_game_choice_runs_11_hcp_simulation(self) -> None:
        cases = (
            ({10: "3H", 11: "4H"}, "3D"),
            ({10: "3H", 11: "3NT"}, "3D"),
            ({10: "3H", 11: "3H"}, "3H"),
        )
        for outcomes, expected in cases:
            with self.subTest(outcomes=outcomes):
                context = _context(
                    (_bid("1H"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
                    HandProfile(12, (3, 4, 3, 3)),
                    opposite_hcp_results=outcomes,
                )
                self.assertEqual(self.system.choose_call(context), _bid(expected))

    def test_spade_three_spades_decision_remains_simulation_based(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(15, (4, 3, 3, 3)),
            opposite_hcp_results={10: "3S", 11: "3S"},
        )
        self.assertEqual(self.system.choose_call(context), _bid("3S"))

    def test_heart_three_spades_decision_ignores_public_hcp(self) -> None:
        context = _context(
            (_bid("1H"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(13, (4, 3, 4, 2)),
            opposite_hcp_results={10: "4H", 13: "4H"},
        )
        self.assertEqual(self.system.choose_call(context), _bid("3S"))

    def test_heart_three_hearts_decision_ignores_public_hcp(self) -> None:
        context = _context(
            (_bid("1H"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(15, (3, 4, 3, 3)),
            opposite_hcp_results={10: "3H", 11: "3H"},
        )
        self.assertEqual(self.system.choose_call(context), _bid("3H"))

    def test_responder_replies_to_three_clubs_with_shortage_or_strength(self) -> None:
        cases = (
            ("1H", 12, (3, 4, 5, 1), "4C"),
            ("1H", 12, (3, 4, 1, 5), "4D"),
            ("1S", 12, (4, 1, 4, 4), "4H"),
            ("1H", 12, (3, 4, 3, 3), "3D"),
            ("1S", 12, (4, 3, 3, 3), "3D"),
            ("1H", 10, (4, 3, 3, 3), "3H"),
            ("1S", 10, (3, 4, 3, 3), "3H"),
            ("1H", 10, (3, 4, 3, 3), "3S"),
            ("1S", 10, (4, 3, 3, 3), "3S"),
            ("1H", 12, (4, 3, 3, 3), "3NT"),
            ("1S", 12, (3, 4, 3, 3), "3NT"),
            ("1H", 10, (1, 3, 4, 5), "3H"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                        _bid("3C"),
                        PassCall.PASS,
                    ),
                    HandProfile(hcp, shape),
                )
                self.assertEqual(self.system.choose_call(context), _bid(expected))

    def test_responder_simulates_games_after_three_other_major(self) -> None:
        cases = (
            ("1H", "3S", "4S"),
            ("1S", "3H", "4H"),
        )
        for opening, opener_call, simulation_call in cases:
            with self.subTest(opening=opening, opener_call=opener_call):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                        _bid(opener_call),
                        PassCall.PASS,
                    ),
                    HandProfile(11, (3, 4, 3, 3)),
                    simulation_call=simulation_call,
                )
                self.assertEqual(
                    self.system.choose_call(context),
                    _bid(simulation_call),
                )

    def test_simulated_major_game_call_is_accepted_during_reconstruction(self) -> None:
        context = _context(
            (
                _bid("1S"),
                PassCall.PASS,
                _bid("2NT"),
                PassCall.PASS,
                _bid("3H"),
                PassCall.PASS,
            ),
            HandProfile(12, (3, 4, 3, 3)),
        )
        condition = self.system.dealer_call_condition(context, _bid("4H"))
        self.assertTrue(condition.selects_call)
        self.assertFalse(condition.impossible)

    def test_responder_simulates_three_major_notrump_and_game_with_12_hcp_opener(self) -> None:
        context = _context(
            (
                _bid("1H"),
                PassCall.PASS,
                _bid("2NT"),
                PassCall.PASS,
                _bid("3H"),
                PassCall.PASS,
            ),
            HandProfile(11, (3, 4, 3, 3)),
            opposite_hcp_results={12: "PASS"},
        )
        self.assertIs(self.system.choose_call(context), PassCall.PASS)

    def test_responder_simulates_three_versus_four_major_after_three_diamonds(self) -> None:
        cases = (("1H", "4H"), ("1S", "4S"))
        for opening, best_game in cases:
            with self.subTest(opening=opening):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                        _bid("3D"),
                        PassCall.PASS,
                    ),
                    HandProfile(12, (3, 4, 3, 3)),
                    simulation_call=best_game,
                )
                self.assertEqual(
                    self.system.choose_call(context),
                    _bid(best_game),
                )

    def test_three_diamonds_allows_stopping_in_three_of_the_major(self) -> None:
        competitive = load_module(ROOT / "systems/modules/responding-after-double.toml")
        for system_path in (SYSTEM_PATH, ROOT / "systems/dutch-doubleton.toml"):
            base = load_system(system_path)
            for doubled in (False, True):
                system = (
                    base if any(module.module_id == competitive.module_id for module in base.modules)
                    else replace(base, modules=(*base.modules, competitive))
                ) if doubled else base
                interference = DoubleCall.DOUBLE if doubled else PassCall.PASS
                for opening in ("1H", "1S"):
                    major = f"3{opening[1:]}"
                    calls = (
                        _bid(opening), interference, _bid("2NT"), PassCall.PASS,
                        _bid("3D"), PassCall.PASS,
                    )
                    responder = _context(
                        calls, HandProfile(11, (3, 4, 3, 3)), simulation_call=major,
                    )
                    opener = _context(
                        (*calls, _bid(major), PassCall.PASS),
                        HandProfile(13, (5, 5, 2, 1)),
                    )
                    with self.subTest(system=system_path.name, doubled=doubled, opening=opening):
                        state = _context_with_public_signals(responder, system.modules)
                        self.assertIs(
                            state.auction_strength,
                            AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                        )
                        self.assertEqual(state.partner_hcp_range, (13, 13))
                        self.assertEqual(system.choose_call(responder), _bid(major))
                        self.assertIs(system.choose_call(opener), PassCall.PASS)

    def test_game_force_continuations_are_publicly_signaled(self) -> None:
        continuations = (
            ("1H", "3C", AuctionStrength.SLAM_INTEREST),
            ("1H", "3S", AuctionStrength.GAME_FORCING),
            ("1H", "3D", AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE),
            ("1H", "3NT", AuctionStrength.GAME_FORCING),
            ("1H", "4C", AuctionStrength.SLAM_INTEREST),
            ("1H", "4D", AuctionStrength.SLAM_INTEREST),
            ("1H", "4H", AuctionStrength.GAME_FORCING),
            ("1S", "3C", AuctionStrength.SLAM_INTEREST),
            ("1S", "3H", AuctionStrength.GAME_FORCING),
            ("1S", "3D", AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE),
            ("1S", "3NT", AuctionStrength.GAME_FORCING),
            ("1S", "4C", AuctionStrength.SLAM_INTEREST),
            ("1S", "4D", AuctionStrength.SLAM_INTEREST),
            ("1S", "4H", AuctionStrength.SLAM_INTEREST),
            ("1S", "4S", AuctionStrength.GAME_FORCING),
        )
        for opening, continuation, strength in continuations:
            with self.subTest(opening=opening, continuation=continuation):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                        _bid(continuation),
                        PassCall.PASS,
                    ),
                    HandProfile(12, (3, 4, 3, 3)),
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertIs(state.auction_strength, strength)
                fit = (
                    Denomination.HEARTS
                    if opening == "1H"
                    else Denomination.SPADES
                )
                self.assertIs(
                    state.fit_states[fit].public,
                    PublicFitState.FIT_ESTABLISHED,
                )

    def test_three_other_major_then_four_other_major_establishes_new_fit(self) -> None:
        cases = (
            ("1H", "3S", "4S", Denomination.HEARTS, Denomination.SPADES),
            ("1S", "3H", "4H", Denomination.SPADES, Denomination.HEARTS),
        )
        for opening, opener_call, responder_call, old_fit, new_fit in cases:
            with self.subTest(opening=opening):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2NT"),
                        PassCall.PASS,
                        _bid(opener_call),
                        PassCall.PASS,
                        _bid(responder_call),
                        PassCall.PASS,
                    ),
                    HandProfile(12, (3, 4, 3, 3)),
                )
                state = _context_with_public_signals(
                    context,
                    self.system.modules,
                )
                self.assertIs(
                    state.fit_states[old_fit].public,
                    PublicFitState.FIT_ESTABLISHED,
                )
                self.assertIs(
                    state.fit_states[new_fit].public,
                    PublicFitState.FIT_ESTABLISHED,
                )

    def test_game_force_simulates_pass_against_another_major_game(self) -> None:
        auction = (
            _bid("1S"),
            PassCall.PASS,
            _bid("2NT"),
            PassCall.PASS,
            _bid("3H"),
            PassCall.PASS,
            _bid("4H"),
            PassCall.PASS,
        )
        for simulation_call in ("PASS", "4S"):
            with self.subTest(simulation_call=simulation_call):
                context = _context(
                    auction,
                    HandProfile(12, (5, 5, 1, 2)),
                    simulation_call=simulation_call,
                )
                self.assertEqual(
                    self.system.choose_call(context),
                    _call(simulation_call),
                )

    def test_game_force_passes_when_current_fit_game_is_only_major_game(self) -> None:
        context = _context(
            (
                _bid("1H"),
                PassCall.PASS,
                _bid("2NT"),
                PassCall.PASS,
                _bid("3S"),
                PassCall.PASS,
                _bid("4S"),
                PassCall.PASS,
            ),
            HandProfile(12, (3, 5, 3, 2)),
        )
        context = replace(
            context,
            legal_calls=frozenset({PassCall.PASS}),
        )
        self.assertIs(self.system.choose_call(context), PassCall.PASS)


if __name__ == "__main__":
    unittest.main()
