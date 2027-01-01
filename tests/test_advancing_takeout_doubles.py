import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import (
    AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, RedoubleCall, Seat,
)
from bridge_sim.model_assistant import _auction_state
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]


def context(auction: str, hand: HandProfile) -> DecisionContext:
    seats = tuple(Seat)
    entries = tuple(
        AuctionEntry(
            seats[index % 4],
            PassCall.PASS if text == "P" else DoubleCall.DOUBLE if text == "X"
            else RedoubleCall.REDOUBLE if text == "XX"
            else Bid(int(text[0]), Denomination(text[1:])),
        )
        for index, text in enumerate(auction.split())
    )
    seat = seats[len(entries) % 4]
    legal_calls, _ = _auction_state(entries, Seat.NORTH, seat)
    return DecisionContext(
        hand=hand, auction=entries, legal_calls=legal_calls, seat=seat,
        dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
    )


class AdvancingTakeoutDoublesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cls.module = load_module(ROOT / "systems/modules/advancing-takeout-doubles.toml")

    def test_direct_advances_resolve_length_strength_and_penalty_priorities(self) -> None:
        for auction, hcp, shape, expected in (
            ("1C X P", 7, (4, 4, 2, 3), "1S"),
            ("1D X P", 7, (4, 2, 2, 5), "2C"),
            ("1C X P", 7, (3, 3, 3, 4), "1D"),
            ("1D X P", 7, (3, 3, 4, 3), "1H"),
            ("1C X P", 7, (3, 3, 2, 5), "PASS"),
            ("1C X P", 9, (4, 3, 1, 5), "1S"),
            ("1C X P", 10, (4, 3, 1, 5), "PASS"),
            ("1D X P", 10, (5, 1, 5, 2), "PASS"),
            ("1C X P", 8, (3, 3, 4, 3), "1NT"),
            ("1D X P", 11, (3, 3, 3, 4), "1NT"),
            ("1D X P", 12, (3, 3, 3, 4), "3NT"),
            ("1C X P", 12, (3, 3, 6, 1), "3NT"),
            ("1D X P", 12, (3, 3, 1, 6), "3NT"),
            ("1C X P", 12, (2, 2, 4, 5), "PASS"),
            ("1D X P", 11, (3, 3, 1, 6), "3C"),
            ("1C X P", 9, (5, 3, 5, 0), "2S"),
            ("1D X P", 9, (4, 1, 3, 5), "3C"),
            ("1C X P", 10, (4, 5, 2, 2), "2H"),
            ("1D X P", 10, (4, 3, 3, 3), "2D"),
            ("P 1C X P", 12, (5, 2, 4, 2), "2C"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(str(self.system.choose_call(context(auction, HandProfile(hcp, shape)))), expected)

    def test_minor_submodule_does_not_activate_outside_supported_minor_doubles(self) -> None:
        module = load_module(ROOT / "systems/modules/advancing-takeout-double-over-1m.toml")
        hand = HandProfile(10, (4, 3, 3, 3))
        for auction in ("1H X P", "2D X P", "1H X 1NT", "2D X XX", "1D P 1H X P"):
            with self.subTest(auction=auction):
                self.assertIsNone(module.choose(context(auction, hand)))

    def test_fourth_seat_advances_do_not_activate_for_undefined_doubles(self) -> None:
        hand = HandProfile(10, (4, 3, 3, 3))
        for auction in ("1D P 2C X P", "1H P 2D X P", "1S P 2H X XX", "2H P 3H X P"):
            with self.subTest(auction=auction):
                self.assertIsNone(self.module.choose(context(auction, hand)))

    def test_fourth_seat_advances_simulate_all_unbid_suits_together(self) -> None:
        for auction, shape, candidates, low, high, expected in (
            ("1C P 1D X P", (4, 4, 3, 2), "1H 1S 4H 4S", "1H", "4S", "3S"),
            ("1H P 1S X XX", (2, 2, 4, 5), "2C 2D 5C 5D", "2C", "5D", "3D"),
            ("1C P 1D X P", (4, 4, 3, 2), "1H 1S 4H 4S", "1H", "1S", "1H"),
            ("1D P 1H X 2C", (4, 2, 2, 5), "2S 4S", "4S", "4S", "4S"),
            ("1S P 2S X P", (2, 4, 4, 3), "3D 3H 4H 5D", "3H", "5D", "5D"),
        ):
            with self.subTest(auction=auction):
                def pass_blast(calls, suit, bounds):
                    self.assertIsNone(suit)
                    self.assertEqual(tuple(map(str, calls)), tuple(candidates.split()))
                    return tuple(next(call for call in calls if str(call) == target) for target in (low, high))

                def evaluate(calls):
                    self.assertEqual(tuple(map(str, calls)), tuple(candidates.split()))
                    return next(call for call in calls if str(call) == high)

                decision = replace(
                    context(auction, HandProfile(10, shape)),
                    pass_blast_invite_evaluator=pass_blast if auction != "1S P 2S X P" else None,
                    simulation_evaluator=evaluate if auction == "1S P 2S X P" else None,
                )
                self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_fourth_seat_advances_use_natural_nonforcing_notrump_only_when_available(self) -> None:
        for auction, hcp, shape, expected in (
            ("1C P 1H X P", 10, (3, 4, 2, 4), "1NT"),
            ("1C P 1H X P", 9, (3, 4, 2, 4), "PASS"),
            ("1H P 1NT X P", 12, (3, 4, 3, 3), "PASS"),
            ("1C P 1H X 1S", 10, (4, 4, 2, 3), "1NT"),
        ):
            with self.subTest(auction=auction, hcp=hcp):
                decision = context(auction, HandProfile(hcp, shape))
                self.assertEqual(str(self.system.choose_call(decision)), expected)

        decision = context("1C P 1H X P 1NT P", HandProfile(12, (4, 1, 4, 4)))
        public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
        self.assertEqual(public.partner_hcp_range, (10, 37))
        self.assertFalse(public.one_round_forcing)

    def test_fourth_seat_high_level_advances_compare_pass(self) -> None:
        for auction, shape, candidates, winner in (
            ("1H P 1S X 4S", (2, 5, 2, 4), "PASS 5C", "PASS"),
            ("1H P 1S X 4S", (2, 5, 2, 4), "PASS 5C", "5C"),
            ("1D P 1H X 3H", (4, 2, 2, 5), "PASS 3S 4C 4S 5C", "3S"),
        ):
            with self.subTest(auction=auction, winner=winner):
                def evaluate(calls):
                    self.assertEqual(tuple(map(str, calls)), tuple(candidates.split()))
                    return next(call for call in calls if str(call) == winner)

                decision = replace(
                    context(auction, HandProfile(2, shape)),
                    simulation_evaluator=evaluate,
                )
                self.assertEqual(str(self.system.choose_call(decision)), winner)

    def test_high_level_pass_dealer_condition_allows_eligible_suit(self) -> None:
        decision = context("1D P 1H X 3H", HandProfile(2, (4, 2, 2, 5)))
        condition = self.system.dealer_call_condition(decision, PassCall.PASS)
        self.assertTrue(condition.selects_call)
        for predeal, possible in (
            ("SAKQ2, H32, D32, CAKQJ2", True),
            ("SAK2, H5432, D432, CAK2", True),
            ("SAKQ98, H32, D432, CAK2", False),
        ):
            with self.subTest(predeal=predeal), TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.EAST, Vulnerability.NONE, condition.expressions, generate=1000,
                ).replace("vulnerable none", f"vulnerable none\npredeal east {predeal}")
                path = Path(directory) / "advance.dealer"
                path.write_text(script, encoding="utf-8")
                if possible:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_fourth_seat_public_invites_do_not_claim_hcp_bounds(self) -> None:
        for auction, invited in (
            ("1C P 1D X P 3S P", True),
            ("1C P 1D X P 1S P", False),
            ("1S P 2S X P 3H P", False),
        ):
            with self.subTest(auction=auction):
                decision = context(auction, HandProfile(14, (4, 4, 1, 4)))
                public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                self.assertEqual(public.invitation, invited)
                self.assertLess(public.partner_hcp_range[0], 8)
                self.assertGreater(public.partner_hcp_range[1], 7)

    def test_one_level_passout_doubles_use_direct_advances(self) -> None:
        for auction, hcp, shape, expected in (
            ("1C P P X P", 7, (4, 4, 2, 3), "1S"),
            ("1D P P X P", 10, (4, 3, 3, 3), "2D"),
            ("1H P P X P", 9, (4, 3, 3, 3), "2S"),
            ("1S P P X P", 9, (3, 4, 3, 3), "3H"),
            ("1C P P X 1H", 0, (4, 4, 4, 1), "2S"),
            ("1S P P X 2D", 0, (1, 4, 2, 6), "2H"),
            ("1H P P X XX", 0, (4, 1, 4, 4), "1S"),
        ):
            with self.subTest(auction=auction, shape=shape):
                decision = context(auction, HandProfile(hcp, shape))
                self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_one_level_passout_doubles_keep_cue_and_limited_continuations(self) -> None:
        for auction, hcp, shape, expected in (
            ("1D P P X P 2D P", 13, (4, 4, 2, 3), "2H"),
            ("1S P P X P 2S P", 13, (3, 3, 4, 3), "3D"),
        ):
            with self.subTest(auction=auction):
                decision = context(auction, HandProfile(hcp, shape))
                public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                self.assertTrue(public.one_round_forcing)
                self.assertEqual(str(self.system.choose_call(decision)), expected)

        decision = context("1D P P X P 2D P 2H P 2S P", HandProfile(13, (2, 4, 3, 4)))
        public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
        self.assertTrue(public.has_tag(decision.seat.next.next, "limited_hand"))

        def evaluate(candidates, bounds):
            self.assertIn(PassCall.PASS, candidates)
            self.assertEqual(bounds, (10, 12))
            return PassCall.PASS

        self.assertIs(self.system.choose_call(replace(
            decision, opposite_hcp_simulation_evaluator=evaluate,
        )), PassCall.PASS)

    def test_lebensohl_separates_weak_invitational_and_forcing_advances(self) -> None:
        for auction, hcp, shape, honors, expected in (
            ("2D X P", 8, (2, 4, 4, 3), None, "2H"),
            ("2H X P", 8, (2, 2, 5, 4), None, "2NT"),
            ("2H X P 2NT P 3C P", 8, (2, 2, 5, 4), None, "3D"),
            ("2D X P 2NT P 3C P", 8, (3, 3, 3, 4), None, "PASS"),
            ("2S P P X P", 9, (2, 3, 5, 3), None, "3D"),
            ("2H X P", 11, (5, 2, 3, 3), None, "2NT"),
            ("2H X P 2NT P 3C P", 11, (5, 2, 3, 3), None, "3S"),
            ("2H X P", 12, (5, 2, 3, 3), None, "3S"),
            ("2S X P", 12, (2, 4, 4, 3), ("", "", "", ""), "3S"),
            ("2S X P", 12, (2, 4, 4, 3), ("A", "", "", ""), "2NT"),
            ("2S X P 2NT P 3C P", 12, (2, 4, 4, 3), ("A", "", "", ""), "3S"),
            ("2S X P", 12, (2, 3, 5, 3), ("", "", "", ""), "3NT"),
            ("2S X P 2NT P 3C P", 12, (2, 3, 5, 3), ("A", "", "", ""), "3NT"),
            ("2S X P", 12, (5, 3, 3, 2), None, "PASS"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                decision = context(auction, HandProfile(hcp, shape, suit_honors=honors))
                self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_lebensohl_weak_bids_four_card_invites_and_passes_in_both_positions(self) -> None:
        for opening, tail, hcp, shape, expected in (
            ("2D", "", 8, (3, 4, 3, 3), "2H"),
            ("2D", "", 9, (3, 4, 3, 3), "2NT"),
            ("2D", " 2NT P 3C P", 9, (3, 4, 3, 3), "3H"),
            ("2H", "", 11, (4, 3, 3, 3), "2NT"),
            ("2H", " 2NT P 3C P", 11, (4, 3, 3, 3), "3S"),
            ("2H", "", 9, (4, 5, 2, 2), "2NT"),
            ("2H", "", 10, (4, 5, 2, 2), "PASS"),
            ("2H", "", 7, (4, 4, 2, 3), "2S"),
            ("2D", "", 7, (3, 3, 4, 3), "PASS"),
            ("2S", "", 11, (4, 3, 3, 3), "PASS"),
        ):
            for prefix in (f"{opening} X P", f"{opening} P P X P"):
                with self.subTest(auction=prefix + tail, hcp=hcp, shape=shape):
                    decision = context(prefix + tail, HandProfile(hcp, shape))
                    self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_lebensohl_relay_and_break_replay(self) -> None:
        for auction, hcp, shape, honors, expected in (
            ("2H X P 2NT P", 18, (2, 3, 2, 6), None, "3C"),
            ("2H X P 2NT P", 19, (5, 2, 3, 3), None, "3S"),
            ("2H P P X P 2NT P", 19, (2, 3, 2, 6), ("", "A", "", ""), "3NT"),
            ("2H X P 2NT P", 19, (2, 3, 2, 6), ("", "", "", ""), "3H"),
            ("2H X P 2NT P 3H P", 6, (3, 4, 3, 3), ("", "", "", ""), "3NT"),
            ("2H X P 2NT P 3H P", 6, (3, 3, 2, 5), ("", "", "", ""), "4C"),
        ):
            with self.subTest(auction=auction, hcp=hcp):
                decision = context(auction, HandProfile(hcp, shape, suit_honors=honors))
                public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                self.assertTrue(public.one_round_forcing)
                self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_lebensohl_public_invitations_and_game_forces(self) -> None:
        hand = HandProfile(15, (4, 4, 2, 3))
        for auction, invited in (
            ("2H X P 3D P", True),
            ("2H P P X P 2NT P 3C P 3S P", True),
            ("2H X P 3S P", False),
            ("2D X P 3D P", False),
            ("2D X P 2NT P 3C P 3D P", False),
        ):
            with self.subTest(auction=auction):
                decision = context(auction, hand)
                public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                self.assertEqual(public.invitation, invited)
                self.assertEqual(public.partner_hcp_range, (9, 11) if invited else (12, 37))
                self.assertEqual(public.auction_strength is AuctionStrength.GAME_FORCING, not invited)
                if invited:
                    def evaluate(candidates, bounds):
                        self.assertEqual(bounds, (9, 11))
                        self.assertIn(PassCall.PASS, candidates)
                        return PassCall.PASS

                    self.assertIs(self.system.choose_call(replace(
                        decision, opposite_hcp_simulation_evaluator=evaluate,
                    )), PassCall.PASS)
        decision = context("2D X P 3D P", hand)
        self.assertEqual(str(self.system.choose_call(decision)), "3H")

    def test_lebensohl_does_not_activate_after_interference(self) -> None:
        module = load_module(ROOT / "systems/modules/advancing-takeout-double-over-2X.toml")
        for auction in ("2C X P", "2H X XX", "2D X 2H", "2D X P 2NT 3D"):
            with self.subTest(auction=auction):
                self.assertIsNone(module.choose(context(auction, HandProfile(8, (4, 3, 3, 3)))))

    def test_high_level_doubles_compare_only_eligible_contracts(self) -> None:
        for opening, shape, candidates, winner, expected in (
            ("3C", (4, 4, 4, 1), "PASS 3D 3H 3S 3NT 4H 4S 5D", "4S", "4C"),
            ("3D", (4, 4, 1, 4), "PASS 3H 3S 4C 3NT 4H 4S 5C", "4H", "4D"),
            ("3D", (4, 4, 1, 4), "PASS 3H 3S 4C 3NT 4H 4S 5C", "3NT", "3NT"),
            ("3D", (4, 4, 1, 4), "PASS 3H 3S 4C 3NT 4H 4S 5C", "3S", "3S"),
            ("3D", (4, 4, 1, 4), "PASS 3H 3S 4C 3NT 4H 4S 5C", "PASS", "PASS"),
            ("3D", (4, 3, 2, 4), "PASS 3S 4C 3NT 4S 5C", "4S", "4S"),
            ("3H", (4, 5, 4, 0), "PASS 3S 4D 3NT 4S 5D", "4D", "4D"),
            ("3S", (1, 4, 4, 4), "PASS 4C 4D 3NT 4H 5C 5D", "5C", "5C"),
            ("3S", (4, 3, 3, 3), "PASS 3NT", "3NT", "3NT"),
            ("4C", (4, 4, 4, 1), "PASS 4D 4H 4S 5D", "4D", "4D"),
            ("4D", (4, 4, 1, 4), "PASS 4H 4S 5C", "4H", "4H"),
            ("4H", (4, 5, 4, 0), "PASS 4S 5D", "PASS", "PASS"),
            ("4S", (1, 4, 4, 4), "PASS 5C 5D 5H", "5H", "5H"),
            ("4S", (4, 3, 3, 3), "PASS", "PASS", "PASS"),
        ):
            for auction in (f"{opening} X P", f"{opening} P P X P"):
                with self.subTest(auction=auction, shape=shape, winner=winner):
                    def evaluate(calls):
                        self.assertEqual(tuple(map(str, calls)), tuple(candidates.split()))
                        return next(call for call in calls if str(call) == winner)

                    decision = replace(
                        context(auction, HandProfile(10, shape)), simulation_evaluator=evaluate
                    )
                    self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_three_level_minor_cue_signals_both_majors_and_doubler_chooses(self) -> None:
        for auction in ("3C X P 4C P", "3D P P X P 4D P"):
            for shape, expected in (((4, 4, 2, 3), "4H"), ((5, 4, 2, 2), "4S"), ((3, 4, 3, 3), "4H")):
                with self.subTest(auction=auction, shape=shape):
                    decision = context(auction, HandProfile(13, shape))
                    public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                    self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)
                    for suit in (Denomination.HEARTS, Denomination.SPADES):
                        self.assertEqual(public.fit_states[suit].partner_length.minimum, 4)
                    self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_high_level_advances_do_not_interpret_responder_interference(self) -> None:
        for level in (3, 4):
            module = load_module(ROOT / f"systems/modules/advancing-takeout-double-over-{level}X.toml")
            for auction in (f"{level}C X XX", f"{level}D X {level}H", f"{level}C P P X {level}D"):
                with self.subTest(auction=auction):
                    self.assertIsNone(module.choose(context(auction, HandProfile(12, (4, 4, 3, 2)))))

    def test_competitive_preempt_doubles_compare_only_legal_unbid_contracts(self) -> None:
        for opening, interference, shape, candidates, winner, expected in (
            ("2D", "2H", (4, 4, 1, 4), "PASS 2S 3C 3NT 4S 5C", "2S", "2S"),
            ("2H", "3H", (4, 4, 4, 1), "PASS 3S 4D 3NT 4S 5D", "4S", "4S"),
            ("2S", "4S", (4, 4, 4, 1), "PASS 5D 5H", "5H", "5H"),
            ("2D", "3D", (4, 4, 1, 4), "PASS 3H 3S 4C 3NT 4H 4S 5C", "4S", "4D"),
            ("2D", "3D", (4, 4, 1, 4), "PASS 3H 3S 4C 3NT 4H 4S 5C", "3NT", "3NT"),
            ("2D", "3D", (4, 3, 2, 4), "PASS 3S 4C 3NT 4S 5C", "4S", "4S"),
            ("3C", "3H", (4, 4, 4, 1), "PASS 3S 4D 3NT 4S 5D", "PASS", "PASS"),
            ("3S", "XX", (1, 4, 4, 4), "PASS 4C 4D 3NT 4H 5C 5D", "4H", "4H"),
            ("4C", "4H", (4, 4, 4, 1), "PASS 4S 5D", "5D", "5D"),
            ("4S", "XX", (4, 4, 3, 2), "PASS 5H", "5H", "5H"),
        ):
            for prefix in (f"{opening} X", f"{opening} P P X"):
                auction = f"{prefix} {interference}"
                with self.subTest(auction=auction, shape=shape, winner=winner):
                    def evaluate(calls):
                        self.assertEqual(tuple(map(str, calls)), tuple(candidates.split()))
                        return next(call for call in calls if str(call) == winner)

                    decision = replace(
                        context(auction, HandProfile(10, shape)), simulation_evaluator=evaluate
                    )
                    self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_raised_weak_diamond_cue_preserves_game_force_and_major_choice(self) -> None:
        for auction in ("2D X 3D 4D P", "2D P P X 3D 4D P"):
            for shape, expected in (((4, 4, 2, 3), "4H"), ((5, 4, 2, 2), "4S")):
                with self.subTest(auction=auction, shape=shape):
                    decision = context(auction, HandProfile(13, shape))
                    public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                    self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)
                    for suit in (Denomination.HEARTS, Denomination.SPADES):
                        self.assertEqual(public.fit_states[suit].partner_length.minimum, 4)
                    self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_competitive_preempt_advances_expose_suit_length_to_dealer(self) -> None:
        decision = context("2D X 2H", HandProfile(10, (3, 4, 3, 3)))
        spades = self.system.dealer_call_condition(decision, Bid(2, Denomination.SPADES))
        self.assertTrue(spades.selects_call)
        self.assertIn("(spades(west) >= 4)", spades.expressions)
        with self.assertRaisesRegex(ValueError, "Call 3H is inconsistent"):
            self.system.dealer_call_condition(decision, Bid(3, Denomination.HEARTS))

    def test_quiet_major_opening_advances(self) -> None:
        for opening, hcp, shape, expected in (
            ("1H", 8, (4, 3, 3, 3), "1S"),
            ("1H", 9, (4, 2, 2, 5), "2S"),
            ("1H", 12, (4, 3, 3, 3), "4S"),
            ("1H", 10, (3, 4, 3, 3), "1NT"),
            ("1H", 11, (3, 4, 3, 3), "2H"),
            ("1S", 8, (3, 4, 3, 3), "2H"),
            ("1S", 9, (2, 4, 5, 2), "3H"),
            ("1S", 11, (3, 4, 3, 3), "3H"),
            ("1S", 12, (3, 4, 3, 3), "4H"),
            ("1S", 10, (3, 3, 3, 4), "1NT"),
            ("1S", 11, (3, 3, 3, 4), "2S"),
            ("1S", 10, (2, 3, 3, 5), "3C"),
            ("1S", 7, (4, 3, 3, 3), "2C"),
            ("1H", 12, (4, 5, 2, 2), "PASS"),
        ):
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = context(f"{opening} X P", HandProfile(hcp, shape))
                self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_major_cue_forces_doubler_to_show_a_minor_or_extra_values(self) -> None:
        for major, suits_with_stopper in (("H", ("", "A", "", "")), ("S", ("A", "", "", ""))):
            auction = f"1{major} X P 2{major} P"
            for hcp, shape, honors, expected in (
                (13, (4, 3, 3, 3), None, "3C"),
                (13, (4, 2, 4, 3), None, "3D"),
                (14, (4, 2, 4, 3), suits_with_stopper, "3NT"),
                (14, (4, 2, 4, 3), ("", "", "", ""), f"3{major}"),
            ):
                with self.subTest(major=major, hcp=hcp, expected=expected):
                    decision = context(auction, HandProfile(hcp, shape, suit_honors=honors))
                    public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                    self.assertTrue(public.one_round_forcing)
                    self.assertEqual(public.partner_hcp_range, (11, 37))
                    self.assertEqual(str(self.system.choose_call(decision)), expected)
                    if expected == f"3{major}":
                        followup = context(f"{auction} {expected} P", HandProfile(11, (3, 3, 4, 3)))
                        public = _context_with_public_signals(followup, self.system.modules, self.system.fallback)
                        self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)

    def test_major_jump_continuations_use_the_agreed_evaluators(self) -> None:
        seen = []

        def pass_blast(candidates, suit, bounds):
            seen.append((tuple(map(str, candidates)), suit, bounds))
            return candidates[0], candidates[1]

        def limited(candidates, bounds):
            seen.append((tuple(map(str, candidates)), bounds))
            return PassCall.PASS

        for auction, shape, expected, evaluation in (
            ("1H X P 2S P", (4, 2, 4, 3), "3S", (("PASS", "4S"), Denomination.SPADES, (9, 11))),
            ("1H X P 2S P", (3, 2, 4, 4), "PASS", (("PASS", "3NT"), (9, 11))),
            ("1S X P 3H P", (2, 4, 4, 3), "PASS", (("PASS", "3NT", "4H"), (9, 11))),
        ):
            with self.subTest(auction=auction, shape=shape):
                seen.clear()
                decision = context(auction, HandProfile(15, shape))
                public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                self.assertTrue(public.has_tag(Seat.WEST, "limited_hand"))
                self.assertEqual(
                    str(self.system.choose_call(replace(
                        decision, pass_blast_invite_evaluator=pass_blast,
                        opposite_hcp_simulation_evaluator=limited,
                    ))),
                    expected,
                )
                self.assertEqual(seen, [evaluation])

    def test_competitive_advances_use_level_then_major_length_and_rank(self) -> None:
        for auction, hcp, shape, expected in (
            ("1C X 1D", 0, (4, 4, 3, 2), "2S"),
            ("1D X 1NT", 0, (4, 5, 2, 2), "2H"),
            ("1D X 1NT", 0, (2, 4, 1, 6), "2H"),
            ("1C X 1S", 0, (5, 4, 3, 1), "2H"),
            ("1C X 2H", 0, (4, 2, 6, 1), "2S"),
            ("1D X 2D", 0, (2, 3, 3, 5), "3C"),
            ("1C X 3C", 0, (5, 6, 2, 0), "3H"),
            ("1D X 2NT", 0, (5, 5, 2, 1), "3S"),
            ("1C X 2NT", 16, (4, 4, 4, 1), "PASS"),
            ("1C X 1S", 16, (5, 3, 3, 2), "PASS"),
            ("1D X 3S", 16, (1, 7, 2, 3), "PASS"),
            ("1H X 1NT", 0, (4, 1, 2, 6), "2S"),
            ("1H X 1S", 0, (5, 1, 3, 4), "2C"),
            ("1S X 1NT", 0, (2, 2, 4, 5), "2C"),
            ("1H X 1NT", 0, (2, 3, 4, 4), "2D"),
            ("1S X 2D", 0, (1, 4, 2, 6), "2H"),
            ("1S X 2S", 0, (1, 5, 1, 6), "3H"),
            ("1H X 2NT", 0, (2, 0, 5, 6), "3C"),
            ("1H X 2C", 12, (3, 3, 2, 5), "PASS"),
            ("1S X 2NT", 12, (2, 4, 4, 3), "PASS"),
        ):
            with self.subTest(auction=auction, shape=shape):
                self.assertEqual(str(self.system.choose_call(context(auction, HandProfile(hcp, shape)))), expected)

    def test_redouble_advances_use_longest_then_cheapest_three_card_fallback(self) -> None:
        for auction, shape, expected in (
            ("1C X XX", (4, 4, 4, 1), "1S"),
            ("1C X XX", (3, 4, 5, 1), "1D"),
            ("1D X XX", (2, 4, 3, 4), "1H"),
            ("1D X XX", (2, 4, 2, 5), "2C"),
            ("1C X XX", (3, 3, 3, 4), "1D"),
            ("1D X XX", (2, 3, 5, 3), "1H"),
            ("1D X XX", (2, 2, 6, 3), "2C"),
            ("1C X XX", (2, 2, 2, 7), "PASS"),
            ("1H X XX", (4, 1, 4, 4), "1S"),
            ("1H X XX", (4, 1, 3, 5), "2C"),
            ("1S X XX", (1, 4, 4, 4), "2H"),
            ("1S X XX", (2, 3, 4, 4), "2D"),
            ("1H X XX", (3, 5, 2, 3), "1S"),
            ("1S X XX", (4, 3, 3, 3), "2C"),
            ("1H X XX", (2, 7, 2, 2), "PASS"),
        ):
            with self.subTest(auction=auction, shape=shape):
                self.assertEqual(str(self.system.choose_call(context(auction, HandProfile(0, shape)))), expected)

    def test_doubler_rebids_cheapest_major_or_handles_no_major(self) -> None:
        for hcp, shape, honors, expected in (
            (13, (4, 4, 1, 4), ("", "", "", ""), "2H"),
            (13, (4, 3, 2, 4), ("", "", "", ""), "2S"),
            (14, (4, 4, 1, 4), ("", "", "", ""), "3H"),
            (14, (4, 3, 2, 4), ("", "", "", ""), "3S"),
            (19, (3, 3, 3, 4), ("", "", "K", ""), "3NT"),
            (19, (3, 3, 3, 4), ("", "", "", ""), "3D"),
        ):
            with self.subTest(hcp=hcp, shape=shape, expected=expected):
                decision = context("1D X P 2D P", HandProfile(hcp, shape, suit_honors=honors))
                public = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                self.assertTrue(public.one_round_forcing)
                self.assertEqual(public.partner_hcp_range, (10, 37))
                self.assertEqual(str(self.system.choose_call(decision)), expected)

    def test_no_fit_pulls_distinguish_limited_and_game_forcing_hands(self) -> None:
        for rebid, hcp, shape, expected, forcing in (
            ("2H", 12, (4, 3, 4, 2), "2S", False),
            ("2H", 13, (4, 3, 4, 2), "3S", True),
            ("2H", 12, (5, 2, 4, 2), "3S", True),
            ("2S", 12, (3, 4, 4, 2), "2NT", False),
            ("2S", 13, (3, 4, 4, 2), "3NT", True),
            ("2S", 12, (2, 5, 4, 2), "3H", True),
            ("3H", 10, (4, 3, 4, 2), "3S", True),
            ("3S", 10, (3, 4, 4, 2), "3NT", True),
            ("3S", 12, (2, 5, 4, 2), "4H", True),
        ):
            with self.subTest(rebid=rebid, hcp=hcp, shape=shape):
                auction = f"1C X P 2C P {rebid} P"
                hand = HandProfile(hcp, shape)
                self.assertEqual(str(self.system.choose_call(context(auction, hand))), expected)
                after = context(f"{auction} {expected} P", hand)
                public = _context_with_public_signals(after, self.system.modules, self.system.fallback)
                self.assertEqual(public.auction_strength is AuctionStrength.GAME_FORCING, forcing)
                if not forcing:
                    self.assertEqual(public.partner_hcp_range, (10, 12))
                    self.assertTrue(public.has_tag(after.seat.next.next, "limited_hand"))
                    self.assertFalse(public.invitation)
                    self.assertFalse(public.pass_blast_invitation)

    def test_fit_after_minimum_uses_pass_blast_invite_but_jump_forces_game(self) -> None:
        hand = HandProfile(12, (5, 4, 2, 2))
        seen = []

        def evaluate(candidates, suit, bounds):
            seen.append((tuple(map(str, candidates)), suit, bounds))
            return candidates[0], candidates[1]

        minimum = replace(context("1D X P 2D P 2H P", hand), pass_blast_invite_evaluator=evaluate)
        self.assertEqual(str(self.system.choose_call(minimum)), "3H")
        self.assertEqual(seen, [(("PASS", "4H"), Denomination.HEARTS, (10, 13))])
        after_invite = context("1D X P 2D P 2H P 3H P", HandProfile(13, (4, 4, 1, 4)))
        public = _context_with_public_signals(after_invite, self.system.modules, self.system.fallback)
        self.assertTrue(public.invitation)
        self.assertIs(public.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_ESTABLISHED)
        self.assertEqual(str(self.system.choose_call(context("1D X P 2D P 3H P", hand))), "4H")

    def test_limited_jump_is_available_to_dealer(self) -> None:
        advancer = context("1C X P", HandProfile(9, (5, 4, 4, 0)))
        spades = Bid(2, Denomination.SPADES)
        dealer = self.system.dealer_call_condition(advancer, spades)
        self.assertTrue(dealer.selects_call)
        self.assertIn("spades(west) >= hearts(west)", " ".join(dealer.expressions))

    def test_direct_major_jump_uses_pass_blast_with_three_card_support(self) -> None:
        for opening in ("1C", "1D"):
            for major, shape in (
                (Denomination.HEARTS, (5, 3, 3, 2)),
                (Denomination.SPADES, (3, 5, 3, 2)),
            ):
                auction = f"{opening} X P 2{major.value} P"
                with self.subTest(auction=auction):
                    seen = []

                    def evaluate(candidates, suit, bounds):
                        seen.append((tuple(map(str, candidates)), suit, bounds))
                        return candidates[0], candidates[1]

                    doubler = context(auction, HandProfile(15, shape))
                    choice = self.system.choose_call(
                        replace(doubler, pass_blast_invite_evaluator=evaluate)
                    )
                    self.assertEqual(choice, Bid(3, major))
                    self.assertEqual(seen, [(("PASS", f"4{major.value}"), major, (9, 11))])

                    after_invite = context(f"{auction} {choice} P", HandProfile(10, shape))
                    public = _context_with_public_signals(
                        after_invite, self.system.modules, self.system.fallback
                    )
                    self.assertTrue(public.invitation)
                    self.assertIs(public.fit_states[major].public, PublicFitState.FIT_ESTABLISHED)

    def test_limited_advances_use_limited_simulation_instead_of_pass_blast(self) -> None:
        for auction, shape, expected_calls, expected_bounds in (
            ("1C X P 2S P", (2, 4, 5, 2), ("PASS", "3NT"), (9, 11)),
            ("1C X P 2C P 2H P 2S P", (3, 4, 5, 1), ("PASS", "3NT"), (10, 12)),
            ("1C X P 2C P 2S P 2NT P", (4, 3, 5, 1), ("PASS", "3NT"), (10, 12)),
        ):
            with self.subTest(auction=auction):
                doubler = context(auction, HandProfile(13, shape))
                public = _context_with_public_signals(doubler, self.system.modules, self.system.fallback)
                self.assertTrue(public.has_tag(Seat.WEST, "limited_hand"))
                self.assertFalse(public.invitation)
                self.assertFalse(public.one_round_forcing)
                seen = []

                def evaluate(candidates, bounds):
                    seen.append((tuple(map(str, candidates)), bounds))
                    return PassCall.PASS

                decision = self.system.choose_call(
                    replace(doubler, opposite_hcp_simulation_evaluator=evaluate)
                )
                self.assertIs(decision, PassCall.PASS)
                self.assertEqual(seen, [(expected_calls, expected_bounds)])
