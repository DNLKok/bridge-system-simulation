import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.model_assistant import _auction_state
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

    def test_submodule_does_not_activate_outside_a_direct_double_and_pass(self) -> None:
        hand = HandProfile(10, (4, 3, 3, 3))
        for auction in ("1H X P", "2D X P", "1D X 1H", "1D P P X P"):
            with self.subTest(auction=auction):
                self.assertIsNone(self.module.choose(context(auction, hand)))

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
