import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)
from bridge_sim.standard_test import _conditional_dealer_conditions, _conditional_dealer_script


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems" / "modules" / "1M-1X.toml"
LEGAL_CALLS: frozenset[Call] = frozenset(
    {PassCall.PASS, *(Bid(level, suit) for level in range(1, 8) for suit in Denomination)}
)


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(opening: str, response: str, hand: HandProfile) -> DecisionContext:
    calls = (bid(opening), PassCall.PASS, bid(response), PassCall.PASS)
    return DecisionContext(
        hand=hand,
        auction=tuple(AuctionEntry(seat, call) for seat, call in zip(Seat, calls)),
        legal_calls=LEGAL_CALLS,
        seat=Seat.NORTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class OneMajorOneResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_weak_lower_suits_over_major_rebid(self) -> None:
        system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        for opening, hcp, shape, expected in (
            ("1H", 9, (2, 2, 2, 7), "3C"),
            ("1H", 9, (3, 1, 3, 6), "3C"),
            ("1H", 9, (2, 2, 3, 6), None),
            ("1H", 9, (2, 1, 6, 4), "3D"),
            ("1H", 9, (1, 0, 6, 6), "3D"),
            ("1H", 9, (0, 0, 6, 7), "3C"),
            ("1S", 9, (0, 6, 0, 7), "3H"),
            ("1S", 9, (1, 6, 6, 0), "3H"),
            ("1S", 9, (2, 7, 2, 2), "3H"),
            ("1S", 9, (2, 6, 2, 3), None),
            ("1S", 9, (2, 3, 7, 1), "3D"),
            ("1S", 9, (1, 0, 6, 6), "3D"),
            ("1S", 10, (1, 0, 5, 7), None),
        ):
            rebid = "2" + opening[1:]
            base = context(opening, "1NT", HandProfile(hcp, shape))
            responder = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(rebid)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
                legal_calls=_legal_calls(bid(rebid), Seat.NORTH, 1, Seat.SOUTH),
            )
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = self.module.choose(responder)
                self.assertEqual(None if decision is None else str(decision.call), expected)
                if expected is not None:
                    self.assertEqual(system.choose_call(responder), bid(expected))

        for opening, rebid in (("1H", "2S"), ("1S", "2H")):
            base = context(opening, "1NT", HandProfile(8, (2, 2, 2, 7)))
            responder = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(rebid)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
                legal_calls=_legal_calls(bid(rebid), Seat.NORTH, 1, Seat.SOUTH),
            )
            with self.subTest(opening=opening, rebid=rebid):
                self.assertIsNone(self.module.choose(responder))

    def test_standard_system_uses_module_for_major_opening_rebids(self) -> None:
        system = load_system(ROOT / "systems" / "standard-2-1-gf.toml")
        for opening, response, hand, expected in (
            ("1H", "1S", HandProfile(12, (4, 5, 2, 2)), "2S"),
            ("1H", "1S", HandProfile(15, (3, 6, 2, 2)), "3H"),
            ("1H", "1NT", HandProfile(12, (3, 5, 3, 2)), "PASS"),
            ("1H", "1NT", HandProfile(15, (0, 5, 4, 4)), "2C"),
            ("1S", "1NT", HandProfile(14, (5, 3, 3, 2)), "PASS"),
            ("1S", "1NT", HandProfile(16, (6, 2, 3, 2)), "3S"),
        ):
            for passed in (False, True):
                with self.subTest(opening=opening, response=response, expected=expected, passed=passed):
                    base = context(opening, response, hand)
                    if passed:
                        base = replace(
                            base,
                            auction=(AuctionEntry(Seat.SOUTH, PassCall.PASS),
                                     AuctionEntry(Seat.WEST, PassCall.PASS), *base.auction),
                            dealer=Seat.SOUTH,
                        )
                    decision = self.module.choose(base)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), expected)
                    self.assertEqual(system.choose_call(base), decision.call)

    def test_standard_major_rebid_signals_enable_game_force(self) -> None:
        system = load_system(ROOT / "systems" / "standard-2-1-gf.toml")
        base = context("1H", "1S", HandProfile(8, (4, 2, 3, 4)))
        responder = replace(
            base,
            auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("3S")),
                     AuctionEntry(Seat.EAST, PassCall.PASS)),
            seat=Seat.SOUTH,
            legal_calls=_legal_calls(bid("3S"), Seat.NORTH, 1, Seat.SOUTH),
            simulation_evaluator=lambda candidates: bid("4S"),
        )
        state = _context_with_public_signals(responder, system.modules, system.fallback)
        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(state.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)
        self.assertEqual(system.choose_call(responder), bid("4S"))

    def test_invitational_jump_rebids_simulate_pass_or_game(self) -> None:
        system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        for opening, response, rebid, shape, game in (
            ("1H", "1S", "3H", (4, 0, 3, 6), "3NT"),
            ("1H", "1NT", "3H", (2, 2, 4, 5), "4H"),
            ("1S", "1NT", "3S", (2, 3, 4, 4), "4S"),
        ):
            base = context(opening, response, HandProfile(8, shape))
            responder = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(rebid)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
                legal_calls=_legal_calls(bid(rebid), Seat.NORTH, 1, Seat.SOUTH),
            )
            state = _context_with_public_signals(responder, system.modules, system.fallback)
            self.assertTrue(state.invitation)
            self.assertEqual(state.partner_hcp_range, (15, 17))
            self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
            for selection in (PassCall.PASS, bid(game)):
                seen = []

                def evaluate(candidates, bounds):
                    self.assertEqual(bounds, (15, 17))
                    seen.append(tuple(candidates))
                    return selection

                with self.subTest(opening=opening, response=response, selection=selection):
                    self.assertEqual(system.choose_call(replace(
                        responder, opposite_hcp_simulation_evaluator=evaluate,
                    )), selection)
                    self.assertEqual(seen, [tuple(dict.fromkeys((PassCall.PASS, bid("3NT"), bid(game))))])

    def test_weak_notrump_and_four_five_pass(self) -> None:
        cases = (
            ("1H", "1S", 11, (3, 5, 3, 2), None),
            ("1H", "1S", 12, (3, 5, 3, 2), "1NT"),
            ("1H", "1S", 14, (2, 5, 3, 3), "1NT"),
            ("1H", "1S", 15, (3, 5, 3, 2), None),
            ("1H", "1S", 18, (2, 5, 3, 3), "2NT"),
            ("1H", "1S", 19, (3, 5, 3, 2), "2NT"),
            ("1H", "1S", 13, (2, 6, 3, 2), "2H"),
            ("1H", "1NT", 12, (3, 5, 3, 2), "PASS"),
            ("1S", "1NT", 14, (5, 3, 3, 2), "PASS"),
            ("1H", "1NT", 15, (4, 5, 4, 0), "PASS"),
            ("1H", "1NT", 16, (4, 5, 4, 0), "2D"),
            ("1H", "1NT", 16, (4, 5, 3, 1), "2S"),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                decision = self.module.choose(context(opening, response, HandProfile(hcp, shape)))
                self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_one_heart_one_spade_support_rebids(self) -> None:
        cases = (
            (14, (4, 4, 3, 2), None, "2S"),
            (14, (4, 5, 2, 2), None, "2S"),
            (14, (5, 5, 2, 1), None, "2S"),
            (15, (4, 5, 2, 2), None, "3S"),
            (17, (4, 5, 3, 1), None, "3S"),
            (18, (4, 5, 4, 0), (7, 9, 2, 0), "4C"),
            (18, (4, 5, 4, 0), None, "4C"),
            (18, (4, 5, 0, 4), None, "4D"),
            (19, (4, 5, 1, 3), (7, 8, 2, 2), "4D"),
            (18, (5, 6, 1, 1), (7, 8, 2, 1), "4C"),
            (19, (5, 6, 1, 1), (7, 6, 2, 4), "4D"),
            (19, (4, 5, 1, 3), (7, 7, 4, 1), "4S"),
            (12, (2, 5, 2, 4), None, "2C"),
            (12, (2, 5, 4, 2), None, "2D"),
            (15, (0, 5, 4, 4), None, "2C"),
            (15, (3, 5, 1, 4), None, "2C"),
            (17, (0, 5, 4, 4), None, "2C"),
            (18, (0, 5, 4, 4), None, "3C"),
            (17, (1, 5, 5, 2), None, "2D"),
            (18, (1, 5, 5, 2), None, "3D"),
            (20, (1, 5, 5, 2), None, "3D"),
            (20, (4, 5, 4, 0), None, "4C"),
            (21, (4, 5, 0, 4), None, "4D"),
            (21, (4, 5, 3, 1), (7, 9, 2, 3), "4S"),
            (20, (4, 5, 2, 2), None, "4S"),
            (14, (3, 6, 2, 2), None, "2S"),
            (14, (3, 5, 3, 2), None, "1NT"),
            (15, (3, 6, 2, 2), None, "3H"),
            (12, (2, 6, 3, 2), None, "2H"),
            (14, (2, 6, 3, 2), None, "2H"),
            (15, (2, 6, 3, 2), None, "3H"),
            (17, (2, 6, 3, 2), None, "3H"),
            (18, (2, 6, 3, 2), None, "3NT"),
            (21, (2, 6, 3, 2), None, "3NT"),
            (16, (1, 6, 4, 2), None, "2D"),
            (20, (1, 6, 4, 2), None, "3D"),
        )
        for hcp, shape, suit_hcp, expected in cases:
            with self.subTest(hcp=hcp, shape=shape, suit_hcp=suit_hcp):
                decision = self.module.choose(
                    context("1H", "1S", HandProfile(hcp, shape, suit_hcp)),
                )
                self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_one_heart_one_spade_public_fit(self) -> None:
        for call, expected in (
            ("2S", PublicFitState.FIT_UNKNOWN),
            ("3S", PublicFitState.FIT_ESTABLISHED),
            ("4C", PublicFitState.FIT_ESTABLISHED),
            ("4D", PublicFitState.FIT_ESTABLISHED),
            ("4S", PublicFitState.FIT_ESTABLISHED),
        ):
            base = context("1H", "1S", HandProfile(8, (4, 2, 3, 4)))
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(call)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
            )
            with self.subTest(call=call):
                state = _context_with_public_signals(after, (self.module,))
                self.assertEqual(state.fit_states[Denomination.SPADES].public, expected)
                if call == "2S":
                    self.assertEqual(state.fit_states[Denomination.SPADES].partner_length.minimum, 3)

    def test_one_heart_one_spade_two_hearts_public_shape(self) -> None:
        base = context("1H", "1S", HandProfile(8, (4, 2, 3, 4)))
        after = replace(
            base,
            auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("2H")),
                     AuctionEntry(Seat.EAST, PassCall.PASS)),
            seat=Seat.SOUTH,
        )
        state = _context_with_public_signals(after, (self.module,))
        self.assertGreaterEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, 6)
        self.assertLessEqual(state.fit_states[Denomination.SPADES].partner_length.maximum, 2)
        for suit in (Denomination.DIAMONDS, Denomination.CLUBS):
            self.assertLessEqual(state.fit_states[suit].partner_length.maximum, 3)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)

    def test_one_heart_one_spade_game_force_signals(self) -> None:
        base = context("1H", "1S", HandProfile(8, (4, 2, 3, 4)))
        generic = load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml")
        for call, game_force in (
            ("2C", False), ("2D", False), ("2NT", True),
            ("3C", True), ("3D", True), ("3NT", True), ("3H", False),
            ("3S", True), ("4C", True), ("4D", True), ("4S", True),
        ):
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(call)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                legal_calls=_legal_calls(bid(call), Seat.NORTH, 1, Seat.SOUTH),
                seat=Seat.SOUTH,
            )
            with self.subTest(call=call):
                state = _context_with_public_signals(after, (self.module,))
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, game_force)
                if call in ("3S", "4C", "4D", "4S"):
                    decision = generic.choose(state)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), "PASS" if call == "4S" else "4S")

    def test_support_shortage_dealer_constraints_respect_honors_and_priority(self) -> None:
        cases = (
            ("4C", "SAKQ9, HKQJ98, DK983, C", True),
            ("4C", "SAKQJT, HKQJ987, DQ, CJ", True),
            ("4D", "SAKQJT, HKQJ987, DQ, CJ", False),
            ("4D", "SAKJ9, HKQJ98, DQ, CQ98", True),
            ("4D", "SAKQ9, HKQJ98, DA, C987", False),
            ("4S", "SAKQ9, HKQJ98, DA, C987", True),
        )
        opener = context("1H", "1S", HandProfile(0, (3, 5, 3, 2)))
        for call, cards, expected in cases:
            condition = self.module.dealer_call_condition(opener, bid(call))
            self.assertTrue(condition.selects_call)
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "support.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_support_shortage_requires_suit_hcp(self) -> None:
        with self.assertRaisesRegex(ValueError, "per-suit HCP"):
            self.module.choose(context("1H", "1S", HandProfile(18, (4, 5, 3, 1))))

    def test_dealer_respects_new_rebid_priorities_and_boundaries(self) -> None:
        cases = (
            ("1H", "1S", "2C", "HAK987, DQJ98, CKQJ9", True),
            ("1H", "1S", "2D", "HAK987, DQJ98, CKQJ9", False),
            ("1H", "1S", "3C", "HAK987, DAKJ9, CKQJ9", True),
            ("1H", "1S", "3D", "HAK987, DAKJ9, CKQJ9", False),
            ("1H", "1S", "2D", "SA, HAK732, DKJ873, CQ5", True),
            ("1H", "1S", "3D", "SA, HAK732, DKJ873, CQ5", False),
            ("1H", "1S", "2D", "SA, HAK732, DAJ873, CA5", False),
            ("1H", "1S", "3D", "SA, HAK732, DAJ873, CA5", True),
            ("1H", "1S", "2D", "S2, HAK987, DQJ98, CKQ3", True),
            ("1H", "1S", "2D", "SKQ98, HAK987, DQJ98", False),
            ("1H", "1S", "2H", "SK9, HAKQ987, D987, C32", True),
            ("1H", "1S", "2H", "SAQ, HAKQ987, D987, C32", False),
            ("1H", "1S", "2H", "SKQ9, HAKQ987, D98, C32", False),
            ("1H", "1S", "2H", "SK9, HAK9876, DQJ98, C2", False),
            ("1H", "1S", "2NT", "SAK, HAKQ98, DQ98, C987", True),
            ("1H", "1S", "3NT", "SAK, HAKQ987, DQJ9, CQ2", True),
            ("1H", "1S", "3H", "SAK, HAKQ987, DQJ9, CQ2", False),
            ("1H", "1S", "4C", "SAKQJ, HAKQJ9, D9876", True),
            ("1H", "1S", "2D", "SAKQJ, HAKQJ9, D9876", False),
            ("1S", "1NT", "2S", "SAK98765432, C432", True),
            ("1S", "1NT", "3NT", "SAKQJT9, HAK, DQJ9, C32", True),
        )
        for opening, response, call, cards, expected in cases:
            opener = context(opening, response, HandProfile(0, (3, 3, 3, 4)))
            condition = self.module.dealer_call_condition(opener, bid(call))
            self.assertTrue(condition.selects_call)
            with self.subTest(opening=opening, response=response, call=call, cards=cards), \
                    tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "major-rebid.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_new_suits_and_six_card_major_priorities(self) -> None:
        cases = (
            ("1H", 14, (1, 6, 2, 4), "2C"),
            ("1H", 16, (4, 5, 4, 0), "2D"),
            ("1S", 17, (5, 4, 0, 4), "2C"),
            ("1S", 17, (5, 4, 3, 1), "2H"),
            ("1H", 18, (1, 5, 4, 3), "3D"),
            ("1S", 18, (5, 4, 0, 4), "3C"),
            ("1S", 19, (4, 4, 3, 2), "3H"),
            ("1H", 18, (4, 4, 3, 2), "2NT"),
            ("1H", 18, (5, 5, 2, 1), "2S"),
            ("1H", 10, (0, 7, 3, 3), "2H"),
            ("1H", 7, (0, 10, 0, 3), "2H"),
            ("1H", 11, (2, 6, 3, 2), "2H"),
            ("1H", 14, (4, 6, 2, 1), "2H"),
            ("1H", 15, (4, 6, 2, 1), "3H"),
            ("1H", 16, (4, 6, 2, 1), "2S"),
            ("1H", 19, (4, 6, 2, 1), "2S"),
            ("1H", 20, (5, 6, 1, 1), "2S"),
            ("1H", 21, (3, 6, 2, 2), "3NT"),
            ("1S", 10, (7, 3, 3, 0), "2S"),
            ("1S", 7, (10, 0, 0, 3), "2S"),
            ("1S", 14, (6, 2, 3, 2), "2S"),
            ("1S", 15, (6, 2, 3, 2), "3S"),
            ("1S", 17, (6, 2, 3, 2), "3S"),
            ("1S", 18, (6, 2, 3, 2), "3NT"),
            ("1H", 19, (2, 6, 3, 2), "3NT"),
            ("1H", 18, (2, 5, 3, 3), "2NT"),
            ("1S", 19, (5, 2, 3, 3), "2NT"),
            ("1S", 20, (6, 2, 3, 2), "3NT"),
            ("1S", 21, (6, 2, 3, 2), "3NT"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = self.module.choose(context(opening, "1NT", HandProfile(hcp, shape)))
                self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_only_uncontested_opener_rebids(self) -> None:
        hand = HandProfile(16, (1, 5, 4, 3))
        normal = context("1H", "1NT", hand)
        auctions = (
            (AuctionEntry(Seat.NORTH, bid("1H")), AuctionEntry(Seat.EAST, DoubleCall.DOUBLE),
             AuctionEntry(Seat.SOUTH, bid("1NT")), AuctionEntry(Seat.WEST, PassCall.PASS)),
            (AuctionEntry(Seat.NORTH, bid("1H")), AuctionEntry(Seat.EAST, PassCall.PASS),
             AuctionEntry(Seat.SOUTH, bid("1NT")), AuctionEntry(Seat.WEST, bid("2C"))),
            (AuctionEntry(Seat.NORTH, bid("1C")), AuctionEntry(Seat.EAST, PassCall.PASS),
             AuctionEntry(Seat.SOUTH, bid("1NT")), AuctionEntry(Seat.WEST, PassCall.PASS)),
        )
        for auction in auctions:
            with self.subTest(auction=auction):
                self.assertIsNone(self.module.choose(replace(normal, auction=auction)))
        self.assertIsNone(self.module.choose(context("1S", "1S", hand)))

    def test_game_force_is_public_only_for_the_specified_rebids(self) -> None:
        for opening, call, expected in (
            ("1H", "2NT", True), ("1S", "2NT", True),
            ("1H", "3NT", True), ("1S", "3NT", True),
            ("1H", "3C", True), ("1S", "3D", True),
            ("1S", "3H", True), ("1H", "3H", False),
            ("1S", "3S", False), ("1H", "2S", False),
        ):
            with self.subTest(opening=opening, call=call):
                base = context(opening, "1NT", HandProfile(10, (3, 3, 3, 4)))
                after = replace(
                    base,
                    auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(call)),
                             AuctionEntry(Seat.EAST, PassCall.PASS)),
                    seat=Seat.SOUTH,
                )
                state = _context_with_public_signals(after, (self.module,))
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, expected)

    def test_balanced_ranges_are_configurable_independently_of_major_rebid(self) -> None:
        text = MODULE_PATH.read_text(encoding="utf-8")
        text = text.replace(
            "weak_notrump = { min_hcp = 12, max_hcp = 14 }",
            "weak_notrump = { min_hcp = 11, max_hcp = 13 }",
        ).replace(
            "very_strong_notrump = { min_hcp = 18, max_hcp = 19 }",
            "very_strong_notrump = { min_hcp = 20, max_hcp = 21 }",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "module.toml"
            path.write_text(text, encoding="utf-8")
            module = load_module(path)
        for opening, response, hand, expected in (
            ("1H", "1S", HandProfile(11, (2, 5, 3, 3)), "1NT"),
            ("1H", "1NT", HandProfile(11, (2, 5, 3, 3)), "PASS"),
            ("1S", "1NT", HandProfile(20, (5, 2, 3, 3)), "2NT"),
            ("1H", "1NT", HandProfile(18, (2, 6, 3, 2)), "3NT"),
        ):
            with self.subTest(opening=opening, response=response, hand=hand):
                decision = module.choose(context(opening, response, hand))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_composed_system_uses_module_in_auction(self) -> None:
        system = CompositeBiddingSystem(
            "1m-1x-test", "1.0.0", "1M-1X test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/2-1-gf.toml"),
                self.module,
            ),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        deal = Deal({
            Seat.NORTH: HandProfile(11, (6, 2, 3, 2)),
            Seat.EAST: HandProfile(10, (3, 3, 4, 3)),
            Seat.SOUTH: HandProfile(6, (2, 3, 4, 4)),
            Seat.WEST: HandProfile(13, (4, 2, 3, 4)),
        })
        result = run_auction(deal, system, opponents)
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1S", "PASS", "1NT", "PASS", "2S", "PASS", "PASS", "PASS"),
        )

    def test_composed_system_raises_one_spade(self) -> None:
        system = CompositeBiddingSystem(
            "1m-1x-test", "1.0.0", "1M-1X test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/2-1-gf.toml"),
                self.module,
            ),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(14, (4, 5, 3, 1)),
            Seat.EAST: HandProfile(10, (2, 3, 3, 5)),
            Seat.SOUTH: HandProfile(6, (4, 2, 4, 3)),
            Seat.WEST: HandProfile(10, (3, 3, 3, 4)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1H", "PASS", "1S", "PASS", "2S", "PASS", "PASS", "PASS"),
        )

    def test_five_card_major_weak_notrump_auctions(self) -> None:
        system = CompositeBiddingSystem(
            "1m-1x-test", "1.0.0", "1M-1X test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/2-1-gf.toml"),
                self.module,
            ),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        for opener, responder, expected in (
            (HandProfile(12, (2, 5, 3, 3)), HandProfile(6, (4, 2, 3, 4)),
             ("1H", "PASS", "1S", "PASS", "1NT", "PASS", "PASS", "PASS")),
            (HandProfile(14, (5, 2, 3, 3)), HandProfile(6, (2, 3, 4, 4)),
             ("1S", "PASS", "1NT", "PASS", "PASS", "PASS")),
        ):
            with self.subTest(opener=opener):
                result = run_auction(
                    Deal({
                        Seat.NORTH: opener, Seat.SOUTH: responder,
                        Seat.EAST: HandProfile(10, (3, 3, 4, 3)),
                        Seat.WEST: HandProfile(10, (4, 2, 3, 4)),
                    }),
                    system, opponents,
                )
                self.assertEqual(tuple(str(entry.call) for entry in result.entries), expected)

    def test_conditional_dealer_generates_strong_new_suit(self) -> None:
        system = CompositeBiddingSystem(
            "1m-1x-test", "1.0.0", "1M-1X test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/2-1-gf.toml"),
                self.module,
            ),
            PassCall.PASS,
        )
        opponents = load_system(ROOT / "systems/always-pass.toml")
        prefix = (*context("1S", "1NT", HandProfile(18, (5, 2, 2, 4))).auction,
                  AuctionEntry(Seat.NORTH, bid("3C")))
        conditions = _conditional_dealer_conditions(
            prefix, Seat.NORTH, Vulnerability.NONE, system, opponents,
        )
        script = _conditional_dealer_script(Seat.NORTH, Vulnerability.NONE, conditions)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "condition.dealer"
            path.write_text(script, encoding="utf-8")
            boards = tuple(DealerProvider().generate(path, seed=53873))
        self.assertEqual(len(boards), 1)
        hand = boards[0].hand_for(Seat.NORTH)
        self.assertGreaterEqual(hand.hcp, 18)
        self.assertGreaterEqual(hand.shape[3], 4)
        decision = self.module.choose(context("1S", "1NT", hand))
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("3C"))


if __name__ == "__main__":
    unittest.main()
