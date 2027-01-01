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
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
)
from bridge_sim.systems import (
    AuctionStateGenerator,
    AuctionStrength,
    DecisionContext,
    PrivateFitState,
    PublicFitState,
    SuitFitAssessment,
    SuitLengthRange,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/advancing-1C-1D-overcall.toml"


class AdvancingFourthSeatOvercallsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cls.module = next(
            module for module in cls.system.modules
            if module.module_id == "advancing-fourth-seat-overcalls"
        )

    def context(
        self, auction: str, hcp: int, shape: tuple[int, int, int, int],
        *, honors: tuple[str, str, str, str] = ("", "", "", ""),
    ) -> DecisionContext:
        seats = tuple(Seat)
        calls = tuple(
            PassCall.PASS if text == "P" else DoubleCall.DOUBLE if text == "X" else bid(text)
            for text in auction.split()
        )
        entries = tuple(AuctionEntry(seats[i % 4], call) for i, call in enumerate(calls))
        seat = seats[len(entries) % 4]
        last = next(entry for entry in reversed(entries) if isinstance(entry.call, Bid))
        assert isinstance(last.call, Bid)
        return DecisionContext(
            hand=HandProfile(hcp, shape, suit_honors=honors),
            auction=entries, legal_calls=_legal_calls(last.call, last.seat, 1, seat),
            seat=seat, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
        )

    def test_one_level_balancing_and_live_response(self) -> None:
        for auction, hcp, shape, expected in (
            ("P 1C P P 1D P", 10, (2, 2, 4, 5), "2C"),
            ("1C P 1D 1H P", 10, (2, 3, 6, 2), "2C"),
            ("1C P 1D 1H P", 9, (2, 2, 6, 3), "1NT"),
            ("1C P 1D 1H P", 8, (2, 2, 6, 3), "PASS"),
            ("1C P 1D 1H P", 12, (2, 2, 6, 3), "3NT"),
            ("1C P 1D 1H P", 8, (5, 2, 4, 2), "1S"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(str(self.system.choose_call(self.context(auction, hcp, shape))), expected)

    def test_competitive_pass_does_not_promise_support_for_overcaller(self) -> None:
        for auction, shape in (
            ("1C P 1H 1S 2C", (0, 5, 4, 4)),
            ("1C P 1D 1H 2C", (5, 0, 4, 4)),
            ("1C 1S 2C", (0, 5, 4, 4)),
        ):
            with self.subTest(auction=auction):
                turn = self.context(auction, 5, shape)
                self.assertEqual(self.system.choose_call(turn), PassCall.PASS)
                condition = self.system.dealer_call_condition(turn, PassCall.PASS)
                self.assertNotIn("spades(", " ".join(condition.expressions))
                self.assertNotIn("hearts(", " ".join(condition.expressions))
                self.assertNotIn(" <= ", " ".join(condition.expressions))

    def test_passout_continuations_reuse_direct_overcall_rules(self) -> None:
        for tail, hcp, shape, expected in (
            ("1D P", 10, (2, 2, 5, 4), "2C"),
            ("1D X", 10, (2, 2, 5, 4), "2C"),
            ("1S 2C", 8, (3, 2, 4, 4), "3S"),
            ("1S X 2D P", 11, (5, 4, 1, 3), "2H"),
        ):
            with self.subTest(tail=tail):
                for prefix in ("1C", "1C P P"):
                    ctx = self.context(f"{prefix} {tail}", hcp, shape)
                    self.assertEqual(self.system.choose_call(ctx), bid(expected))

    def test_minor_overcalls_use_the_available_cue_and_opener_stopper(self) -> None:
        for auction, hcp, shape, honors, expected in (
            ("1D P 1H 2C P", 10, (1, 5, 4, 3), ("", "", "", ""), "2D"),
            ("1D P 1H 2C P", 11, (2, 5, 4, 2), ("", "", "K", ""), "2NT"),
            ("1D P 1H 2C P", 11, (2, 5, 4, 2), ("", "A", "", ""), "PASS"),
            ("1C P 1S 2D P", 10, (5, 2, 3, 3), ("", "", "", ""), "3C"),
            ("1C P 1S 2D P", 10, (5, 5, 3, 0), ("", "", "", ""), "2H"),
            ("1C P 1S 2D P 3C P", 10, (1, 3, 6, 3), ("", "", "", "K"), "3D"),
            ("1C P 1NT 2D P", 8, (5, 2, 2, 4), ("", "", "", ""), "2S"),
        ):
            with self.subTest(auction=auction, hcp=hcp, honors=honors):
                context = self.context(auction, hcp, shape, honors=honors)
                self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_two_level_major_raises_and_natural_fallback(self) -> None:
        for auction, hcp, shape, expected in (
            ("1S P P 2H P", 10, (2, 3, 3, 5), "2S"),
            ("1D P 1S 2H P", 10, (5, 3, 3, 2), "3D"),
            ("1D P 1S 2H P", 10, (5, 4, 3, 1), "2NT"),
            ("1D P 1S 2H P", 8, (5, 4, 3, 1), "3H"),
            ("1D P 2C 2S P", 12, (2, 3, 3, 5), "3NT"),
            ("1D P 2C 2S P", 11, (2, 3, 3, 5), "PASS"),
            ("1S P 2C 2H P", 12, (2, 2, 3, 6), "3NT"),
            ("1S P 2C 2H P", 12, (2, 2, 6, 3), "3D"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(str(self.system.choose_call(self.context(auction, hcp, shape))), expected)

    def test_two_level_major_compares_even_when_partscore_is_blocked(self) -> None:
        for auction, winner, expected in (
            ("1D P 2C 2S 2NT", "4S", "3D"),
            ("1D P 2C 2S 3S", "3S", "PASS"),
            ("1D P 2C 2S 3S", "4S", "4S"),
            ("1D P 2C 2S P 3D P", "3S", "3S"),
        ):
            with self.subTest(auction=auction, winner=winner):
                def evaluate(calls: Sequence[Call]) -> Call:
                    self.assertEqual(tuple(map(str, calls)), ("3S", "4S"))
                    return bid(winner)

                context = self.context(auction, 11, (5, 3, 3, 2))
                context = replace(context, hypothetical_contract_evaluator=evaluate)
                self.assertEqual(str(self.system.choose_call(context)), expected)

        context = self.context("1D P 2C 2S 2NT 3D P", 12, (5, 3, 3, 2))
        public = _context_with_public_signals(context, self.system.modules)
        self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIs(public.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)

    def test_original_responder_suit_is_not_a_game_simulation_candidate(self) -> None:
        def evaluate(calls: Sequence[Call]) -> Call:
            self.assertEqual(tuple(map(str, calls)), ("PASS", "4S"))
            return PassCall.PASS

        context = self.context("1C P 1D 1S 3C", 10, (3, 2, 6, 2))
        context = replace(context, simulation_evaluator=evaluate)
        decision = self.module.choose(context)
        assert decision is not None
        self.assertEqual(decision.call, PassCall.PASS)

    def test_jump_three_level_and_notrump_overcalls_do_not_activate(self) -> None:
        for auction in ("1C P P 2D P", "1D P 1H 2S P", "1D P 2H 3C P", "1C P 1D 1NT P"):
            with self.subTest(auction=auction):
                self.assertIsNone(self.module.choose(self.context(auction, 12, (2, 3, 5, 3))))


class AdvancingOverPreemptsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cls.module = next(module for module in cls.system.modules if module.module_id == "advancing-over-preempts")

    context = AdvancingFourthSeatOvercallsTests.context

    def test_weak_two_to_two_major_raises_and_natural_notrump(self) -> None:
        for auction, hcp, shape, honors, expected in (
            ("2H 2S P", 10, (3, 2, 4, 4), ("", "K", "", ""), "3H"),
            ("2H 2S P", 9, (3, 2, 4, 4), ("", "K", "", ""), "3S"),
            ("2H 2S P", 10, (2, 3, 4, 4), ("", "K", "", ""), "2NT"),
            ("2H 2S P", 10, (2, 3, 4, 4), ("", "", "", ""), "PASS"),
            ("2D P P 2H P", 11, (3, 2, 4, 4), ("", "", "Q", ""), "2NT"),
            ("2D P P 2H P", 10, (3, 3, 3, 4), ("", "", "", ""), "3D"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(str(self.system.choose_call(
                    self.context(auction, hcp, shape, honors=honors)
                )), expected)

    def test_limited_major_raise_compares_partscore_and_game(self) -> None:
        for auction in (
            "2H 2S P 3S P",
            "2H P P 2S P 3S P",
            "1C 1S 2C 3S P",
            "1C P P 1S 2C 3S P",
        ):
            for winner in (PassCall.PASS, bid("4S")):
                with self.subTest(auction=auction, winner=winner):
                    def evaluate(calls: Sequence[Call], hcp: tuple[int, int]) -> Call:
                        self.assertEqual(calls, (PassCall.PASS, bid("4S")))
                        self.assertEqual(hcp, (6, 9))
                        return winner

                    ctx = self.context(auction, 17, (5, 0, 5, 3))
                    self.assertEqual(self.system.choose_call(replace(
                        ctx, opposite_hcp_simulation_evaluator=evaluate,
                    )), winner)

    def test_three_level_major_uses_game_forcing_cue_only_if_game_wins(self) -> None:
        for auction, winner, expected in (
            ("3C 3H P", "3H", "PASS"),
            ("3C 3H P", "4H", "4C"),
            ("3C 3H 4C", "4H", "4H"),
            ("3C P P 3H P", "4H", "4C"),
        ):
            with self.subTest(auction=auction, winner=winner):
                def evaluate(calls: Sequence[Call]) -> Call:
                    self.assertEqual(tuple(map(str, calls)), ("3H", "4H"))
                    return bid(winner)

                context = self.context(auction, 8, (3, 3, 4, 3))
                self.assertEqual(str(self.system.choose_call(replace(
                    context, hypothetical_contract_evaluator=evaluate,
                ))), expected)
        context = self.context("3C 3H P 4C P", 12, (2, 5, 4, 2))
        public = _context_with_public_signals(context, self.system.modules)
        self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIs(public.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_ESTABLISHED)
        self.assertEqual(public.partner_hcp_range, (10, 37))

    def test_minor_cue_and_rebid_compare_only_available_contracts(self) -> None:
        initial = self.context("2H 3C P", 10, (3, 3, 4, 3))
        self.assertEqual(str(self.system.choose_call(initial)), "3H")
        for auction, expected_calls, winner in (
            ("2H 3C P 3H P", ("3NT", "4C", "5C"), "4C"),
            ("2H 3C P 3H 4H", ("5C",), "5C"),
        ):
            with self.subTest(auction=auction):
                def evaluate(calls: Sequence[Call]) -> Call:
                    self.assertEqual(tuple(map(str, calls)), expected_calls)
                    return bid(winner)

                context = self.context(auction, 14, (2, 2, 3, 6))
                self.assertEqual(str(self.system.choose_call(replace(
                    context, simulation_evaluator=evaluate,
                ))), winner)

    def test_four_minor_fallback_excludes_responder_suit_and_short_majors(self) -> None:
        def evaluate(calls: Sequence[Call]) -> Call:
            self.assertEqual(tuple(map(str, calls)), ("PASS", "5D"))
            return bid("5D")

        context = self.context("3C P 3H 4D P", 9, (2, 5, 4, 2))
        self.assertEqual(str(self.system.choose_call(replace(
            context, simulation_evaluator=evaluate,
        ))), "5D")

    def test_jump_and_above_four_minor_do_not_activate(self) -> None:
        for auction in ("2H 4C P", "2H P P 4C P", "3S 4H P", "2H 2NT P"):
            with self.subTest(auction=auction):
                self.assertIsNone(self.module.choose(self.context(auction, 12, (2, 4, 4, 3))))


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def respond(
    opening: str,
    overcall: str,
    hcp: int,
    shape: tuple[int, int, int, int],
    diamond_honors: str = "",
    responder_call: Call = PassCall.PASS,
    club_honors: str = "",
) -> DecisionContext:
    last_bid = (
        responder_call if isinstance(responder_call, Bid) else bid(overcall)
    )
    bidder = Seat.SOUTH if isinstance(responder_call, Bid) else Seat.EAST
    multiplier = 2 if responder_call is DoubleCall.DOUBLE else 1
    return DecisionContext(
        hand=HandProfile(
            hcp,
            shape,
            suit_honors=("", "", diamond_honors, club_honors),
            suit_intermediates=("", "", "", ""),
        ),
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)),
            AuctionEntry(Seat.EAST, bid(overcall)),
            AuctionEntry(Seat.SOUTH, responder_call),
        ),
        legal_calls=_legal_calls(last_bid, bidder, multiplier, Seat.WEST),
        seat=Seat.WEST,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def overcaller_after_strong_raise_context(
    initial_response: Call,
    hcp: int,
    shape: tuple[int, int, int, int],
    suit_honors: tuple[str, str, str, str] = ("", "", "", ""),
    opener_call: Call = PassCall.PASS,
) -> DecisionContext:
    last_bid = opener_call if isinstance(opener_call, Bid) else bid("2C")
    last_bidder = Seat.NORTH if isinstance(opener_call, Bid) else Seat.WEST
    return DecisionContext(
        hand=HandProfile(hcp, shape, suit_honors=suit_honors),
        auction=(
            AuctionEntry(Seat.NORTH, bid("1C")),
            AuctionEntry(Seat.EAST, bid("1D")),
            AuctionEntry(Seat.SOUTH, initial_response),
            AuctionEntry(Seat.WEST, bid("2C")),
            AuctionEntry(Seat.NORTH, opener_call),
        ),
        legal_calls=_legal_calls(last_bid, last_bidder, 1, Seat.EAST),
        seat=Seat.EAST,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def advancer_after_overcaller_rebid_context(
    initial_response: Call,
    overcaller_call: Bid,
    hcp: int,
    shape: tuple[int, int, int, int],
    opener_call: Call = PassCall.PASS,
) -> DecisionContext:
    return DecisionContext(
        hand=HandProfile(hcp, shape),
        auction=(
            AuctionEntry(Seat.NORTH, bid("1C")),
            AuctionEntry(Seat.EAST, bid("1D")),
            AuctionEntry(Seat.SOUTH, initial_response),
            AuctionEntry(Seat.WEST, bid("2C")),
            AuctionEntry(Seat.NORTH, opener_call),
            AuctionEntry(Seat.EAST, overcaller_call),
            AuctionEntry(Seat.SOUTH, PassCall.PASS),
        ),
        legal_calls=_legal_calls(overcaller_call, Seat.EAST, 1, Seat.WEST),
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

    def test_double_by_responder_uses_the_pass_system(self) -> None:
        for hcp, shape, expected in (
            (4, (2, 6, 2, 3), "2H"),
            (10, (2, 2, 3, 6), "2C"),
        ):
            with self.subTest(hcp=hcp, expected=expected):
                decision = self.module.choose(respond(
                    "1C", "1D", hcp, shape, responder_call=DoubleCall.DOUBLE,
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_one_notrump_response_uses_weak_major_two_overcalls(self) -> None:
        for hcp, shape, expected in (
            (4, (2, 5, 3, 3), "2H"),
            (11, (5, 3, 3, 2), "2S"),
            (6, (2, 2, 4, 5), "3C"),
        ):
            with self.subTest(hcp=hcp, expected=expected):
                decision = self.module.choose(respond(
                    "1C", "1D", hcp, shape, responder_call=bid("1NT"),
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_one_major_response_prioritizes_double_and_other_major(self) -> None:
        cases = (
            (bid("1H"), 8, (4, 3, 3, 3), "X"),
            (bid("1H"), 10, (4, 3, 3, 3), "X"),
            (bid("1H"), 12, (4, 3, 3, 3), "X"),
            (bid("1H"), 9, (5, 3, 3, 2), "1S"),
            (bid("1H"), 10, (3, 4, 2, 4), "1NT"),
            (bid("1H"), 12, (3, 4, 2, 4), "3NT"),
            (bid("1H"), 6, (6, 2, 3, 2), "2S"),
            (bid("1S"), 8, (3, 4, 3, 3), "X"),
            (bid("1S"), 9, (3, 5, 3, 2), "2H"),
        )
        for response, hcp, shape, expected in cases:
            with self.subTest(response=response, hcp=hcp, expected=expected):
                decision = self.module.choose(respond(
                    "1C", "1D", hcp, shape, responder_call=response,
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_two_level_responses_and_cross_major_continuations(self) -> None:
        cases = (
            (bid("2C"), 0, (2, 3, 4, 4), "2NT"),
            (bid("2D"), 7, (2, 3, 4, 4), "3D"),
            (bid("2S"), 10, (2, 3, 3, 5), "3C"),
            (bid("2H"), 6, (5, 3, 3, 2), "2S"),
            (bid("2S"), 6, (3, 5, 3, 2), "3H"),
            (bid("2D"), 12, (2, 2, 2, 7), "3NT"),
        )
        for response, hcp, shape, expected in cases:
            with self.subTest(response=response, hcp=hcp, expected=expected):
                decision = self.module.choose(respond(
                    "1C", "1D", hcp, shape, responder_call=response,
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_two_notrump_response_has_no_weak_diamond_raise(self) -> None:
        for hcp, shape, expected in (
            (0, (2, 3, 4, 4), "PASS"),
            (8, (2, 3, 3, 5), "3D"),
            (10, (2, 4, 3, 4), "3C"),
            (12, (4, 3, 2, 4), "3NT"),
        ):
            with self.subTest(hcp=hcp, expected=expected):
                decision = self.module.choose(respond(
                    "1C", "1D", hcp, shape, responder_call=bid("2NT"),
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_three_club_response_uses_diamond_raise_or_club_stopper(self) -> None:
        cases = (
            (6, (2, 3, 4, 4), "", "3D"),
            (11, (2, 3, 4, 4), "", "3D"),
            (12, (2, 3, 4, 4), "A", "3NT"),
            (12, (2, 3, 4, 4), "", "X"),
            (5, (2, 3, 4, 4), "", "PASS"),
        )
        for hcp, shape, club_honors, expected in cases:
            with self.subTest(hcp=hcp, club_honors=club_honors, expected=expected):
                decision = self.module.choose(respond(
                    "1C", "1D", hcp, shape, responder_call=bid("3C"),
                    club_honors=club_honors,
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_three_level_or_higher_response_simulates_legal_contracts(self) -> None:
        evaluated = []

        def evaluate(candidates: Sequence[Call]) -> Call:
            evaluated.extend(str(candidate) for candidate in candidates)
            return bid("4S")

        context = respond(
            "1C", "1D", 10, (5, 3, 3, 2), responder_call=bid("3D"),
        )
        context = replace(context, simulation_evaluator=evaluate)
        decision = self.module.choose(context)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "4S")
        self.assertEqual(set(evaluated), {"PASS", "5D", "4S"})

    def test_three_major_preempt_simulation_only_offers_unbid_major(self) -> None:
        cases = (
            (bid("3H"), {"PASS", "5D", "4S"}),
            (bid("3S"), {"PASS", "5D", "4H"}),
        )
        for responder_call, expected_candidates in cases:
            with self.subTest(responder_call=responder_call):
                evaluated = []

                def evaluate(candidates: Sequence[Call]) -> Call:
                    evaluated.extend(str(candidate) for candidate in candidates)
                    return PassCall.PASS

                context = respond(
                    "1C", "1D", 10, (5, 5, 1, 2),
                    responder_call=responder_call,
                )
                context = replace(context, simulation_evaluator=evaluate)
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), "PASS")
                self.assertEqual(set(evaluated), expected_candidates)

    def overcaller_context(
        self,
        advancer_call: Call,
        hcp: int,
        shape: tuple[int, int, int, int],
        initial_response: Call = PassCall.PASS,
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
                AuctionEntry(Seat.SOUTH, initial_response),
                AuctionEntry(Seat.WEST, advancer_call),
                AuctionEntry(Seat.NORTH, PassCall.PASS),
            ),
            legal_calls=_legal_calls(advancer_call, Seat.WEST, 1, Seat.EAST),
            seat=Seat.EAST,
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
        )

    def test_minimum_overcaller_rebids_two_diamonds_over_forcing_two_clubs(self) -> None:
        for initial_response in (
            PassCall.PASS,
            DoubleCall.DOUBLE,
            bid("1NT"),
            bid("1H"),
            bid("1S"),
        ):
            with self.subTest(initial_response=initial_response):
                decision = self.module.choose(self.overcaller_context(
                    bid("2C"), 11, (3, 3, 4, 3), initial_response,
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), "2D")

    def test_overcaller_rebids_after_strong_diamond_raise(self) -> None:
        cases = (
            (PassCall.PASS, 12, (4, 4, 3, 2), ("", "", "", ""), "2H"),
            (PassCall.PASS, 12, (4, 3, 3, 3), ("", "", "", ""), "2S"),
            (bid("1H"), 12, (4, 4, 3, 2), ("", "", "", ""), "2S"),
            (bid("1H"), 12, (3, 4, 3, 3), ("", "A", "", ""), "2NT"),
            (bid("1H"), 12, (3, 3, 4, 3), ("", "", "", ""), "3D"),
            (PassCall.PASS, 12, (3, 3, 4, 3), ("", "", "", ""), "2NT"),
        )
        for initial_response, hcp, shape, suit_honors, expected in cases:
            with self.subTest(
                initial_response=initial_response,
                hcp=hcp,
                shape=shape,
                expected=expected,
            ):
                context = overcaller_after_strong_raise_context(
                    initial_response, hcp, shape, suit_honors,
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_other_overcaller_hands_simulate_three_notrump_vs_five_diamonds(self) -> None:
        evaluated = []

        def evaluate(candidates: Sequence[Call]) -> Call:
            evaluated.extend(str(candidate) for candidate in candidates)
            return bid("5D")

        context = overcaller_after_strong_raise_context(
            PassCall.PASS, 14, (3, 3, 3, 4),
        )
        decision = self.module.choose(
            replace(context, simulation_evaluator=evaluate)
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "5D")
        self.assertEqual(set(evaluated), {"3NT", "5D"})

    def test_overcaller_skips_unavailable_rebids_after_opener_bids(self) -> None:
        cases = (
            (PassCall.PASS, 11, (3, 3, 4, 3), bid("2D"), "PASS"),
            (PassCall.PASS, 12, (4, 4, 3, 2), bid("2D"), "2H"),
            (PassCall.PASS, 12, (4, 4, 3, 2), bid("2H"), "2S"),
            (PassCall.PASS, 12, (3, 3, 4, 3), bid("2H"), "2NT"),
            (bid("1H"), 12, (3, 3, 4, 3), bid("2D"), "3D"),
        )
        for initial_response, hcp, shape, opener_call, expected in cases:
            with self.subTest(opener_call=opener_call, expected=expected):
                decision = self.module.choose(overcaller_after_strong_raise_context(
                    initial_response,
                    hcp,
                    shape,
                    opener_call=opener_call,
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

        evaluated: list[tuple[str, ...]] = []

        def evaluate(candidates: Sequence[Call]) -> Call:
            evaluated.append(tuple(str(candidate) for candidate in candidates))
            return candidates[-1]

        context = overcaller_after_strong_raise_context(
            bid("1H"), 12, (3, 3, 4, 3), opener_call=bid("3D"),
        )
        decision = self.module.choose(
            replace(context, simulation_evaluator=evaluate)
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "5D")
        self.assertEqual(evaluated, [("3NT", "5D")])

        context = overcaller_after_strong_raise_context(
            PassCall.PASS, 14, (3, 3, 3, 4), opener_call=bid("3NT"),
        )
        decision = self.module.choose(
            replace(context, simulation_evaluator=evaluate)
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "5D")
        self.assertEqual(evaluated[-1], ("5D",))

        context = overcaller_after_strong_raise_context(
            PassCall.PASS, 14, (3, 3, 3, 4), opener_call=bid("5D"),
        )
        decision = self.module.choose(
            replace(context, simulation_evaluator=evaluate)
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "PASS")
        self.assertEqual(len(evaluated), 2)

    def test_advancer_responds_to_overcaller_major_rebid(self) -> None:
        cases = (
            (bid("2H"), 10, (3, 4, 3, 3), "4H"),
            (bid("2H"), 10, (3, 3, 4, 3), "3D"),
        )
        for overcaller_call, hcp, shape, expected in cases:
            with self.subTest(overcaller_call=overcaller_call, expected=expected):
                decision = self.module.choose(
                    advancer_after_overcaller_rebid_context(
                        PassCall.PASS, overcaller_call, hcp, shape,
                    )
                )
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

        evaluated = []

        def evaluate(candidates: Sequence[Call]) -> Call:
            evaluated.extend(str(candidate) for candidate in candidates)
            return bid("3NT")

        context = advancer_after_overcaller_rebid_context(
            PassCall.PASS, bid("2S"), 12, (3, 3, 4, 3),
        )
        decision = self.module.choose(
            replace(context, simulation_evaluator=evaluate)
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "3NT")
        self.assertEqual(set(evaluated), {"3NT", "5D"})

    def test_advancer_major_responses_continue_after_opener_bids(self) -> None:
        cases = (
            (bid("2H"), 10, (3, 4, 3, 3), "4H"),
            (bid("2S"), 10, (3, 3, 4, 3), "3D"),
        )
        for overcaller_call, hcp, shape, expected in cases:
            with self.subTest(overcaller_call=overcaller_call, expected=expected):
                context = advancer_after_overcaller_rebid_context(
                    PassCall.PASS,
                    overcaller_call,
                    hcp,
                    shape,
                    opener_call=bid("2D"),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

        evaluated: list[tuple[str, ...]] = []

        def evaluate(candidates: Sequence[Call]) -> Call:
            evaluated.append(tuple(str(candidate) for candidate in candidates))
            return bid("3NT")

        context = advancer_after_overcaller_rebid_context(
            PassCall.PASS,
            bid("2S"),
            12,
            (3, 3, 4, 3),
            opener_call=bid("2D"),
        )
        decision = self.module.choose(
            replace(context, simulation_evaluator=evaluate)
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "3NT")
        self.assertEqual(evaluated, [("3NT", "5D")])

    def test_advancer_uses_pbi_after_overcaller_rebids_two_diamonds(self) -> None:
        def evaluate(
            calls: Sequence[Call],
            fit_suit: Denomination,
            hcp_range: tuple[int, int] | None,
        ) -> tuple[Call, Call]:
            self.assertEqual(tuple(str(call) for call in calls), ("PASS", "3NT", "5D"))
            self.assertIs(fit_suit, Denomination.DIAMONDS)
            self.assertEqual(hcp_range, (0, 11))
            return PassCall.PASS, bid("5D")

        initial_responses = (
            PassCall.PASS,
            DoubleCall.DOUBLE,
            bid("1NT"),
            bid("1H"),
            bid("1S"),
        )
        for initial_response in initial_responses:
            with self.subTest(initial_response=initial_response):
                context = advancer_after_overcaller_rebid_context(
                    initial_response, bid("2D"), 13, (3, 3, 3, 4),
                )
                fits = dict(context.fit_states)
                fits[Denomination.DIAMONDS] = SuitFitAssessment(
                    private=PrivateFitState.FIT,
                    public=PublicFitState.FIT_ESTABLISHED,
                    partner_length=SuitLengthRange(3, 5),
                )
                context = replace(
                    context,
                    fit_states=fits,
                    partner_hcp_range=(0, 11),
                    pass_blast_invite_evaluator=evaluate,
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), "3D")

    def test_overcaller_simulates_after_three_club_diamond_raise(self) -> None:
        evaluated_calls = []

        def evaluate(calls: Sequence[Call]) -> Call:
            evaluated_calls.extend(str(call) for call in calls)
            return bid("3NT")

        context = self.overcaller_context(bid("3C"), 13, (3, 3, 3, 4))
        context = replace(context, simulation_evaluator=evaluate)
        decision = self.module.choose(context)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(str(decision.call), "3NT")
        self.assertEqual(set(evaluated_calls), {"3D", "3NT", "5D"})

    def test_overcaller_uses_pbi_after_advancer_two_diamond_raise(self) -> None:
        def evaluate(
            calls: Sequence[Call],
            fit_suit: Denomination,
            hcp_range: tuple[int, int] | None,
        ) -> tuple[Call, Call]:
            self.assertEqual(tuple(str(call) for call in calls), ("PASS", "3NT", "5D"))
            self.assertIs(fit_suit, Denomination.DIAMONDS)
            self.assertEqual(hcp_range, (6, 9))
            return PassCall.PASS, bid("5D")

        for initial_response in (PassCall.PASS, DoubleCall.DOUBLE):
            context = self.overcaller_context(
                bid("2D"), 13, (3, 3, 3, 4), initial_response,
            )
            fits = dict(context.fit_states)
            fits[Denomination.DIAMONDS] = SuitFitAssessment(
                private=PrivateFitState.FIT,
                public=PublicFitState.FIT_ESTABLISHED,
                partner_length=SuitLengthRange(3, 5),
            )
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



    def test_system_infers_limited_overcaller_range_after_two_diamonds(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        context = advancer_after_overcaller_rebid_context(
            PassCall.PASS, bid("2D"), 13, (3, 3, 3, 4),
        )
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
            self.assertEqual(hcp_range, (0, 11))
            return PassCall.PASS, bid("5D")

        decision = system.choose_call(replace(
            context,
            fit_states=fits,
            pass_blast_invite_evaluator=evaluate,
        ))
        self.assertEqual(str(decision), "3D")

    def test_limited_overcaller_rebids_use_limited_bidding_logic(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cases = (
            (PassCall.PASS, bid("2NT"), ("PASS", "3NT", "3D", "5D")),
            (bid("1H"), bid("3D"), ("PASS", "3NT", "5D")),
        )
        for initial_response, overcaller_call, expected in cases:
            with self.subTest(initial_response=initial_response, overcaller_call=overcaller_call):
                context = advancer_after_overcaller_rebid_context(
                    initial_response, overcaller_call, 10, (3, 3, 4, 3),
                )
                fits = dict(context.fit_states)
                fits[Denomination.DIAMONDS] = SuitFitAssessment(
                    private=PrivateFitState.FIT,
                    public=PublicFitState.FIT_ESTABLISHED,
                    partner_length=SuitLengthRange(3, 5),
                )
                context = replace(context, fit_states=fits)
                seen = []

                def evaluate(
                    candidates: Sequence[Call],
                    partner_hcp_range: tuple[int, int],
                ) -> Call:
                    seen.append(
                        (tuple(str(call) for call in candidates), partner_hcp_range)
                    )
                    return candidates[0]

                decision = system.choose_call(replace(
                    context,
                    opposite_hcp_simulation_evaluator=evaluate,
                ))
                self.assertEqual(str(decision), "PASS")
                self.assertEqual(seen, [(expected, (12, 13))])

    def test_limited_responses_continue_after_opener_bids(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cases = (
            (
                PassCall.PASS,
                bid("2NT"),
                ("PASS", "3NT", "3D", "5D"),
            ),
            (
                bid("1H"),
                bid("3D"),
                ("PASS", "3NT", "5D"),
            ),
        )
        for initial_response, overcaller_call, expected in cases:
            with self.subTest(initial_response=initial_response):
                context = advancer_after_overcaller_rebid_context(
                    initial_response,
                    overcaller_call,
                    10,
                    (3, 3, 4, 3),
                    opener_call=bid("2D"),
                )
                fits = dict(context.fit_states)
                fits[Denomination.DIAMONDS] = SuitFitAssessment(
                    private=PrivateFitState.FIT,
                    public=PublicFitState.FIT_ESTABLISHED,
                    partner_length=SuitLengthRange(3, 5),
                )
                seen: list[tuple[tuple[str, ...], tuple[int, int]]] = []

                def evaluate(
                    candidates: Sequence[Call],
                    partner_hcp_range: tuple[int, int],
                ) -> Call:
                    seen.append(
                        (tuple(str(call) for call in candidates), partner_hcp_range)
                    )
                    return candidates[0]

                decision = system.choose_call(replace(
                    context,
                    fit_states=fits,
                    opposite_hcp_simulation_evaluator=evaluate,
                ))
                self.assertEqual(str(decision), "PASS")
                self.assertEqual(seen, [(expected, (12, 13))])

class AdvancingMajorOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/advancing-1M-overcall.toml")
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def test_nonjump_major_overcall_advertises_fit_and_gets_simple_raise(self) -> None:
        system = self.system
        for opening, overcall, shape, expected in (
            ("2H", "2S", (3, 3, 5, 2), "3S"),
            ("2D", "2H", (3, 3, 2, 5), "3H"),
            ("2D", "2S", (3, 3, 2, 5), "3S"),
            ("1C", "1S", (3, 3, 2, 5), "2S"),
            ("1D", "1H", (3, 3, 2, 5), "2H"),
        ):
            auction = (
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, bid(opening)),
                AuctionEntry(Seat.EAST, bid(overcall)),
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
            )
            major = bid(overcall).denomination
            decision = DecisionContext(
                hand=HandProfile(8, shape), auction=auction, seat=Seat.WEST,
                dealer=Seat.SOUTH, vulnerability=Vulnerability.NONE,
                legal_calls=_legal_calls(bid(overcall), Seat.EAST, 1, Seat.WEST),
            )
            with self.subTest(opening=opening, overcall=overcall):
                state = _context_with_public_signals(decision, system.modules, system.fallback)
                self.assertGreaterEqual(state.fit_states[major].partner_length.minimum, 5)
                self.assertIs(state.fit_states[major].private, PrivateFitState.FIT)
                self.assertLessEqual(state.partner_hcp_range[1], 18 if opening.startswith("2") else 17)
                self.assertEqual(system.choose_call(decision), bid(expected))

                generator = AuctionStateGenerator(system.modules, fallback=system.fallback)
                for index, entry in enumerate(auction):
                    previous_bid = next(
                        (item for item in reversed(auction[:index]) if isinstance(item.call, Bid)),
                        None,
                    )
                    generator.advance(entry, replace(
                        decision, auction=auction[:index], seat=entry.seat,
                        legal_calls=_legal_calls(
                            previous_bid.call if previous_bid else None,
                            previous_bid.seat if previous_bid else None,
                            1, entry.seat,
                        ),
                    ))
                live = generator.context_for(decision)
                self.assertEqual(live.fit_states[major], state.fit_states[major])
                self.assertEqual(live.partner_hcp_range, state.partner_hcp_range)

    def test_raises_take_priority_over_new_suits_and_notrump(self) -> None:
        for opening, major, cue in (
                ("1C", "1H", "C"), ("1D", "1H", "D"),
                ("1C", "1S", "C"), ("1D", "1S", "D"), ("1H", "1S", "H"),
        ):
                suit = major[1]
                for hcp, support, expected in (
                    (5, 4, f"3{suit}"), (6, 3, f"2{suit}"), (9, 4, f"3{cue}"),
                    (10, 3, f"2{cue}"), (12, 4, "2NT"),
                ):
                    shape = (8 - support, support, 3, 2) if suit == "H" else (support, 2, 2, 9 - support)
                    for response in (PassCall.PASS, DoubleCall.DOUBLE):
                        with self.subTest(opening=opening, major=major, hcp=hcp, response=response):
                            self.assertEqual(
                                self.system.choose_call(respond(opening, major, hcp, shape, responder_call=response)),
                                bid(expected),
                            )

    def test_new_two_level_suit_requires_five_cards_and_eight_hcp(self) -> None:
        for hcp, shape, expected in (
                (8, (2, 2, 4, 5), bid("2C")),
                (7, (2, 2, 4, 5), PassCall.PASS),
                (8, (2, 2, 5, 4), PassCall.PASS),
        ):
                with self.subTest(hcp=hcp, shape=shape):
                    self.assertEqual(
                        self.system.choose_call(respond("1D", "1S", hcp, shape)),
                        expected,
                    )

    def test_competitive_advances_keep_raise_priority(self) -> None:
        for opening, response, hcp, shape, expected in (
                ("1C", "2S", 10, (2, 3, 6, 2), "3C"),
                ("1C", "2S", 10, (2, 4, 6, 1), "2NT"),
                ("1C", "2S", 9, (2, 3, 6, 2), "3H"),
                ("1C", "2S", 9, (2, 4, 6, 1), "3H"),
                ("1C", "2S", 5, (2, 4, 6, 1), "PASS"),
                ("1C", "2S", 6, (3, 2, 6, 2), "3D"),
                ("1C", "2D", 6, (3, 2, 6, 2), "PASS"),
                ("1D", "2S", 10, (2, 3, 2, 6), "3D"),
                ("1D", "2S", 6, (3, 2, 2, 6), "3C"),
                ("1C", "2NT", 10, (2, 4, 6, 1), "3C"),
                ("1C", "2H", 9, (2, 3, 6, 2), "3H"),
                ("1C", "1S", 9, (2, 3, 6, 2), "2H"),
                ("1C", "1S", 8, (3, 2, 6, 2), "2D"),
                ("1D", "1S", 10, (2, 3, 2, 6), "2D"),
                ("1D", "1S", 8, (3, 2, 2, 6), "2C"),
                ("1C", "2C", 10, (2, 3, 6, 2), "3C"),
                ("1C", "2C", 6, (3, 2, 6, 2), "3D"),
                ("1D", "2C", 6, (3, 2, 2, 6), "PASS"),
        ):
                with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                    context = respond(opening, "1H", hcp, shape, responder_call=bid(response))
                    self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_advances_over_responder_one_notrump(self) -> None:
        for opening, overcall, hcp, shape, expected in (
            ("1C", "1H", 4, (5, 2, 4, 2), "2S"),
            ("1C", "1S", 4, (2, 5, 4, 2), "2H"),
            ("1H", "1S", 4, (2, 5, 4, 2), "PASS"),
            ("1C", "1H", 8, (5, 3, 4, 1), "2H"),
            ("1C", "1H", 8, (4, 2, 5, 2), "2D"),
            ("1C", "1H", 7, (4, 2, 5, 2), "PASS"),
            ("1D", "1H", 10, (5, 3, 4, 1), "2D"),
        ):
            with self.subTest(opening=opening, overcall=overcall, hcp=hcp, shape=shape):
                    context = respond(opening, overcall, hcp, shape, responder_call=bid("1NT"))
                    self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_high_interference_simulates_only_legal_games_in_eligible_suits(self) -> None:
        for opening, overcall, response, shape, expected in (
            ("1C", "1H", "3C", (5, 2, 5, 1), ("PASS", "4H", "5D", "4S")),
            ("1C", "1H", "3S", (5, 2, 5, 1), ("PASS", "4H", "5D")),
            ("1D", "1H", "3NT", (1, 2, 5, 5), ("PASS", "4H", "5C")),
            ("1C", "1H", "3H", (5, 3, 4, 1), ("PASS", "4H", "4S")),
            ("1H", "1S", "4D", (2, 1, 5, 5), ("PASS", "4S", "5C")),
            ("1D", "1S", "5S", (1, 6, 1, 5), ("PASS",)),
        ):
            with self.subTest(opening=opening, overcall=overcall, response=response):
                    seen = []

                    def evaluate(candidates: Sequence[Call]) -> Call:
                        seen.append(tuple(map(str, candidates)))
                        return candidates[-1]

                    context = respond(opening, overcall, 8, shape, responder_call=bid(response))
                    self.assertEqual(str(self.system.choose_call(replace(
                        context, simulation_evaluator=evaluate,
                    ))), expected[-1])
                    self.assertEqual(seen, [expected])

    def test_overcaller_rebids_after_raises(self) -> None:
        cases = (
                ("1H", PassCall.PASS, "2H", 11, None, "2S"),
                ("1C", PassCall.PASS, "2C", 12, None, "2H"),
                ("1C", PassCall.PASS, "3C", 12, ("3S", "3NT", "4S"), "4S"),
                ("1H", PassCall.PASS, "2NT", 12, ("3S", "4S"), "4S"),
                ("1C", PassCall.PASS, "2H", 11, None, None),
                ("1C", bid("2H"), "3C", 11, None, "3S"),
                ("1C", bid("2H"), "3C", 12, ("3NT", "4S"), "4S"),
                ("1C", bid("2H"), "2NT", 12, ("3S", "4S"), "4S"),
                ("1C", bid("2C"), "3C", 12, ("3NT", "4S"), "4S"),
                ("1H", bid("1NT"), "2H", 11, None, "2S"),
                ("1H", bid("1NT"), "2NT", 12, ("3S", "4S"), "4S"),
        )
        for opening, response, advance, hcp, candidates, expected in cases:
                with self.subTest(opening=opening, advance=advance):
                    def evaluate(calls: Sequence[Call]) -> Call:
                        self.assertEqual(tuple(map(str, calls)), candidates)
                        return calls[-1]

                    context = respond(opening, "1S", hcp, (5, 4, 2, 2), responder_call=response)
                    chosen_advance = bid(advance)
                    context = replace(
                        context,
                        auction=(*context.auction, AuctionEntry(Seat.WEST, chosen_advance),
                                 AuctionEntry(Seat.NORTH, PassCall.PASS)),
                        seat=Seat.EAST,
                        legal_calls=_legal_calls(chosen_advance, Seat.WEST, 1, Seat.EAST),
                        simulation_evaluator=evaluate,
                    )
                    decision = self.module.choose(context)
                    self.assertEqual(str(decision.call) if decision else None, expected)


class AdvancingMinorOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/advancing-2m-overcall.toml")
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def test_raises_and_forcing_majors(self) -> None:
        for opening, minor in (
            ("1D", "C"), ("1H", "C"), ("1H", "D"), ("1S", "C"), ("1S", "D"),
        ):
            shape = (3, 3, 3, 4) if minor == "C" else (3, 3, 4, 3)
            for hcp, expected in ((5, "PASS"), (6, f"3{minor}"), (9, f"3{minor}"),
                                      (10, f"2{opening[1]}"), (12, f"2{opening[1]}")):
                    with self.subTest(opening=opening, minor=minor, hcp=hcp):
                        context = respond(opening, f"2{minor}", hcp, shape, responder_call=DoubleCall.DOUBLE)
                        self.assertEqual(str(self.system.choose_call(context)), expected)


    def test_notrump_requires_stopper_only_in_the_lower_range(self) -> None:
        for hcp, stopper, expected in (
            (9, "A", "PASS"), (10, "A", "2NT"), (12, "A", "2NT"),
            (12, "", "PASS"), (13, "", "3NT"),
        ):
            with self.subTest(hcp=hcp, stopper=stopper):
                    context = respond(
                        "1D", "2C", hcp, (3, 4, 4, 2), diamond_honors=stopper,
                        responder_call=bid("2S"),
                    )
                    self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_jump_overcall_does_not_use_these_advances(self) -> None:
        self.assertIsNone(self.module.choose(respond("1C", "2D", 10, (3, 3, 4, 3))))

    def test_limited_continuations_use_the_agreed_range_and_candidates(self) -> None:
        for tail, candidates, strength in (
            (("PASS", "3C", "PASS"), ("PASS", "3NT", "5C"), (6, 9)),
            (("2D", "3C", "PASS"), ("PASS", "3NT", "5C"), (6, 11)),
            (("2S", "2NT", "PASS"), ("PASS", "3NT"), (10, 12)),
            (("PASS", "2D", "PASS", "3C", "PASS"), ("PASS", "3NT", "5C"), (0, 11)),
            (("PASS", "2D", "PASS", "2NT", "PASS"), ("PASS", "3NT", "3C", "5C"), (11, 13)),
        ):
            with self.subTest(tail=tail):
                    auction = tuple(
                        AuctionEntry(seat, PassCall.PASS if call == "PASS" else bid(call))
                        for index, call in enumerate(("1D", "2C", *tail))
                        for seat in (tuple(Seat)[index % 4],)
                    )
                    seat = auction[-1].seat.next
                    last_bid = auction[-2]
                    self.assertIsInstance(last_bid.call, Bid)
                    assert isinstance(last_bid.call, Bid)
                    seen = []

                    def evaluate(calls: Sequence[Call], hcp_range: tuple[int, int]) -> Call:
                        seen.append((tuple(map(str, calls)), hcp_range))
                        return calls[-1]

                    context = replace(
                        respond("1D", "2C", 12, (3, 2, 3, 5)),
                        auction=auction,
                        seat=seat,
                        legal_calls=_legal_calls(last_bid.call, last_bid.seat, 1, seat),
                        opposite_hcp_simulation_evaluator=evaluate,
                    )
                    self.assertEqual(str(self.system.choose_call(context)), candidates[-1])
                    self.assertEqual(seen, [(candidates, strength)])

    def test_interference_widens_raise_or_switches_to_simulation(self) -> None:
        for overcall, response, hcp, shape, expected, candidates in (
            ("2C", "2D", 10, (3, 3, 3, 4), "3C", None),
            ("2C", "2D", 12, (3, 3, 3, 4), "5C", ("3NT", "5C")),
            ("2C", "3C", 12, (5, 3, 2, 3), "4S", ("PASS", "5C", "4S")),
            ("2C", "3S", 12, (5, 3, 2, 3), "5C", ("PASS", "5C")),
            ("2C", "5C", 12, (5, 3, 2, 3), "PASS", ("PASS",)),
        ):
            with self.subTest(overcall=overcall, response=response, hcp=hcp):
                    seen = []

                    def evaluate(calls: Sequence[Call]) -> Call:
                        seen.append(tuple(map(str, calls)))
                        return calls[-1]

                    context = respond("1D", overcall, hcp, shape, responder_call=bid(response))
                    decision = self.system.choose_call(replace(context, simulation_evaluator=evaluate))
                    self.assertEqual(str(decision), expected)
                    self.assertEqual(seen, [candidates] if candidates else [])

    def test_overcaller_rebids_after_strong_cue(self) -> None:
        for hcp, stopper, opener_call, expected in (
            (10, "A", PassCall.PASS, "3C"),
            (11, "A", PassCall.PASS, "2NT"),
            (11, "", PassCall.PASS, "3C"),
            (13, "A", PassCall.PASS, "2NT"),
            (13, "", PassCall.PASS, "5C"),
            (14, "A", PassCall.PASS, "5C"),
            (11, "A", bid("2NT"), "3C"),
            (11, "A", bid("3C"), "PASS"),
        ):
            with self.subTest(hcp=hcp, stopper=stopper, opener_call=opener_call):
                    context = respond("1D", "2C", hcp, (2, 3, 3, 5), diamond_honors=stopper)
                    last_bid, bidder = (
                        (opener_call, Seat.NORTH) if isinstance(opener_call, Bid)
                        else (bid("2D"), Seat.WEST)
                    )

                    def evaluate(calls: Sequence[Call]) -> Call:
                        self.assertEqual(tuple(map(str, calls)), ("3NT", "5C"))
                        return calls[-1]

                    context = replace(
                        context,
                        auction=(*context.auction, AuctionEntry(Seat.WEST, bid("2D")),
                                 AuctionEntry(Seat.NORTH, opener_call)),
                        seat=Seat.EAST,
                        legal_calls=_legal_calls(last_bid, bidder, 1, Seat.EAST),
                        simulation_evaluator=evaluate,
                    )
                    self.assertEqual(str(self.system.choose_call(context)), expected)

class AdvancingAfterOneSpadeTwoHeartsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def test_raises_have_priority_and_natural_minors_show_game_values(self) -> None:
        for response, hcp, shape, expected in (
            (PassCall.PASS, 12, (2, 3, 2, 6), "2S"),
            (DoubleCall.DOUBLE, 12, (2, 4, 2, 5), "2NT"),
            (bid("2S"), 10, (2, 3, 2, 6), "2NT"),
            (bid("2S"), 6, (2, 3, 2, 6), "3H"),
            (PassCall.PASS, 9, (2, 4, 2, 5), "3H"),
            (PassCall.PASS, 5, (2, 4, 2, 5), "PASS"),
            (PassCall.PASS, 11, (3, 2, 2, 6), "PASS"),
            (PassCall.PASS, 12, (3, 2, 3, 5), "3C"),
            (bid("3C"), 12, (2, 2, 5, 4), "3D"),
            (bid("3D"), 12, (2, 2, 6, 3), "3NT"),
            (bid("3C"), 12, (3, 2, 4, 4), "3NT"),
        ):
            with self.subTest(response=response, hcp=hcp, shape=shape):
                        context = respond("1S", "2H", hcp, shape, responder_call=response)
                        self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_contested_fit_compares_partscore_even_when_blocked(self) -> None:
        for response, winner, expected in (
            ("2NT", "3H", "3H"), ("3D", "4H", "3S"),
            ("3H", "3H", "PASS"), ("3H", "4H", "3S"),
            ("3S", "3H", "PASS"), ("3S", "4H", "4H"),
            ("4D", "4H", "4H"), ("4H", None, "PASS"),
        ):
            with self.subTest(response=response, winner=winner):
                        seen = []

                        def evaluate(calls: Sequence[Call]) -> Call:
                            seen.append(tuple(map(str, calls)))
                            assert winner is not None
                            return bid(winner)

                        context = respond("1S", "2H", 8, (3, 3, 4, 3), responder_call=bid(response))
                        self.assertEqual(str(self.system.choose_call(replace(
                            context, simulation_evaluator=evaluate,
                            hypothetical_contract_evaluator=evaluate,
                        ))), expected)
                        self.assertEqual(seen, [("3H", "4H")] if winner else [])

    def test_artificial_three_spades_establishes_game_force_and_heart_fit(self) -> None:
        context = respond("1S", "2H", 11, (2, 5, 3, 3), responder_call=bid("3D"))
        context = replace(
            context,
            auction=(*context.auction, AuctionEntry(Seat.WEST, bid("3S")),
                             AuctionEntry(Seat.NORTH, PassCall.PASS)),
            seat=Seat.EAST,
            legal_calls=_legal_calls(bid("3S"), Seat.WEST, 1, Seat.EAST),
        )
        public = _context_with_public_signals(context, self.system.modules)
        self.assertIs(public.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIs(public.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_ESTABLISHED)

    def test_overcaller_compares_three_and_four_hearts_after_each_strong_raise(self) -> None:
        for response, advance, hcp, winner in (
            (PassCall.PASS, "2S", 9, "3H"),
            (DoubleCall.DOUBLE, "2NT", 14, "4H"),
            (bid("2S"), "2NT", 11, "4H"),
        ):
            with self.subTest(response=response, advance=advance):
                        context = respond("1S", "2H", hcp, (2, 5, 3, 3), responder_call=response)
                        chosen_advance = bid(advance)

                        def evaluate(calls: Sequence[Call]) -> Call:
                            self.assertEqual(tuple(map(str, calls)), ("3H", "4H"))
                            return bid(winner)

                        self.assertEqual(self.system.choose_call(replace(
                            context,
                            auction=(*context.auction, AuctionEntry(Seat.WEST, chosen_advance),
                                     AuctionEntry(Seat.NORTH, PassCall.PASS)),
                            seat=Seat.EAST,
                            legal_calls=_legal_calls(chosen_advance, Seat.WEST, 1, Seat.EAST),
                            simulation_evaluator=evaluate,
                        )), bid(winner))

        for opening, hcp, shape, expected in (
            ("1D", 8, (5, 2, 2, 4), "2S"),
            ("1D", 7, (5, 2, 2, 4), "3C"),
            ("1D", 8, (4, 3, 2, 4), "3C"),
            ("1S", 10, (5, 2, 2, 4), "2S"),
        ):
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                    self.assertEqual(str(self.system.choose_call(respond(opening, "2C", hcp, shape))), expected)
