import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, Vulnerability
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
from bridge_sim.model_assistant import _auction_state
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    BiddingModule,
    CompositeBiddingSystem,
    DealerCallCondition,
    DecisionContext,
    PrivateFitState,
    PublicFitState,
    PublicAuctionSignal,
    SuitFitAssessment,
    SuitLengthRange,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems" / "modules" / "2-1-gf.toml"
SCHULER_PATH = ROOT / "systems" / "modules" / "schuler-shift.toml"
SYSTEM_PATH = ROOT / "systems" / "standard-2-1-gf.toml"
LEGAL_CALLS = frozenset(
    {
        PassCall.PASS,
        DoubleCall.DOUBLE,
        *(
            Bid(level, denomination)
            for level in range(1, 8)
            for denomination in Denomination
        ),
    }
)


def _context(
    calls: tuple[Call, ...],
    hand: HandProfile | None = None,
) -> DecisionContext:
    seat = Seat.NORTH
    auction: list[AuctionEntry] = []
    for call in calls:
        auction.append(AuctionEntry(seat, call))
        seat = seat.next
    return DecisionContext(
        hand=hand or HandProfile(10, (4, 3, 3, 3)),
        auction=tuple(auction),
        legal_calls=LEGAL_CALLS,
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def _bid(value: str) -> Bid:
    denomination = next(
        denomination
        for denomination in Denomination
        if denomination.value == value[1:]
    )
    return Bid(int(value[0]), denomination)


class GenericGameForceDescriptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml")
        self.prefix = (_bid("1C"), PassCall.PASS, _bid("2NT"), PassCall.PASS)

    def context(self, calls: tuple[Call, ...], shape: tuple[int, int, int, int]) -> DecisionContext:
        context = _context(calls, HandProfile(14, shape))
        legal_calls, _ = _auction_state(context.auction, context.dealer, context.seat)
        return replace(context, legal_calls=legal_calls, auction_strength=AuctionStrength.GAME_FORCING)

    def test_cheapest_description_uses_unbid_suit_or_adds_to_previous_minimum(self) -> None:
        clubs, diamonds = Denomination.CLUBS, Denomination.DIAMONDS
        for shape, expected in (((1, 2, 4, 6), "3C"), ((1, 3, 4, 5), "3D"), ((2, 3, 3, 5), "3NT")):
            with self.subTest(shape=shape):
                context = self.context(self.prefix, shape)
                announced = {**context.own_suit_lengths, clubs: SuitLengthRange(5)}
                context = replace(
                    context, announced_suit_lengths=announced,
                    own_suit_lengths={**announced, diamonds: SuitLengthRange(0, 8)},
                )
                decision = self.module.choose(context)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)
        condition = self.module.dealer_call_condition(replace(
            context, auction_strength=AuctionStrength.GAME_FORCING,
        ), _bid("3D"))
        self.assertTrue(condition.selects_call)
        self.assertIn("diamonds(north) >= 4", " ".join(condition.expressions))
        self.assertIn("!((", " ".join(condition.expressions))
        self.assertIn("clubs(north) >= 6", " ".join(condition.expressions))

    def test_max_only_description_publishes_exact_length(self) -> None:
        clubs = Denomination.CLUBS
        cap = PublicAuctionSignal(
            (), _bid("1C"), None, None, None, None, False,
            on_opening=True, suit_lengths=((clubs, None, 3),),
        )
        fixture = BiddingModule("cap", "1", "Club cap", (), public_signals=(cap,))
        system = CompositeBiddingSystem("gf-test", "1", "GF test", (fixture, self.module), PassCall.PASS)
        context = self.context(self.prefix, (3, 3, 4, 3))
        self.assertEqual(system.choose_call(context), _bid("3C"))
        condition = system.dealer_call_condition(context, _bid("3C"))
        self.assertTrue(condition.selects_call)
        self.assertIn("clubs(north) == 3", " ".join(condition.expressions))
        partner = self.context(self.prefix + (_bid("3C"), PassCall.PASS), (3, 3, 3, 4))
        public = _context_with_public_signals(partner, system.modules)
        self.assertEqual(public.fit_states[clubs].partner_length, SuitLengthRange(3, 3))

    def test_enemy_suits_and_calls_past_three_notrump_are_not_descriptive(self) -> None:
        for calls, expected in (
            ((_bid("1C"), _bid("1H"), _bid("2NT"), PassCall.PASS), "3NT"),
            ((_bid("1C"), PassCall.PASS, _bid("2NT"), _bid("3S")), "3NT"),
        ):
            with self.subTest(calls=calls):
                context = self.context(calls, (1, 6, 3, 3))
                decision = self.module.choose(context)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_penalty_simulation_takes_priority_over_description(self) -> None:
        calls = (_bid("1C"), PassCall.PASS, _bid("2NT"), _bid("3D"), DoubleCall.DOUBLE, PassCall.PASS)
        context = self.context(calls, (1, 6, 3, 3))

        def simulate(candidates: Sequence[Call]) -> Call:
            self.assertIn(PassCall.PASS, candidates)
            self.assertIn(_bid("3NT"), candidates)
            return PassCall.PASS

        decision = self.module.choose(replace(context, simulation_evaluator=simulate))
        assert decision is not None
        self.assertIs(decision.call, PassCall.PASS)


class SchulerShiftTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_module(SCHULER_PATH)
        self.system = load_system(SYSTEM_PATH)

    def test_stop_after_major_fit_must_be_boolean(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "schuler-shift.toml"
            path.write_text(
                SCHULER_PATH.read_text(encoding="utf-8").replace(
                    "stop_after_major_fit = true",
                    'stop_after_major_fit = "true"',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "stop_after_major_fit must be a boolean"):
                load_module(path)

    def test_all_two_over_one_auctions_use_major_rebid_and_two_notrump(self) -> None:
        for opening, response in (
            ("1H", "2C"), ("1H", "2D"),
            ("1S", "2C"), ("1S", "2D"), ("1S", "2H"),
        ):
            for hcp, major_length, expected in (
                (14, 5, "2" + opening[1:]),
                (18, 5, "2" + opening[1:]),
                (14, 6, "2NT"),
            ):
                shape = (
                    (2, major_length, 3, 8 - major_length)
                    if opening == "1H"
                    else (major_length, 2, 3, 8 - major_length)
                )
                with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                    context = _context(
                        (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS),
                        HandProfile(hcp, shape),
                    )
                    decision = self.module.choose(context)
                    self.assertIsNotNone(decision)
                    self.assertEqual(str(decision.call), expected)
                    self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_cheapest_eligible_bid_and_minor_raise(self) -> None:
        cases = (
            ("1S", "2C", 16, (5, 4, 4, 0), "2D"),
            ("1S", "2C", 16, (6, 2, 4, 1), "2D"),
            ("1S", "2C", 16, (6, 4, 2, 1), "2H"),
            ("1H", "2C", 14, (4, 5, 2, 2), "2S"),
            ("1S", "2D", 14, (6, 1, 2, 4), "2NT"),
            ("1S", "2D", 15, (6, 1, 2, 4), "2NT"),
            ("1S", "2C", 15, (5, 1, 3, 4), "3C"),
            ("1H", "2D", 15, (1, 5, 4, 3), "3D"),
            ("1S", "2H", 15, (5, 0, 4, 4), "3C"),
            ("1H", "2D", 15, (0, 5, 4, 4), "3C"),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), expected)
                self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_major_rebid_and_minor_strength_boundaries(self) -> None:
        cases = (
            ("1S", "2D", 14, (5, 1, 4, 3), "2S"),
            ("1S", "2D", 15, (5, 1, 4, 3), "3D"),
            ("1H", "2D", 14, (1, 5, 4, 3), "2H"),
            ("1H", "2D", 15, (1, 5, 4, 3), "3D"),
            ("1S", "2H", 15, (5, 1, 3, 4), "3C"),
            ("1S", "2H", 14, (4, 1, 4, 4), None),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_not_used_for_passed_responder_or_other_auctions(self) -> None:
        hand = HandProfile(14, (5, 2, 3, 3))
        cases = (
            (PassCall.PASS, PassCall.PASS, _bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS),
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS),
            (_bid("1S"), PassCall.PASS, _bid("1NT"), PassCall.PASS),
            (_bid("1S"), DoubleCall.DOUBLE, _bid("2C"), PassCall.PASS),
            (_bid("1S"), PassCall.PASS, _bid("2C"), _bid("2D")),
        )
        for calls in cases:
            with self.subTest(calls=calls):
                self.assertIsNone(self.module.choose(_context(calls, hand)))

    def test_two_notrump_advertises_six_card_major(self) -> None:
        for opening, response, major in (
            ("1H", "2D", Denomination.HEARTS),
            ("1S", "2C", Denomination.SPADES),
        ):
            with self.subTest(opening=opening):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS,
                     _bid("2NT"), PassCall.PASS)
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(state.fit_states[major].partner_length.minimum, 6)

    def test_responder_second_bid_priorities(self) -> None:
        cases = (
            # A known major fit takes priority; the cheapest wins with both.
            ("1S", "2C", "2H", (3, 4, 2, 4), "2S"),
            ("1H", "2C", "2S", (4, 3, 2, 4), "3H"),
            ("1S", "2C", "2H", (2, 4, 2, 5), "3H"),
            ("1S", "2C", "2NT", (2, 3, 3, 5), "3S"),
            # New suits and six-card rebids precede NT outside the exception.
            ("1S", "2C", "2D", (2, 4, 2, 5), "2H"),
            ("1S", "2C", "2S", (2, 2, 4, 5), "3D"),
            ("1S", "2C", "2S", (2, 2, 3, 6), "3C"),
            ("1S", "2C", "2S", (2, 3, 3, 5), "2NT"),
            ("1S", "2C", "3C", (1, 3, 4, 5), "3D"),
            # After a six-card major rebid, 3D promises five clubs.
            ("1S", "2C", "2NT", (1, 4, 4, 4), "3NT"),
            ("1H", "2C", "2NT", (4, 1, 4, 4), "3NT"),
            ("1S", "2C", "2NT", (1, 3, 4, 5), "3D"),
            ("1H", "2C", "2NT", (3, 1, 4, 5), "3D"),
            ("1S", "2C", "2NT", (1, 3, 5, 4), "3NT"),
            ("1H", "2C", "2NT", (3, 1, 5, 4), "3NT"),
            ("1S", "2C", "2NT", (1, 4, 3, 5), "3H"),
            ("1H", "2C", "2NT", (4, 1, 3, 5), "3S"),
            ("1S", "2C", "2NT", (2, 2, 4, 5), "3S"),
            ("1H", "2C", "2NT", (2, 2, 4, 5), "3H"),
            ("1S", "2C", "2NT", (1, 2, 4, 6), "3C"),
            ("1H", "2C", "2NT", (2, 1, 4, 6), "3C"),
            # The fourth-suit exception, including both six-card orderings.
            ("1S", "2C", "2H", (1, 3, 4, 5), "2NT"),
            ("1S", "2D", "2H", (1, 2, 5, 5), "2NT"),
            ("1S", "2C", "2H", (1, 2, 4, 6), "3C"),
            ("1S", "2D", "2H", (2, 1, 6, 4), "3D"),
            ("1S", "2H", "3D", (1, 5, 3, 4), "3NT"),
            # A cheaper fourth suit still wins over NT and a rebid.
            ("1S", "2C", "2D", (1, 4, 2, 6), "2H"),
        )
        for opening, response, rebid, shape, expected in cases:
            with self.subTest(opening=opening, response=response, rebid=rebid, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS,
                     _bid(rebid), PassCall.PASS),
                    HandProfile(15, shape),
                )
                self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_three_diamonds_after_two_notrump_promises_clubs(self) -> None:
        for opening in ("1H", "1S"):
            with self.subTest(opening=opening):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid("2C"), PassCall.PASS,
                     _bid("2NT"), PassCall.PASS, _bid("3D"), PassCall.PASS),
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(
                    state.fit_states[Denomination.CLUBS].partner_length.minimum, 5
                )
                self.assertEqual(
                    state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 4
                )

    def test_responder_major_fit_bids_are_public(self) -> None:
        for opening, response, rebid, fit_bid, major in (
            ("1S", "2C", "2D", "2S", Denomination.SPADES),
            ("1S", "2C", "2H", "3H", Denomination.HEARTS),
            ("1H", "2C", "2S", "3S", Denomination.SPADES),
            ("1H", "2D", "2NT", "3H", Denomination.HEARTS),
        ):
            with self.subTest(opening=opening, rebid=rebid, fit_bid=fit_bid):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS,
                     _bid(rebid), PassCall.PASS, _bid(fit_bid), PassCall.PASS),
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(state.fit_states[major].public, PublicFitState.FIT_ESTABLISHED)

    def test_new_major_does_not_invent_a_fit(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS),
        )
        state = _context_with_public_signals(context, self.system.modules)
        self.assertEqual(state.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_UNKNOWN)
        self.assertEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, 4)

    def test_confirmed_second_major_fit_uses_default_continuation(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2H"), PassCall.PASS, _bid("3H"), PassCall.PASS),
            HandProfile(15, (5, 4, 1, 3)),
        )
        state = _context_with_public_signals(context, self.system.modules)
        self.assertIsNone(self.module.choose(state))
        self.assertEqual(str(self.system.choose_call(context)), "4H")

    def test_confirmed_opening_major_fit_uses_default_continuation(self) -> None:
        for opening, response, rebid, fit_bid, hand, expected in (
            ("1H", "2D", "2S", "3H", HandProfile(12, (5, 6, 2, 0)), "3S"),
            ("1H", "2D", "2NT", "3H", HandProfile(14, (1, 7, 4, 1)), "4H"),
            ("1S", "2C", "2D", "2S", HandProfile(14, (5, 1, 4, 3)), "4S"),
        ):
            with self.subTest(opening=opening, rebid=rebid):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS,
                     _bid(rebid), PassCall.PASS, _bid(fit_bid), PassCall.PASS),
                    hand,
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertIsNone(self.module.choose(state))
                self.assertEqual(
                    self.module.dealer_call_condition(state, _bid(expected)),
                    DealerCallCondition(),
                )
                self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_confirmed_minor_fit_does_not_stop_schuler_shift(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2D"), PassCall.PASS,
             _bid("2S"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
            HandProfile(14, (5, 2, 2, 4)),
        )
        context = replace(
            context,
            fit_states={
                **context.fit_states,
                Denomination.CLUBS: SuitFitAssessment(
                    public=PublicFitState.FIT_ESTABLISHED
                ),
            },
        )
        state = _context_with_public_signals(context, self.system.modules)
        decision = self.module.choose(state)
        self.assertEqual(None if decision is None else str(decision.call), "3C")
        self.assertEqual(str(self.system.choose_call(context)), "3C")

    def test_schuler_shift_does_not_infer_lengths_after_major_fit(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2H"), PassCall.PASS, _bid("3H"), PassCall.PASS,
             _bid("4C"), PassCall.PASS),
        )
        state = _context_with_public_signals(context, self.system.modules)
        self.assertEqual(
            state.fit_states[Denomination.HEARTS].public,
            PublicFitState.FIT_ESTABLISHED,
        )
        self.assertEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 0)

    def test_opener_third_bid_priorities(self) -> None:
        cases = (
            # A privately known major fit is shown first.
            ("1S", "2C", "2D", "2H", 15, (5, 4, 4, 0), "3H"),
            ("1S", "2H", "2NT", "3C", 15, (8, 3, 2, 0), "3H"),
            # Extra length in an already bid major precedes other actions.
            ("1S", "2C", "2D", "2H", 15, (6, 3, 4, 0), "2S"),
            ("1S", "2C", "2NT", "3C", 15, (7, 2, 1, 3), "3S"),
            ("1S", "2C", "2NT", "3C", 15, (6, 2, 2, 3), "4C"),
            # A new suit below 3NT, then support, then NT.
            ("1S", "2D", "2S", "2NT", 14, (5, 2, 2, 4), "3C"),
            ("1S", "2D", "2S", "2NT", 14, (5, 2, 3, 3), "3D"),
            ("1S", "2D", "2S", "2NT", 14, (5, 3, 2, 3), "3NT"),
            # A confirmed major fit leaves the auction to the default continuation.
            ("1S", "2C", "2H", "3H", 15, (6, 4, 1, 2), "3S"),
            # Four-card support is also eligible.
            ("1S", "2C", "3C", "3D", 15, (5, 1, 3, 4), "4C"),
            # A new suit at 4C is not below 3NT.
            ("1S", "2D", "2H", "3D", 15, (5, 4, 0, 4), "3NT"),
        )
        for opening, response, rebid, second, hcp, shape, expected in cases:
            with self.subTest(opening=opening, rebid=rebid, second=second, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS,
                     _bid(rebid), PassCall.PASS, _bid(second), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_extra_length_on_later_turns(self) -> None:
        prefix = (
            _bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
            _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS,
        )
        cases = (
            (prefix, (5, 3, 5, 0), "3D"),
            (prefix, (5, 3, 4, 1), "2NT"),
            (prefix, (5, 4, 4, 0), "3H"),
            (prefix, (6, 2, 5, 0), "2S"),
            (prefix + (_bid("2NT"), PassCall.PASS), (1, 5, 1, 6), "3H"),
            (prefix + (_bid("3D"), PassCall.PASS), (1, 5, 1, 6), "3H"),
            (prefix + (_bid("2NT"), PassCall.PASS), (1, 4, 2, 6), "3NT"),
            ((_bid("1H"), PassCall.PASS, _bid("2C"), PassCall.PASS,
              _bid("2D"), PassCall.PASS, _bid("2S"), PassCall.PASS),
             (3, 5, 5, 0), "3D"),
            ((_bid("1H"), PassCall.PASS, _bid("2C"), PassCall.PASS,
              _bid("3D"), PassCall.PASS, _bid("3S"), PassCall.PASS),
             (1, 6, 5, 1), "3NT"),
        )
        for calls, shape, expected in cases:
            with self.subTest(calls=calls, shape=shape):
                self.assertEqual(
                    str(self.system.choose_call(_context(calls, HandProfile(15, shape)))),
                    expected,
                )

    def test_extra_length_rebid_is_public(self) -> None:
        calls = (
            _bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
            _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS,
            _bid("3D"), PassCall.PASS, _bid("3H"), PassCall.PASS,
        )
        state = _context_with_public_signals(
            self._with_actual_legal_calls(_context(calls)), self.system.modules,
        )
        self.assertEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, 5)

        responder = self._with_actual_legal_calls(
            _context(calls[:10], HandProfile(15, (1, 5, 1, 6)))
        )
        responder_state = _context_with_public_signals(responder, self.system.modules)
        self.assertEqual(
            responder_state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 5
        )
        self.assertEqual(str(self.system.choose_call(responder)), "3H")

    def test_extra_length_dealer_conditions(self) -> None:
        context = self._with_actual_legal_calls(_context((
            _bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
            _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS,
        )))
        condition = self.system.dealer_call_condition(context, _bid("3D"))
        self.assertTrue(condition.selects_call)
        expression = " ".join(condition.expressions)
        self.assertIn("diamonds(north) >= 5", expression)
        self.assertIn("spades(north) >= 6", expression)

        responder = self._with_actual_legal_calls(_context(
            tuple(entry.call for entry in context.auction)
            + (_bid("3D"), PassCall.PASS)
        ))
        condition = self.system.dealer_call_condition(responder, _bid("3H"))
        self.assertTrue(condition.selects_call)
        self.assertIn("hearts(south) >= 5", " ".join(condition.expressions))

    @staticmethod
    def _with_actual_legal_calls(context: DecisionContext) -> DecisionContext:
        legal_calls, _ = _auction_state(context.auction, context.dealer, context.seat)
        return replace(context, legal_calls=legal_calls)

    def test_opener_third_bid_confirms_fit_only_when_guaranteed(self) -> None:
        auction = (
            _bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
            _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS,
        )
        context = _context(auction, HandProfile(15, (5, 4, 4, 0)))
        self.assertEqual(str(self.system.choose_call(context)), "3H")
        state = _context_with_public_signals(
            _context(auction + (_bid("3H"), PassCall.PASS)),
            self.system.modules,
        )
        self.assertEqual(
            state.fit_states[Denomination.HEARTS].public,
            PublicFitState.FIT_ESTABLISHED,
        )

        ambiguous = (
            _bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
            _bid("2NT"), PassCall.PASS, _bid("3C"), PassCall.PASS,
        )
        for spades, shape in ((7, (7, 2, 1, 3)), (8, (8, 1, 1, 3))):
            with self.subTest(spades=spades):
                context = _context(ambiguous, HandProfile(15, shape))
                self.assertEqual(str(self.system.choose_call(context)), "3S")
        state = _context_with_public_signals(
            _context(ambiguous + (_bid("3S"), PassCall.PASS)),
            self.system.modules,
        )
        self.assertEqual(
            state.fit_states[Denomination.SPADES].public,
            PublicFitState.FIT_UNKNOWN,
        )

    def test_opener_third_bid_leaves_game_reached_to_existing_continuation(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2D"), PassCall.PASS,
             _bid("2S"), PassCall.PASS, _bid("3NT"), PassCall.PASS),
            HandProfile(14, (5, 2, 3, 3)),
        )
        self.assertIsNone(self.module.choose(context))
        self.assertEqual(self.system.choose_call(context), PassCall.PASS)

    def test_opener_third_bid_after_an_opponent_passed_before_opening(self) -> None:
        context = _context(
            (PassCall.PASS, _bid("1S"), PassCall.PASS, _bid("2C"),
             PassCall.PASS, _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS),
            HandProfile(15, (5, 4, 4, 0)),
        )
        self.assertEqual(str(self.system.choose_call(context)), "3H")

    def test_opener_third_bid_dealer_conditions_preserve_priority(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2D"), PassCall.PASS,
             _bid("2S"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
        )
        condition = self.system.dealer_call_condition(context, _bid("3C"))
        self.assertTrue(condition.selects_call)
        expression = " ".join(condition.expressions)
        self.assertIn("clubs(north) >= 4", expression)
        self.assertIn("spades(north) >= 8", expression)

    def test_opener_third_bid_excludes_passed_and_competitive_auctions(self) -> None:
        hand = HandProfile(15, (5, 4, 4, 0))
        cases = (
            (PassCall.PASS, PassCall.PASS, _bid("1S"), PassCall.PASS,
             _bid("2C"), PassCall.PASS, _bid("2D"), PassCall.PASS,
             _bid("2H"), PassCall.PASS),
            (_bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS, _bid("2H"), DoubleCall.DOUBLE),
        )
        for calls in cases:
            with self.subTest(calls=calls):
                self.assertIsNone(self.module.choose(_context(calls, hand)))

    def test_responder_second_bid_excludes_passed_and_competitive_auctions(self) -> None:
        hand = HandProfile(15, (2, 2, 4, 5))
        cases = (
            (PassCall.PASS, PassCall.PASS, _bid("1S"), PassCall.PASS,
             _bid("2C"), PassCall.PASS, _bid("2S"), PassCall.PASS),
            (_bid("1S"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2S"), DoubleCall.DOUBLE),
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS),
            (_bid("1S"), PassCall.PASS, _bid("2NT"), PassCall.PASS,
             _bid("3C"), PassCall.PASS),
        )
        for calls in cases:
            with self.subTest(calls=calls):
                self.assertIsNone(self.module.choose(_context(calls, hand)))

    def test_responder_dealer_conditions_capture_priority(self) -> None:
        context = _context(
            (_bid("1S"), PassCall.PASS, _bid("2D"), PassCall.PASS,
             _bid("2H"), PassCall.PASS),
        )
        condition = self.module.dealer_call_condition(context, _bid("2NT"))
        self.assertTrue(condition.selects_call)
        expression = " ".join(condition.expressions)
        self.assertIn("diamonds(south) >= 5", expression)
        self.assertIn("clubs(south) >= 4", expression)
        self.assertIn("diamonds(south) >= 6", expression)


class OneDiamondTwoClubsContinuationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_module(MODULE_PATH)
        self.system = load_system(SYSTEM_PATH)

    def test_passed_responder_minimum_opener_and_signoff(self) -> None:
        prefix = (
            PassCall.PASS, PassCall.PASS, _bid("1D"), PassCall.PASS,
            _bid("2C"), PassCall.PASS,
        )
        for system_path in (SYSTEM_PATH, ROOT / "systems" / "dutch-doubleton.toml"):
            system = load_system(system_path)
            for hcp, shape in ((10, (2, 2, 5, 4)), (13, (2, 2, 5, 4))):
                with self.subTest(system=system_path.name, hcp=hcp):
                    context = _context(prefix, HandProfile(hcp, shape))
                    decision = self.module.choose(context)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(decision.call, PassCall.PASS)
                    self.assertEqual(system.choose_call(context), PassCall.PASS)
            for hcp, diamonds in ((10, 6), (13, 6), (13, 7)):
                for selected in (PassCall.PASS, _bid("2D")):
                    with self.subTest(system=system_path.name, hcp=hcp, diamonds=diamonds, selected=selected):
                        seen: list[tuple[Call, ...]] = []

                        def evaluate(candidates: Sequence[Call]) -> Call:
                            seen.append(tuple(candidates))
                            return selected

                        hand = HandProfile(hcp, (2, 2, diamonds, 9 - diamonds))
                        context = replace(_context(prefix, hand), simulation_evaluator=evaluate)
                        self.assertEqual(system.choose_call(context), selected)
                        self.assertEqual(seen, [(PassCall.PASS, _bid("2D"))])

            responder = _context(
                prefix + (_bid("2D"), PassCall.PASS),
                HandProfile(10, (2, 2, 3, 6)),
            )
            state = _context_with_public_signals(responder, system.modules, system.fallback)
            self.assertEqual(state.partner_hcp_range, (7, 13))
            self.assertEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 6)
            self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
            for selected in (PassCall.PASS, _bid("3C")):
                with self.subTest(system=system_path.name, responder=selected):
                    seen_with_hcp: list[tuple[tuple[Call, ...], tuple[int, int]]] = []

                    def evaluate_responder(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
                        seen_with_hcp.append((tuple(candidates), hcp))
                        return selected

                    self.assertEqual(system.choose_call(replace(
                        responder, opposite_hcp_simulation_evaluator=evaluate_responder,
                    )), selected)
                    self.assertEqual(seen_with_hcp, [((PassCall.PASS, _bid("3C")), (0, 13))])
            opener = _context(
                prefix + (_bid("2D"), PassCall.PASS, _bid("3C"), PassCall.PASS),
                HandProfile(13, (2, 2, 7, 2)),
            )
            decision = self.module.choose(opener)
            self.assertIsNotNone(decision)
            assert decision is not None
            self.assertEqual(decision.call, PassCall.PASS)
            self.assertEqual(system.choose_call(opener), PassCall.PASS)

    def test_passed_responder_strong_opener_activates_generic_game_force(self) -> None:
        prefix = (
            PassCall.PASS, PassCall.PASS, _bid("1D"), PassCall.PASS,
            _bid("2C"), PassCall.PASS,
        )
        cases = (
            ((4, 4, 5, 0), "2H"),
            ((4, 2, 6, 1), "2S"),
            ((2, 3, 5, 3), "2NT"),
            ((2, 2, 6, 3), "3C"),
            ((3, 3, 7, 0), "3D"),
        )
        for system_path in (SYSTEM_PATH, ROOT / "systems" / "dutch-doubleton.toml"):
            system = load_system(system_path)
            generic = next(module for module in system.modules if module.module_id == "jump-to-game-in-GF")
            for shape, call in cases:
                for hcp in (14, 18):
                    with self.subTest(system=system_path.name, shape=shape, hcp=hcp):
                        opener = _context(prefix, HandProfile(hcp, shape))
                        self.assertEqual(str(system.choose_call(opener)), call)
                        responder = _context(
                            prefix + (_bid(call), PassCall.PASS),
                            HandProfile(10, (2, 2, 3, 6)),
                        )
                        legal_calls, _ = _auction_state(
                            responder.auction, responder.dealer, responder.seat,
                        )
                        responder = replace(
                            responder, legal_calls=legal_calls,
                            simulation_evaluator=lambda options: options[-1],
                        )
                        state = _context_with_public_signals(
                            responder, system.modules, system.fallback,
                        )
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                        self.assertIsNotNone(state.partner_hcp_range)
                        assert state.partner_hcp_range is not None
                        self.assertEqual(state.partner_hcp_range[0], 14)
                        if call == "3C":
                            self.assertEqual(
                                state.fit_states[Denomination.CLUBS].public,
                                PublicFitState.FIT_ESTABLISHED,
                            )
                        decision = generic.choose(state)
                        self.assertIsNotNone(decision)
                        assert decision is not None
                        self.assertEqual(system.choose_call(responder), decision.call)

    def test_passed_responder_two_diamond_dealer_constraints(self) -> None:
        opener = _context((
            PassCall.PASS, PassCall.PASS, _bid("1D"), PassCall.PASS,
            _bid("2C"), PassCall.PASS,
        ))
        for call, cards, accepted in (
            ("2D", "S2, HK3, DAKQ987, CJ987", True),
            ("2D", "S2, HA3, DAKQ987, CJ987", False),
            ("2D", "S2, HK3, DAKQ98, CJ9876", False),
            ("PASS", "S2, HK3, DAKQ987, CJ987", True),
            ("PASS", "S2, HA3, DAKQ987, CJ987", False),
            ("PASS", "S2, HK3, DAKQ98, CJ9876", True),
        ):
            with self.subTest(call=call, cards=cards), TemporaryDirectory() as directory:
                observed = PassCall.PASS if call == "PASS" else _bid(call)
                condition = self.system.dealer_call_condition(opener, observed)
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "opener.dealer"
                path.write_text(script, encoding="utf-8")
                if accepted:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_responder_simulation_dealer_script_constrains_opener(self) -> None:
        responder = _context(
            (PassCall.PASS, PassCall.PASS, _bid("1D"), PassCall.PASS,
             _bid("2C"), PassCall.PASS, _bid("2D"), PassCall.PASS),
            HandProfile(10, (2, 2, 3, 6)),
        )
        script = generate_dealer_script(
            perspective=responder.seat,
            hand=CardHand(("K2", "J2", "J32", "AJ8765")),
            auction=responder.auction,
            partner_system=self.system,
            opponent_system=self.system,
            dealer=responder.dealer,
            vulnerability=Vulnerability.NONE,
            produce=1,
            generate=1000,
            unconstrained_entries=(1, 3, 5, 7),
            opposite_hcp_range=(0, 13),
        )
        for cards, accepted in (
            ("S3, HA3, DAKQ987, CT943", True),
            ("S3, HA3, DAKQ987, CQT94", False),
        ):
            with self.subTest(cards=cards), TemporaryDirectory() as directory:
                path = Path(directory) / "responder.dealer"
                path.write_text(
                    script.replace("vulnerable none", f"vulnerable none\npredeal south {cards}"),
                    encoding="utf-8",
                )
                if accepted:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_opener_rebids_cheapest_qualifying_call(self) -> None:
        cases = (
            ((1, 4, 6, 2), "2D"),
            ((4, 4, 4, 1), "2H"),
            ((4, 2, 5, 2), "2S"),
            ((3, 3, 5, 2), "2NT"),
            ((2, 2, 5, 4), "3C"),
        )
        for shape, expected in cases:
            with self.subTest(shape=shape):
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS),
                    HandProfile(14, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)
                self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_responder_rebid_priorities_and_four_five_exception(self) -> None:
        cases = (
            ("2D", (4, 4, 0, 5), "2H"),
            ("2D", (1, 2, 4, 6), "3D"),
            ("2D", (1, 0, 5, 7), "3D"),
            ("2D", (2, 2, 3, 6), "3C"),
            ("2D", (2, 3, 3, 5), "3D"),
            ("2D", (3, 3, 2, 5), "2NT"),
            ("2H", (4, 4, 0, 5), "3H"),
            ("2H", (4, 2, 2, 5), "2S"),
            ("2H", (1, 2, 4, 6), "3D"),
            ("2S", (4, 4, 0, 5), "3S"),
            ("2S", (1, 2, 4, 6), "3D"),
            ("2S", (1, 4, 3, 5), "2NT"),
            ("2S", (1, 4, 2, 6), "3C"),
            ("2S", (1, 5, 2, 5), "3H"),
            ("2NT", (0, 6, 0, 7), "3H"),
            ("2NT", (6, 0, 0, 7), "3S"),
            ("2NT", (1, 2, 4, 6), "3D"),
            ("2NT", (1, 4, 2, 6), "3C"),
            ("2NT", (2, 3, 3, 5), "3D"),
            ("2NT", (2, 4, 2, 5), "3H"),
            ("2NT", (3, 3, 2, 5), "3NT"),
            ("3C", (2, 2, 3, 6), "3D"),
            ("3C", (1, 4, 2, 6), "3H"),
            ("3C", (3, 2, 2, 6), "4C"),
            ("3C", (3, 3, 2, 5), "3NT"),
        )
        for rebid, shape, expected in cases:
            with self.subTest(rebid=rebid, shape=shape):
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
                     _bid(rebid), PassCall.PASS),
                    HandProfile(12, shape),
                )
                self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_responder_club_rebid_dealer_condition_excludes_four_diamonds(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS),
        )
        condition = self.module.dealer_call_condition(context, _bid("3C"))
        self.assertTrue(condition.selects_call)
        expression = " ".join(condition.expressions)
        self.assertIn("diamonds(south) >= 4", expression)
        self.assertIn("clubs(south) >= 6", expression)

    def test_opener_third_bid_priorities_and_level_limits(self) -> None:
        cases = (
            ("2D", "2H", (1, 2, 7, 3), "3C"),
            ("2D", "2S", (1, 3, 6, 3), "3C"),
            ("2D", "2NT", (2, 2, 6, 3), "3C"),
            ("2D", "2H", (2, 1, 6, 4), "3C"),
            ("2H", "2S", (2, 4, 4, 3), "3C"),
            ("2H", "2NT", (2, 4, 4, 3), "3C"),
            ("2S", "2NT", (4, 1, 5, 3), "3C"),
            ("2D", "2H", (2, 2, 7, 2), "3D"),
            ("2D", "2H", (1, 2, 8, 2), "3D"),
            ("2D", "2S", (2, 2, 7, 2), "3D"),
            ("2D", "2NT", (2, 2, 7, 2), "3D"),
            ("2D", "3C", (1, 2, 7, 3), "3D"),
            ("2D", "2H", (2, 3, 6, 2), "2NT"),
            ("2D", "2S", (2, 3, 6, 2), "2NT"),
            ("2H", "2S", (3, 4, 4, 2), "2NT"),
            ("2D", "2NT", (2, 3, 6, 2), None),
            ("2D", "3C", (2, 3, 6, 2), None),
            ("2H", "3H", (2, 4, 4, 3), "4H"),
            ("2D", "3D", (1, 2, 7, 3), None),
        )
        for rebid, response, shape, expected in cases:
            with self.subTest(rebid=rebid, response=response, shape=shape):
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"),
                     PassCall.PASS, _bid(rebid), PassCall.PASS,
                     _bid(response), PassCall.PASS),
                    HandProfile(14, shape),
                )
                decision = self.module.choose(context)
                self.assertEqual(None if decision is None else str(decision.call), expected)
                if expected is not None:
                    self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_opener_third_bid_raises_known_major_fit_first(self) -> None:
        cases = (
            ("2D", "2H", (0, 4, 6, 3), "3H"),
            ("2D", "2H", (0, 4, 7, 2), "3H"),
            ("2D", "2H", (1, 4, 6, 2), "3H"),
            ("2D", "2S", (4, 0, 6, 3), "3S"),
            ("2D", "2S", (4, 0, 7, 2), "3S"),
            ("2H", "2S", (4, 4, 4, 1), "3S"),
            ("2H", "3H", (2, 4, 4, 3), "4H"),
            ("2S", "3S", (4, 1, 5, 3), "4S"),
            # A natural three-level major after 2NT can be only four cards.
            ("2NT", "3H", (3, 3, 5, 2), None),
            ("2NT", "3S", (3, 3, 5, 2), None),
        )
        for rebid, response, shape, expected in cases:
            with self.subTest(rebid=rebid, response=response, shape=shape):
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"),
                     PassCall.PASS, _bid(rebid), PassCall.PASS,
                     _bid(response), PassCall.PASS),
                    HandProfile(14, shape),
                )
                decision = self.module.choose(context)
                self.assertEqual(None if decision is None else str(decision.call), expected)
                if expected is not None:
                    self.assertEqual(str(self.system.choose_call(context)), expected)

    def test_opener_third_bid_major_raises_confirm_fit(self) -> None:
        cases = (
            ("2D", "2H", "3H", Denomination.HEARTS),
            ("2D", "2S", "3S", Denomination.SPADES),
            ("2H", "2S", "3S", Denomination.SPADES),
            ("2H", "3H", "4H", Denomination.HEARTS),
            ("2S", "3S", "4S", Denomination.SPADES),
        )
        for rebid, response, raise_call, major in cases:
            with self.subTest(rebid=rebid, response=response):
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"),
                     PassCall.PASS, _bid(rebid), PassCall.PASS,
                     _bid(response), PassCall.PASS, _bid(raise_call),
                     PassCall.PASS),
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(state.fit_states[major].public, PublicFitState.FIT_ESTABLISHED)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_opener_third_bid_confirms_club_fit_and_preserves_force(self) -> None:
        sequences = (
            ("2D", "2H"), ("2D", "2S"), ("2D", "2NT"),
            ("2H", "2S"), ("2H", "2NT"), ("2S", "2NT"),
        )
        for rebid, response in sequences:
            with self.subTest(rebid=rebid, response=response):
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"),
                     PassCall.PASS, _bid(rebid), PassCall.PASS,
                     _bid(response), PassCall.PASS, _bid("3C"), PassCall.PASS),
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(
                    state.fit_states[Denomination.CLUBS].public,
                    PublicFitState.FIT_ESTABLISHED,
                )
                self.assertEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 3)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_opener_third_bid_advertises_seven_diamonds(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS,
             _bid("3D"), PassCall.PASS),
        )
        state = _context_with_public_signals(context, self.system.modules)
        self.assertEqual(
            state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 7
        )
        self.assertEqual(
            state.fit_states[Denomination.CLUBS].partner_length.maximum, 2
        )
        self.assertEqual(
            state.fit_states[Denomination.CLUBS].public, PublicFitState.FIT_UNKNOWN
        )

        after_club_rebid = _context(
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS, _bid("3C"), PassCall.PASS,
             _bid("3D"), PassCall.PASS),
        )
        state = _context_with_public_signals(
            after_club_rebid, self.system.modules
        )
        self.assertEqual(
            state.fit_states[Denomination.CLUBS].partner_length.maximum, 6
        )

    def test_opener_third_bid_notrump_denies_both_suit_options(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS,
             _bid("2NT"), PassCall.PASS),
        )
        state = _context_with_public_signals(context, self.system.modules)
        self.assertEqual(
            state.fit_states[Denomination.CLUBS].partner_length.maximum, 2
        )
        self.assertEqual(
            state.fit_states[Denomination.DIAMONDS].partner_length.maximum, 6
        )

    def test_opener_third_bid_dealer_conditions_preserve_priority(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS, _bid("2H"), PassCall.PASS),
        )
        for call in ("3D", "2NT"):
            with self.subTest(call=call):
                condition = self.module.dealer_call_condition(context, _bid(call))
                self.assertTrue(condition.selects_call)
                expression = " ".join(condition.expressions)
                self.assertIn("hearts(north) >= 4", expression)
                self.assertIn("clubs(north) >= 3", expression)
                self.assertIn("diamonds(north) >= 7", expression)

    def test_opener_third_bid_excludes_competition(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
             _bid("2D"), PassCall.PASS, _bid("2H"), DoubleCall.DOUBLE),
            HandProfile(14, (1, 2, 7, 3)),
        )
        self.assertIsNone(self.module.choose(context))

    def test_major_raises_confirm_fit_and_preserve_force_status(self) -> None:
        for rebid, response, major in (
                ("2H", "3H", Denomination.HEARTS),
                ("2S", "3S", Denomination.SPADES),
        ):
            with self.subTest(rebid=rebid):
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"),
                     PassCall.PASS, _bid(rebid), PassCall.PASS,
                     _bid(response), PassCall.PASS),
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(state.fit_states[major].public, PublicFitState.FIT_ESTABLISHED)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_natural_major_after_two_notrump_does_not_confirm_fit(self) -> None:
        for response, major, shape in (
            ("3H", Denomination.HEARTS, (0, 6, 0, 7)),
            ("3S", Denomination.SPADES, (6, 0, 0, 7)),
        ):
            with self.subTest(response=response):
                hand = HandProfile(12, shape)
                initial = _context((_bid("1D"), PassCall.PASS), hand)
                initial_decision = self.module.choose(initial)
                self.assertIsNotNone(initial_decision)
                self.assertEqual(str(initial_decision.call), "2C")
                responder = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
                     _bid("2NT"), PassCall.PASS),
                    hand,
                )
                private_state = _context_with_public_signals(
                    responder, self.system.modules
                )
                self.assertEqual(
                    private_state.fit_states[major].private, PrivateFitState.FIT
                )
                self.assertEqual(str(self.system.choose_call(responder)), response)
                context = _context(
                    (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS,
                     _bid("2NT"), PassCall.PASS, _bid(response), PassCall.PASS),
                )
                state = _context_with_public_signals(context, self.system.modules)
                self.assertEqual(
                    state.fit_states[major].public, PublicFitState.FIT_UNKNOWN
                )

    def test_unrelated_and_competitive_auctions_are_excluded(self) -> None:
        hand = HandProfile(14, (1, 4, 6, 2))
        cases = (
            (_bid("1D"), PassCall.PASS, _bid("2D"), PassCall.PASS),
            (_bid("1D"), DoubleCall.DOUBLE, _bid("2C"), PassCall.PASS),
            (_bid("1D"), PassCall.PASS, _bid("2C"), _bid("2D")),
        )
        for calls in cases:
            with self.subTest(calls=calls):
                self.assertIsNone(self.module.choose(_context(calls, hand)))


class TwoOverOneGFTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_module(MODULE_PATH)

    def test_weak_responder_passes_only_after_other_responses(self) -> None:
        for prefix in ((), (PassCall.PASS, PassCall.PASS)):
            for opening, weak_shape, defined_call, six_hcp_call in (
                ("1D", (3, 3, 4, 3), "2NT", "1NT"),
                ("1H", (3, 4, 3, 3), "3H", "2H"),
                ("1S", (4, 3, 3, 3), "3S", "2S"),
            ):
                for hcp, shape, expected in (
                    (0, (3, 3, 3, 4), "PASS"),
                    (5, (3, 3, 3, 4), "PASS"),
                    (5, weak_shape, defined_call),
                    (6, (3, 3, 3, 4), six_hcp_call),
                ):
                    with self.subTest(passed=bool(prefix), opening=opening, hcp=hcp, shape=shape):
                        context = _context(
                            prefix + (_bid(opening), PassCall.PASS), HandProfile(hcp, shape),
                        )
                        decision = self.module.choose(context)
                        self.assertIsNotNone(decision)
                        assert decision is not None
                        self.assertEqual(str(decision.call), expected)

    def test_after_game_routes_standard_openings_to_generic_game_force(self) -> None:
        system = load_system(SYSTEM_PATH)
        generic = next(
            module for module in system.modules if module.module_id == "jump-to-game-in-GF"
        )
        auctions = [
            ("1D", "1H", "3NT"), ("1D", "1S", "3NT"),
            ("1D", "1NT", "3NT"),
            ("1H", "2NT", "3H", "3NT"), ("1H", "2NT", "3H", "4H"),
            ("1S", "2NT", "3S", "3NT"), ("1S", "2NT", "3S", "4S"),
        ]
        for major in ("H", "S"):
            auctions.extend(
                ("1D", "1" + major, "2" + major, game)
                for game in ("3NT", "4" + major, "5C", "5D")
            )
            auctions.extend(
                ("1D", "1" + major, "3D", game) for game in ("3NT", "5C", "5D")
            )
            for invitation in ("2" + major, "2NT", "3D"):
                games = ("3NT", "5D", "4" + major) if invitation == "2" + major else ("3NT", "5D")
                auctions.extend(("1D", "1" + major, "2D", invitation, game) for game in games)
            for invitation, games in (
                ("2NT", ("3NT",)), ("3D", ("3NT", "5D")),
                ("3C", ("3NT", "5C")), ("2" + major, ("3NT", "4" + major)),
            ):
                auctions.extend(
                    ("1D", "1" + major, "1NT", "2C", "2D", invitation, game)
                    for game in games
                )
        auctions.append(("1D", "1S", "1NT", "2C", "2D", "2H", "3NT"))
        for rebid in ("2H", "2S", "3C", "3D"):
            auctions.append(("1D", "1NT", rebid, "3NT"))
        for rebid in ("2H", "2S"):
            auctions.append(("1D", "1NT", rebid, "2NT", "3NT"))
            auctions.extend(("1D", "1NT", rebid, "3D", game) for game in ("3NT", "5D"))
        for rebid, invitation, games in (
            ("2C", "3D", ("3NT", "5D")), ("2D", "3D", ("3NT", "5D")),
            ("2C", "3C", ("3NT", "5C")),
        ):
            auctions.extend(("1D", "1NT", rebid, invitation, game) for game in games)
        auctions.extend((
            ("1D", "2C", "2NT", "3NT"),
            ("1D", "2C", "3C", "3NT"),
            ("1D", "2H", "3NT"), ("1D", "2H", "4H"),
        ))

        for prefix in ((), (PassCall.PASS, PassCall.PASS)):
            for auction in auctions:
                with self.subTest(passed=bool(prefix), auction=auction):
                    calls = prefix + tuple(
                        call for text in auction for call in (_bid(text), PassCall.PASS)
                    )
                    context = _context(calls, HandProfile(14, (2, 2, 5, 4)))
                    legal_calls, _ = _auction_state(
                        context.auction, context.dealer, context.seat,
                    )
                    context = replace(
                        context, legal_calls=legal_calls,
                        simulation_evaluator=lambda options: options[0],
                    )
                    state = _context_with_public_signals(
                        context, system.modules, system.fallback,
                    )
                    self.assertTrue(state.game_reached)
                    decision = generic.choose(state)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(system.choose_call(context), decision.call)

    def test_after_game_preserves_scope_and_corrects_to_a_major_fit(self) -> None:
        system = load_system(SYSTEM_PATH)
        system = replace(system, modules=tuple(
            module for module in system.modules if module.module_id != "pass-blast-invite"
        ))
        generic = next(
            module for module in system.modules if module.module_id == "jump-to-game-in-GF"
        )
        for auction, shape, expected in (
            (("1D", "1H", "2H", "3NT"), (2, 4, 5, 2), "4H"),
            (("1H", "2NT", "3H", "3NT"), (2, 5, 4, 2), "4H"),
            (("1S", "2NT", "3S", "3NT"), (5, 2, 4, 2), "4S"),
            (("1C", "1H", "3NT"), (2, 5, 4, 2), None),
            (("1D", "1H", "2C"), (2, 5, 4, 2), None),
        ):
            with self.subTest(auction=auction):
                context = _context(
                    tuple(call for text in auction for call in (_bid(text), PassCall.PASS)),
                    HandProfile(14, shape),
                )
                legal_calls, _ = _auction_state(context.auction, context.dealer, context.seat)
                context = replace(context, legal_calls=legal_calls)
                state = _context_with_public_signals(
                    context, system.modules, system.fallback,
                )
                expected_strength = (
                    AuctionStrength.GAME_FORCING
                    if auction == ("1D", "1H", "2H", "3NT")
                    else AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
                )
                self.assertEqual(state.auction_strength, expected_strength)
                decision = generic.choose(state)
                self.assertEqual(None if decision is None else str(decision.call), expected)
                if expected is not None:
                    self.assertEqual(str(system.choose_call(context)), expected)

        contested = _context(
            (_bid("1D"), PassCall.PASS, _bid("1H"), _bid("1S"),
             _bid("3NT"), PassCall.PASS),
            HandProfile(14, (2, 5, 4, 2)),
        )
        state = _context_with_public_signals(contested, system.modules, system.fallback)
        self.assertTrue(state.game_reached)
        self.assertIsNone(generic.choose(state))

    def test_one_diamond_two_notrump_compares_contracts(self) -> None:
        system = load_system(SYSTEM_PATH)
        for prefix in ((), (PassCall.PASS, PassCall.PASS)):
            for hcp, shape, winner in (
                (9, (1, 1, 6, 5), "3D"),
                (14, (2, 2, 5, 4), "5D"),
                (21, (2, 2, 5, 4), "3NT"),
            ):
                with self.subTest(passed=bool(prefix), opener_hcp=hcp):
                    context = _context(
                        prefix + (_bid("1D"), PassCall.PASS, _bid("2NT"), PassCall.PASS),
                        HandProfile(hcp, shape),
                    )
                    def evaluate(candidates):
                        self.assertEqual(tuple(map(str, candidates)), ("3D", "5D", "3NT"))
                        return _bid(winner)

                    context = replace(context, simulation_evaluator=evaluate)
                    decision = self.module.choose(context)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), winner)
                    self.assertEqual(str(system.choose_call(context)), winner)
            for hcp in (0, 5):
                with self.subTest(passed=bool(prefix), responder_hcp=hcp):
                    context = _context(
                        prefix + (
                            _bid("1D"), PassCall.PASS, _bid("2NT"), PassCall.PASS,
                            _bid("3D"), PassCall.PASS,
                        ),
                        HandProfile(hcp, (3, 3, 4, 3)),
                    )
                    decision = self.module.choose(context)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(decision.call, PassCall.PASS)
                    self.assertEqual(system.choose_call(context), PassCall.PASS)
        contested = _context(
            (_bid("1D"), DoubleCall.DOUBLE, _bid("2NT"), PassCall.PASS),
        )
        self.assertIsNone(self.module.choose(contested))

    def test_direct_responses_use_limited_hand_simulation(self) -> None:
        system = load_system(SYSTEM_PATH)
        system = replace(system, modules=tuple(
            module for module in system.modules if module.module_id != "pass-blast-invite"
        ))
        cases = (
            ("1D", "3C", (2, 2, 5, 4), (10, (2, 2, 3, 6)), ("5C", "3NT"), False),
            ("1D", "3D", (2, 2, 5, 4), (7, (2, 2, 5, 4)), ("5D", "3NT"), True),
            ("1H", "2H", (2, 5, 3, 3), (8, (2, 3, 4, 4)), ("4H",), True),
            ("1H", "3C", (2, 5, 3, 3), (10, (2, 2, 3, 6)), ("5C", "3NT"), False),
            ("1H", "3D", (2, 5, 3, 3), (10, (2, 2, 6, 3)), ("5D", "3NT"), False),
            ("1H", "3H", (2, 5, 3, 3), (4, (2, 4, 3, 4)), ("4H",), True),
            ("1S", "2S", (5, 2, 3, 3), (8, (3, 2, 4, 4)), ("4S",), True),
            ("1S", "3C", (5, 2, 3, 3), (10, (2, 2, 3, 6)), ("5C", "3NT"), False),
            ("1S", "3D", (5, 2, 3, 3), (10, (2, 2, 6, 3)), ("5D", "3NT"), False),
            ("1S", "3H", (5, 2, 3, 3), (10, (2, 6, 3, 2)), ("4H",), False),
            ("1S", "3S", (5, 2, 3, 3), (4, (4, 2, 3, 4)), ("4S",), True),
        )
        for prefix in ((), (PassCall.PASS, PassCall.PASS)):
            for opening, response, shape, responder, games, passed_allowed in cases:
                if prefix and not passed_allowed:
                    continue
                responder_context = _context(
                    prefix + (_bid(opening), PassCall.PASS),
                    HandProfile(*responder),
                )
                self.assertEqual(str(system.choose_call(responder_context)), response)
                expected = tuple(dict.fromkeys((PassCall.PASS, _bid("3NT"), *(_bid(game) for game in games))))
                for selected in expected:
                    with self.subTest(passed=bool(prefix), opening=opening,
                                      response=response, selected=selected):
                        calls = prefix + (
                            _bid(opening), PassCall.PASS, _bid(response), PassCall.PASS,
                        )
                        context = _context(calls, HandProfile(14, shape))
                        legal_calls, _ = _auction_state(
                            context.auction, context.dealer, context.seat,
                        )
                        seen: list[tuple[Call, ...]] = []

                        def evaluate(options: Sequence[Call], _bounds: tuple[int, int]) -> Call:
                            seen.append(tuple(options))
                            return selected

                        context = replace(
                            context, legal_calls=legal_calls, opposite_hcp_simulation_evaluator=evaluate,
                        )
                        state = _context_with_public_signals(
                            context, system.modules, system.fallback,
                        )
                        self.assertTrue(state.invitation)
                        self.assertEqual(
                            state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                        )
                        self.assertEqual(system.choose_call(context), selected)
                        self.assertEqual(seen, [expected])

    def test_direct_response_simulations_are_standard_system_only(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS, _bid("2S"), PassCall.PASS),
            HandProfile(14, (2, 2, 5, 4)),
        )
        for system_path in (
            ROOT / "systems" / "dutch-doubleton.toml",
            ROOT / "systems" / "standard-stayman-jacoby.toml",
        ):
            with self.subTest(system=system_path.name):
                system = load_system(system_path)
                state = _context_with_public_signals(
                    context, system.modules, system.fallback,
                )
                self.assertFalse(state.invitation)

    def test_only_agreed_two_over_one_responses_establish_game_force(self) -> None:
        cases = (
            ("1D", "2C"),
            ("1H", "2C"),
            ("1H", "2D"),
            ("1S", "2C"),
            ("1S", "2D"),
            ("1S", "2H"),
        )
        for opening, response in cases:
            with self.subTest(opening=opening, response=response):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid(response),
                        PassCall.PASS,
                    )
                )
                state = _context_with_public_signals(
                    context,
                    (self.module,),
                )
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_FORCING,
                )

    def test_jump_shifts_and_same_suit_raises_do_not_establish_game_force(self) -> None:
        cases = (
            ("1D", "2H"),
            ("1D", "2S"),
            ("1H", "2H"),
            ("1H", "2S"),
            ("1S", "2S"),
        )
        for opening, response in cases:
            with self.subTest(opening=opening, response=response):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid(response),
                        PassCall.PASS,
                    )
                )
                state = _context_with_public_signals(
                    context,
                    (self.module,),
                )
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                )

    def test_one_diamond_two_diamonds_force_depends_on_responder(self) -> None:
        for passed in (False, True):
            with self.subTest(passed=passed):
                prefix = (PassCall.PASS, PassCall.PASS) if passed else ()
                response_context = _context(
                    prefix + (_bid("1D"), PassCall.PASS),
                    HandProfile(10 if passed else 12, (2, 3, 4, 4)),
                )
                decision = self.module.choose(response_context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), "2D")
                state = _context_with_public_signals(
                    _context(prefix + (_bid("1D"), PassCall.PASS,
                                       _bid("2D"), PassCall.PASS)),
                    (self.module,),
                )
                expected = (
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
                    if passed else AuctionStrength.GAME_FORCING
                )
                self.assertEqual(state.auction_strength, expected)

    def test_competitive_one_diamond_two_diamonds_is_not_game_forcing(self) -> None:
        context = _context(
            (_bid("1D"), DoubleCall.DOUBLE, _bid("2D"), PassCall.PASS)
        )
        state = _context_with_public_signals(context, (self.module,))
        self.assertEqual(
            state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE
        )

    def test_one_diamond_jump_raise_for_passed_and_unpassed_responder(self) -> None:
        hand = HandProfile(9, (2, 2, 4, 5))
        for prefix in ((), (PassCall.PASS, PassCall.PASS)):
            with self.subTest(passed=bool(prefix)):
                decision = self.module.choose(
                    _context(prefix + (_bid("1D"), PassCall.PASS), hand)
                )
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), "3D")

    def test_board_seven_passed_responder_now_raises_to_three_diamonds(self) -> None:
        context = DecisionContext(
            hand=HandProfile(9, (2, 2, 4, 5)),
            auction=(
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, _bid("1D")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            ),
            legal_calls=LEGAL_CALLS,
            seat=Seat.SOUTH,
            dealer=Seat.SOUTH,
            vulnerability=Vulnerability.ALL,
        )
        self.assertEqual(str(load_system(SYSTEM_PATH).choose_call(context)), "3D")

    def test_splinters_establish_game_force_and_major_fit(self) -> None:
        cases = (
            ("1H", "4C", Denomination.HEARTS),
            ("1H", "4D", Denomination.HEARTS),
            ("1H", "3S", Denomination.HEARTS),
            ("1S", "4C", Denomination.SPADES),
            ("1S", "4D", Denomination.SPADES),
            ("1S", "4H", Denomination.SPADES),
        )
        for opening, response, major in cases:
            for passed in (False, True):
                with self.subTest(opening=opening, response=response, passed=passed):
                    prefix = (PassCall.PASS, PassCall.PASS) if passed else ()
                    context = _context(
                        prefix + (
                            _bid(opening),
                            PassCall.PASS,
                            _bid(response),
                            PassCall.PASS,
                        ),
                    )
                    state = _context_with_public_signals(context, (self.module,))
                    self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                    self.assertEqual(
                        state.fit_states[major].public, PublicFitState.FIT_ESTABLISHED
                    )
                    self.assertFalse(state.game_reached)

    def test_major_two_notrump_confirms_fit_without_game_force(self) -> None:
        for opening, major in (
            ("1H", Denomination.HEARTS),
            ("1S", Denomination.SPADES),
        ):
            for passed in (False, True):
                with self.subTest(opening=opening, passed=passed):
                    prefix = (PassCall.PASS, PassCall.PASS) if passed else ()
                    context = _context(
                        prefix + (
                            _bid(opening),
                            PassCall.PASS,
                            _bid("2NT"),
                            PassCall.PASS,
                        ),
                    )
                    state = _context_with_public_signals(context, (self.module,))
                    self.assertEqual(
                        state.auction_strength,
                        AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                    )
                    self.assertEqual(
                        state.fit_states[major].public, PublicFitState.FIT_ESTABLISHED
                    )

    def test_splinter_and_two_notrump_signals_exclude_competitive_auctions(self) -> None:
        for response in ("4C", "2NT"):
            with self.subTest(response=response):
                context = _context(
                    (_bid("1H"), DoubleCall.DOUBLE, _bid(response), PassCall.PASS)
                )
                state = _context_with_public_signals(context, (self.module,))
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                )
                self.assertEqual(
                    state.fit_states[Denomination.HEARTS].public,
                    PublicFitState.FIT_UNKNOWN,
                )

    def test_splinter_game_force_directs_opener_to_major_game(self) -> None:
        system = load_system(SYSTEM_PATH)
        for opening, response, expected in (
            ("1H", "4C", "4H"),
            ("1H", "3S", "4H"),
            ("1S", "4D", "4S"),
            ("1S", "4H", "4S"),
        ):
            with self.subTest(opening=opening, response=response):
                context = _context(
                    (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS),
                    HandProfile(
                        12, (2, 5, 3, 3) if opening == "1H" else (5, 2, 3, 3)
                    ),
                )
                self.assertEqual(str(system.choose_call(context)), expected)

    def test_two_over_one_comparison_and_1d_major_ties(self) -> None:
        cases = (
            ("1D", 12, (3, 4, 0, 6), "2C"),
            ("1D", 12, (5, 3, 0, 5), "1S"),
            ("1H", 12, (4, 1, 5, 3), "2D"),
            ("1H", 12, (5, 1, 5, 2), "1S"),
            ("1S", 12, (4, 5, 2, 2), "2NT"),
            ("1S", 12, (3, 2, 5, 3), "2NT"),
            ("1D", 8, (4, 4, 2, 3), "1H"),
            ("1D", 8, (5, 5, 0, 3), "1S"),
            ("1D", 8, (5, 4, 1, 3), "1S"),
            ("1D", 8, (4, 5, 1, 3), "1H"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), expected)

    def test_unpassed_two_clubs_over_major_alternatives(self) -> None:
        cases = (
            ("1S", 12, (1, 3, 3, 6), "2C"),
            ("1H", 12, (3, 1, 3, 6), "2C"),
            ("1S", 12, (1, 4, 4, 4), "2C"),
            ("1H", 12, (4, 1, 4, 4), "2C"),
            ("1S", 12, (2, 3, 4, 4), "2C"),
            ("1H", 12, (3, 2, 4, 4), "2C"),
            ("1S", 15, (3, 1, 3, 6), "2C"),
            ("1H", 15, (1, 3, 3, 6), "2C"),
            ("1S", 12, (3, 4, 3, 3), "2NT"),
            ("1H", 12, (4, 3, 3, 3), "2NT"),
            ("1S", 12, (3, 2, 3, 5), "2NT"),
            ("1H", 12, (2, 3, 3, 5), "2NT"),
            ("1S", 15, (3, 2, 3, 5), "2C"),
            ("1H", 15, (2, 3, 3, 5), "2C"),
            ("1H", 12, (4, 2, 2, 5), "2C"),
            ("1S", 11, (2, 3, 4, 4), "1NT"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), expected)

    def test_unpassed_two_over_one_response_priorities(self) -> None:
        cases = (
            ("1S", 12, (3, 5, 3, 2), "2NT"),
            ("1H", 12, (2, 3, 5, 3), "2NT"),
            ("1S", 12, (2, 5, 3, 3), "2H"),
            ("1H", 12, (2, 2, 5, 4), "2D"),
            ("1S", 12, (1, 5, 2, 5), "2H"),
            ("1S", 12, (1, 2, 5, 5), "2D"),
            ("1S", 12, (1, 5, 1, 6), "2C"),
            ("1H", 12, (1, 2, 5, 5), "2D"),
            ("1H", 12, (1, 2, 4, 6), "2C"),
            ("1S", 15, (3, 5, 3, 2), "2H"),
            ("1H", 15, (2, 3, 5, 3), "2D"),
            ("1H", 12, (4, 1, 5, 3), "2D"),
            ("1H", 12, (5, 1, 5, 2), "1S"),
            ("1H", 15, (5, 3, 5, 0), "1S"),
            ("1H", 15, (5, 3, 0, 5), "1S"),
            ("1H", 15, (4, 3, 2, 4), "2C"),
            ("1S", 12, (4, 1, 4, 4), "4H"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), expected)

    def test_two_clubs_does_not_establish_a_major_fit(self) -> None:
        system = load_system(SYSTEM_PATH)
        for opening, denomination, shape in (
            ("1S", Denomination.SPADES, (5, 2, 4, 2)),
            ("1H", Denomination.HEARTS, (2, 5, 4, 2)),
        ):
            with self.subTest(opening=opening):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid("2C"),
                        PassCall.PASS,
                    ),
                    HandProfile(12, shape),
                )
                state = _context_with_public_signals(context, system.modules)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertEqual(
                    state.fit_states[denomination].public,
                    PublicFitState.FIT_UNKNOWN,
                )
                self.assertEqual(
                    state.fit_states[denomination].private,
                    PrivateFitState.NOT_YET_KNOWN,
                )
                self.assertEqual(str(system.choose_call(context)), "2D")

    def test_response_priority_for_fits_weak_jumps_and_one_notrump(self) -> None:
        cases = (
            ("1H", 15, (3, 3, 3, 4), "2C"),
            ("1S", 15, (3, 3, 3, 4), "2C"),
            ("1H", 8, (6, 3, 2, 2), "2H"),
            ("1D", 8, (2, 6, 4, 1), "2H"),
            ("1D", 8, (3, 3, 4, 3), "3D"),
            ("1D", 8, (4, 4, 4, 1), "1H"),
            ("1D", 12, (3, 3, 3, 4), "2D"),
            ("1D", 13, (2, 1, 5, 5), "2D"),
            ("1D", 12, (1, 1, 6, 5), "2D"),
            ("1D", 12, (1, 1, 5, 6), "2D"),
            ("1D", 12, (2, 2, 4, 5), "2C"),
            ("1D", 12, (2, 1, 4, 6), "2C"),
            ("1D", 12, (2, 3, 3, 5), "2C"),
            ("1D", 12, (4, 0, 4, 5), "2C"),
            ("1D", 12, (4, 1, 5, 3), "1S"),
            ("1D", 12, (1, 4, 5, 3), "1H"),
            ("1D", 8, (6, 6, 0, 1), "2S"),
            ("1H", 8, (6, 2, 3, 2), "2S"),
            ("1S", 8, (2, 2, 5, 4), "1NT"),
            ("1H", 0, (3, 4, 3, 3), "3H"),
            ("1H", 5, (3, 4, 3, 3), "3H"),
            ("1S", 0, (4, 3, 3, 3), "3S"),
            ("1S", 5, (4, 3, 3, 3), "3S"),
            ("1D", 0, (3, 3, 4, 3), "2NT"),
            ("1D", 5, (3, 3, 4, 3), "2NT"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), expected)

    def test_fit_response_rules_apply_after_responder_has_passed(self) -> None:
        context = _context(
            (
                PassCall.PASS,
                PassCall.PASS,
                _bid("1S"),
                PassCall.PASS,
            ),
            HandProfile(10, (3, 5, 1, 4)),
        )
        decision = self.module.choose(context)
        self.assertIsNotNone(decision)
        self.assertEqual(str(decision.call), "2NT")

    def test_composite_system_responds_two_notrump_on_passed_board_two_hand(self) -> None:
        system = load_system(SYSTEM_PATH)
        context = DecisionContext(
            hand=HandProfile(10, (3, 5, 1, 4)),
            auction=(
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, PassCall.PASS),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, _bid("1S")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            ),
            legal_calls=LEGAL_CALLS,
            seat=Seat.SOUTH,
            dealer=Seat.EAST,
            vulnerability=Vulnerability.NORTH_SOUTH,
        )
        self.assertEqual(str(system.choose_call(context)), "2NT")

    def test_two_over_one_response_rules_remain_unpassed_only(self) -> None:
        context = _context(
            (
                PassCall.PASS,
                PassCall.PASS,
                _bid("1D"),
                PassCall.PASS,
            ),
            HandProfile(12, (3, 4, 0, 6)),
        )
        decision = self.module.choose(context)
        self.assertIsNotNone(decision)
        self.assertEqual(str(decision.call), "1H")

    def test_passed_hand_two_over_one_responses_and_priorities(self) -> None:
        cases = (
            ("1D", 10, (3, 3, 2, 5), "2C"),
            ("1D", 11, (3, 2, 2, 6), "2C"),
            ("1D", 10, (2, 2, 3, 6), "2D"),
            ("1D", 11, (2, 2, 4, 5), "2D"),
            ("1D", 10, (1, 1, 5, 6), "2D"),
            ("1D", 10, (4, 1, 5, 3), "1S"),
            ("1D", 9, (2, 3, 3, 5), "1NT"),
            ("1D", 12, (2, 3, 4, 4), None),
            ("1D", 10, (4, 1, 3, 5), "1S"),
            ("1H", 10, (2, 2, 4, 5), "2C"),
            ("1H", 11, (2, 2, 5, 4), "2D"),
            ("1S", 10, (2, 3, 3, 5), "2C"),
            ("1S", 11, (2, 3, 5, 3), "2D"),
            ("1S", 10, (2, 5, 3, 3), "2H"),
            ("1H", 10, (1, 2, 5, 5), "2D"),
            ("1S", 10, (1, 2, 5, 5), "2D"),
            ("1S", 11, (1, 5, 5, 2), "2H"),
            ("1S", 10, (1, 5, 1, 6), "2C"),
            ("1D", 10, (4, 1, 2, 6), "1S"),
            ("1D", 11, (1, 4, 2, 6), "1H"),
            ("1D", 10, (5, 1, 2, 5), "1S"),
            ("1H", 10, (4, 1, 6, 2), "1S"),
            ("1H", 11, (5, 1, 5, 2), "1S"),
            ("1H", 10, (2, 3, 5, 3), "2NT"),
            ("1S", 11, (3, 5, 3, 2), "2NT"),
            ("1S", 9, (2, 3, 3, 5), "1NT"),
            ("1S", 12, (2, 3, 3, 5), None),
            ("1S", 10, (2, 3, 4, 4), "1NT"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                context = _context(
                    (PassCall.PASS, PassCall.PASS, _bid(opening), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertEqual(
                    str(decision.call) if decision is not None else None,
                    expected,
                )

    def test_passed_hand_major_two_over_one_uses_limited_hand_simulation(self) -> None:
        cases = (
            ("1H", "2C", (2, 2, 4, 5), (2, 5, 3, 3), ("5C", "3NT")),
            ("1H", "2D", (2, 2, 5, 4), (2, 5, 3, 3), ("5D", "3NT")),
            ("1S", "2C", (2, 3, 3, 5), (5, 2, 3, 3), ("5C", "3NT")),
            ("1S", "2D", (2, 3, 5, 3), (5, 2, 3, 3), ("5D", "3NT")),
            ("1S", "2H", (2, 5, 3, 3), (5, 3, 2, 3), ("4H",)),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules if module.module_id != "pass-blast-invite"
            ))
            for opening, response, responder_shape, opener_shape, games in cases:
                expected = tuple(dict.fromkeys((PassCall.PASS, _bid("3NT"), *(_bid(game) for game in games))))
                for prefix in (
                    (PassCall.PASS, PassCall.PASS),
                    (PassCall.PASS, PassCall.PASS, PassCall.PASS),
                ):
                    responder = _context(
                        prefix + (_bid(opening), PassCall.PASS),
                        HandProfile(10, responder_shape),
                    )
                    self.assertEqual(system.choose_call(responder), _bid(response))
                    for selected in expected:
                        with self.subTest(system=system_name, opening=opening, response=response,
                                          prefix=prefix, selected=selected):
                            opener = _context(
                                prefix + (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS),
                                HandProfile(14, opener_shape),
                            )
                            legal_calls, _ = _auction_state(opener.auction, opener.dealer, opener.seat)
                            seen: list[tuple[Call, ...]] = []

                            def evaluate(candidates: Sequence[Call], bounds: tuple[int, int]) -> Call:
                                self.assertEqual(bounds, (10, 11))
                                seen.append(tuple(candidates))
                                return selected

                            opener = replace(opener, legal_calls=legal_calls, opposite_hcp_simulation_evaluator=evaluate)
                            state = _context_with_public_signals(opener, system.modules, system.fallback)
                            self.assertTrue(state.invitation)
                            self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                            self.assertEqual(state.partner_hcp_range, (10, 11))
                            self.assertEqual(system.choose_call(opener), selected)
                            self.assertEqual(seen, [expected])

                for prefix in ((), (PassCall.PASS,)):
                    with self.subTest(system=system_name, opening=opening, response=response, prefix=prefix):
                        opener = _context(
                            prefix + (_bid(opening), PassCall.PASS, _bid(response), PassCall.PASS),
                            HandProfile(14, opener_shape),
                        )
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertFalse(state.invitation)
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

            for calls in (
                (PassCall.PASS, PassCall.PASS, _bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS),
                (PassCall.PASS, PassCall.PASS, _bid("1H"), DoubleCall.DOUBLE, _bid("2C"), PassCall.PASS),
            ):
                state = _context_with_public_signals(_context(calls), system.modules, system.fallback)
                self.assertFalse(state.invitation)

    def test_passed_hand_three_level_jump_exceptions(self) -> None:
        cases = (
            ("1H", 0, (3, 4, 3, 3), "3H"),
            ("1S", 0, (4, 3, 3, 3), "3S"),
            ("1H", 5, (6, 4, 2, 1), "3H"),
            ("1S", 5, (4, 3, 3, 3), "3S"),
            ("1H", 6, (3, 4, 3, 3), "2H"),
            ("1S", 6, (4, 3, 3, 3), "2S"),
            ("1H", 5, (3, 3, 3, 4), "PASS"),
            ("1S", 5, (3, 3, 3, 4), "PASS"),
            ("1H", 12, (1, 4, 4, 4), "3S"),
            ("1H", 12, (0, 4, 5, 4), "3S"),
            ("1H", 12, (2, 4, 4, 3), "2NT"),
            ("1D", 8, (3, 3, 4, 3), "3D"),
            ("1D", 10, (3, 3, 1, 6), "2C"),
            ("1H", 10, (1, 2, 4, 6), "2C"),
            ("1H", 10, (0, 1, 6, 6), "2D"),
            ("1S", 10, (2, 3, 6, 2), "2D"),
            ("1S", 10, (2, 3, 2, 6), "2C"),
            ("1S", 11, (2, 6, 3, 2), "2H"),
            ("1H", 12, (3, 4, 1, 5), "4D"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                context = _context(
                    (PassCall.PASS, PassCall.PASS, _bid(opening), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertEqual(
                    str(decision.call) if decision is not None else None,
                    expected,
                )

    def test_weak_major_raises_require_four_cards_in_the_opening_suit(self) -> None:
        for opening in ("1H", "1S"):
            with self.subTest(opening=opening):
                context = _context(
                    (_bid(opening), PassCall.PASS),
                    HandProfile(0, (3, 3, 3, 4)),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, PassCall.PASS)

    def test_one_diamond_weak_major_jumps_take_priority_over_weak_raise(self) -> None:
        cases = (
            (0, (2, 7, 4, 0), "2H"),
            (0, (6, 3, 4, 0), "2S"),
        )
        for hcp, shape, expected in cases:
            with self.subTest(shape=shape):
                context = _context(
                    (_bid("1D"), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), expected)

    def test_splinters_and_lower_suit_jumps(self) -> None:
        cases = (
            ("1H", 12, (7, 4, 1, 1), "4C"),
            ("1H", 12, (1, 4, 4, 4), "3S"),
            ("1H", 12, (3, 4, 3, 3), "2NT"),
            ("1H", 12, (1, 4, 5, 3), "3S"),
            ("1S", 12, (7, 4, 1, 1), "4C"),
            ("1H", 12, (3, 4, 1, 5), "4D"),
            ("1S", 12, (4, 1, 4, 4), "4H"),
            ("1S", 12, (4, 3, 1, 5), "4D"),
            ("1S", 12, (4, 3, 3, 3), "2NT"),
            ("1D", 10, (3, 3, 1, 6), "3C"),
            ("1H", 10, (1, 2, 4, 6), "3C"),
            ("1H", 10, (0, 1, 6, 6), "3D"),
            ("1S", 10, (2, 3, 6, 2), "3D"),
            ("1S", 10, (2, 3, 2, 6), "3C"),
            ("1S", 11, (2, 6, 3, 2), "3H"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, shape=shape):
                context = _context(
                    (_bid(opening), PassCall.PASS),
                    HandProfile(hcp, shape),
                )
                decision = self.module.choose(context)
                self.assertIsNotNone(decision)
                self.assertEqual(str(decision.call), expected)

    def test_dealer_conditions_include_opening_and_relative_length_constraints(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS),
            HandProfile(12, (3, 4, 0, 6)),
        )
        condition = self.module.dealer_call_condition(context, _bid("2C"))
        self.assertTrue(condition.selects_call)
        expression = " ".join(condition.expressions)
        self.assertIn("clubs(south) > hearts(south)", expression)
        self.assertIn("hearts(south) < 4", expression)
        self.assertIn("diamonds(south) <= 4", expression)

    def test_one_diamond_two_clubs_denies_five_diamonds(self) -> None:
        context = _context(
            (_bid("1D"), PassCall.PASS, _bid("2C"), PassCall.PASS),
        )
        state = _context_with_public_signals(context, (self.module,))
        self.assertEqual(
            state.fit_states[Denomination.DIAMONDS].partner_length.maximum, 4
        )

    def test_same_suit_two_level_raises_do_not_establish_game_force(self) -> None:
        for opening in ("1H", "1S"):
            response = f"2{opening[1]}"
            with self.subTest(opening=opening, response=response):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid(response),
                        PassCall.PASS,
                    )
                )
                state = _context_with_public_signals(
                    context,
                    (self.module,),
                )
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                )

    def test_game_force_signal_excludes_competitive_auctions(self) -> None:
        context = _context(
            (
                _bid("1H"),
                DoubleCall.DOUBLE,
                _bid("2C"),
                PassCall.PASS,
            )
        )
        state = _context_with_public_signals(context, (self.module,))
        self.assertEqual(
            state.auction_strength,
            AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
        )

    def test_game_force_signal_excludes_a_previously_passed_responder(self) -> None:
        for opening, response in (
            ("1D", "2C"),
            ("1H", "2C"),
            ("1H", "2D"),
            ("1S", "2C"),
            ("1S", "2D"),
            ("1S", "2H"),
        ):
            with self.subTest(opening=opening, response=response):
                context = _context(
                    (
                        PassCall.PASS,
                        PassCall.PASS,
                        _bid(opening),
                        PassCall.PASS,
                        _bid(response),
                        PassCall.PASS,
                    )
                )
                state = _context_with_public_signals(context, (self.module,))
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                )


if __name__ == "__main__":
    unittest.main()
