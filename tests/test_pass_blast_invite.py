import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, NoDealsGeneratedError, Vulnerability, parse_pbn
from bridge_sim.model import AuctionEntry, Bid, Contract, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.model_assistant import (
    CallRating, InsufficientDealsGeneratedError, rate_pass_blast_invite,
    rate_pass_blast_notrump, run_model_assistant, _competitive_raise_unconstrained_entries,
    _rate_calls, _score_call_ns,
)
from bridge_sim.systems import (
    AuctionStateGenerator,
    AuctionStrength,
    BiddingModule,
    BiddingRule,
    CompositeBiddingSystem,
    DecisionContext,
    OutOfBookDecision,
    PrivateFitState,
    PublicFitState,
    RuleCondition,
    SuitFitAssessment,
    SuitLengthRange,
    _auction_rule_order,
    _context_with_public_signals,
    _pass_blast_priority_modules,
    _parse_condition,
    _parse_public_signals,
    _split_pass_blast_priority_module,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
H = Denomination.HEARTS
S = Denomination.SPADES
D = Denomination.DIAMONDS
P = PassCall.PASS


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: tuple, shape: tuple[int, int, int, int] = (3, 3, 3, 4)) -> DecisionContext:
    seat = Seat.NORTH
    entries = []
    current_bid = None
    bidder = None
    multiplier = 1
    for call in calls:
        entries.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            current_bid, bidder, multiplier = call, seat, 1
        elif call is DoubleCall.DOUBLE:
            multiplier = 2
        seat = seat.next
    return DecisionContext(
        hand=HandProfile(10, shape), auction=tuple(entries),
        legal_calls=_legal_calls(current_bid, bidder, multiplier, seat),
        seat=seat, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
    )


class PassBlastInviteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/pass-blast-invite.toml")
        cls.openings = load_module(ROOT / "systems/modules/standard-openings.toml")

    def test_priority_cache_preserves_context_and_replaced_modules(self) -> None:
        specific = BiddingModule(
            "specific", "1", "Specific",
            (BiddingRule("specific", RuleCondition(), (bid("1C"),)),),
        )
        limited_rule = BiddingRule(
            "limited", RuleCondition(), (bid("2C"),), after_partner_limited=True,
        )
        limited = BiddingModule(
            "limited", "1", "Limited", (limited_rule,),
            enabled_auctions=((bid("1H"), P),),
        )
        matching = context((bid("1H"), P))
        other = context((bid("1S"), P))
        with patch(
            "bridge_sim.systems._split_pass_blast_priority_module",
            wraps=_split_pass_blast_priority_module,
        ) as split:
            first = _pass_blast_priority_modules(matching, (specific, limited))
            second = _pass_blast_priority_modules(other, (specific, limited))
            self.assertEqual([module.module_id for module in first], ["specific", "limited"])
            self.assertEqual([module.module_id for module in second], ["specific"])
            self.assertEqual(split.call_count, 2)

            changed = replace(limited, rules=())
            _pass_blast_priority_modules(matching, (changed,))
            self.assertEqual(split.call_count, 3)
            self.assertIsNone(changed._pass_blast_priority_parts)

    def test_public_inference_reuses_rule_order_per_observed_call(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        opening = (bid("1H"), P)
        raise_call = bid("2H")
        double = DoubleCall.DOUBLE
        state = AuctionStateGenerator(system.modules, context(opening), fallback=system.fallback)
        last_context = None

        for prefix, call in ((opening, raise_call), ((*opening, raise_call), double)):
            with self.subTest(call=call), patch(
                "bridge_sim.systems._auction_rule_order", wraps=_auction_rule_order,
            ) as order:
                turn = context(prefix)
                state.advance(AuctionEntry(turn.seat, call), turn)
                calls = order.call_args_list
                inputs = [(tuple(map(id, args[1])), kwargs.get("descriptions", False))
                          for args, kwargs in calls]
                self.assertEqual(len(inputs), len(set(inputs)))
                original = tuple(map(id, system.modules))
                self.assertIn((original, False), inputs)
                self.assertTrue(any(modules != original and not descriptions
                                    for modules, descriptions in inputs))
                if call is raise_call:
                    self.assertIn((original, True), inputs)
                    self.assertTrue(any(len(modules) == 1 for modules, _ in inputs))
                else:
                    self.assertEqual(len(inputs), 2)
                current_context = calls[0].args[0]
                self.assertIsNot(current_context, last_context)
                self.assertTrue(all(args[0] is current_context for args, _ in calls))
                last_context = current_context

        result = state.context_for(context((*opening, raise_call, double)))
        self.assertEqual(result.partner_hcp_range, (6, 9))
        self.assertEqual(result.fit_states[H].public, PublicFitState.FIT_ESTABLISHED)

    def test_outcomes_and_standing_partscore(self) -> None:
        for opening, expected_partscore in (("1H", bid("2H")), ("2H", P)):
            initial = context((bid(opening), P))
            fits = dict(initial.fit_states)
            fits[H] = SuitFitAssessment(
                private=PrivateFitState.FIT, partner_length=SuitLengthRange(5, 6),
            )
            for minimum, maximum, expected in (
                (bid("4H"), bid("4H"), bid("4H")),
                (bid("4H"), expected_partscore, bid("4H")),
                (expected_partscore, expected_partscore, expected_partscore),
                (expected_partscore, bid("4H"), bid("3H")),
            ):
                seen = []

                def evaluate(candidates, major, hcp):
                    seen.append((candidates, major, hcp))
                    return minimum, maximum

                with self.subTest(opening=opening, minimum=minimum, maximum=maximum):
                    decision = self.module.choose(replace(
                        initial, fit_states=fits, partner_hcp_range=(12, 15),
                        pass_blast_invite_evaluator=evaluate,
                    ))
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(decision.call, expected)
                    self.assertEqual(seen, [((expected_partscore, bid("4H")), H, (12, 15))])

    def test_major_choice_and_eligibility(self) -> None:
        initial = context((bid("1D"), P), (4, 4, 3, 2))
        fits = dict(initial.fit_states)
        fits[H] = SuitFitAssessment(private=PrivateFitState.FIT, partner_length=SuitLengthRange(4, 6))
        fits[S] = SuitFitAssessment(private=PrivateFitState.FIT, partner_length=SuitLengthRange(4, 6))
        seen = []

        def evaluate(candidates, major, _hcp):
            seen.append(major)
            return candidates[0], candidates[0]

        self.module.choose(replace(initial, fit_states=fits, pass_blast_invite_evaluator=evaluate))
        self.assertEqual(seen, [H])
        fits[S] = replace(fits[S], partner_length=SuitLengthRange(5, 6))
        self.module.choose(replace(initial, fit_states=fits, pass_blast_invite_evaluator=evaluate))
        self.assertEqual(seen[-1], S)
        for item in (
            replace(initial, fit_states=fits, auction_strength=AuctionStrength.GAME_FORCING),
            replace(initial, fit_states=fits, game_reached=True),
            replace(context((bid("1D"), DoubleCall.DOUBLE)), fit_states=fits),
            replace(context((bid("1D"), bid("1H"), P, P)), fit_states=fits),
            replace(context((bid("2S"), P)), fit_states={**fits, S: SuitFitAssessment()}),
            replace(context((bid("2NT"), P)), fit_states=fits),
        ):
            with self.subTest(auction=item.auction, strength=item.auction_strength):
                self.assertIsNone(self.module.choose(item))

    def test_diamond_fit_considers_pass_notrump_and_diamond_game(self) -> None:
        initial = context((bid("1C"), bid("1D"), P, bid("2D"), P))
        fits = dict(initial.fit_states)
        fits[D] = SuitFitAssessment(
            private=PrivateFitState.FIT,
            public=PublicFitState.FIT_ESTABLISHED,
            partner_length=SuitLengthRange(3, 5),
        )
        for minimum, maximum, expected in (
            (bid("3NT"), P, bid("3NT")),
            (P, P, P),
            (P, bid("5D"), bid("3D")),
            (bid("5D"), bid("3NT"), bid("5D")),
        ):
            seen = []

            def evaluate(candidates, fit_suit, hcp):
                seen.append((candidates, fit_suit, hcp))
                return minimum, maximum

            with self.subTest(minimum=minimum, maximum=maximum):
                decision = self.module.choose(replace(
                    initial, fit_states=fits, partner_hcp_range=(10, 14),
                    pass_blast_invite_evaluator=evaluate,
                ))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, expected)
                self.assertEqual(
                    seen,
                    [((P, bid("3NT"), bid("5D")), D, (10, 14))],
                )

    def test_no_known_fit_outcomes_and_possible_majors(self) -> None:
        initial = context((bid("1D"), P))
        for possible in ((), (H,), (H, S)):
            fits = dict(initial.fit_states)
            for suit in (H, S):
                fits[suit] = SuitFitAssessment(
                    private=(PrivateFitState.NOT_YET_KNOWN if suit in possible
                             else PrivateFitState.NO_FIT),
                )
            for game, partscore, expected in (
                (True, False, bid("3NT")), (True, True, bid("3NT")),
                (False, True, P), (False, False, bid("2NT")),
            ):
                seen = []

                def evaluate(majors, hcp):
                    seen.append((majors, hcp))
                    return game, partscore

                with self.subTest(possible=possible, game=game, partscore=partscore):
                    decision = self.module.choose(replace(
                        initial, fit_states=fits, partner_hcp_range=(12, 15),
                        pass_blast_notrump_evaluator=evaluate,
                    ))
                    assert decision is not None
                    self.assertEqual(decision.call, expected)
                    self.assertEqual(seen, [(possible, (12, 15))])

    def test_possible_fit_uses_actual_length_and_public_maximum(self) -> None:
        initial = context((bid("1D"), P), (3, 3, 3, 4))
        fits = dict(initial.fit_states)
        fits[H] = SuitFitAssessment(partner_length=SuitLengthRange(0, 4))
        fits[S] = SuitFitAssessment(partner_length=SuitLengthRange(0, 5))
        state = _context_with_public_signals(
            replace(initial, fit_states=fits), (self.module,), P,
        )
        self.assertIs(state.fit_states[H].private, PrivateFitState.NO_FIT)
        self.assertIs(state.fit_states[S].private, PrivateFitState.NOT_YET_KNOWN)
        seen = []

        def evaluate(majors, _hcp):
            seen.append(majors)
            return False, False

        decision = self.module.choose(replace(state, pass_blast_notrump_evaluator=evaluate))
        assert decision is not None
        self.assertEqual(decision.call, bid("2NT"))
        self.assertEqual(seen, [(S,)])

    def test_opponents_preempt_removes_impossible_major_from_simulation(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        initial = replace(
            context((bid("2H"), bid("2S"), P), (2, 3, 4, 4)),
            hand=HandProfile(14, (2, 3, 4, 4)),
        )
        replayed = _context_with_public_signals(initial, system.modules, system.fallback)
        self.assertIs(replayed.fit_states[H].public, PublicFitState.FIT_REJECTED)
        self.assertIs(replayed.fit_states[H].private, PrivateFitState.NO_FIT)
        self.assertIs(replayed.fit_states[S].private, PrivateFitState.NOT_YET_KNOWN)
        seen = []

        def evaluate(majors, hcp):
            seen.append((majors, hcp))
            return False, False

        self.module.choose(replace(replayed, pass_blast_notrump_evaluator=evaluate))
        self.assertEqual(seen[0][0], (S,))
        generator = AuctionStateGenerator(system.modules, fallback=system.fallback)
        for index, entry in enumerate(initial.auction):
            generator.advance(entry, replace(initial, auction=initial.auction[:index], seat=entry.seat))
        self.assertEqual(generator.context_for(initial).fit_states, replayed.fit_states)

    def test_fit_uses_both_opponents_promises_not_just_their_bid_suit(self) -> None:
        for hearts, expected in ((2, PrivateFitState.NOT_YET_KNOWN), (3, PrivateFitState.NO_FIT)):
            with self.subTest(other_opponent_hearts=hearts):
                signals = _parse_public_signals([
                    {"after_opening_calls": [], "on_opening": True, "call": "1C",
                     "suit_lengths": {"hearts": {"min": 3}}},
                    {"opening_call": "1C", "after_opening_calls": ["1S"], "call": "2C",
                     "suit_lengths": {"hearts": {"min": hearts}}},
                ], {})
                module = BiddingModule("info", "1", "info", (), public_signals=signals)
                state = _context_with_public_signals(
                    context((bid("1C"), bid("1S"), bid("2C")), (2, 3, 4, 4)), (module,), P,
                )
                self.assertIs(state.fit_states[H].private, expected)

    def test_multiple_calls_propagate_suit_totals_without_publishing_private_cards(self) -> None:
        signals = _parse_public_signals([
            {"after_opening_calls": [], "on_opening": True, "call": "1S",
             "suit_lengths": {"spades": {"min": 5}}},
            {"opening_call": "1S", "after_opening_calls": ["PASS", "1NT", "PASS"], "call": "2D",
             "suit_lengths": {"diamonds": {"min": 5}, "clubs": {"min": 2}}},
        ], {})
        module = BiddingModule("info", "1", "info", (), public_signals=signals)
        initial = context((bid("1S"), P, bid("1NT"), P, bid("2D"), P), (2, 6, 3, 2))
        state = _context_with_public_signals(initial, (module,), P)
        self.assertEqual(state.fit_states[H].partner_length.maximum, 1)
        self.assertIs(state.fit_states[H].public, PublicFitState.FIT_UNKNOWN)
        self.assertIs(state.fit_states[H].private, PrivateFitState.NO_FIT)
        generator = AuctionStateGenerator((module,), initial, fallback=P)
        alternate = generator.context_for(replace(initial, hand=HandProfile(10, (2, 7, 2, 2))))
        self.assertIs(alternate.fit_states[H].private, PrivateFitState.NOT_YET_KNOWN)
        self.assertEqual(alternate.fit_states[H].public, state.fit_states[H].public)
        self.assertEqual(alternate.fit_states[H].partner_length, state.fit_states[H].partner_length)
        self.assertEqual(generator.context_for(initial).fit_states, state.fit_states)

    def test_opponents_upper_bounds_can_establish_a_fit(self) -> None:
        signals = _parse_public_signals([
            {"after_opening_calls": [], "on_opening": True, "call": "1C",
             "suit_lengths": {"spades": {"min": 4}, "diamonds": {"min": 4}, "clubs": {"min": 3}}},
            {"opening_call": "1C", "after_opening_calls": ["1S"], "call": "2D",
             "suit_lengths": {"hearts": {"max": 3}}},
        ], {})
        module = BiddingModule("info", "1", "info", (), public_signals=signals)
        state = _context_with_public_signals(
            context((bid("1C"), bid("1S"), bid("2D")), (2, 3, 4, 4)), (module,), P,
        )
        self.assertIs(state.fit_states[H].public, PublicFitState.FIT_ESTABLISHED)
        self.assertIs(state.fit_states[H].private, PrivateFitState.FIT)

    def test_inconsistent_public_suit_lengths_are_reported(self) -> None:
        signals = _parse_public_signals([
            {"after_opening_calls": [], "on_opening": True, "call": "1C",
             "suit_lengths": {"hearts": {"min": 7}}},
            {"opening_call": "1C", "after_opening_calls": [], "call": "1S",
             "suit_lengths": {"hearts": {"min": 7}}},
        ], {})
        module = BiddingModule("info", "1", "info", (), public_signals=signals)
        with self.assertRaisesRegex(RuntimeError, "inconsistent .* length constraints"):
            _context_with_public_signals(context((bid("1C"), bid("1S"))), (module,), P)

    def test_notrump_invitation_responses(self) -> None:
        initial = replace(
            context((bid("1D"), P, bid("2NT"), P)),
            pass_blast_invitation=True, own_hcp_range=(12, 16),
        )
        for hcp, fit, expected in (
            (12, False, P), (14, False, P), (15, False, bid("3NT")),
            (14, True, bid("3H")), (15, True, bid("4H")),
        ):
            fits = dict(initial.fit_states)
            if fit:
                fits[H] = SuitFitAssessment(private=PrivateFitState.FIT)
            decision = self.module.choose(replace(
                initial, hand=HandProfile(hcp, (3, 3, 3, 4)), fit_states=fits,
            ))
            assert decision is not None
            self.assertEqual(decision.call, expected)
        fits = dict(initial.fit_states)
        fits[H] = SuitFitAssessment(private=PrivateFitState.FIT)
        seen = []

        def evaluate(candidates):
            seen.append(candidates)
            return candidates[1]

        decision = self.module.choose(replace(
            initial, fit_states=fits, own_hcp_range=(0, 37),
            pass_blast_response_evaluator=evaluate,
        ))
        assert decision is not None
        self.assertEqual(decision.call, bid("4H"))
        self.assertEqual(seen, [(bid("3H"), bid("4H"))])

    def test_notrump_signals_and_replay(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule("open", RuleCondition(
                no_contract_bid=True, min_hcp=12, max_hcp=15,
                suit_lengths=((H, 5, None),),
            ), (bid("1H"),)),
        ))
        system = CompositeBiddingSystem("test", "1", "test", (opening, self.module), P)
        for call, game_force in (("2NT", False), ("3NT", True)):
            replay = context((bid("1H"), P, bid(call), P), (3, 5, 3, 2))
            state = _context_with_public_signals(replay, system.modules, P)
            self.assertEqual(state.pass_blast_invitation, not game_force)
            self.assertEqual(state.invitation, not game_force)
            self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, game_force)
            self.assertLessEqual(state.fit_states[H].partner_length.maximum, 2)
            if not game_force:
                self.assertEqual(system.choose_call(replace(
                    replay, hand=HandProfile(12, (3, 5, 3, 2)),
                )), P)
                self.assertEqual(system.choose_call(replace(
                    replay, hand=HandProfile(15, (3, 5, 3, 2)),
                )), bid("3NT"))
                completed = context((bid("1H"), P, bid("2NT"), P, bid("3NT"), P))
                after = _context_with_public_signals(completed, system.modules, P)
                self.assertEqual(after.partner_hcp_range, (14, 15))
                condition = system.dealer_call_condition(replay, bid("3NT"))
                self.assertIn("(hcp(north) > 13)", condition.expressions)

    def test_notrump_invitation_and_game_force_find_private_fit(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule("open", RuleCondition(
                no_contract_bid=True, min_hcp=12, max_hcp=15,
                suit_lengths=((H, 4, None),),
            ), (bid("1D"),)),
            BiddingRule("response", RuleCondition(
                opening_call=bid("1D"), after_opening_calls=(P,),
                suit_lengths=((H, 3, None),),
            ), (bid("1H"),)),
            BiddingRule("rebid", RuleCondition(
                opening_call=bid("1D"), after_opening_calls=(P, bid("1H"), P),
                suit_lengths=((S, 4, None),),
            ), (bid("1S"),)),
        ))
        game_force = load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml")
        system = CompositeBiddingSystem(
            "test", "1", "test", (opening, game_force, self.module), P,
        )
        prefix = (bid("1D"), P, bid("1H"), P, bid("1S"), P)
        inviter = context(prefix, (3, 3, 4, 3))
        for game, expected in ((False, bid("2NT")), (True, bid("3NT"))):
            decision = system.choose_call(replace(
                inviter, pass_blast_notrump_evaluator=lambda _majors, _hcp: (game, False),
            ))
            self.assertEqual(decision, expected)
        for invitation, hcp, expected in (
            ("2NT", 12, bid("3H")), ("2NT", 15, bid("4H")),
            ("3NT", 12, bid("4H")),
        ):
            responder = context(prefix + (bid(invitation), P), (4, 5, 2, 2))
            self.assertEqual(system.choose_call(replace(
                responder, hand=HandProfile(hcp, (4, 5, 2, 2)),
            )), expected)
        replay = context(prefix + (bid("2NT"), P, bid("3H"), P))
        state = _context_with_public_signals(replay, system.modules, P)
        self.assertIs(state.fit_states[H].public, PublicFitState.FIT_ESTABLISHED)
        self.assertEqual(state.partner_hcp_range, (12, 13))

    def test_public_signals_dealer_constraints_and_replay(self) -> None:
        system = CompositeBiddingSystem("test", "1", "test", (self.openings, self.module), P)
        initial = context((bid("1H"), P), (3, 3, 3, 4))
        before = _context_with_public_signals(initial, system.modules, P)
        self.assertEqual(before.partner_hcp_range, (7, 37))
        self.assertEqual(before.fit_states[H].partner_length.minimum, 5)
        decision = system.choose_call(replace(
            initial, pass_blast_invite_evaluator=lambda calls, _s, _h: (calls[0], calls[1]),
        ))
        self.assertEqual(decision, bid("3H"))
        condition = system.dealer_call_condition(initial, bid("3H"))
        self.assertIn("(hearts(south) >= 3)", condition.expressions)
        replay = context((bid("1H"), P, bid("3H"), P))
        replayed = _context_with_public_signals(replay, system.modules, P)
        self.assertIs(replayed.fit_states[H].public, PublicFitState.FIT_ESTABLISHED)
        self.assertTrue(replayed.invitation)
        self.assertGreaterEqual(replayed.fit_states[H].partner_length.minimum, 3)

        # A pass, including the fallback when there is no fit, conveys no new fit.
        after_pass = context((bid("2H"), P, P, P))
        state = _context_with_public_signals(after_pass, (self.module,), P)
        self.assertIs(state.fit_states[H].public, PublicFitState.FIT_UNKNOWN)

    def test_existing_auction_logic_blocks_even_when_hand_does_not_match(self) -> None:
        prior = BiddingModule("prior", "1", "prior", (
            BiddingRule("strong", RuleCondition(no_contract_bid=False, min_hcp=30), (bid("2H"),)),
        ))
        system = CompositeBiddingSystem("test", "1", "test", (self.openings, prior, self.module), P)
        initial = context((bid("1H"), P))
        self.assertEqual(system.choose_call(initial), P)
        replay = context((bid("1H"), P, bid("2H"), P))
        state = _context_with_public_signals(replay, system.modules, P)
        self.assertIs(state.fit_states[H].public, PublicFitState.FIT_UNKNOWN)

    def test_limited_raise_and_opening_inference(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        calls = (P, P, P, bid("1C"), P, bid("1H"), P, bid("2H"), P)
        initial = context(calls, (2, 4, 4, 3))
        state = _context_with_public_signals(initial, system.modules, P)
        self.assertEqual(state.partner_hcp_range, (7, 14))
        self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
        self.assertEqual(state.fit_states[S].partner_length.maximum, 4)
        self.assertIs(state.fit_states[S].private, PrivateFitState.NO_FIT)
        opening = _context_with_public_signals(
            context((bid("1C"), P), (3, 3, 4, 3)), system.modules, P,
        )
        self.assertFalse(opening.has_tag(opening.seat.next.next, "limited_hand"))
        self.assertGreaterEqual(opening.fit_states[S].partner_length.maximum, 5)
        minimum_opener = HandProfile(7, (0, 3, 0, 10))
        self.assertEqual(system.choose_call(replace(
            context((P, P, P)), hand=minimum_opener,
        )), bid("1C"))
        self.assertEqual(system.choose_call(replace(
            context((bid("1C"), P, bid("1H"), P)), hand=minimum_opener,
        )), bid("2H"))
        self.assertEqual(system.choose_call(replace(
            initial, pass_blast_notrump_evaluator=lambda _majors, _hcp: (False, False),
        )), bid("2NT"))

    def test_limited_tag_is_public_seat_specific_and_not_inferred_from_hcp(self) -> None:
        module = load_module(ROOT / "systems/modules/1m-1M.toml")
        calls = (bid("1D"), P, bid("1H"), P, bid("2H"), P)
        initial = context(calls)
        tagged = _context_with_public_signals(initial, (module,), P)
        self.assertTrue(tagged.has_tag(tagged.seat.next.next, "limited_hand"))
        self.assertEqual(tagged.partner_hcp_range, (0, 37))
        condition = RuleCondition(required_tags=(("partner", frozenset({"limited_hand"})),))
        self.assertTrue(condition.matches_public_context(tagged))

        other_side = _context_with_public_signals(context(calls + (P,)), (module,), P)
        self.assertFalse(other_side.has_tag(other_side.seat.next.next, "limited_hand"))
        self.assertTrue(other_side.has_tag(Seat.NORTH, "limited_hand"))
        without_tag = _context_with_public_signals(initial, (), P)
        self.assertFalse(without_tag.has_tag(without_tag.seat.next.next, "limited_hand"))
        self.assertFalse(condition.matches_public_context(
            replace(without_tag, partner_hcp_range=(12, 14)),
        ))

    def test_multiple_public_tags_are_replayed_and_removed_per_seat(self) -> None:
        signals = _parse_public_signals([
            {"after_opening_calls": ["PASS"], "call": "1D", "add_tags": ["alpha", "beta"]},
            {"after_opening_calls": ["PASS", "1D", "PASS"], "call": "1H", "add_tags": ["gamma"]},
            {"after_opening_calls": ["PASS", "1D", "PASS", "1H", "PASS"],
             "call": "2H", "remove_tags": ["alpha"]},
        ], {})
        module = BiddingModule("tags", "1", "tags", (), public_signals=signals)
        calls = (bid("1C"), P, bid("1D"), P, bid("1H"), P, bid("2H"), P)
        state = _context_with_public_signals(context(calls), (module,), P)
        self.assertEqual(state.public_tags[Seat.SOUTH], frozenset({"beta"}))
        self.assertEqual(state.public_tags[Seat.NORTH], frozenset({"gamma"}))
        condition = _parse_condition(
            {"tags": {"self": ["gamma"], "partner": ["beta"]}}, 0, {},
        )
        self.assertTrue(condition.matches_public_context(state))
        self.assertFalse(_parse_condition(
            {"tags": {"partner": ["alpha"]}}, 0, {},
        ).matches_public_context(state))
        with self.assertRaises(ValueError):
            _parse_condition({"tags": {"partner": ["beta", "beta"]}}, 0, {})
        with self.assertRaises(ValueError):
            _parse_public_signals([
                {"after_opening_calls": ["PASS"], "call": "1D",
                 "add_tags": ["alpha"], "remove_tags": ["alpha"]},
            ], {})

    def test_opening_tag_is_available_after_passed_hand(self) -> None:
        for calls in ((bid("1NT"), P), (P, bid("1NT"), P)):
            with self.subTest(calls=calls):
                state = _context_with_public_signals(context(calls), (self.openings,), P)
                self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_two_value_public_bid_ranges_limit_the_caller(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule("open", RuleCondition(
                no_contract_bid=True, min_hcp=20, max_hcp=21,
            ), (bid("1C"),)),
        ))
        condition = RuleCondition(
            opening_call=bid("1C"), after_opening_calls=(P,), min_hcp=10, max_hcp=11,
        )
        response = BiddingModule("response", "1", "response", (
            BiddingRule("limited", condition, (bid("1D"),)),
        ))
        opening_state = _context_with_public_signals(
            context((bid("1C"), P)), (opening, response), P,
        )
        self.assertFalse(opening_state.has_tag(Seat.NORTH, "limited_hand"))

        calls = (bid("1C"), P, bid("1D"), P)
        for prefix in ((), (P, P)):
            with self.subTest(passed=bool(prefix)):
                state = _context_with_public_signals(
                    context(prefix + calls), (opening, response), P,
                )
                self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

        for minimum, maximum in ((10, 10), (10, 12)):
            with self.subTest(minimum=minimum, maximum=maximum):
                other = replace(response, rules=(
                    replace(response.rules[0], condition=replace(
                        condition, min_hcp=minimum, max_hcp=maximum,
                    )),
                ))
                state = _context_with_public_signals(context(calls), (opening, other), P)
                self.assertFalse(state.has_tag(Seat.SOUTH, "limited_hand"))

        for alternate in (
            BiddingRule("wide", replace(condition, min_hcp=8, max_hcp=12), (bid("1D"),)),
            BiddingRule("overlap", replace(condition, min_hcp=11, max_hcp=12), (bid("1D"),)),
            BiddingRule("private", replace(condition, min_hcp=8, max_hcp=12),
                        (bid("1D"),), private_only=True),
            BiddingRule("private-simulation", replace(condition, min_hcp=8, max_hcp=12),
                        (), private_only=True, xynt_major_simulation=True),
        ):
            other = replace(response, rules=(*response.rules, alternate))
            state = _context_with_public_signals(context(calls), (opening, other), P)
            self.assertFalse(state.has_tag(Seat.SOUTH, "limited_hand"))

        advertised = replace(response, public_signals=_parse_public_signals([{
            "opening_call": "1C", "after_opening_calls": ["PASS"], "call": "1D",
            "min_hcp": 10, "max_hcp": 11,
        }], {}))
        other = BiddingModule("other", "1", "other", (
            BiddingRule("wide", replace(condition, min_hcp=8, max_hcp=12), (bid("1D"),)),
        ))
        state = _context_with_public_signals(context(calls), (opening, advertised, other), P)
        self.assertFalse(state.has_tag(Seat.SOUTH, "limited_hand"))

        state = _context_with_public_signals(context(calls), (opening, response), bid("1D"))
        self.assertFalse(state.has_tag(Seat.SOUTH, "limited_hand"))
        state = _context_with_public_signals(context(calls), (opening, response), None)
        self.assertFalse(state.has_tag(Seat.SOUTH, "limited_hand"))

        forcing = replace(response, public_signals=_parse_public_signals([{
            "opening_call": "1C", "after_opening_calls": ["PASS"], "call": "1D",
            "establishes_game_force": True,
        }], {}))
        state = _context_with_public_signals(context(calls), (opening, forcing), P)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertFalse(state.has_tag(Seat.SOUTH, "limited_hand"))

    def test_strong_two_club_notrump_rebid_is_not_automatically_limited(self) -> None:
        system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        calls = tuple(call for text in ("2C", "2D", "2NT") for call in (bid(text), P))
        for passed in (False, True):
            with self.subTest(passed=passed):
                state = _context_with_public_signals(
                    context(((P, P) if passed else ()) + calls),
                    system.modules, system.fallback,
                )
                self.assertEqual(state.partner_hcp_range, (22, 23))
                self.assertFalse(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_major_raise_tags_include_dutch_one_heart_one_spade(self) -> None:
        calls = (bid("1H"), P, bid("1S"), P, bid("2S"), P)
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            with self.subTest(system=system_name):
                system = load_system(ROOT / "systems" / system_name)
                state = _context_with_public_signals(context(calls), system.modules, P)
                self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_weak_jump_shifts_use_pass_blast_invite(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            sequences = [("1D", "2H"), ("1D", "2S"), ("1H", "2S")]
            if system_name == "dutch-doubleton.toml":
                sequences.extend(("1C", response) for response in ("2D", "2H", "2S"))
            for opening, response in sequences:
                calls = tuple(call for text in (opening, response) for call in (bid(text), P))
                shape = (3, 5, 3, 2) if opening == "1H" else (3, 3, 4, 3)
                for passed in (False, True):
                    with self.subTest(system=system_name, opening=opening,
                                      response=response, passed=passed):
                        opener = context(((P, P) if passed else ()) + calls, shape)
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
                        self.assertFalse(state.invitation)
                        self.assertEqual(state.partner_hcp_range, (4, 8) if opening == "1C" else (0, 8))
                        self.assertEqual(
                            state.fit_states[Denomination(response[1:])].partner_length.minimum, 6,
                        )
                        seen = []

                        def major(candidates, suit, hcp):
                            seen.append(("major", suit, hcp))
                            return candidates[0], candidates[1]

                        def notrump(majors, hcp):
                            seen.append(("notrump", majors, hcp))
                            return False, False

                        selected = system.choose_call(replace(
                            opener, pass_blast_invite_evaluator=major,
                            pass_blast_notrump_evaluator=notrump,
                        ))
                        if response == "2D":
                            self.assertEqual(selected, bid("2NT"))
                            self.assertEqual(seen[0][0], "notrump")
                        else:
                            self.assertEqual(selected, bid("3" + response[1:]))
                            self.assertEqual(seen[0][0], "major")
                        self.assertEqual(len(seen), 1)

    def test_explicit_stayman_and_jacoby_limited_meanings(self) -> None:
        system = load_system(ROOT / "systems/standard-stayman-jacoby.toml")
        for calls in (
            (bid("1NT"), P, bid("2C"), P, bid("2D"), P, bid("2NT"), P),
            (bid("1NT"), P, bid("2H"), P, bid("2S"), P, bid("3S"), P),
        ):
            with self.subTest(calls=calls):
                state = _context_with_public_signals(context(calls), system.modules, P)
                self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_xynt_invitations_explicitly_limit_responder(self) -> None:
        system = load_system(ROOT / "systems/standard-2-1-gf.toml")
        for calls, limited in (
            ((bid("1D"), P, bid("1H"), P, bid("1NT"), P, bid("2C"), P,
              bid("2D"), P, bid("2H"), P), True),
            ((bid("1C"), P, bid("1S"), P, bid("1NT"), P, bid("2C"), P,
              bid("2D"), P, bid("2NT"), P), True),
            ((bid("1D"), P, bid("1H"), P, bid("1NT"), P, bid("2C"), P), False),
            ((bid("1D"), P, bid("1H"), P, bid("1NT"), P, bid("2D"), P), False),
        ):
            with self.subTest(calls=calls):
                state = _context_with_public_signals(context(calls), system.modules, P)
                self.assertEqual(state.has_tag(Seat.SOUTH, "limited_hand"), limited)

    def test_lower_suit_invitations_explicitly_limit_responder(self) -> None:
        cases = (
            (("1D", "1H", "2C", "2H"), True),
            (("1D", "1S", "2C", "3D"), True),
            (("1H", "1S", "2C", "2NT"), True),
            (("1S", "1NT", "2D", "3D"), True),
            (("1D", "1H", "2C", "2D"), True),
            (("1D", "1H", "2C", "2S"), False),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for sequence, limited in cases:
                calls = tuple(call for text in sequence for call in (bid(text), P))
                for passed in (False, True):
                    with self.subTest(system=system_name, sequence=sequence, passed=passed):
                        state = _context_with_public_signals(
                            context(((P, P) if passed else ()) + calls),
                            system.modules, system.fallback,
                        )
                        self.assertEqual(state.has_tag(state.seat.next.next, "limited_hand"), limited)

    def test_opening_suit_preferences_limit_responder_except_xynt(self) -> None:
        preferences = (
            ("1D", "1H", "1S", "2D"),
            ("1D", "1H", "2C", "2D"),
            ("1D", "1S", "2C", "2D"),
            ("1D", "1NT", "2C", "2D"),
            ("1H", "1S", "2C", "2H"),
            ("1H", "1S", "2D", "2H"),
            ("1H", "1NT", "2C", "2H"),
            ("1H", "1NT", "2D", "2H"),
            ("1S", "1NT", "2C", "2S"),
            ("1S", "1NT", "2D", "2S"),
            ("1S", "1NT", "2H", "2S"),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            cases = [(sequence, True) for sequence in preferences]
            cases.extend([
                (("1C", "1H", "1NT", "2C"), False),
                (("1D", "1H", "1NT", "2D"), False),
                (("1H", "1S", "2C", "2D"), False),
            ])
            if system_name == "dutch-doubleton.toml":
                cases.extend([
                    (("1C", "1D", "1H", "2C"), True),
                    (("1C", "1D", "1S", "2C"), True),
                ])
            for sequence, limited in cases:
                calls = tuple(call for text in sequence for call in (bid(text), P))
                for passed in (False, True):
                    with self.subTest(system=system_name, sequence=sequence, passed=passed):
                        state = _context_with_public_signals(
                            context(((P, P) if passed else ()) + calls),
                            system.modules, system.fallback,
                        )
                        self.assertEqual(state.has_tag(state.seat.next.next, "limited_hand"), limited)

    def test_diamond_preference_is_limited_not_invitational(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for passed in (False, True):
                calls = tuple(call for text in ("1D", "1H", "1S", "2D") for call in (bid(text), P))
                with self.subTest(system=system_name, passed=passed):
                    opener = context(((P, P) if passed else ()) + calls)
                    state = _context_with_public_signals(opener, system.modules, system.fallback)
                    self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
                    self.assertFalse(state.invitation)
                    seen = []

                    def evaluate(candidates, hcp):
                        seen.append((candidates, hcp))
                        return P

                    self.assertEqual(system.choose_call(replace(
                        opener, opposite_hcp_simulation_evaluator=evaluate,
                        pass_blast_notrump_evaluator=lambda _majors, _hcp: (False, True),
                    )), P)
                    self.assertEqual(seen, [])
                    without_pass_blast = replace(system, modules=tuple(
                        module for module in system.modules if module.module_id != "pass-blast-invite"
                    ))
                    self.assertEqual(without_pass_blast.choose_call(replace(
                        opener, opposite_hcp_simulation_evaluator=evaluate,
                    )), P)
                    self.assertEqual(len(seen), 1)

    def test_weak_long_minor_rebids_limit_responder(self) -> None:
        sequences = (
            ("1D", "1NT", "2D", "3C"),
            ("1H", "1NT", "2C", "2D"),
            ("1H", "1NT", "2D", "3C"),
            ("1S", "1NT", "2C", "2D"),
            ("1S", "1NT", "2D", "3C"),
            ("1S", "1NT", "2H", "3C"),
            ("1S", "1NT", "2H", "3D"),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for sequence in sequences:
                calls = tuple(call for text in sequence for call in (bid(text), P))
                for passed in (False, True):
                    with self.subTest(system=system_name, sequence=sequence, passed=passed):
                        state = _context_with_public_signals(
                            context(((P, P) if passed else ()) + calls),
                            system.modules, system.fallback,
                        )
                        self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
                        self.assertFalse(state.invitation)

    def test_weak_heart_rebid_after_spade_notrump_is_limited(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for rebid in ("2C", "2D"):
                calls = tuple(call for text in ("1S", "1NT", rebid, "2H")
                              for call in (bid(text), P))
                for passed in (False, True):
                    with self.subTest(system=system_name, rebid=rebid, passed=passed):
                        state = _context_with_public_signals(
                            context(((P, P) if passed else ()) + calls),
                            system.modules, system.fallback,
                        )
                        self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
                        self.assertFalse(state.invitation)

    def test_jump_minor_rebids_are_limited_and_use_existing_simulation(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for opening, rebid in (("1C", "3C"), ("1D", "3D")):
                for response in ("1H", "1S"):
                    calls = tuple(call for text in (opening, response, rebid)
                                  for call in (bid(text), P))
                    for passed in (False, True):
                        with self.subTest(system=system_name, calls=calls, passed=passed):
                            responder = context(((P, P) if passed else ()) + calls)
                            state = _context_with_public_signals(
                                responder, system.modules, system.fallback,
                            )
                            self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
                            seen = []

                            def evaluate(candidates, hcp):
                                seen.append((candidates, hcp))
                                return P

                            self.assertEqual(system.choose_call(replace(
                                responder, opposite_hcp_simulation_evaluator=evaluate,
                            )), P)
                            self.assertEqual(len(seen), 1)

            calls = tuple(call for text in ("1C", "1H", "3C") for call in (bid(text), P))
            responder = replace(context(calls), hand=HandProfile(8, (2, 6, 2, 3)))
            self.assertEqual(system.choose_call(responder), bid("3H"))

    def test_dutch_one_club_one_diamond_jump_rebid_is_limited(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        calls = tuple(call for text in ("1C", "1D", "3C") for call in (bid(text), P))
        for passed in (False, True):
            with self.subTest(passed=passed):
                responder = context(((P, P) if passed else ()) + calls)
                state = _context_with_public_signals(responder, system.modules, system.fallback)
                self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
                seen = []

                def evaluate(candidates, hcp):
                    seen.append((candidates, hcp))
                    return P

                self.assertEqual(system.choose_call(replace(
                    responder, opposite_hcp_simulation_evaluator=evaluate,
                )), P)
                self.assertEqual(len(seen), 1)

    def test_dutch_four_four_major_response_is_not_tagged(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        calls = tuple(call for text in ("1C", "1D", "1H", "1NT") for call in (bid(text), P))
        for passed in (False, True):
            with self.subTest(passed=passed):
                state = _context_with_public_signals(
                    context(((P, P) if passed else ()) + calls),
                    system.modules, system.fallback,
                )
                self.assertFalse(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_one_notrump_responder_rebids_are_limited(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            sequences = [("1D", "1H", "1S", "1NT")]
            if system_name == "dutch-doubleton.toml":
                sequences.extend([
                    ("1C", "1D", "1S", "1NT"),
                    ("1C", "1H", "1S", "1NT"),
                ])
            for sequence in sequences:
                calls = tuple(call for text in sequence for call in (bid(text), P))
                for passed in (False, True):
                    with self.subTest(system=system_name, sequence=sequence, passed=passed):
                        state = _context_with_public_signals(
                            context(((P, P) if passed else ()) + calls),
                            system.modules, system.fallback,
                        )
                        self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_dutch_long_diamond_responses_are_limited(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for rebid in ("1H", "1S"):
            calls = tuple(call for text in ("1C", "1D", rebid, "2D") for call in (bid(text), P))
            for passed in (False, True):
                with self.subTest(rebid=rebid, passed=passed):
                    state = _context_with_public_signals(
                        context(((P, P) if passed else ()) + calls),
                        system.modules, system.fallback,
                    )
                    self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_dutch_spade_raise_is_limited_including_four_four_majors(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for hcp, shape in ((6, (4, 2, 3, 4)), (7, (4, 2, 3, 4)),
                           (8, (4, 4, 3, 2)), (9, (4, 4, 3, 2))):
            with self.subTest(hcp=hcp):
                hand = HandProfile(hcp, shape)
                self.assertEqual(system.choose_call(replace(
                    context((bid("1C"), P)), hand=hand,
                )), bid("1D"))
                calls = tuple(call for text in ("1C", "1D", "1S") for call in (bid(text), P))
                self.assertEqual(system.choose_call(replace(context(calls), hand=hand)), bid("2S"))

        calls = tuple(call for text in ("1C", "1D", "1S", "2S") for call in (bid(text), P))
        for passed in (False, True):
            with self.subTest(passed=passed):
                state = _context_with_public_signals(
                    context(((P, P) if passed else ()) + calls),
                    system.modules, system.fallback,
                )
                self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_dutch_ten_to_eleven_hcp_rebids_are_limited(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for final in ("2NT", "3S"):
            calls = tuple(call for text in ("1C", "1D", "1S", final) for call in (bid(text), P))
            for passed in (False, True):
                with self.subTest(final=final, passed=passed):
                    state = _context_with_public_signals(
                        context(((P, P) if passed else ()) + calls),
                        system.modules, system.fallback,
                    )
                    self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))

    def test_responder_suit_rebids_are_limited_with_reverse_exception(self) -> None:
        sequences = (
            ("1C", "1D", "2C", "2D"),
            ("1C", "1H", "1S", "2H"),
            ("1C", "1H", "2C", "2H"),
            ("1C", "1S", "2C", "2S"),
            ("1D", "1H", "1S", "2H"),
            ("1D", "1H", "2C", "2H"),
            ("1D", "1H", "2D", "2H"),
            ("1D", "1S", "2C", "2S"),
            ("1D", "1S", "2D", "2S"),
            ("1H", "1S", "2C", "2S"),
            ("1H", "1S", "2D", "2S"),
            ("1H", "1S", "2H", "2S"),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            cases = [(sequence, True) for sequence in sequences]
            cases.extend([
                (("1D", "1S", "2H", "2S"), False),
                (("1D", "1NT", "2D", "2NT"), True),
                (("1D", "1H", "1NT", "2D"), False),
                (("1C", "1H", "2D", "2H"), False),
                (("1C", "1S", "2D", "2S"), False),
                (("1C", "1S", "2H", "2S"), False),
            ])
            for sequence, limited in cases:
                calls = tuple(call for text in sequence for call in (bid(text), P))
                for passed in (False, True):
                    with self.subTest(system=system_name, sequence=sequence, passed=passed):
                        state = _context_with_public_signals(
                            context(((P, P) if passed else ()) + calls),
                            system.modules, system.fallback,
                        )
                        self.assertEqual(state.has_tag(state.seat.next.next, "limited_hand"), limited)
                        if sequence in (
                            ("1C", "1H", "2D", "2H"),
                            ("1C", "1S", "2D", "2S"),
                            ("1C", "1S", "2H", "2S"),
                        ):
                            self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_reverse_relay_minimum_rebids_limit_opener(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        sequences = (
            ("1D", "1NT", "2H", "2NT", "3D"),
            ("1D", "1NT", "2S", "2NT", "3D"),
            ("1D", "1S", "2H", "2NT", "3D"),
            ("1C", "1D", "2D", "2NT", "3C"),
            ("1C", "1D", "1H", "1S", "2H", "2NT", "3C"),
            ("1C", "1D", "1H", "1S", "2S", "2NT", "3C"),
        )
        for sequence in sequences:
            for final, limited in ((sequence[-1], True), ("3NT", False)):
                calls = tuple(call for text in (*sequence[:-1], final)
                              for call in (bid(text), P))
                for passed in (False, True):
                    with self.subTest(sequence=sequence, final=final, passed=passed):
                        state = _context_with_public_signals(
                            context(((P, P) if passed else ()) + calls),
                            system.modules, system.fallback,
                        )
                        self.assertEqual(state.has_tag(state.seat.next.next, "limited_hand"), limited)

        calls = tuple(call for text in sequences[0] for call in (bid(text), P))
        responder = replace(context(calls), hand=HandProfile(8, (3, 4, 3, 3)))
        self.assertEqual(system.choose_call(responder), bid("3H"))

        calls = tuple(call for text in sequences[0] for call in (bid(text), P))
        seen = []

        def evaluate(candidates, hcp):
            seen.append((candidates, hcp))
            return P

        self.assertEqual(system.choose_call(replace(
            context(calls, (3, 2, 3, 5)), opposite_hcp_simulation_evaluator=evaluate,
        )), P)
        self.assertEqual(len(seen), 1)

    def test_conflicting_call_meanings_do_not_leak_a_tag(self) -> None:
        other_opening = BiddingModule("other", "1", "other", (
            BiddingRule("open", RuleCondition(no_contract_bid=True), (bid("1NT"),)),
        ))
        initial = context((bid("1NT"), P))
        state = _context_with_public_signals(
            initial, (other_opening, self.openings), P,
        )
        self.assertFalse(state.has_tag(state.seat.next.next, "limited_hand"))
        tagged_opening = replace(other_opening, public_signals=self.openings.public_signals)
        for shape in ((3, 3, 3, 4), (0, 0, 0, 13)):
            state = _context_with_public_signals(
                context((bid("1NT"), P), shape), (tagged_opening, self.openings), P,
            )
            self.assertTrue(state.has_tag(state.seat.next.next, "limited_hand"))
        unknown = _context_with_public_signals(
            initial, (self.openings,), OutOfBookDecision.OUT_OF_BOOK,
        )
        self.assertFalse(unknown.has_tag(unknown.seat.next.next, "limited_hand"))

    def test_tag_only_signal_does_not_claim_auction(self) -> None:
        signals = _parse_public_signals([
            {"after_opening_calls": ["PASS"], "call": "2D", "add_tags": ["example"]},
        ], {})
        metadata = BiddingModule("metadata", "1", "metadata", (), public_signals=signals)
        system = CompositeBiddingSystem("test", "1", "test", (metadata, self.module), P)
        decision = system.choose_call(replace(
            context((bid("1D"), P)),
            pass_blast_notrump_evaluator=lambda _majors, _hcp: (False, False),
        ))
        self.assertEqual(decision, bid("2NT"))

    def test_forced_call_is_not_replayed_as_pass_blast_invitation(self) -> None:
        signals = _parse_public_signals([{
            "after_opening_calls": ["PASS"], "call": "1H",
            "establishes_one_round_force": True,
        }], {})
        forcing = BiddingModule("forcing", "1", "forcing", (), public_signals=signals)
        calls = (bid("1C"), P, bid("1H"), P, bid("2NT"), P)
        state = _context_with_public_signals(context(calls), (forcing, self.module), P)
        self.assertFalse(state.pass_blast_invitation)
        self.assertFalse(state.invitation)

    def test_two_notrump_invitation_after_limited_raise(self) -> None:
        for system_name, expected in (
            ("standard-2-1-gf.toml", "3NT"),
            ("dutch-doubleton.toml", "4H"),
        ):
            system = load_system(ROOT / "systems" / system_name)
            calls = (bid("1C"), P, bid("1H"), P, bid("2H"), P, bid("2NT"), P)
            opener = replace(context(calls), hand=HandProfile(13, (4, 4, 3, 2)))
            state = _context_with_public_signals(opener, system.modules, P)
            with self.subTest(system=system_name):
                self.assertTrue(state.pass_blast_invitation)
                self.assertEqual(system.choose_call(opener), bid(expected))

    def test_pass_blast_precedes_limited_hand_at_low_level(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule("open", RuleCondition(no_contract_bid=True), (bid("1D"),)),
        ))
        limited = load_module(ROOT / "systems/modules/after-partner-limited-the-hand.toml")
        system = CompositeBiddingSystem(
            "test", "1", "test", (opening, limited, self.module), P,
        )
        selected = system.choose_call(replace(
            context((bid("1D"), P)),
            pass_blast_notrump_evaluator=lambda _majors, _bounds: (False, False),
            opposite_hcp_simulation_evaluator=lambda _calls, _bounds: self.fail(
                "limited-hand simulation must not take priority"
            ),
        ))
        self.assertEqual(selected, bid("2NT"))

        high = system.choose_call(replace(
            context((bid("2NT"), P)),
            opposite_hcp_simulation_evaluator=lambda calls, _bounds: calls[0],
        ))
        self.assertEqual(high, P)

    def test_competitive_invitation_response_and_dealer_constraints(self) -> None:
        signals = _parse_public_signals([{
            "after_opening_calls": ["1S", "PASS", "2S", "PASS"],
            "call": "3S", "establishes_invitation": True,
            "suit_lengths": {"spades": {"min": 5}},
        }], {})
        source = BiddingModule("competitive", "1", "competitive", (), public_signals=signals)
        invitation = load_module(ROOT / "systems/modules/respond-to-invitational-only.toml")
        system = CompositeBiddingSystem(
            "test", "1", "test", (source, invitation), OutOfBookDecision.OUT_OF_BOOK,
        )
        calls = (bid("1C"), bid("1S"), P, bid("2S"), P, bid("3S"), P)
        initial = context(calls, (3, 3, 3, 4))
        chosen = system.choose_call(replace(
            initial, opposite_hcp_simulation_evaluator=lambda options, _bounds: bid("4S"),
        ))
        self.assertEqual(chosen, bid("4S"))
        assert isinstance(chosen, Bid)
        condition = system.dealer_call_condition(initial, chosen)
        self.assertTrue(condition.selects_call)
        self.assertIn("(spades(west) >= 3)", condition.expressions)
        script = generate_dealer_script(
            perspective=Seat.EAST, hand=CardHand(("AKQJ", "AKQ", "AKQ", "AKQ")),
            auction=context(calls + (bid("4S"), P)).auction,
            partner_system=system, opponent_system=system,
            dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
        )
        self.assertIn("(spades(west) >= 3)", script)

    def test_specific_rules_block_generic_invitation_even_when_hand_does_not_match(self) -> None:
        signals = _parse_public_signals([{
            "after_opening_calls": ["PASS"], "call": "2C",
            "establishes_invitation": True,
        }], {})
        source = BiddingModule("source", "1", "source", (), public_signals=signals)
        specific = BiddingModule("specific", "1", "specific", (
            BiddingRule("strong", RuleCondition(
                after_opening_calls=(P, bid("2C"), P), min_hcp=30,
            ), (bid("2D"),)),
        ))
        invitation = load_module(ROOT / "systems/modules/respond-to-invitational-only.toml")
        initial = context((bid("1C"), P, bid("2C"), P))
        seen: list[tuple] = []

        def evaluate(options, _bounds):
            seen.append(tuple(options))
            return bid("3NT")

        generic = CompositeBiddingSystem("test", "1", "test", (source, invitation), P)
        self.assertEqual(generic.choose_call(replace(initial, opposite_hcp_simulation_evaluator=evaluate)), bid("3NT"))
        blocked = replace(generic, modules=(source, invitation, specific))
        seen.clear()
        self.assertEqual(blocked.choose_call(replace(initial, opposite_hcp_simulation_evaluator=evaluate)), P)
        self.assertEqual(seen, [])
        with self.assertRaises(ValueError):
            blocked.dealer_call_condition(initial, bid("3NT"))

    def test_tagged_limited_hand_applies_in_competition_but_not_over_specific_logic(self) -> None:
        opening = BiddingModule(
            "opening", "1", "opening",
            (BiddingRule("open", RuleCondition(no_contract_bid=True), (bid("1NT"),)),),
            public_signals=_parse_public_signals([{
                "on_opening": True, "after_opening_calls": [], "call": "1NT",
                "add_tags": ["limited_hand"],
            }], {}),
        )
        limited = replace(
            load_module(ROOT / "systems/modules/after-partner-limited-the-hand.toml"),
            enabled_auctions=(),
            enabled_by_tags=(("partner", frozenset({"limited_hand"})),),
        )
        system = CompositeBiddingSystem("test", "1", "test", (opening, limited), P)
        initial = context((bid("1NT"), bid("2C")))
        seen = []

        def evaluate(calls, bounds):
            seen.append((calls, bounds))
            return bid("3NT")

        self.assertEqual(system.choose_call(replace(
            initial, opposite_hcp_simulation_evaluator=evaluate,
        )), bid("3NT"))
        self.assertEqual(len(seen), 1)
        self.assertTrue(system.dealer_call_condition(initial, bid("3NT")).selects_call)

        specific = BiddingModule("specific", "1", "specific", (
            BiddingRule("strong", RuleCondition(
                after_opening_calls=(bid("2C"),), min_hcp=30,
            ), (bid("2D"),)),
        ))
        blocked = replace(system, modules=(opening, limited, specific))
        seen.clear()
        self.assertEqual(blocked.choose_call(replace(
            initial, opposite_hcp_simulation_evaluator=evaluate,
        )), P)
        self.assertEqual(seen, [])

        unknown = context((bid("1C"), bid("2C")))
        self.assertEqual(system.choose_call(replace(
            unknown, opposite_hcp_simulation_evaluator=evaluate,
        )), P)
        self.assertEqual(seen, [])

    def test_system_uses_opening_tag_after_competitive_bid(self) -> None:
        system = load_system(ROOT / "systems/standard-stayman-jacoby.toml")
        initial = context((bid("1NT"), bid("2C")))
        seen = []

        def evaluate(calls, bounds):
            seen.append(bounds)
            return bid("3NT")

        self.assertEqual(system.choose_call(replace(
            initial, opposite_hcp_simulation_evaluator=evaluate,
        )), bid("3NT"))
        self.assertEqual(seen, [(15, 17)])
        self.assertTrue(system.dealer_call_condition(initial, bid("3NT")).selects_call)

    def test_later_one_notrump_system_takes_priority(self) -> None:
        notrump = load_module(ROOT / "systems/modules/1nt-system.toml")
        game_force = load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml")
        system = CompositeBiddingSystem(
            "test", "1", "test", (self.openings, self.module, notrump, game_force), P,
        )
        responder = context((bid("1NT"), P), (5, 4, 1, 3))
        self.assertEqual(system.choose_call(replace(
            responder, pass_blast_notrump_evaluator=lambda _majors, _hcp: (True, False),
        )), bid("2C"))
        self.assertTrue(system.dealer_call_condition(responder, bid("2C")).selects_call)
        opener_hand = HandProfile(15, (2, 3, 4, 4))
        after_stayman = (bid("1NT"), P, bid("2C"), P)
        self.assertEqual(system.choose_call(replace(
            context(after_stayman), hand=opener_hand,
        )), bid("2D"))
        after_two_diamonds = after_stayman + (bid("2D"), P)
        self.assertEqual(system.choose_call(
            context(after_two_diamonds, (5, 4, 1, 3)),
        ), bid("3H"))
        self.assertEqual(system.choose_call(replace(
            context(after_two_diamonds + (bid("3H"), P)), hand=opener_hand,
            simulation_evaluator=lambda candidates: bid("3NT"),
        )), bid("3NT"))
        state = _context_with_public_signals(
            context((bid("1NT"), P, bid("3NT"), P)), system.modules, P,
        )
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(state.fit_states[S].partner_length.maximum, 4)

        mixed = replace(notrump, rules=(self.module.rules[0],) + notrump.rules)
        system = replace(system, modules=(self.openings, mixed))
        self.assertEqual(system.choose_call(replace(
            responder, pass_blast_notrump_evaluator=lambda _majors, _hcp: (True, False),
        )), bid("2C"))
        self.assertTrue(system.dealer_call_condition(responder, bid("2C")).selects_call)

    def test_limited_hand_notrump_game_is_forcing_without_fit_constraints(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule("open", RuleCondition(
                no_contract_bid=True, suit_lengths=((H, 5, None),),
            ), (bid("2S"),)),
        ))
        limited = load_module(ROOT / "systems/modules/after-partner-limited-the-hand.toml")
        system = CompositeBiddingSystem(
            "test", "1", "test", (opening, limited, self.module), P,
        )
        initial = context((bid("2S"), P))
        self.assertEqual(system.choose_call(replace(
            initial, opposite_hcp_simulation_evaluator=lambda _calls, _hcp: bid("3NT"),
        )), bid("3NT"))
        condition = system.dealer_call_condition(initial, bid("3NT"))
        self.assertFalse(any("hearts(south) <" in item for item in condition.expressions))
        replay = _context_with_public_signals(
            context((bid("2S"), P, bid("3NT"), P)), system.modules, P,
        )
        self.assertIs(
            replay.auction_strength, AuctionStrength.GAME_FORCING,
        )
        other = BiddingModule("other", "1", "other", (
            BiddingRule("other-call", RuleCondition(no_contract_bid=False), (bid("3C"),)),
        ))
        replay = _context_with_public_signals(
            context((bid("2S"), P, bid("3NT"), P)),
            (opening, other, limited, self.module), P,
        )
        self.assertIs(replay.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
        ambiguous = replace(other, rules=(
            BiddingRule("other-notrump", RuleCondition(no_contract_bid=False), (bid("3NT"),)),
        ))
        replay = _context_with_public_signals(
            context((bid("2S"), P, bid("3NT"), P)),
            (opening, ambiguous, limited, self.module), P,
        )
        self.assertIs(replay.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)

    def test_enabled_last_in_both_systems(self) -> None:
        for filename in ("dutch-doubleton.toml", "standard-2-1-gf.toml"):
            self.assertEqual(load_system(ROOT / "systems" / filename).modules[-1].module_id,
                             "pass-blast-invite")


class PassBlastSimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        with (ROOT / "dealer/output2.txt").open(encoding="utf-8") as file:
            self.board = next(parse_pbn(file))
        self.auction = (AuctionEntry(Seat.NORTH, bid("1H")), AuctionEntry(Seat.EAST, P))
        self.candidates = (bid("2H"), bid("4H"))
    def rate(self, partner_hcp_range):
        return rate_pass_blast_invite(
            perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=self.auction,
            partner_system=str(ROOT / "systems/passout-cheapest-call.toml"),
            opponent_system=str(ROOT / "systems/passout-cheapest-call.toml"),
            dealer=Seat.NORTH, vulnerability=Vulnerability.NONE, candidates=self.candidates,
            fit_suit=H, n=5, seed=7, partner_hcp_range=partner_hcp_range,
        )

    def test_diamond_candidates_are_rated_together(self) -> None:
        auction = (
            AuctionEntry(Seat.NORTH, bid("1C")),
            AuctionEntry(Seat.EAST, bid("1D")),
            AuctionEntry(Seat.SOUTH, P),
            AuctionEntry(Seat.WEST, bid("2D")),
            AuctionEntry(Seat.NORTH, P),
        )
        candidates = (P, bid("3NT"), bid("5D"))
        ratings = tuple(
            CallRating(call, index)
            for index, call in enumerate(candidates, start=1)
        )
        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
            result = rate_pass_blast_invite(
                perspective=Seat.EAST, hand=self.board.hands[Seat.EAST],
                auction=auction,
                partner_system=str(ROOT / "systems/passout-cheapest-call.toml"),
                opponent_system=str(ROOT / "systems/passout-cheapest-call.toml"),
                dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                candidates=candidates, fit_suit=D, n=5, seed=7,
                partner_hcp_range=(10, 13),
            )
        self.assertEqual(result, (bid("5D"), bid("5D")))
        self.assertEqual(rate.call_count, 2)

    def test_pass_can_keep_partners_two_of_the_major(self) -> None:
        self.auction = (AuctionEntry(Seat.NORTH, bid("2H")), AuctionEntry(Seat.EAST, P))
        self.candidates = (P, bid("4H"))
        ratings = (CallRating(P, 2), CallRating(bid("4H"), 1))
        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings):
            self.assertEqual(self.rate((11, 12)), (P, P))

    def test_competitive_pass_uses_actual_contract_multiplier(self) -> None:
        table = {suit: {seat: 0 for seat in Seat} for suit in Denomination}
        table[S][Seat.WEST] = 6
        table[H][Seat.NORTH] = 6
        self.assertEqual(
            _score_call_ns(P, table, Vulnerability.NONE, Seat.NORTH,
                           Contract(2, S, Seat.WEST), pass_actual_multiplier=True),
            100,
        )
        self.assertEqual(
            _score_call_ns(P, table, Vulnerability.NONE, Seat.NORTH,
                           Contract(2, H, Seat.NORTH, multiplier=2),
                           pass_actual_multiplier=True),
            -300,
        )
        self.assertEqual(
            _score_call_ns(P, table, Vulnerability.NONE, Seat.NORTH,
                           Contract(2, S, Seat.WEST)),
            300,
        )

    def test_competitive_pass_scoring_reaches_both_sampling_paths(self) -> None:
        auction = context((bid("1H"), P, bid("2H"), bid("2S"))).auction
        candidates = (P, bid("4H"))
        ratings = (CallRating(P, 2), CallRating(bid("4H"), 1))

        def rate_competitive(bounds):
            return rate_pass_blast_invite(
                perspective=Seat.NORTH, hand=self.board.hands[Seat.NORTH], auction=auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, candidates=candidates, fit_suit=H,
                n=2, seed=7, partner_hcp_range=bounds,
            )

        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
            self.assertEqual(rate_competitive((6, 9)), (P, P))
        self.assertTrue(all(item.kwargs["pass_actual_multiplier"] for item in rate.call_args_list))

        tables = ({H: {Seat.NORTH: 7}}, {H: {Seat.NORTH: 8}})
        with patch(
            "bridge_sim.model_assistant._sample_auction_boards",
            return_value=((self.board, self.board), tables),
        ), patch("bridge_sim.model_assistant._rate_calls", return_value=ratings) as rate:
            self.assertEqual(rate_competitive((6, 10)), (P, P))
        self.assertTrue(all(item.kwargs["pass_actual_multiplier"] for item in rate.call_args_list))

    def test_competitive_pass_scoring_after_direct_interference(self) -> None:
        ratings = (CallRating(P, 2), CallRating(bid("4H"), 1))
        for calls in (
            (bid("1H"), bid("1S"), bid("2H"), bid("3C")),
            (bid("1C"), bid("1D"), bid("2H"), bid("2S")),
        ):
            with self.subTest(calls=calls):
                auction = context(calls).auction
                with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
                    self.assertEqual(
                        rate_pass_blast_invite(
                            perspective=Seat.NORTH, hand=self.board.hands[Seat.NORTH], auction=auction,
                            partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                            vulnerability=Vulnerability.NONE, candidates=(P, bid("4H")),
                            fit_suit=H, n=2, seed=7, partner_hcp_range=(6, 9),
                        ),
                        (P, P),
                    )
                self.assertTrue(all(item.kwargs["pass_actual_multiplier"] for item in rate.call_args_list))

    def test_competitive_undoubled_penalty_can_change_the_winner(self) -> None:
        auction = context((bid("1H"), P, bid("2H"), bid("2S"))).auction
        board = replace(self.board, dealer=Seat.NORTH, vulnerability=Vulnerability.EAST_WEST)
        table = {suit: {seat: 0 for seat in Seat} for suit in Denomination}
        table[S][Seat.WEST] = 6
        table[H][Seat.NORTH] = 10
        with patch(
            "bridge_sim.model_assistant._sample_auction_boards",
            return_value=((board,), (table,)),
        ), patch("bridge_sim.model_assistant.calculate_par_result", return_value=Mock(score_ns=0)):
            result = rate_pass_blast_invite(
                perspective=Seat.NORTH, hand=board.hands[Seat.NORTH], auction=auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.EAST_WEST, candidates=(P, bid("4H")),
                fit_suit=H, n=1, seed=7, partner_hcp_range=(6, 10),
            )
            ratings = _rate_calls(
                (board,), (table,), frozenset((P, bid("4H"))),
                Contract(2, S, Seat.WEST), Seat.NORTH, auction,
            )
        self.assertEqual(result, (bid("4H"), bid("4H")))
        self.assertGreater(
            next(rating.expected_imps for rating in ratings if rating.call is P),
            next(rating.expected_imps for rating in ratings if rating.call == bid("4H")),
        )

    def test_competitive_two_notrump_bidder_is_unconstrained(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        auction = context((bid("1H"), P, bid("2H"), bid("2NT"))).auction
        ratings = (CallRating(P, 2), CallRating(bid("4H"), 1))
        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
            result = rate_pass_blast_invite(
                perspective=Seat.NORTH, hand=self.board.hands[Seat.NORTH], auction=auction,
                partner_system=system, opponent_system=system, dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, candidates=(P, bid("4H")),
                fit_suit=H, n=2, seed=7, partner_hcp_range=(6, 9),
            )
        self.assertEqual(result, (P, P))
        self.assertTrue(all(item.kwargs["unconstrained_entries"] == (3,) for item in rate.call_args_list))
        continuation = context((bid("1H"), P, bid("2H"), bid("2NT"), bid("3H"), P)).auction
        self.assertEqual(_competitive_raise_unconstrained_entries(continuation, system, (1,)), (1, 3))
        different = context((bid("1H"), P, bid("2H"), bid("2S"))).auction
        self.assertEqual(_competitive_raise_unconstrained_entries(different, system, ()), ())

    def test_exact_hcp_endpoints(self) -> None:
        ratings = (CallRating(self.candidates[0], 1), CallRating(self.candidates[1], 2))
        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
            self.assertEqual(self.rate((11, 14)),
                             (self.candidates[1], self.candidates[1]))
        self.assertEqual([call.kwargs["opposite_hcp_range"] for call in rate.call_args_list],
                         [(11, 11), (14, 14)])
        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
            self.assertEqual(self.rate((12, 12)), (self.candidates[1], self.candidates[1]))
            self.assertEqual(rate.call_count, 1)

    def test_multi_suit_pass_blast_splits_by_best_available_strain(self) -> None:
        candidates = (bid("1H"), bid("1S"), bid("4H"), bid("4S"))
        strong = {H: {Seat.SOUTH: 7}, S: {Seat.SOUTH: 10}}
        weak = {H: {Seat.SOUTH: 8}, S: {Seat.SOUTH: 7}}
        with patch(
            "bridge_sim.model_assistant._sample_auction_boards",
            return_value=((self.board, self.board), (strong, weak)),
        ) as sample, patch(
            "bridge_sim.model_assistant._rate_calls",
            side_effect=(
                tuple(CallRating(call, int(call == bid("1H"))) for call in candidates),
                tuple(CallRating(call, int(call == bid("4S"))) for call in candidates),
            ),
        ) as rate:
            result = rate_pass_blast_invite(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH],
                auction=(AuctionEntry(Seat.NORTH, bid("1D")), AuctionEntry(Seat.EAST, P)),
                partner_system="unused", opponent_system="unused",
                dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                candidates=candidates, fit_suit=None, n=2, seed=7, partner_hcp_range=(11, 37),
            )
        self.assertEqual(result, (bid("1H"), bid("4S")))
        sample.assert_called_once()
        self.assertEqual([call.args[1] for call in rate.call_args_list], [(weak,), (strong,)])
        self.assertTrue(all(call.args[2] == frozenset(candidates) for call in rate.call_args_list))

    def test_notrump_group_scores_are_best_per_deal(self) -> None:
        from types import SimpleNamespace

        boards = (self.board, self.board)
        minimum_tables = (
            {"PASS": 7, "2NT": 7, "3H": 7, "3NT": 12, "4H": 0},
            {"PASS": 7, "2NT": 7, "3H": 7, "3NT": 0, "4H": 12},
        )
        maximum_tables = (
            {"PASS": 12, "2NT": 1, "3H": 0, "3NT": 7, "4H": 7},
            {"PASS": 0, "2NT": 1, "3H": 12, "3NT": 7, "4H": 7},
        )

        def score(call, table, *_args):
            return table[str(call)]

        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   side_effect=((boards, minimum_tables), (boards, maximum_tables))) as sample, \
             patch("bridge_sim.model_assistant._score_call_ns", side_effect=score), \
             patch("bridge_sim.model_assistant.calculate_par_result", return_value=SimpleNamespace(score_ns=0)), \
             patch("bridge_sim.model_assistant.calculate_imps", side_effect=lambda value: value):
            result = rate_pass_blast_notrump(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=self.auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, majors=(H,), partner_hcp_range=(12, 15),
                n=2, seed=7,
            )
        self.assertEqual(result, (True, True))
        self.assertEqual([call.kwargs["opposite_hcp_range"] for call in sample.call_args_list],
                         [(12, 12), (15, 15)])

    def test_xynt_group_scores_and_endpoint_sampling(self) -> None:
        from types import SimpleNamespace
        from bridge_sim.model_assistant import rate_xynt_majors

        boards = (self.board, self.board)
        minimum = ({"2H": 7, "4H": 12, "3NT": 0},
                   {"2H": 7, "4H": 0, "3NT": 12})
        maximum = ({"2H": 12, "4H": 7, "3NT": 7},
                   {"2H": 12, "4H": 7, "3NT": 7})
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   side_effect=((boards, minimum), (boards, maximum))) as sample, \
             patch("bridge_sim.model_assistant._score_call_ns",
                   side_effect=lambda call, table, *_args: table[str(call)]), \
             patch("bridge_sim.model_assistant.calculate_par_result",
                   return_value=SimpleNamespace(score_ns=0)), \
             patch("bridge_sim.model_assistant.calculate_imps", side_effect=lambda value: value):
            result = rate_xynt_majors(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=self.auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, partscores=(bid("2H"),),
                games=(bid("4H"), bid("3NT")), partner_hcp_range=(12, 15),
                n=2, seed=7,
            )
        self.assertEqual(result, (True, True))
        self.assertEqual([call.kwargs["opposite_hcp_range"] for call in sample.call_args_list],
                         [(12, 12), (15, 15)])

    def test_xynt_wide_range_uses_sampled_halves(self) -> None:
        from types import SimpleNamespace
        from bridge_sim.model_assistant import rate_xynt_majors

        boards = (self.board,) * 4
        tables = tuple({"2H": score, "4H": 25} for score in (40, 10, 30, 20))
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   return_value=(boards, tables)) as sample, \
             patch("bridge_sim.model_assistant._score_call_ns",
                   side_effect=lambda call, table, *_args: table[str(call)]), \
             patch("bridge_sim.model_assistant.calculate_par_result",
                   return_value=SimpleNamespace(score_ns=0)), \
             patch("bridge_sim.model_assistant.calculate_imps", side_effect=lambda value: value):
            result = rate_xynt_majors(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=self.auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, partscores=(bid("2H"),),
                games=(bid("4H"),), partner_hcp_range=(7, 14), n=4, seed=7,
            )
        self.assertEqual(result, (True, True))
        self.assertEqual(sample.call_count, 1)
        self.assertIsNone(sample.call_args.kwargs["opposite_hcp_range"])

    def test_wide_hcp_ranges_skip_exact_endpoints(self) -> None:
        boards = (self.board,) * 5
        tables = tuple({H: {Seat.NORTH: tricks, Seat.SOUTH: 13 - tricks}, "1NT": tricks}
                       for tricks in (10, 7, 9, 8, 11))
        groups = []

        def rate_major(_boards, sampled_tables, _calls, _standing, _seat, _auction, **_kwargs):
            groups.append(tuple(table[H][Seat.NORTH] for table in sampled_tables))
            return (CallRating(self.candidates[0], 1), CallRating(self.candidates[1], 0))

        def rate_notrump(_boards, sampled_tables, _calls, _standing, _seat, _auction):
            groups.append(tuple(table["1NT"] for table in sampled_tables))
            return (CallRating(P, 1), CallRating(bid("2NT"), 0), CallRating(bid("3NT"), 0))

        for hcp_range in ((11, 15), (7, 14)):
            with self.subTest(hcp_range=hcp_range):
                groups.clear()
                with patch("bridge_sim.model_assistant.rate_candidate_calls") as endpoints, \
                     patch("bridge_sim.model_assistant._sample_auction_boards",
                           return_value=(boards, tables)) as sample, \
                     patch("bridge_sim.model_assistant._rate_calls", side_effect=rate_major):
                    self.assertEqual(self.rate(hcp_range),
                                     (self.candidates[0], self.candidates[0]))
                endpoints.assert_not_called()
                self.assertEqual(sample.call_count, 1)
                self.assertEqual(groups, [(7, 8, 9), (9, 10, 11)])

                groups.clear()
                with patch("bridge_sim.model_assistant._sample_auction_boards",
                           return_value=(boards, tables)) as sample, \
                     patch("bridge_sim.model_assistant._score_call_ns",
                           side_effect=lambda _call, table, *_args: table["1NT"]), \
                     patch("bridge_sim.model_assistant._rate_calls", side_effect=rate_notrump):
                    result = rate_pass_blast_notrump(
                        perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH],
                        auction=self.auction, partner_system="unused", opponent_system="unused",
                        dealer=Seat.NORTH, vulnerability=Vulnerability.NONE, majors=(),
                        partner_hcp_range=hcp_range, n=5, seed=7,
                    )
                self.assertEqual(result, (False, True))
                self.assertEqual(sample.call_count, 1)
                self.assertIsNone(sample.call_args.kwargs["opposite_hcp_range"])
                self.assertEqual(groups, [(7, 8, 9), (9, 10, 11)])

    def test_notrump_missing_endpoint_uses_score_ranked_half(self) -> None:
        boards = (self.board,) * 5
        tables = tuple({"1NT": score} for score in (100, 40, 80, 60, 120))
        groups = []

        def score(call, table, *_args):
            return table[str(call)]

        def rate(_boards, sampled_tables, _calls, _standing, _seat, _auction, **_kwargs):
            groups.append(tuple(table["1NT"] for table in sampled_tables))
            return (
                CallRating(P, 2 if len(groups) == 1 else 0),
                CallRating(bid("2NT"), 1),
                CallRating(bid("3NT"), 0 if len(groups) == 1 else 2),
            )

        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   side_effect=(NoDealsGeneratedError("none"), (boards, tables), (boards, tables))), \
             patch("bridge_sim.model_assistant._score_call_ns", side_effect=score), \
             patch("bridge_sim.model_assistant._rate_calls", side_effect=rate), \
             self.assertWarnsRegex(RuntimeWarning, "12 HCP"):
            result = rate_pass_blast_notrump(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=self.auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, majors=(), partner_hcp_range=(12, 15),
                n=5, seed=7,
            )
        self.assertEqual(result, (True, True))
        self.assertEqual(groups, [(100, 40, 80, 60, 120), (40, 60, 80)])

    def test_unknown_and_missing_endpoint_split_by_declarer_tricks(self) -> None:
        boards = (self.board,) * 5
        tables = tuple({H: {Seat.NORTH: tricks, Seat.SOUTH: 13 - tricks}}
                       for tricks in (10, 7, 9, 8, 11))
        seen = []

        def rate(_boards, sampled_tables, _calls, _standing, _seat, _auction, **_kwargs):
            seen.append(tuple(table[H][Seat.NORTH] for table in sampled_tables))
            return (CallRating(self.candidates[0], 1), CallRating(self.candidates[1], 0))

        with patch("bridge_sim.model_assistant._sample_auction_boards", return_value=(boards, tables)), \
             patch("bridge_sim.model_assistant._rate_calls", side_effect=rate):
            self.assertEqual(self.rate(None),
                             (self.candidates[0], self.candidates[0]))
        self.assertEqual(seen, [(7, 8, 9), (9, 10, 11)])
        seen.clear()
        ratings = (CallRating(self.candidates[0], 0), CallRating(self.candidates[1], 1))
        with patch("bridge_sim.model_assistant.rate_candidate_calls",
                   side_effect=(NoDealsGeneratedError("none"), ratings)), \
             patch("bridge_sim.model_assistant._sample_auction_boards", return_value=(boards, tables)), \
             patch("bridge_sim.model_assistant._rate_calls", side_effect=rate), \
             self.assertWarnsRegex(RuntimeWarning, "12 HCP"):
            self.assertEqual(self.rate((12, 15)),
                             (self.candidates[0], self.candidates[1]))
        self.assertEqual(seen, [(7, 8, 9)])
        with patch("bridge_sim.model_assistant.rate_candidate_calls",
                   side_effect=RuntimeError("solver failed")):
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                self.rate((12, 15))

    def test_partial_endpoint_uses_fallback_in_both_branches(self) -> None:
        boards = (self.board,) * 2
        tables = ({H: {Seat.NORTH: 7, Seat.SOUTH: 6}},) * 2
        ratings = (CallRating(self.candidates[0], 1), CallRating(self.candidates[1], 0))
        with patch("bridge_sim.model_assistant.rate_candidate_calls",
                   side_effect=(InsufficientDealsGeneratedError("only one deal"), ratings)), \
             patch("bridge_sim.model_assistant._sample_auction_boards", return_value=(boards, tables)), \
             patch("bridge_sim.model_assistant._rate_calls", return_value=ratings), \
             self.assertWarnsRegex(RuntimeWarning, "12 HCP endpoint.*only one deal"):
            self.assertEqual(self.rate((12, 15)), (self.candidates[0], self.candidates[0]))

        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   side_effect=(InsufficientDealsGeneratedError("only one deal"),
                                (boards, ({}, {})), (boards, ({}, {})))), \
             patch("bridge_sim.model_assistant._score_call_ns", return_value=0), \
             patch("bridge_sim.model_assistant.calculate_par_result") as par, \
             patch("bridge_sim.model_assistant.calculate_imps", return_value=0), \
             self.assertWarnsRegex(RuntimeWarning, "12 HCP endpoint.*only one deal"):
            par.return_value.score_ns = 0
            result = rate_pass_blast_notrump(
                perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=self.auction,
                partner_system="unused", opponent_system="unused", dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE, majors=(), partner_hcp_range=(12, 15),
                n=2, seed=7,
            )
        self.assertEqual(result, (False, True))

    def test_both_entry_points_invoke_endpoint_evaluator(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule(
                "open", RuleCondition(
                    no_contract_bid=True, min_hcp=12, max_hcp=15,
                    suit_lengths=((S, 5, None),),
                ), (bid("1S"),),
            ),
        ))
        module = load_module(ROOT / "systems/modules/pass-blast-invite.toml")
        system = CompositeBiddingSystem("test", "1", "test", (opening, module), P)
        opponents = CompositeBiddingSystem("pass", "1", "pass", (), P)
        with patch("bridge_sim.model_assistant.rate_pass_blast_invite",
                   return_value=(bid("2S"), bid("4S"))) as evaluate:
            result = run_auction(
                self.board, opponents, system, dealer=Seat.WEST,
                vulnerability=self.board.vulnerability, simulation_n=1, simulation_seed=7,
            )
        self.assertEqual(result.entries[2].call, bid("3S"))
        self.assertEqual(evaluate.call_args.kwargs["partner_hcp_range"], (12, 15))

        auction = (AuctionEntry(Seat.WEST, bid("1S")), AuctionEntry(Seat.NORTH, P))
        ratings = (CallRating(bid("2S"), 0), CallRating(bid("4S"), 1))
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   return_value=((self.board,), ({},))), \
             patch("bridge_sim.model_assistant._rate_calls", return_value=ratings), \
             patch("bridge_sim.model_assistant.rate_pass_blast_invite",
                   return_value=(bid("2S"), bid("4S"))) as evaluate:
            assistant = run_model_assistant(
                perspective=Seat.EAST, hand=self.board.hands[Seat.EAST], auction=auction,
                partner_system=system, opponent_system=opponents, dealer=Seat.WEST,
                vulnerability=self.board.vulnerability, n=1, seed=7,
            )
        self.assertEqual(assistant.system_call, bid("3S"))
        self.assertEqual(evaluate.call_args.kwargs["partner_hcp_range"], (12, 15))

    def test_notrump_entry_points_use_only_current_hand(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule("open", RuleCondition(
                no_contract_bid=True, suit_lengths=((Denomination.DIAMONDS, 2, None),),
            ), (bid("1D"),)),
        ))
        module = load_module(ROOT / "systems/modules/pass-blast-invite.toml")
        system = CompositeBiddingSystem("test", "1", "test", (opening, module), P)
        opponents = CompositeBiddingSystem("pass", "1", "pass", (), P)
        ratings = (CallRating(P, 0), CallRating(bid("3NT"), 1))
        with patch("bridge_sim.model_assistant.rate_pass_blast_notrump",
                   return_value=(False, False)) as notrump, \
             patch("bridge_sim.model_assistant.rate_candidate_calls",
                   return_value=ratings) as response:
            result = run_auction(
                self.board, opponents, system, dealer=Seat.WEST,
                vulnerability=self.board.vulnerability, simulation_n=1, simulation_seed=7,
            )
        self.assertEqual(result.entries[2].call, bid("2NT"))
        self.assertEqual(result.entries[4].call, bid("3NT"))
        self.assertEqual(notrump.call_args.kwargs["hand"], self.board.hands[Seat.EAST])
        self.assertEqual(response.call_args.kwargs["hand"], self.board.hands[Seat.WEST])
        self.assertNotIn("unconstrained_entries", notrump.call_args.kwargs)
        self.assertNotIn("unconstrained_entries", response.call_args.kwargs)

        auction = (AuctionEntry(Seat.WEST, bid("1D")), AuctionEntry(Seat.NORTH, P))
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   return_value=((self.board,), ({},))), \
             patch("bridge_sim.model_assistant._rate_calls", return_value=ratings), \
             patch("bridge_sim.model_assistant.rate_pass_blast_notrump",
                   return_value=(False, False)) as notrump:
            assistant = run_model_assistant(
                perspective=Seat.EAST, hand=self.board.hands[Seat.EAST], auction=auction,
                partner_system=system, opponent_system=opponents, dealer=Seat.WEST,
                vulnerability=self.board.vulnerability, n=1, seed=7,
            )
        self.assertEqual(assistant.system_call, bid("2NT"))
        self.assertEqual(notrump.call_args.kwargs["hand"], self.board.hands[Seat.EAST])


if __name__ == "__main__":
    unittest.main()
