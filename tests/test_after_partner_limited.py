import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, PBNBoard, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.model_assistant import CallRating
from bridge_sim.systems import (
    AuctionStrength,
    AuctionPatternToken,
    BiddingModule,
    BiddingRule,
    CompositeBiddingSystem,
    DecisionContext,
    OutOfBookDecision,
    PrivateFitState,
    PublicAuctionSignal,
    RuleCondition,
    SuitFitAssessment,
    SuitLengthRange,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "systems/modules/after-partner-limited-the-hand.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: tuple[Call, ...], hcp_range: tuple[int, int] | None = (12, 15)) -> DecisionContext:
    seat = Seat.NORTH
    entries = []
    current_bid = None
    bidder = None
    for call in calls:
        entries.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            current_bid, bidder = call, seat
        seat = seat.next
    return DecisionContext(
        hand=HandProfile(10, (3, 4, 3, 3)),
        auction=tuple(entries),
        legal_calls=_legal_calls(current_bid, bidder, 1, seat),
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
        partner_hcp_range=hcp_range,
    )


def one_nt_continuations() -> set[tuple[Call, ...]]:
    sequences = (
        ("2C", "2D", "2NT"), ("2C", "2S", "2NT"),
        ("2D", "2H", "2NT"), ("2H", "2S", "2NT"),
        ("2C", "2H", "3H"), ("2C", "2S", "3S"),
        ("2D", "2H", "3H"), ("2H", "2S", "3S"),
    )
    return {
        tuple(call for text in sequence for call in (bid(text), PassCall.PASS))
        for sequence in sequences
    }


class AfterPartnerLimitedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE)

    def descriptive_fixture(
        self, standing: str, *, earlier_rules: tuple[BiddingRule, ...] = (),
    ) -> tuple[CompositeBiddingSystem, DecisionContext]:
        p = PassCall.PASS
        calls = (bid("1D"), p, bid("1S"), p, bid(standing), p)
        diamonds = Denomination.DIAMONDS
        signals = (
            PublicAuctionSignal(
                (p,), bid("1S"), None, None, None, None, False,
                opening_call=bid("1D"), suit_lengths=((diamonds, None, 3),),
            ),
            PublicAuctionSignal(
                (p, bid("1S"), p), bid(standing), None, None, None, None, False,
                opening_call=bid("1D"), suit_lengths=((diamonds, 5, None),),
            ),
        )
        fixture = BiddingModule("fixture", "1", "Fixture", earlier_rules, public_signals=signals)
        limited = replace(self.module, enabled_auctions=(calls,))
        system = CompositeBiddingSystem("limited-fixture", "1", "Limited fixture", (fixture, limited), p)
        return system, replace(context(calls, None), hand=HandProfile(10, (5, 2, 3, 3)))

    def test_game_winner_uses_description_and_publishes_force_and_length(self) -> None:
        system, initial = self.descriptive_fixture("2D")
        for winner, expected in (("PASS", PassCall.PASS), ("3NT", bid("3D")), ("5D", bid("3D"))):
            with self.subTest(winner=winner):
                def evaluate(candidates: Sequence[Call], _hcp: tuple[int, int]) -> Call:
                    self.assertEqual(tuple(map(str, candidates)), ("PASS", "3NT", "5D"))
                    return next(call for call in candidates if str(call) == winner)

                self.assertEqual(system.choose_call(replace(
                    initial, opposite_hcp_simulation_evaluator=evaluate,
                )), expected)
        condition = system.dealer_call_condition(initial, bid("3D"))
        self.assertTrue(condition.selects_call)
        self.assertIn("diamonds(south) == 3", " ".join(condition.expressions))
        calls = tuple(entry.call for entry in initial.auction) + (bid("3D"), PassCall.PASS)
        state = _context_with_public_signals(context(calls, None), system.modules)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(state.fit_states[Denomination.DIAMONDS].partner_length, SuitLengthRange(3, 3))

    def test_possible_partscore_is_not_repurposed_as_a_force(self) -> None:
        system, initial = self.descriptive_fixture("2NT")
        for winner in ("3D", "3NT"):
            with self.subTest(winner=winner):
                self.assertEqual(system.choose_call(replace(
                    initial, opposite_hcp_simulation_evaluator=lambda _calls, _hcp: bid(winner),
                )), bid(winner))
        calls = tuple(entry.call for entry in initial.auction) + (bid("3D"), PassCall.PASS)
        state = _context_with_public_signals(context(calls, None), system.modules)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)

    def test_earlier_bids_keep_their_agreed_meaning(self) -> None:
        specific = BiddingRule(
            "specific-three-diamonds", RuleCondition(
                opening_call=bid("1D"),
                after_opening_calls=(PassCall.PASS, bid("1S"), PassCall.PASS, bid("2D"), PassCall.PASS),
                min_hcp=14,
            ), (bid("3D"),),
        )
        system, initial = self.descriptive_fixture("2D", earlier_rules=(specific,))
        self.assertEqual(system.choose_call(replace(
            initial, opposite_hcp_simulation_evaluator=lambda _calls, _hcp: bid("3NT"),
        )), bid("3NT"))
        calls = tuple(entry.call for entry in initial.auction) + (bid("3D"), PassCall.PASS)
        state = _context_with_public_signals(context(calls, None), system.modules)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)

    def test_candidate_contracts_and_selection(self) -> None:
        initial = context((bid("1NT"), PassCall.PASS))
        for fits, expected in (
            ((), ("PASS", "3NT")),
            ((Denomination.HEARTS,), ("PASS", "3NT", "4H", "2H")),
            ((Denomination.DIAMONDS,), ("PASS", "3NT", "2D", "5D")),
            ((Denomination.HEARTS, Denomination.DIAMONDS),
             ("PASS", "3NT", "4H", "2H", "2D", "5D")),
            ((Denomination.HEARTS, Denomination.SPADES, Denomination.CLUBS, Denomination.DIAMONDS),
             ("PASS", "3NT", "4H", "4S", "2H", "2S", "2C", "2D", "5C", "5D")),
        ):
            assessments = dict(initial.fit_states)
            for suit in fits:
                assessments[suit] = SuitFitAssessment(private=PrivateFitState.FIT)
            for selected in expected:
                seen: list[tuple[tuple[str, ...], tuple[int, int]]] = []

                def evaluate(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
                    seen.append((tuple(str(call) for call in candidates), hcp))
                    return next(call for call in candidates if str(call) == selected)

                with self.subTest(fits=fits, selected=selected):
                    decision = self.module.choose(replace(
                        initial, fit_states=assessments, opposite_hcp_simulation_evaluator=evaluate,
                    ))
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), selected)
                    self.assertEqual(seen, [(expected, (12, 15))])

    def test_standing_fit_is_pass_and_other_fit_is_cheapest_legal(self) -> None:
        initial = context((
            bid("1H"), PassCall.PASS, bid("1S"), PassCall.PASS,
            bid("2H"), PassCall.PASS,
        ))
        fits = dict(initial.fit_states)
        fits[Denomination.HEARTS] = SuitFitAssessment(private=PrivateFitState.FIT)
        fits[Denomination.DIAMONDS] = SuitFitAssessment(private=PrivateFitState.FIT)
        seen: list[tuple[str, ...]] = []

        def evaluate(candidates: Sequence[Call], _hcp: tuple[int, int]) -> Call:
            seen.append(tuple(str(call) for call in candidates))
            return PassCall.PASS

        self.module.choose(replace(initial, fit_states=fits, opposite_hcp_simulation_evaluator=evaluate))
        self.assertEqual(seen, [("PASS", "3NT", "4H", "3D", "5D")])

    def test_cheapest_fit_at_game_is_not_duplicated(self) -> None:
        initial = context((bid("3S"), PassCall.PASS))
        fits = dict(initial.fit_states)
        fits[Denomination.HEARTS] = SuitFitAssessment(private=PrivateFitState.FIT)
        seen: list[tuple[str, ...]] = []

        def evaluate(candidates: Sequence[Call], _hcp: tuple[int, int]) -> Call:
            seen.append(tuple(str(call) for call in candidates))
            return bid("4H")

        self.module.choose(replace(initial, fit_states=fits, opposite_hcp_simulation_evaluator=evaluate))
        self.assertEqual(seen, [("PASS", "3NT", "4H")])

    def test_eligibility_and_errors(self) -> None:
        initial = context((bid("1NT"), PassCall.PASS))
        evaluate = lambda calls, _hcp: calls[0]
        for bounds, strength, game, applies in (
            ((12, 15), AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE, False, True),
            ((12, 16), AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE, False, True),
            ((7, 7), AuctionStrength.GAME_NO_LONGER_POSSIBLE, False, True),
            (None, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE, False, True),
            ((12, 15), AuctionStrength.GAME_FORCING, False, False),
            ((12, 15), AuctionStrength.SLAM_INTEREST, False, False),
            ((12, 15), AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE, True, False),
        ):
            with self.subTest(bounds=bounds, strength=strength, game=game):
                decision = self.module.choose(replace(
                    initial, partner_hcp_range=bounds, auction_strength=strength,
                    game_reached=game, opposite_hcp_simulation_evaluator=evaluate,
                ))
                self.assertEqual(decision is not None, applies)
        with self.assertRaisesRegex(RuntimeError, "opposite-HCP-range"):
            self.module.choose(initial)
        with self.assertRaisesRegex(RuntimeError, "unconfigured call"):
            self.module.choose(replace(
                initial, opposite_hcp_simulation_evaluator=lambda _calls, _hcp: bid("6NT"),
            ))
        game = context((bid("1C"), bid("3NT"), PassCall.PASS, PassCall.PASS))
        self.assertIsNone(self.module.choose(game))
        with self.assertRaisesRegex(ValueError, "partner_hcp_range"):
            replace(initial, partner_hcp_range=(16, 12))

    def test_unknown_partner_range_uses_full_range(self) -> None:
        seen: list[tuple[int, int]] = []

        def evaluate(_calls: Sequence[Call], hcp: tuple[int, int]) -> Call:
            seen.append(hcp)
            return PassCall.PASS

        self.module.choose(replace(
            context((bid("1NT"), PassCall.PASS), None),
            opposite_hcp_simulation_evaluator=evaluate,
        ))
        self.assertEqual(seen, [(0, 37)])

    def test_actual_auction_infers_opening_and_rebid_ranges(self) -> None:
        openings = load_module(ROOT / "systems/modules/standard-openings.toml")
        minor_rebids = load_module(ROOT / "systems/modules/1m-1M.toml")
        modules = (openings, minor_rebids, self.module)
        cases = (
            ((bid("1NT"), PassCall.PASS), (15, 17)),
            ((bid("1C"), PassCall.PASS, bid("1H"), PassCall.PASS,
              bid("1NT"), PassCall.PASS), (12, 14)),
        )
        for calls, expected in cases:
            initial = context(calls, None)
            state = _context_with_public_signals(initial, modules, PassCall.PASS)
            with self.subTest(calls=calls):
                self.assertEqual(state.partner_hcp_range, expected)
                seen: list[tuple[int, int]] = []

                def evaluate(_candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
                    seen.append(hcp)
                    return PassCall.PASS

                decision = self.module.choose(replace(state, opposite_hcp_simulation_evaluator=evaluate))
                self.assertIsNotNone(decision)
                self.assertEqual(seen, [expected])

    def test_ambiguous_ranges_and_fallbacks_remain_conservative(self) -> None:
        text = '''\
schema_version = 1
kind = "module"
id = "test-ranges"
version = "1.0.0"
name = "Test ranges"
[[rules]]
id = "first"
call = "1C"
when = { no_contract_bid = true, min_hcp = 10, max_hcp = 12 }
[[rules]]
id = "second"
call = "1C"
when = { no_contract_bid = true, min_hcp = 18, max_hcp = 19 }
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranges.toml"
            path.write_text(text, encoding="utf-8")
            source = load_module(path)
            initial = context((bid("1C"), PassCall.PASS), None)
            state = _context_with_public_signals(initial, (source, self.module), PassCall.PASS)
            self.assertEqual(state.partner_hcp_range, (10, 19))
            seen: list[tuple[int, int]] = []

            def evaluate(_calls: Sequence[Call], hcp: tuple[int, int]) -> Call:
                seen.append(hcp)
                return PassCall.PASS

            self.assertIsNotNone(self.module.choose(replace(
                state, opposite_hcp_simulation_evaluator=evaluate,
            )))
            self.assertEqual(seen, [(10, 19)])
            fallback_state = _context_with_public_signals(initial, (source, self.module), bid("1C"))
            self.assertEqual(fallback_state.partner_hcp_range, (0, 37))
            out_of_book = _context_with_public_signals(
                initial, (source, self.module), OutOfBookDecision.OUT_OF_BOOK,
            )
            self.assertEqual(out_of_book.partner_hcp_range, (0, 37))

    def test_explicit_hcp_signal_constrains_matching_auction(self) -> None:
        text = '''\
schema_version = 1
kind = "module"
id = "test-signal"
version = "1.0.0"
name = "Test signal"
partner_opening_calls = ["1C"]
[[public_signals]]
after_opening_calls = ["PASS", "1H", "PASS"]
call = "1NT"
min_hcp = 12
max_hcp = 14
dealer_constraint_only = true
[[rules]]
id = "rebid"
call = "1NT"
when = { after_opening_calls = ["PASS", "1H", "PASS"] }
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signal.toml"
            path.write_text(text, encoding="utf-8")
            source = load_module(path)
            calls = (bid("1C"), PassCall.PASS, bid("1H"), PassCall.PASS,
                     bid("1NT"), PassCall.PASS)
            state = _context_with_public_signals(context(calls, None), (source, self.module), PassCall.PASS)
            self.assertEqual(state.partner_hcp_range, (12, 14))

    def test_replay_prefers_the_convention_to_the_generic_bid(self) -> None:
        modules = (
            load_module(ROOT / "systems/modules/standard-openings.toml"),
            self.module,
            load_module(ROOT / "systems/modules/jacoby.toml"),
        )
        calls = (bid("1NT"), PassCall.PASS, bid("2H"), PassCall.PASS,
                 bid("2S"), PassCall.PASS)
        state = _context_with_public_signals(context(calls, None), modules, PassCall.PASS)
        self.assertEqual(state.own_suit_lengths[Denomination.SPADES].minimum, 5)

    def test_system_manifest_enables_only_specified_exact_auctions(self) -> None:
        manifest = f'''\
schema_version = 1
kind = "system"
id = "scoped"
version = "1.0.0"
name = "Scoped"
on_no_match = "PASS"
[[modules]]
id = "standard-openings"
version = "1.1.0"
path = "{ROOT / "systems/modules/standard-openings.toml"}"
[[modules]]
id = "after-partner-limited-the-hand"
version = "1.0.0"
path = "{MODULE}"
after_partner_limited_the_hand_auctions = [["1NT", "PASS"]]
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "system.toml"
            path.write_text(manifest, encoding="utf-8")
            system = load_system(path)
            for calls in (
                (bid("1NT"), PassCall.PASS),
                (PassCall.PASS, PassCall.PASS, bid("1NT"), PassCall.PASS),
            ):
                seen: list[tuple[int, int]] = []

                def evaluate(_calls: Sequence[Call], hcp: tuple[int, int]) -> Call:
                    seen.append(hcp)
                    return bid("3NT")

                with self.subTest(calls=calls):
                    self.assertEqual(system.choose_call(replace(
                        context(calls, None), opposite_hcp_simulation_evaluator=evaluate,
                    )), bid("3NT"))
                    self.assertEqual(seen, [(15, 17)])
            unlisted = context((
                bid("1NT"), PassCall.PASS, bid("2C"), PassCall.PASS,
                bid("2D"), PassCall.PASS,
            ), None)
            self.assertEqual(system.choose_call(unlisted), PassCall.PASS)
            path.write_text(manifest.replace('[["1NT", "PASS"]]', "[]"), encoding="utf-8")
            self.assertEqual(load_system(path).choose_call(context((bid("1NT"), PassCall.PASS), None)), PassCall.PASS)
            for invalid in (
                '[[\"PASS\", \"1NT\"]]',
                '[[]]',
                '[[\"1NT\", \"PASS\"], [\"1NT\", \"PASS\"]]',
                '\"1NT\"',
            ):
                with self.subTest(invalid=invalid):
                    path.write_text(manifest.replace('[["1NT", "PASS"]]', invalid), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "after_partner_limited_the_hand_auctions"):
                        load_system(path)

            path.write_text(manifest.replace(
                'after_partner_limited_the_hand_auctions = [["1NT", "PASS"]]',
                'enabled_auctions = [["1NT", "PASS"]]',
            ), encoding="utf-8")
            self.assertEqual(
                load_system(path).modules[-1].enabled_auctions,
                ((bid("1NT"), PassCall.PASS),),
            )
            path.write_text(manifest + 'enabled_auctions = [["1NT", "PASS"]]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot specify both"):
                load_system(path)
            path.write_text(manifest.replace(
                'path = "' + str(ROOT / "systems/modules/standard-openings.toml") + '"',
                'path = "' + str(ROOT / "systems/modules/standard-openings.toml") + '"\n'
                'after_partner_limited_the_hand_auctions = [["1NT", "PASS"]]',
            ), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only valid for after-partner-limited-the-hand"):
                load_system(path)

    def test_requested_system_auctions_invoke_simulation(self) -> None:
        def auction(*bids: str) -> tuple[Call, ...]:
            return tuple(call for text in bids for call in (bid(text), PassCall.PASS))

        def response_call(text: str) -> Call:
            if text == "PASS":
                return PassCall.PASS
            if text == "X":
                return DoubleCall.DOUBLE
            return bid(text)

        xynt = {
            auction(opening, response, "1NT", "2C", "2D", continuation)
            for opening, response in (
                ("1C", "1H"), ("1C", "1S"), ("1D", "1H"),
                ("1D", "1S"), ("1H", "1S"),
            )
            for continuation in ("2H", "2S", "2NT", "3C", "3D")
        }
        dutch = (
            {auction("1C", call) for call in ("2D", "2H", "2S")}
            | {auction("1C", "1D", "3C")}
            | {auction("1C", "1D", "1H", call) for call in ("1NT", "2C", "2D")}
            | {auction("1C", "1D", "1S", call) for call in ("1NT", "2C", "2D", "2S", "2NT", "3S")}
            | {auction("1C", "1D", "1H", "1S", call) for call in ("2C", "2D")}
        )
        minor_rebids = {
            auction(opening, response, rebid)
            for opening, rebid in (("1C", "3C"), ("1D", "3D"))
            for response in ("1H", "1S")
        }
        adapted_notrump = {
            prefix + auction("1NT") + continuation
            for prefix in (auction("1C", "1D"), auction("1C", "1D", "1H", "1S"))
            for continuation in one_nt_continuations()
        }
        direct_notrump = {auction("1NT") + continuation for continuation in one_nt_continuations()}
        reverse_relay = {
            auction("1D", "1S", "2H", "2NT", "3D"),
            *(auction("1D", "1NT", rebid, "2NT", "3D") for rebid in ("2H", "2S")),
        }
        club_over_diamonds_jump_raises = {
            (bid("1C"), bid("1D"), DoubleCall.DOUBLE, PassCall.PASS, bid(rebid), PassCall.PASS)
            for rebid in ("3H", "3S")
        }
        club_over_diamonds = club_over_diamonds_jump_raises | {
            (bid("1C"), bid("1D"), response, PassCall.PASS, bid(rebid), PassCall.PASS)
            for response, rebids in (
                (DoubleCall.DOUBLE, ("1NT", "2C", "2H", "2S", "3C")),
                (bid("1H"), ("1NT", "2C", "2H", "3C")),
                (bid("1S"), ("1NT", "2C", "2S", "3C")),
                (bid("2D"), ("2NT", "3C")),
            )
            for rebid in rebids
        }
        strong_diamond_raise = {
            *(
                (
                    bid("1C"),
                    bid("1D"),
                    response_call(response),
                    bid("2C"),
                    PassCall.PASS,
                    bid(rebid),
                    PassCall.PASS,
                )
                for response in ("PASS", "X", "1NT", "1H", "1S")
                for rebid in ("2NT",)
            ),
            *(
                (
                    bid("1C"),
                    bid("1D"),
                    bid(response),
                    bid("2C"),
                    PassCall.PASS,
                    bid("3D"),
                    PassCall.PASS,
                )
                for response in ("1H", "1S")
            ),
            *(
                (
                    bid("1C"),
                    bid("1D"),
                    response_call(response),
                    bid("2C"),
                    AuctionPatternToken.ANY_BID,
                    bid("2NT"),
                    PassCall.PASS,
                )
                for response in ("PASS", "X", "1NT", "1H", "1S")
            ),
            *(
                (
                    bid("1C"),
                    bid("1D"),
                    bid(response),
                    bid("2C"),
                    AuctionPatternToken.ANY_BID,
                    bid("3D"),
                    PassCall.PASS,
                )
                for response in ("1H", "1S")
            ),
        }
        lower_suit_rebids = {
            auction(opening, response, rebid, call)
            for opening, response, rebid, continuations in (
                ("1D", "1H", "2C", ("2D", "2H", "3C", "3D", "2NT")),
                ("1D", "1S", "2C", ("2D", "2S", "3C", "3D", "2NT")),
                ("1D", "1NT", "2C", ("2D", "3C", "3D", "2NT")),
                ("1H", "1S", "2C", ("2H", "2S", "3C", "3H", "2NT")),
                ("1H", "1S", "2D", ("2H", "2S", "3D", "3H", "2NT")),
                ("1H", "1NT", "2C", ("2D", "2H", "3C", "3H", "2NT")),
                ("1H", "1NT", "2D", ("2H", "3C", "3D", "3H", "2NT")),
                ("1S", "1NT", "2C", ("2D", "2H", "2S", "3C", "3S", "2NT")),
                ("1S", "1NT", "2D", ("2H", "2S", "3C", "3D", "3S", "2NT")),
                ("1S", "1NT", "2H", ("2S", "3C", "3D", "3H", "3S", "2NT")),
            )
            for call in continuations
        }
        for system_file, expected in (
            ("standard-2-1-gf.toml", xynt | minor_rebids | lower_suit_rebids),
            ("dutch-doubleton.toml", xynt | dutch | adapted_notrump | direct_notrump | minor_rebids | lower_suit_rebids | reverse_relay | strong_diamond_raise | club_over_diamonds),
        ):
            system = load_system(ROOT / "systems" / system_file)
            system = replace(system, modules=tuple(
                module for module in system.modules if module.module_id != "pass-blast-invite"
            ))
            limited_module = next(
                module for module in system.modules
                if module.module_id == "after-partner-limited-the-hand"
            )
            self.assertEqual(set(limited_module.enabled_auctions or ()), expected)
            for calls in expected - adapted_notrump - direct_notrump - reverse_relay - club_over_diamonds_jump_raises:
                if AuctionPatternToken.ANY_BID in calls:
                    continue
                seen: list[tuple[int, int]] = []

                def evaluate(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
                    seen.append(hcp)
                    self.assertIn(bid("3NT"), candidates)
                    return PassCall.PASS

                with self.subTest(system=system_file, calls=calls):
                    turn = context(calls, None)
                    if calls in club_over_diamonds:
                        turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "A", "")))
                    decision = system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate))
                    self.assertIs(decision, PassCall.PASS)
                    self.assertEqual(len(seen), 1)

            unlisted = context(auction("1C", "1S", "1NT", "2C", "2D"), None)
            self.assertEqual(system.choose_call(unlisted), PassCall.PASS)

    def test_notrump_continuation_scopes_and_simulation_priority(self) -> None:
        standard = load_system(ROOT / "systems/standard-stayman-jacoby.toml")
        opening = (bid("1NT"), PassCall.PASS)
        undefined = {
            tuple(call for text in sequence for call in (bid(text), PassCall.PASS))
            for sequence in (("2C", "2H", "2NT"), ("2D", "2S", "2NT"))
        }
        expected = {opening + calls for calls in one_nt_continuations()}
        limited_module = next(
            module for module in standard.modules
            if module.module_id == "after-partner-limited-the-hand"
        )
        self.assertEqual(set(limited_module.enabled_auctions or ()), expected)

        calls = opening + (bid("2C"), PassCall.PASS, bid("2D"), PassCall.PASS,
                           bid("2NT"), PassCall.PASS)
        prior_calls: list[tuple[str, ...]] = []
        limited_calls: list[tuple[int, int]] = []
        limited_candidates: list[tuple[str, ...]] = []

        def prior(candidates: Sequence[Call]) -> Call:
            prior_calls.append(tuple(map(str, candidates)))
            return bid("3NT")

        def limited(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
            limited_calls.append(hcp)
            limited_candidates.append(tuple(map(str, candidates)))
            return PassCall.PASS

        self.assertEqual(standard.choose_call(replace(
            context(calls, None), simulation_evaluator=prior,
            opposite_hcp_simulation_evaluator=limited,
        )), PassCall.PASS)
        self.assertEqual(prior_calls, [])
        self.assertEqual(limited_calls, [(8, 8)])

        dutch = load_system(ROOT / "systems/dutch-doubleton.toml")
        dutch = replace(dutch, modules=tuple(
            module for module in dutch.modules if module.module_id != "pass-blast-invite"
        ))
        for prefix, expected_hcp in (
            ((), (8, 8)),
            ((bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS), (6, 6)),
            ((bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS,
              bid("1H"), PassCall.PASS, bid("1S"), PassCall.PASS), (11, 11)),
        ):
            with self.subTest(prefix=prefix):
                limited_calls.clear()
                self.assertEqual(dutch.choose_call(replace(
                    context(prefix + calls, None), simulation_evaluator=prior,
                    opposite_hcp_simulation_evaluator=limited,
                )), PassCall.PASS)
                self.assertEqual(limited_calls, [expected_hcp])

        spade_raise = (bid("2C"), PassCall.PASS, bid("2S"), PassCall.PASS,
                       bid("3S"), PassCall.PASS)
        for system, prefix in (
            (standard, ()),
            (dutch, ()),
            (dutch, (bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS)),
            (dutch, (bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS,
                     bid("1H"), PassCall.PASS, bid("1S"), PassCall.PASS)),
        ):
            with self.subTest(system=system.system_id):
                limited_calls.clear()
                limited_candidates.clear()
                state = _context_with_public_signals(
                    context(prefix + opening + spade_raise, None), system.modules,
                    system.fallback,
                )
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                self.assertTrue(state.invitation)
                self.assertEqual(system.choose_call(replace(
                    state,
                    simulation_evaluator=prior,
                    opposite_hcp_simulation_evaluator=limited,
                )), PassCall.PASS)
                self.assertEqual(len(limited_calls), 1)
                self.assertEqual(limited_candidates, [("PASS", "3NT", "4S")])

        for system, prefix in (
            (standard, ()),
            (dutch, ()),
            (dutch, (bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS)),
            (dutch, (bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS,
                     bid("1H"), PassCall.PASS, bid("1S"), PassCall.PASS)),
        ):
            for continuation in one_nt_continuations():
                with self.subTest(system=system.system_id, prefix=prefix, continuation=continuation):
                    limited_calls.clear()
                    self.assertEqual(system.choose_call(replace(
                        context(prefix + opening + continuation, None),
                        simulation_evaluator=prior,
                        opposite_hcp_simulation_evaluator=limited,
                    )), PassCall.PASS)
                    self.assertEqual(len(limited_calls), 1)
                    self.assertEqual(prior_calls, [])

        for system, prefix in (
            (standard, ()),
            (dutch, ()),
            (dutch, (bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS)),
            (dutch, (bid("1C"), PassCall.PASS, bid("1D"), PassCall.PASS,
                     bid("1H"), PassCall.PASS, bid("1S"), PassCall.PASS)),
        ):
            for continuation in undefined:
                with self.subTest(system=system.system_id, prefix=prefix, undefined=continuation):
                    limited_calls.clear()
                    self.assertEqual(system.choose_call(replace(
                        context(prefix + opening + continuation, None),
                        opposite_hcp_simulation_evaluator=limited,
                    )), PassCall.PASS)
                    self.assertEqual(limited_calls, [])

    def test_wide_dutch_response_range_is_used_in_simulation(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        system = replace(system, modules=tuple(
            module for module in system.modules if module.module_id != "pass-blast-invite"
        ))
        seen: list[tuple[tuple[str, ...], tuple[int, int]]] = []

        def evaluate(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
            seen.append((tuple(str(call) for call in candidates), hcp))
            return bid("4H")

        calls = (bid("1C"), PassCall.PASS, bid("2H"), PassCall.PASS)
        decision = system.choose_call(replace(
            context(calls, None), opposite_hcp_simulation_evaluator=evaluate,
        ))
        self.assertEqual(decision, bid("4H"))
        self.assertEqual(seen, [(("PASS", "3NT", "4H"), (4, 8))])

    def test_direct_diamond_raises_over_two_clubs_activate_limited_continuations(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        initial = context((bid("1D"), bid("2C"), bid("3D"), PassCall.PASS), None)
        seen = []

        def evaluate(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
            seen.append((tuple(str(call) for call in candidates), hcp))
            return bid("5D")

        decision = system.choose_call(replace(
            initial, hand=HandProfile(15, (1, 4, 6, 2)),
            opposite_hcp_simulation_evaluator=evaluate,
        ))
        self.assertEqual(decision, bid("5D"))
        self.assertEqual(seen, [(("PASS", "3NT", "5D"), (6, 9))])

        notrump_ranges: list[tuple[int, int] | None] = []

        def evaluate_notrump(
            _majors: Sequence[Denomination], hcp: tuple[int, int] | None,
        ) -> tuple[bool, bool]:
            notrump_ranges.append(hcp)
            return True, False

        initial = context((bid("1D"), bid("2C"), bid("2D"), PassCall.PASS), None)
        decision = system.choose_call(replace(
            initial, hand=HandProfile(15, (1, 4, 6, 2)),
            pass_blast_notrump_evaluator=evaluate_notrump,
        ))
        self.assertEqual(decision, bid("3NT"))
        self.assertEqual(notrump_ranges, [(6, 9)])

    def test_real_auction_passes_inferred_range_to_simulation(self) -> None:
        system = CompositeBiddingSystem(
            "limited-test", "1.0.0", "Limited test",
            (load_module(ROOT / "systems/modules/standard-openings.toml"), self.module),
            PassCall.PASS,
        )
        board = PBNBoard(1, Seat.NORTH, Vulnerability.NONE, {
            Seat.NORTH: CardHand(("AKQ7", "A43", "K32", "432")),
            Seat.EAST: CardHand(("JT85", "JT9", "AQT", "987")),
            Seat.SOUTH: CardHand(("96", "KQ2", "J98", "QJT65")),
            Seat.WEST: CardHand(("432", "8765", "7654", "AK")),
        })
        with patch(
            "bridge_sim.model_assistant.rate_candidate_calls",
            return_value=(CallRating(PassCall.PASS, 0.0), CallRating(bid("3NT"), 1.0)),
        ) as rate:
            result = run_auction(board, system, load_system(ROOT / "systems/always-pass.toml"), simulation_n=1)
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1NT", "PASS", "3NT", "PASS", "PASS", "PASS"),
        )
        self.assertEqual(rate.call_args.kwargs["opposite_hcp_range"], (15, 17))
        self.assertEqual(rate.call_args.kwargs["candidates"], (PassCall.PASS, bid("3NT")))
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=board.hands[Seat.SOUTH],
            auction=result.entries[:2],
            partner_system=system,
            opponent_system=load_system(ROOT / "systems/always-pass.toml"),
            dealer=Seat.NORTH,
            vulnerability=Vulnerability.NONE,
            opposite_hcp_range=rate.call_args.kwargs["opposite_hcp_range"],
        )
        self.assertIn("(hcp(north) >= 15)", script)
        self.assertIn("(hcp(north) <= 17)", script)


if __name__ == "__main__":
    unittest.main()
