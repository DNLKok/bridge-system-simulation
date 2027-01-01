import unittest
import tempfile
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.auction_assistant import generate_dealer_script
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Denomination, DoubleCall, HandProfile, PassCall, RedoubleCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    AuctionStateGenerator,
    CompositeBiddingSystem,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def response_context(opening: str, hcp: int, shape: tuple[int, int, int, int]) -> DecisionContext:
    opening_bid = bid(opening)
    return DecisionContext(
        hand=HandProfile(hcp, shape),
        auction=(AuctionEntry(Seat.NORTH, opening_bid), AuctionEntry(Seat.EAST, DoubleCall.DOUBLE)),
        legal_calls=_legal_calls(opening_bid, Seat.NORTH, 2, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class RespondingAfterDoubleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/responding-after-double.toml")

    def test_dutch_system_includes_competitive_responses_before_generic_modules(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertLess(module_ids.index("responding-after-double"), module_ids.index("reverses"))
        for opening, hand, expected in (
            ("1C", (2, 2, 4, 5), "2C"),
            ("1D", (2, 2, 4, 5), "2D"),
            ("1H", (3, 4, 3, 3), "2H"),
        ):
            with self.subTest(opening=opening):
                self.assertEqual(system.choose_call(response_context(opening, 8, hand)), bid(expected))

    def test_limited_jump_rebids_after_double_use_limited_hand_simulation(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for opening, response, rebid in (
            ("1H", "1S", "3H"), ("1C", "1D", "3C"), ("1C", "1D", "3D"),
        ):
            shape = (4, 2, 4, 3) if opening == "1H" else (3, 3, 4, 3)
            base = response_context(opening, 8, shape)
            responder = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.SOUTH, bid(response)),
                         AuctionEntry(Seat.WEST, PassCall.PASS),
                         AuctionEntry(Seat.NORTH, bid(rebid)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                legal_calls=_legal_calls(bid(rebid), Seat.NORTH, 1, Seat.SOUTH),
            )
            state = _context_with_public_signals(responder, system.modules, system.fallback)
            with self.subTest(opening=opening, rebid=rebid):
                self.assertTrue(state.invitation)
                self.assertFalse(state.one_round_forcing)
                self.assertEqual(state.partner_hcp_range, (15, 17))
                seen = []

                def evaluate(candidates, bounds):
                    self.assertEqual(bounds, (15, 17))
                    seen.append(tuple(candidates))
                    return PassCall.PASS

                self.assertEqual(system.choose_call(replace(
                    responder, opposite_hcp_simulation_evaluator=evaluate,
                )), PassCall.PASS)
                self.assertIn(bid("4H") if rebid == "3H" else bid("3NT"), seen[0])

    def test_raise_ranges_and_priority(self) -> None:
        for opening, suit_index in (("1H", 1), ("1S", 0)):
            for hcp, support, level in (
                (0, 3, None), (5, 3, 2), (9, 3, 2), (10, 3, 2),
                (0, 4, 3), (5, 4, 3), (6, 4, 2), (10, 4, 2),
                (0, 5, 4), (5, 5, 4), (6, 5, 2), (10, 5, 2),
            ):
                shape = [2, 2, 4, 5]
                other_major = 1 - suit_index
                shape[suit_index] = support
                shape[other_major] = 2
                shape[2] = 4
                shape[3] = 7 - support
                with self.subTest(opening=opening, hcp=hcp, support=support):
                    decision = self.module.choose(response_context(
                        opening, hcp, (shape[0], shape[1], shape[2], shape[3]),
                    ))
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    expected = PassCall.PASS if level is None else (
                        bid("2NT") if hcp >= 10 else bid(f"{level}{opening[1]}")
                    )
                    self.assertEqual(decision.call, expected)

    def test_spade_minor_and_remaining_responses(self) -> None:
        cases = (
            ("1H", 5, (5, 2, 3, 3), PassCall.PASS),
            ("1H", 6, (5, 2, 3, 3), bid("1S")),
            ("1H", 10, (5, 2, 5, 1), bid("1S")),
            ("1H", 10, (5, 3, 4, 1), bid("2NT")),
            ("1H", 10, (2, 2, 5, 4), bid("2D")),
            ("1S", 10, (2, 2, 4, 5), bid("2C")),
            ("1H", 10, (1, 2, 5, 5), bid("2D")),
            ("1S", 10, (1, 1, 5, 6), bid("2C")),
            ("1S", 10, (1, 1, 6, 5), bid("2D")),
            ("1S", 10, (2, 5, 3, 3), bid("2H")),
            ("1S", 10, (1, 5, 5, 2), bid("2H")),
            ("1S", 10, (3, 5, 3, 2), bid("2NT")),
            ("1S", 9, (2, 5, 3, 3), bid("1NT")),
            ("1H", 7, (3, 2, 4, 4), PassCall.PASS),
            ("1H", 8, (3, 2, 4, 4), bid("1NT")),
            ("1S", 10, (2, 3, 4, 4), bid("1NT")),
            ("1S", 11, (2, 3, 4, 4), RedoubleCall.REDOUBLE),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = self.module.choose(response_context(opening, hcp, shape))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, expected)

    def test_every_shape_and_strength_has_a_legal_response(self) -> None:
        for opening in ("1H", "1S"):
            for hcp in (0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 37):
                for spades in range(14):
                    for hearts in range(14 - spades):
                        for diamonds in range(14 - spades - hearts):
                            shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                            initial = response_context(opening, hcp, shape)
                            decision = self.module.choose(initial)
                            self.assertIsNotNone(decision, (opening, hcp, shape))
                            assert decision is not None
                            self.assertIn(decision.call, initial.legal_calls, (opening, hcp, shape))

    def test_dealer_constraints_respect_raise_priority(self) -> None:
        initial = response_context("1H", 5, (4, 4, 3, 2))
        cases = (
            ("3H", "SJ876, HA765, D987, C32", True),
            ("2H", "SJ876, HA765, D987, C32", False),
            ("4H", "SJ87, HA8765, D987, C32", True),
            ("2H", "SJ87, HA8765, D987, C32", False),
            ("2NT", "SK87, HQ76, DAJ98, C987", True),
            ("1NT", "SK87, HQ76, DAJ98, C987", False),
        )
        for call, cards, expected in cases:
            condition = self.module.dealer_call_condition(initial, bid(call))
            self.assertTrue(condition.selects_call)
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal south {cards}",
            )
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "response.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_forcing_bids_and_one_round_lifetime(self) -> None:
        for opening, response in (
            ("1H", "1S"), ("1H", "2C"), ("1H", "2D"), ("1H", "2NT"),
            ("1S", "2C"), ("1S", "2D"), ("1S", "2H"), ("1S", "2NT"),
        ):
            initial = response_context(opening, 10, (2, 3, 4, 4))
            for interference, forcing in (
                (PassCall.PASS, True), (bid("3C"), False),
            ):
                if isinstance(interference, Bid) and interference.order <= bid(response).order:
                    continue
                auction = (*initial.auction, AuctionEntry(Seat.SOUTH, bid(response)),
                           AuctionEntry(Seat.WEST, interference))
                opener = DecisionContext(
                    hand=HandProfile(13, (5, 3, 3, 2)), auction=auction,
                    legal_calls=frozenset({PassCall.PASS}), seat=Seat.NORTH,
                    dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                )
                with self.subTest(opening=opening, response=response, interference=interference):
                    state = _context_with_public_signals(opener, (self.module,))
                    self.assertEqual(state.one_round_forcing, forcing)
                    self.assertFalse(state.invitation)
                    self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
        initial = response_context("1H", 8, (2, 3, 4, 4))
        auction = (*initial.auction, AuctionEntry(Seat.SOUTH, bid("2H")),
                   AuctionEntry(Seat.WEST, PassCall.PASS))
        opener = DecisionContext(
            hand=HandProfile(13, (2, 5, 3, 3)), auction=auction,
            legal_calls=frozenset({PassCall.PASS}), seat=Seat.NORTH,
            dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
        )
        self.assertFalse(_context_with_public_signals(opener, (self.module,)).one_round_forcing)

    def test_forcing_two_level_responses_simulate_rebid_vs_game(self) -> None:
        system = CompositeBiddingSystem("test", "1", "test", (self.module,), PassCall.PASS)
        for opening, response in (
            ("1H", "2C"), ("1H", "2D"), ("1S", "2C"), ("1S", "2D"), ("1S", "2H"),
        ):
            initial = response_context(opening, 10, (2, 3, 4, 4))
            auction = (*initial.auction, AuctionEntry(Seat.SOUTH, bid(response)),
                       AuctionEntry(Seat.WEST, PassCall.PASS))
            rebid = bid(f"2{opening[1:]}")
            shape = (2, 5, 3, 3) if opening == "1H" else (5, 2, 3, 3)
            for winner in ("rebid", "game"):
                seen = []
                def evaluate(candidates):
                    seen.append(tuple(candidates))
                    return candidates[0] if winner == "rebid" else candidates[-1]
                opener = DecisionContext(
                    hand=HandProfile(13, shape), auction=auction,
                    legal_calls=_legal_calls(bid(response), Seat.SOUTH, 1, Seat.NORTH),
                    seat=Seat.NORTH, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                    simulation_evaluator=evaluate,
                )
                with self.subTest(opening=opening, response=response, winner=winner):
                    result = system.choose_call(opener)
                    self.assertEqual(seen[0][0], rebid)
                    self.assertNotIn(PassCall.PASS, seen[0])
                    self.assertEqual(result, seen[0][0 if winner == "rebid" else -1])
                    self.assertTrue(any(call != rebid for call in seen[0]))

    def test_forcing_two_notrump_cannot_fall_back_to_pass(self) -> None:
        system = CompositeBiddingSystem("test", "1", "test", (self.module,), PassCall.PASS)
        for opening in ("1H", "1S"):
            initial = response_context(opening, 10, (3, 3, 4, 3))
            auction = (*initial.auction, AuctionEntry(Seat.SOUTH, bid("2NT")),
                       AuctionEntry(Seat.WEST, PassCall.PASS))
            opener = DecisionContext(
                hand=HandProfile(13, (2, 5, 3, 3)), auction=auction,
                legal_calls=_legal_calls(bid("2NT"), Seat.SOUTH, 1, Seat.NORTH),
                seat=Seat.NORTH, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                opposite_hcp_simulation_evaluator=lambda calls, bounds: calls[0],
            )
            with self.subTest(opening=opening):
                self.assertEqual(system.choose_call(opener), bid(f"3{opening[1:]}"))
                with self.assertRaisesRegex(ValueError, "pass contradicts"):
                    system.dealer_call_condition(opener, PassCall.PASS)

    def test_force_replay_matches_incremental_state_and_expires(self) -> None:
        for intervening in (PassCall.PASS, DoubleCall.DOUBLE):
            calls = (
                bid("1H"), DoubleCall.DOUBLE, bid("2C"), intervening,
                bid("2H"), PassCall.PASS, bid("2S"), PassCall.PASS,
            )
            generator = AuctionStateGenerator((self.module,))
            history = ()
            for index, call in enumerate(calls):
                seat = tuple(Seat)[index % 4]
                context = DecisionContext(
                    hand=HandProfile(13, (2, 5, 3, 3)), auction=history,
                    legal_calls=frozenset({PassCall.PASS}), seat=seat,
                    dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                )
                entry = AuctionEntry(seat, call)
                generator.advance(entry, context)
                history = (*history, entry)
                current = DecisionContext(
                    hand=context.hand, auction=history,
                    legal_calls=context.legal_calls, seat=seat.next,
                    dealer=context.dealer, vulnerability=context.vulnerability,
                )
                incremental = generator.context_for(current)
                replayed = _context_with_public_signals(current, (self.module,))
                with self.subTest(intervening=intervening, calls=index + 1):
                    self.assertEqual(incremental.one_round_forcing, replayed.one_round_forcing)
                    self.assertEqual(
                        incremental.one_round_forcing,
                        index == 3 and intervening is PassCall.PASS,
                    )

    def test_forcing_two_level_dealer_conditions_restrict_candidates(self) -> None:
        system = CompositeBiddingSystem("test", "1", "test", (self.module,), PassCall.PASS)
        initial = response_context("1S", 10, (2, 2, 4, 5))
        auction = (*initial.auction, AuctionEntry(Seat.SOUTH, bid("2C")),
                   AuctionEntry(Seat.WEST, PassCall.PASS))
        opener = DecisionContext(
            hand=HandProfile(13, (5, 2, 3, 3)), auction=auction,
            legal_calls=_legal_calls(bid("2C"), Seat.SOUTH, 1, Seat.NORTH),
            seat=Seat.NORTH, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
        )
        self.assertTrue(system.dealer_call_condition(opener, bid("2S")).selects_call)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            system.dealer_call_condition(opener, bid("7S"))
        for call, cards, expected in (
            ("5C", "SAKQJ9, H876, D98, CA32", True),
            ("5C", "SAKQJ9, H8765, D98, CA2", False),
            ("3NT", "SAKQJ9876, H8, D98, CA2", False),
            ("4S", "SAKQJ9876, H8, D98, CA2", True),
        ):
            condition = system.dealer_call_condition(opener, bid(call))
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal north {cards}",
            )
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "opener.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_one_spade_uses_standard_opener_rebids(self) -> None:
        standard = load_module(ROOT / "systems/modules/1M-1X.toml")
        for hcp, shape in (
            (12, (4, 5, 2, 2)), (16, (4, 5, 2, 2)), (18, (4, 5, 0, 4)),
            (13, (2, 5, 3, 3)), (16, (2, 5, 4, 2)), (13, (2, 6, 3, 2)),
            (18, (0, 5, 4, 4)), (20, (1, 5, 5, 2)),
        ):
            initial = response_context("1H", 6, (5, 2, 3, 3))
            auction = (*initial.auction, AuctionEntry(Seat.SOUTH, bid("1S")),
                       AuctionEntry(Seat.WEST, PassCall.PASS))
            opener = DecisionContext(
                hand=HandProfile(hcp, shape), auction=auction,
                legal_calls=_legal_calls(bid("1S"), Seat.SOUTH, 1, Seat.NORTH),
                seat=Seat.NORTH, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
            )
            standard_auction = (auction[0], AuctionEntry(Seat.EAST, PassCall.PASS), *auction[2:])
            standard_opener = DecisionContext(
                hand=opener.hand, auction=standard_auction, legal_calls=opener.legal_calls,
                seat=Seat.NORTH, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
            )
            with self.subTest(hcp=hcp, shape=shape):
                expected = standard.choose(standard_opener)
                actual = self.module.choose(opener)
                self.assertIsNotNone(expected)
                self.assertIsNotNone(actual)
                assert expected is not None and actual is not None
                self.assertEqual(actual.call, expected.call)

    def test_strong_minor_rebids_after_double_are_game_forcing(self) -> None:
        for rebid in ("3C", "3D"):
            initial = response_context("1H", 6, (5, 2, 3, 3))
            auction = (
                *initial.auction, AuctionEntry(Seat.SOUTH, bid("1S")),
                AuctionEntry(Seat.WEST, PassCall.PASS), AuctionEntry(Seat.NORTH, bid(rebid)),
                AuctionEntry(Seat.EAST, PassCall.PASS),
            )
            responder = replace(initial, auction=auction)
            with self.subTest(rebid=rebid):
                state = _context_with_public_signals(responder, (self.module,))
                self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_fit_is_public_for_all_raises_and_two_notrump(self) -> None:
        for opening, suit, calls in (
            ("1H", Denomination.HEARTS, ("2H", "3H", "4H", "2NT")),
            ("1S", Denomination.SPADES, ("2S", "3S", "4S", "2NT")),
        ):
            for call in calls:
                initial = response_context(opening, 8, (3, 3, 4, 3))
                auction = (*initial.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                           AuctionEntry(Seat.WEST, PassCall.PASS))
                opener = DecisionContext(
                    hand=HandProfile(13, (5, 3, 3, 2)), auction=auction,
                    legal_calls=frozenset({PassCall.PASS}), seat=Seat.NORTH,
                    dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                )
                with self.subTest(opening=opening, call=call):
                    state = _context_with_public_signals(opener, (self.module,))
                    self.assertIs(state.fit_states[suit].public, PublicFitState.FIT_ESTABLISHED)
                    minimum = {"2": 3, "3": 4, "4": 5}[call[0]]
                    self.assertGreaterEqual(state.fit_states[suit].partner_length.minimum, minimum)

    def test_other_auctions_do_not_select_a_response(self) -> None:
        initial = response_context("1H", 13, (4, 3, 3, 3))
        for call in (PassCall.PASS, bid("1S")):
            auction = (initial.auction[0], AuctionEntry(Seat.EAST, call))
            with self.subTest(interference=call):
                self.assertIsNone(self.module.choose(
                    DecisionContext(
                        hand=initial.hand, auction=auction, legal_calls=initial.legal_calls,
                        seat=Seat.SOUTH, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                    )
                ))

    def test_passed_hand_can_respond(self) -> None:
        initial = response_context("1H", 5, (3, 4, 3, 3))
        decision = self.module.choose(
            DecisionContext(
                hand=initial.hand,
                auction=(AuctionEntry(Seat.SOUTH, PassCall.PASS),
                         AuctionEntry(Seat.WEST, PassCall.PASS), *initial.auction),
                legal_calls=initial.legal_calls, seat=Seat.SOUTH, dealer=Seat.SOUTH,
                vulnerability=Vulnerability.NONE,
            )
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("3H"))


class RespondingAfterDiamondDoubleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/responding-after-double.toml")
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cls.base = replace(cls.system, modules=tuple(
            module for module in cls.system.modules if module.module_id != cls.module.module_id
        ))

    def test_initial_responses_and_priorities(self) -> None:
        cases = (
            (11, (3, 4, 2, 4), RedoubleCall.REDOUBLE),
            (11, (4, 3, 2, 4), RedoubleCall.REDOUBLE),
            (11, (4, 4, 1, 4), RedoubleCall.REDOUBLE),
            (11, (4, 4, 2, 3), RedoubleCall.REDOUBLE),
            (10, (4, 4, 2, 3), bid("1H")),
            (6, (6, 2, 2, 3), bid("1S")),
            (8, (2, 6, 3, 2), bid("1H")),
            (12, (5, 5, 2, 1), bid("1S")),
            (5, (2, 2, 4, 5), bid("2NT")),
            (5, (3, 3, 3, 4), bid("2D")),
            (9, (3, 2, 3, 5), bid("2D")),
            (10, (3, 2, 3, 5), bid("3D")),
            (11, (3, 3, 4, 3), bid("3D")),
            (10, (3, 3, 2, 5), bid("2C")),
            (8, (3, 3, 2, 5), bid("1NT")),
            (12, (3, 3, 4, 3), RedoubleCall.REDOUBLE),
            (4, (3, 3, 3, 4), PassCall.PASS),
        )
        for hcp, shape, expected in cases:
            with self.subTest(hcp=hcp, shape=shape):
                result = self.module.choose(response_context("1D", hcp, shape))
                self.assertIsNotNone(result)
                assert result is not None
                self.assertEqual(result.call, expected)

    def test_every_shape_and_strength_has_a_response(self) -> None:
        for hcp in range(38):
            for spades in range(14):
                for hearts in range(14 - spades):
                    for diamonds in range(14 - spades - hearts):
                        shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                        context = response_context("1D", hcp, shape)
                        decision = self.module.choose(context)
                        self.assertIsNotNone(decision, (hcp, shape))
                        assert decision is not None
                        self.assertIn(decision.call, context.legal_calls)

    @staticmethod
    def auction_context(calls: tuple[Call, ...], hand: HandProfile) -> DecisionContext:
        auction = tuple(AuctionEntry(tuple(Seat)[index % 4], call)
                        for index, call in enumerate(calls))
        seat = tuple(Seat)[len(calls) % 4]
        standing = next(entry for entry in reversed(auction) if isinstance(entry.call, Bid))
        assert isinstance(standing.call, Bid)
        return DecisionContext(
            hand=hand, auction=auction,
            legal_calls=_legal_calls(standing.call, standing.seat, 1, seat),
            seat=seat, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
            simulation_evaluator=lambda candidates: candidates[0],
            opposite_hcp_simulation_evaluator=lambda candidates, _bounds: candidates[0],
            xynt_major_evaluator=lambda _partscore, _game, _bounds: (False, False),
            preempt_response_evaluator=lambda parts, games, _preferred, _bounds: (
                False, True, games[0], parts[0],
            ),
        )

    def test_uncontested_continuations_are_reused(self) -> None:
        cases = (
            ((bid("1NT"), PassCall.PASS), HandProfile(13, (2, 3, 5, 3))),
            ((bid("1NT"), PassCall.PASS, bid("2C"), PassCall.PASS), HandProfile(8, (3, 3, 4, 3))),
            ((bid("1H"), PassCall.PASS, bid("1NT"), PassCall.PASS), HandProfile(7, (2, 5, 3, 3))),
        )
        for suffix, hand in cases:
            quiet = self.auction_context((bid("1D"), PassCall.PASS, *suffix), hand)
            doubled = self.auction_context((bid("1D"), DoubleCall.DOUBLE, *suffix), hand)
            with self.subTest(suffix=suffix, hand=hand):
                self.assertEqual(self.system.choose_call(doubled), self.base.choose_call(quiet))
                actual = _context_with_public_signals(doubled, self.system.modules)
                expected = _context_with_public_signals(quiet, self.base.modules)
                self.assertEqual(actual.auction_strength, expected.auction_strength)
                if suffix[0] == bid("1H"):
                    for suit in (Denomination.HEARTS, Denomination.SPADES):
                        self.assertEqual(actual.fit_states[suit].partner_length.maximum, 3)
                else:
                    self.assertEqual(actual.fit_states, expected.fit_states)
                selected = self.base.choose_call(quiet)
                if isinstance(selected, (Bid, PassCall, DoubleCall, RedoubleCall)):
                    self.assertEqual(
                        self.system.dealer_call_condition(doubled, selected),
                        self.base.dealer_call_condition(quiet, selected),
                    )

    def test_forcing_clubs_uses_passed_hand_continuations(self) -> None:
        calls = (bid("1D"), DoubleCall.DOUBLE, bid("2C"), PassCall.PASS)
        for hand, expected in (
            (HandProfile(12, (3, 3, 4, 3)), "2D"),
            (HandProfile(13, (2, 2, 6, 3)), "2D"),
            (HandProfile(14, (2, 4, 4, 3)), "2H"),
            (HandProfile(14, (4, 2, 4, 3)), "2S"),
            (HandProfile(14, (3, 3, 4, 3)), "2NT"),
        ):
            context = self.auction_context(calls, hand)
            with self.subTest(hand=hand):
                self.assertEqual(self.system.choose_call(context), bid(expected))
                with self.assertRaisesRegex(ValueError, "pass contradicts"):
                    self.system.dealer_call_condition(context, PassCall.PASS)
        context = self.auction_context(
            (*calls, bid("2D"), PassCall.PASS),
            HandProfile(12, (3, 3, 2, 5)),
        )
        self.assertIs(self.system.choose_call(context), PassCall.PASS)
        state = _context_with_public_signals(context, self.system.modules)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
        self.assertFalse(state.one_round_forcing)

    def test_strong_club_continuation_signals_and_interference(self) -> None:
        for rebid, suit in (("2H", Denomination.HEARTS), ("2S", Denomination.SPADES)):
            context = self.auction_context(
                (bid("1D"), DoubleCall.DOUBLE, bid("2C"), PassCall.PASS,
                 bid(rebid), PassCall.PASS),
                HandProfile(12, (3, 3, 2, 5)),
            )
            state = _context_with_public_signals(context, self.system.modules)
            with self.subTest(rebid=rebid):
                self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertGreaterEqual(state.fit_states[suit].partner_length.minimum, 4)
                assert state.partner_hcp_range is not None
                self.assertGreaterEqual(state.partner_hcp_range[0], 14)
        for interference in (DoubleCall.DOUBLE, bid("2H")):
            context = self.auction_context(
                (bid("1D"), DoubleCall.DOUBLE, bid("2C"), interference),
                HandProfile(12, (3, 3, 4, 3)),
            )
            with self.subTest(interference=interference):
                self.assertFalse(_context_with_public_signals(
                    context, self.system.modules,
                ).one_round_forcing)

    def test_strong_club_continuations_keep_passed_hand_force_and_describe_length(self) -> None:
        for rebid, description in (("2H", "2S"), ("2S", "3H"), ("2NT", "3H"), ("3C", "3H")):
            doubled = self.auction_context(
                (bid("1D"), DoubleCall.DOUBLE, bid("2C"), PassCall.PASS,
                 bid(rebid), PassCall.PASS),
                HandProfile(11, (3, 3, 2, 5)),
            )
            quiet = self.auction_context(
                (PassCall.PASS, PassCall.PASS, bid("1D"), PassCall.PASS,
                 bid("2C"), PassCall.PASS, bid(rebid), PassCall.PASS),
                doubled.hand,
            )
            with self.subTest(rebid=rebid):
                self.assertEqual(self.system.choose_call(doubled), bid(description))
                actual = _context_with_public_signals(doubled, self.system.modules)
                expected = _context_with_public_signals(quiet, self.base.modules)
                self.assertEqual(actual.auction_strength, expected.auction_strength)

    def test_forced_diamond_rebid_dealer_does_not_require_six_diamonds(self) -> None:
        auction = tuple(
            AuctionEntry(tuple(Seat)[index % 4], call)
            for index, call in enumerate((
                bid("1D"), DoubleCall.DOUBLE, bid("2C"), PassCall.PASS,
                bid("2D"), PassCall.PASS,
            ))
        )
        script = generate_dealer_script(
            perspective=Seat.SOUTH,
            hand=CardHand(("A2", "KQ", "32", "AKQT987")),
            auction=auction, partner_system=self.system,
            opponent_system=load_system(ROOT / "systems/always-pass.toml"),
            dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
            unconstrained_entries=(1,), generate=1000,
        ).replace(
            "vulnerable none",
            "vulnerable none\npredeal north SKQ, HA54, DQJT98, C432",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "diamond-rebid.dealer"
            path.write_text(script, encoding="utf-8")
            self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)

    def test_strong_club_rebid_dealer_respects_hearts_priority(self) -> None:
        context = self.auction_context(
            (bid("1D"), DoubleCall.DOUBLE, bid("2C"), PassCall.PASS),
            HandProfile(17, (4, 2, 5, 2)),
        )
        condition = self.system.dealer_call_condition(context, bid("2S"))
        for cards, expected in (
            ("SKQJ9, HA5, DAKT98, C32", True),
            ("SAKQJ, HAKQJ, D9876, C2", False),
        ):
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal north {cards}",
            )
            with self.subTest(cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "strong-rebid.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_incremental_replay_preserves_continuation_state(self) -> None:
        for response, rebid in (("1H", "1NT"), ("1NT", "2C"), ("2C", "2D")):
            calls = (bid("1D"), DoubleCall.DOUBLE, bid(response), PassCall.PASS,
                     bid(rebid), PassCall.PASS)
            generator = AuctionStateGenerator(self.system.modules, fallback=self.system.fallback)
            for index, call in enumerate(calls):
                if index == 0:
                    before = DecisionContext(
                        hand=HandProfile(12, (3, 3, 4, 3)), auction=(),
                        legal_calls=frozenset({bid("1D")}), seat=Seat.NORTH,
                        dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                    )
                else:
                    before = self.auction_context(calls[:index], HandProfile(12, (3, 3, 4, 3)))
                generator.advance(AuctionEntry(before.seat, call), before)
            current = self.auction_context(calls, HandProfile(12, (3, 3, 4, 3)))
            incremental = generator.context_for(current)
            replayed = _context_with_public_signals(
                current, self.system.modules, self.system.fallback,
            )
            with self.subTest(response=response):
                self.assertEqual(incremental.fit_states, replayed.fit_states)
                self.assertEqual(incremental.auction_strength, replayed.auction_strength)
                self.assertEqual(incremental.partner_hcp_range, replayed.partner_hcp_range)
                self.assertEqual(incremental.one_round_forcing, replayed.one_round_forcing)

    def test_actual_double_is_not_ignored_for_opponents(self) -> None:
        context = self.auction_context(
            (bid("1D"), DoubleCall.DOUBLE, bid("1H")), HandProfile(8, (4, 2, 3, 4)),
        )
        state = _context_with_public_signals(context, self.system.modules)
        self.assertFalse(state.one_round_forcing)


class RespondingAfterClubDoubleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/responding-after-double.toml")
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cls.base = replace(cls.system, modules=tuple(
            module for module in cls.system.modules if module.module_id != cls.module.module_id
        ))

    def test_responses_and_priorities(self) -> None:
        cases = (
            (11, (3, 4, 4, 2), RedoubleCall.REDOUBLE),
            (11, (4, 3, 4, 2), RedoubleCall.REDOUBLE),
            (11, (4, 4, 3, 2), RedoubleCall.REDOUBLE),
            (11, (4, 4, 4, 1), RedoubleCall.REDOUBLE),
            (10, (4, 4, 3, 2), bid("1H")),
            (6, (5, 5, 2, 1), bid("1S")),
            (6, (2, 6, 2, 3), bid("1H")),
            (9, (4, 2, 2, 5), bid("1S")),
            (5, (2, 2, 4, 5), bid("2NT")),
            (6, (2, 2, 4, 5), bid("2C")),
            (9, (2, 2, 4, 5), bid("2C")),
            (10, (2, 2, 4, 5), bid("3C")),
            (11, (2, 2, 4, 5), bid("3C")),
            (12, (2, 2, 4, 5), bid("1D")),
            (6, (3, 3, 4, 3), bid("1D")),
            (6, (3, 3, 3, 4), PassCall.PASS),
            (7, (3, 3, 3, 4), PassCall.PASS),
            (8, (3, 3, 3, 4), bid("1NT")),
            (11, (3, 3, 3, 4), bid("1NT")),
            (12, (3, 3, 3, 4), RedoubleCall.REDOUBLE),
        )
        for hcp, shape, expected in cases:
            with self.subTest(hcp=hcp, shape=shape):
                result = self.module.choose(response_context("1C", hcp, shape))
                self.assertIsNotNone(result)
                assert result is not None
                self.assertEqual(result.call, expected)

    def test_every_shape_and_strength_has_a_legal_response(self) -> None:
        for hcp in range(38):
            for spades in range(14):
                for hearts in range(14 - spades):
                    for diamonds in range(14 - spades - hearts):
                        shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                        context = response_context("1C", hcp, shape)
                        decision = self.module.choose(context)
                        self.assertIsNotNone(decision, (hcp, shape))
                        assert decision is not None
                        self.assertIn(decision.call, context.legal_calls)

    def test_opener_rebids_after_diamonds(self) -> None:
        calls = (bid("1C"), DoubleCall.DOUBLE, bid("1D"), PassCall.PASS)
        cases = (
            (12, (3, 3, 3, 4), "1NT"),
            (18, (4, 4, 1, 4), "1H"),
            (12, (4, 1, 3, 5), "1S"),
            (14, (2, 1, 4, 6), "2C"),
            (15, (2, 1, 4, 6), "3C"),
            (14, (2, 2, 4, 5), "2D"),
            (16, (2, 2, 4, 5), "3D"),
            (18, (3, 3, 3, 4), "2NT"),
            (18, (2, 2, 3, 6), "3NT"),
        )
        for hcp, shape, expected in cases:
            context = RespondingAfterDiamondDoubleTests.auction_context(calls, HandProfile(hcp, shape))
            with self.subTest(hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context), bid(expected))

    def test_all_club_openers_have_a_rebid_after_diamonds(self) -> None:
        opening = self.base.modules[0]
        calls = (bid("1C"), DoubleCall.DOUBLE, bid("1D"), PassCall.PASS)
        for hcp in range(11, 22):
            for spades in range(14):
                for hearts in range(14 - spades):
                    for diamonds in range(14 - spades - hearts):
                        shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                        if diamonds > 9:
                            continue
                        hand = HandProfile(hcp, shape)
                        initial = DecisionContext(
                            hand=hand, auction=(), legal_calls=frozenset({bid("1C"), bid("1D"),
                                bid("1H"), bid("1S"), bid("1NT"), bid("2C"), bid("2NT"),
                                PassCall.PASS}),
                            seat=Seat.NORTH, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                        )
                        decision = opening.choose(initial)
                        if decision is None or decision.call != bid("1C"):
                            continue
                        context = RespondingAfterDiamondDoubleTests.auction_context(calls, hand)
                        result = self.module.choose(context)
                        with self.subTest(hcp=hcp, shape=shape):
                            self.assertIsNotNone(result)
                            assert result is not None
                            self.assertIsInstance(result.call, Bid)

    def test_major_rebids_and_reverse_signals(self) -> None:
        cases = (
            ("1H", 16, (2, 2, 4, 5), "2D"),
            ("1S", 16, (2, 2, 4, 5), "2D"),
            ("1S", 16, (2, 4, 2, 5), "2H"),
            ("1S", 15, (3, 4, 1, 5), "2H"),
            ("1S", 18, (2, 2, 3, 6), "3NT"),
        )
        for response, hcp, shape, rebid in cases:
            calls = (bid("1C"), DoubleCall.DOUBLE, bid(response), PassCall.PASS)
            context = RespondingAfterDiamondDoubleTests.auction_context(calls, HandProfile(hcp, shape))
            with self.subTest(response=response, hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context), bid(rebid))
                if rebid in ("2D", "2H"):
                    after = RespondingAfterDiamondDoubleTests.auction_context(
                        (*calls, bid(rebid), PassCall.PASS), HandProfile(7, (4, 3, 3, 3)),
                    )
                    state = _context_with_public_signals(after, self.system.modules)
                    self.assertIs(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                    self.assertTrue(state.one_round_forcing)
                    assert state.partner_hcp_range is not None
                    self.assertEqual(state.partner_hcp_range[0], 15 if rebid == "2H" else 16)

    def test_reverse_relay_and_other_continuation_reuse(self) -> None:
        for response, rebid in (("1H", "2D"), ("1S", "2D"), ("1S", "2H")):
            calls = (bid("1C"), DoubleCall.DOUBLE, bid(response), PassCall.PASS,
                     bid(rebid), PassCall.PASS)
            context = RespondingAfterDiamondDoubleTests.auction_context(
                calls, HandProfile(7, (4, 3, 3, 3)),
            )
            with self.subTest(response=response, rebid=rebid):
                self.assertEqual(self.system.choose_call(context), bid("2NT"))
                opener = RespondingAfterDiamondDoubleTests.auction_context(
                    (*calls, bid("2NT"), PassCall.PASS), HandProfile(16, (2, 4, 2, 5)),
                )
                self.assertEqual(self.system.choose_call(opener), bid("3C"))
        suffix = (bid("1H"), PassCall.PASS, bid("1NT"), PassCall.PASS)
        hand = HandProfile(7, (2, 5, 3, 3))
        doubled = RespondingAfterDiamondDoubleTests.auction_context(
            (bid("1C"), DoubleCall.DOUBLE, *suffix), hand,
        )
        quiet = RespondingAfterDiamondDoubleTests.auction_context(
            (bid("1C"), PassCall.PASS, *suffix), hand,
        )
        self.assertEqual(self.system.choose_call(doubled), self.base.choose_call(quiet))

    def test_dealer_constraints_respect_response_and_reverse_priority(self) -> None:
        response = response_context("1C", 7, (2, 2, 4, 5))
        opener = RespondingAfterDiamondDoubleTests.auction_context(
            (bid("1C"), DoubleCall.DOUBLE, bid("1H"), PassCall.PASS),
            HandProfile(17, (2, 2, 4, 5)),
        )
        cases = (
            (response, "2C", Seat.SOUTH, "S32, H32, DKJ98, CQJ543", True),
            (response, "1D", Seat.SOUTH, "S32, H32, DKJ98, CQJ543", False),
            (opener, "2D", Seat.NORTH, "SKQ, H32, DAQJ9, CAJ543", True),
            (opener, "2D", Seat.NORTH, "SKQ, H32, DQJ98, CAK543", False),
        )
        for context, call, seat, cards, expected in cases:
            condition = self.system.dealer_call_condition(context, bid(call))
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal {seat.name.lower()} {cards}",
            )
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "club-double.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_incremental_replay_and_reverse_force(self) -> None:
        for response, rebid in (("1H", "2D"), ("1S", "2H"), ("1H", "1NT")):
            calls = (bid("1C"), DoubleCall.DOUBLE, bid(response), PassCall.PASS,
                     bid(rebid), PassCall.PASS)
            generator = AuctionStateGenerator(self.system.modules, fallback=self.system.fallback)
            for index, call in enumerate(calls):
                if index == 0:
                    before = DecisionContext(
                        hand=HandProfile(12, (3, 3, 3, 4)), auction=(),
                        legal_calls=frozenset({bid("1C")}), seat=Seat.NORTH,
                        dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
                    )
                else:
                    before = RespondingAfterDiamondDoubleTests.auction_context(
                        calls[:index], HandProfile(12, (3, 3, 3, 4)),
                    )
                generator.advance(AuctionEntry(before.seat, call), before)
            current = RespondingAfterDiamondDoubleTests.auction_context(
                calls, HandProfile(7, (4, 4, 2, 3)),
            )
            incremental = generator.context_for(current)
            replayed = _context_with_public_signals(
                current, self.system.modules, self.system.fallback,
            )
            with self.subTest(response=response, rebid=rebid):
                self.assertEqual(incremental.fit_states, replayed.fit_states)
                self.assertEqual(incremental.auction_strength, replayed.auction_strength)
                self.assertEqual(incremental.partner_hcp_range, replayed.partner_hcp_range)
                self.assertEqual(incremental.one_round_forcing, replayed.one_round_forcing)
                self.assertEqual(incremental.one_round_forcing, rebid in ("2D", "2H"))

    def test_interference_cancels_forcing_bid(self) -> None:
        for response, rebid in (("1H", "2D"), ("1S", "2H")):
            context = RespondingAfterDiamondDoubleTests.auction_context(
                (bid("1C"), DoubleCall.DOUBLE, bid(response), PassCall.PASS,
                 bid(rebid), DoubleCall.DOUBLE), HandProfile(7, (4, 4, 2, 3)),
            )
            with self.subTest(rebid=rebid):
                self.assertFalse(_context_with_public_signals(
                    context, self.system.modules,
                ).one_round_forcing)


if __name__ == "__main__":
    unittest.main()
