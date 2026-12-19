import unittest
import tempfile
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, RedoubleCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    AuctionStateGenerator,
    CompositeBiddingSystem,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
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
        for opening in ("1C", "1D"):
            self.assertIsNone(self.module.choose(response_context(opening, 13, (4, 3, 3, 3))))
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


if __name__ == "__main__":
    unittest.main()
