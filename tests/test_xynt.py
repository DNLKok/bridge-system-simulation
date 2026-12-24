import unittest
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence
from unittest.mock import patch

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, PBNBoard, Vulnerability
from bridge_sim.model import (
    AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile,
    PassCall, Seat,
)
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    PrivateFitState,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)
from bridge_sim.standard_test import _conditional_dealer_script


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems" / "modules" / "XYNT.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(
    calls: tuple[Call, ...],
    hand: HandProfile,
    evaluator: Callable[[Sequence[Call]], Call] | None = None,
) -> DecisionContext:
    seat = Seat.NORTH
    auction = []
    current_bid = None
    current_bidder = None
    for call in calls:
        auction.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            current_bid = call
            current_bidder = seat
        seat = seat.next
    return DecisionContext(
        hand=hand,
        auction=tuple(auction),
        legal_calls=_legal_calls(current_bid, current_bidder, 1, seat),
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
        simulation_evaluator=evaluator,
        xynt_major_evaluator=lambda _parts, _games, _hcp: (hand.hcp >= 12, hand.hcp < 12),
    )


def prefix(opening: str, response: str) -> tuple[Call, ...]:
    return (bid(opening), PassCall.PASS, bid(response), PassCall.PASS,
            bid("1NT"), PassCall.PASS)


class XYNTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def assert_call(self, calls: tuple[Call, ...], hand: HandProfile, expected: str | None) -> None:
        decision = self.module.choose(context(calls, hand))
        self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_simulated_major_routes_and_candidates(self) -> None:
        cases = (
            ("1C", "1H", (2, 6, 4, 1), ("2H",), ("4H",), ("4H", "2H", "2C")),
            ("1C", "1H", (3, 5, 3, 2), ("2H",), ("4H", "3NT"), ("2D", "2H", "2C")),
            ("1C", "1S", (5, 5, 2, 1), ("2H", "2S"), ("4H", "4S"), ("2NT", "2H", "2C")),
            ("1C", "1H", (5, 6, 1, 1), ("2H",), ("4H",), ("4H", "2H", "2C")),
            ("1H", "1S", (5, 5, 2, 1), ("2H",), ("4H", "4S"), ("2NT", "2H", "2C")),
            ("1H", "1S", (4, 6, 2, 1), ("2H",), ("4H",), ("4H", "2H", "2C")),
        )
        for opening, response, shape, parts, games, expected in cases:
            for result, call in zip(((True, True), (False, True), (False, False)), expected):
                with self.subTest(opening=opening, response=response, shape=shape, result=result):
                    seen = []
                    def evaluate(part, game, hcp_range):
                        seen.append((tuple(map(str, part)), tuple(map(str, game)), hcp_range))
                        return result
                    hand = HandProfile(8, shape)
                    ctx = replace(context(prefix(opening, response), hand),
                                  xynt_major_evaluator=evaluate, partner_hcp_range=(12, 14))
                    decision = self.module.choose(ctx)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), call)
                    self.assertEqual(seen, [(parts, games, (12, 14))])

    def test_simulated_relays_and_one_heart_signoff(self) -> None:
        for opening, response, shape, call in (
            ("1C", "1H", (2, 6, 4, 1), "2H"),
            ("1C", "1S", (5, 2, 4, 2), "2S"),
            ("1C", "1S", (5, 5, 2, 1), "2H"),
            ("1C", "1H", (5, 6, 1, 1), "2H"),
        ):
            auction = (*prefix(opening, response), bid("2C"), PassCall.PASS,
                       bid("2D"), PassCall.PASS)
            self.assert_call(auction, HandProfile(8, shape), call)
        auction = (*prefix("1C", "1S"), bid("2NT"), PassCall.PASS,
                   bid("3C"), PassCall.PASS)
        self.assert_call(auction, HandProfile(8, (5, 5, 2, 1)), "3H")
        auction = (*prefix("1H", "1S"), bid("2H"), PassCall.PASS)
        self.assert_call(auction, HandProfile(12, (2, 5, 3, 3)), "PASS")

    def test_simulation_is_required_and_slam_routes_take_priority(self) -> None:
        ctx = replace(context(prefix("1C", "1H"), HandProfile(8, (2, 6, 4, 1))),
                      xynt_major_evaluator=None)
        with self.assertRaisesRegex(RuntimeError, "requires an XYNT simulation evaluator"):
            self.module.choose(ctx)
        ctx = replace(context(prefix("1C", "1S"), HandProfile(18, (6, 2, 3, 2))),
                      xynt_major_evaluator=None)
        decision = self.module.choose(ctx)
        assert decision is not None
        self.assertEqual(str(decision.call), "3S")

    def test_public_hcp_ranges_ignore_private_simulation(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for call, expected in (("2H", (8, 10)), ("2D", (12, 37)),
                               ("2C", (8, 11)), ("4H", (12, 17))):
            auction = (*prefix("1C", "1H"), bid(call), PassCall.PASS)
            state = _context_with_public_signals(
                context(auction, HandProfile(12, (3, 3, 4, 3))), system.modules, system.fallback,
            )
            self.assertEqual(state.partner_hcp_range, expected)

    def test_board_29_real_auction_uses_simulation(self) -> None:
        board = PBNBoard(29, Seat.NORTH, Vulnerability.ALL, {
            Seat.NORTH: CardHand(("AK97", "K4", "K965", "J96")),
            Seat.EAST: CardHand(("QJ5", "QJ63", "T7", "KT43")),
            Seat.SOUTH: CardHand(("8", "AT9872", "J8432", "A")),
            Seat.WEST: CardHand(("T6432", "5", "AQ", "Q8752")),
        })
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        opponents = load_system(ROOT / "systems/always-pass.toml")
        initial = ("1C", "PASS", "1H", "PASS", "1NT", "PASS")
        for result, continuation in (
            ((True, False), ("4H", "PASS", "PASS", "PASS")),
            ((False, True), ("2H", "PASS", "PASS", "PASS")),
            ((False, False), ("2C", "PASS", "2D", "PASS", "2H", "PASS",
                              "2S", "PASS", "3H", "PASS", "3S", "PASS",
                              "4H", "PASS", "PASS", "PASS")),
        ):
            with self.subTest(result=result), patch(
                "bridge_sim.model_assistant.rate_xynt_majors", return_value=result,
            ) as rate:
                auction = run_auction(board, system, opponents, dealer=board.dealer,
                                      vulnerability=board.vulnerability, simulation_seed=1)
                self.assertEqual(tuple(str(entry.call) for entry in auction.entries),
                                 (*initial, *continuation))
                self.assertEqual(rate.call_count, 1)

        from bridge_sim.model_assistant import CallRating, run_model_assistant
        entries = context(tuple(bid(c) if c != "PASS" else PassCall.PASS
                                for c in initial), board.hands[Seat.SOUTH].profile).auction
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   return_value=((board,), ({},))), \
             patch("bridge_sim.model_assistant._rate_calls",
                   return_value=(CallRating(bid("4H"), 0),)), \
             patch("bridge_sim.model_assistant.rate_xynt_majors",
                   return_value=(True, False)) as rate:
            result = run_model_assistant(
                perspective=Seat.SOUTH, hand=board.hands[Seat.SOUTH], auction=entries,
                partner_system=system, opponent_system=opponents, dealer=Seat.NORTH,
                vulnerability=Vulnerability.ALL, n=1, seed=1,
            )
        self.assertEqual(result.recommended_call, bid("4H"))
        self.assertEqual(rate.call_count, 1)

    def test_low_hcp_five_five_auction_relays(self) -> None:
        from bridge_sim.model_assistant import CallRating

        board = PBNBoard(1, Seat.NORTH, Vulnerability.ALL, {
            Seat.NORTH: CardHand(("54", "A85", "QJT7", "KQ75")),
            Seat.EAST: CardHand(("J763", "3", "A954", "J983")),
            Seat.SOUTH: CardHand(("AT982", "KQT72", "3", "T4")),
            Seat.WEST: CardHand(("KQ", "J964", "K862", "A62")),
        })
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        opponents = load_system(ROOT / "systems/always-pass.toml")
        prefix_calls = ("1C", "PASS", "1S", "PASS", "1NT", "PASS")
        for result, continuation in (
            ((True, False), ("2NT", "PASS", "3C", "PASS", "3H", "PASS", "4H",
                             "PASS", "PASS", "PASS")),
            ((False, True), ("2H", "PASS", "PASS", "PASS")),
            ((False, False), ("2C", "PASS", "2D", "PASS", "2H", "PASS",
                              "PASS", "PASS")),
        ):
            def rate(**kwargs):
                return tuple(CallRating(call, -index)
                             for index, call in enumerate(kwargs["candidates"]))
            with self.subTest(result=result), \
                 patch("bridge_sim.model_assistant.rate_xynt_majors", return_value=result), \
                 patch("bridge_sim.model_assistant.rate_candidate_calls", side_effect=rate):
                auction = run_auction(board, system, opponents, dealer=board.dealer,
                                      vulnerability=board.vulnerability, simulation_seed=1)
            self.assertEqual(tuple(str(entry.call) for entry in auction.entries),
                             (*prefix_calls, *continuation))

    def test_standard_system_enables_minor_auction_continuations(self) -> None:
        system = load_system(ROOT / "systems" / "standard-2-1-gf.toml")
        for opening in ("1C", "1D"):
            for response, weak_shape, invite_shape in (
                ("1H", (2, 5, 3, 3), (3, 4, 3, 3)),
                ("1S", (5, 2, 3, 3), (4, 3, 3, 3)),
            ):
                initial = prefix(opening, response)
                for hcp, shape, expected in (
                    (8, weak_shape, "2H" if response == "1H" else "2S"),
                    (11, invite_shape, "2C"),
                    (12, weak_shape, "2D"),
                ):
                    with self.subTest(opening=opening, response=response, hcp=hcp):
                        self.assertEqual(
                            str(system.choose_call(context(initial, HandProfile(hcp, shape)))),
                            expected,
                        )
                relay = (*initial, bid("2C"), PassCall.PASS)
                with self.subTest(opening=opening, response=response, relay=True):
                    self.assertEqual(
                        str(system.choose_call(context(relay, HandProfile(12, (2, 3, 5, 3))))),
                        "2D",
                    )
                game_force = (*initial, bid("2D"), PassCall.PASS)
                state = _context_with_public_signals(
                    context(game_force, HandProfile(12, (2, 3, 5, 3))), system.modules,
                )
                self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_standard_system_runs_diamond_xynt_auction(self) -> None:
        system = load_system(ROOT / "systems" / "standard-2-1-gf.toml")
        deal = Deal({
            Seat.NORTH: HandProfile(12, (2, 3, 5, 3)),
            Seat.EAST: HandProfile(10, (4, 3, 2, 4)),
            Seat.SOUTH: HandProfile(8, (5, 2, 4, 2)),
            Seat.WEST: HandProfile(10, (2, 5, 2, 4)),
        })
        with self.assertRaisesRegex(RuntimeError, "requires a PBNBoard"):
            run_auction(deal, system, load_system(ROOT / "systems" / "always-pass.toml"))

    def test_weak_responder_priorities_and_strength_boundaries(self) -> None:
        cases = (
            ("1H", "1S", 9, (5, 4, 2, 2), "2S"),
            ("1C", "1H", 9, (5, 6, 1, 1), "2H"),
            ("1C", "1H", 10, (3, 5, 3, 2), "2H"),
            ("1C", "1S", 10, (5, 3, 3, 2), "2S"),
            ("1C", "1S", 9, (4, 2, 5, 2), "2C"),
            ("1D", "1S", 9, (4, 3, 3, 3), "2C"),
            ("1C", "1S", 9, (4, 3, 3, 3), "PASS"),
            ("1C", "1S", 9, (4, 2, 1, 6), "2NT"),
            ("1D", "1S", 9, (4, 0, 3, 6), "2C"),
            ("1D", "1S", 10, (4, 3, 3, 3), "2C"),
            ("1D", "1S", 11, (4, 3, 3, 3), "2C"),
            ("1C", "1S", 10, (4, 2, 1, 6), "2C"),
            ("1C", "1H", 12, (3, 5, 3, 2), "2D"),
            ("1C", "1H", 18, (3, 5, 3, 2), "2D"),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                self.assert_call(prefix(opening, response), HandProfile(hcp, shape), expected)

    def test_relay_and_invitational_continuations(self) -> None:
        cases = (
            ("1H", "1S", 10, (5, 4, 2, 2), "2S"),
            ("1C", "1H", 10, (5, 6, 1, 1), "2H"),
            ("1C", "1H", 11, (3, 5, 3, 2), "2H"),
            ("1C", "1S", 11, (5, 3, 3, 2), "2S"),
            ("1C", "1S", 10, (4, 2, 1, 6), "3C"),
            ("1C", "1S", 10, (4, 2, 6, 1), "3D"),
            ("1D", "1S", 11, (4, 3, 3, 3), "3D"),
            ("1C", "1S", 11, (4, 3, 3, 3), "2NT"),
            ("1C", "1S", 10, (4, 3, 3, 3), "PASS"),
            ("1C", "1S", 12, (4, 3, 3, 3), None),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                auction = (*prefix(opening, response), bid("2C"), PassCall.PASS,
                           bid("2D"), PassCall.PASS)
                self.assert_call(auction, HandProfile(hcp, shape), expected)

        for response in ("1H", "1S"):
            initial = prefix("1D", response)
            self.assert_call((*initial, bid("2C"), PassCall.PASS),
                             HandProfile(12, (3, 2, 5, 3)), "2D")
            self.assert_call((*initial, bid("2NT"), PassCall.PASS),
                             HandProfile(12, (3, 2, 5, 3)), "3C")
            self.assert_call((*initial, bid("2NT"), PassCall.PASS,
                              bid("3C"), PassCall.PASS),
                             HandProfile(8, (4, 2, 1, 6)), "PASS")

    def test_opener_compares_two_major_contracts(self) -> None:
        auction = (*prefix("1C", "1S"), bid("2H"), PassCall.PASS)
        for selected in (PassCall.PASS, bid("2S")):
            seen = []

            def evaluate(candidates: Sequence[Call]) -> Call:
                seen.append(tuple(candidates))
                return selected

            with self.subTest(winner=selected):
                decision = self.module.choose(context(auction, HandProfile(12, (2, 5, 3, 3)), evaluate))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, selected)
                self.assertEqual(seen, [(PassCall.PASS, bid("2S"))])
        self.assert_call((*auction, bid("2S"), PassCall.PASS),
                         HandProfile(9, (5, 4, 2, 2)), "PASS")
        for response, rebid in (("1H", "2H"), ("1H", "2S"), ("1S", "2S")):
            with self.subTest(response=response, rebid=rebid):
                self.assert_call((*prefix("1C", response), bid(rebid), PassCall.PASS),
                                 HandProfile(12, (3, 3, 4, 3)), "PASS")

    def test_public_heart_length_and_invitation(self) -> None:
        auction = (*prefix("1C", "1S"), bid("2H"), PassCall.PASS)
        state = _context_with_public_signals(
            context(auction, HandProfile(12, (2, 5, 3, 3))), (self.module,),
        )
        self.assertGreaterEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, 4)
        self.assertFalse(state.invitation)
        for response in ("1H", "1S"):
            for invitation in ("2H", "2S", "2NT", "3C", "3D"):
                with self.subTest(response=response, invitation=invitation):
                    auction = (*prefix("1D", response), bid("2C"), PassCall.PASS,
                               bid("2D"), PassCall.PASS, bid(invitation), PassCall.PASS)
                    state = _context_with_public_signals(
                        context(auction, HandProfile(12, (3, 2, 5, 3))), (self.module,),
                    )
                    self.assertTrue(state.invitation)
                    self.assertIsNone(self.module.choose(context(auction, HandProfile(12, (3, 2, 5, 3)))))

    def test_game_and_slam_initial_responses(self) -> None:
        cases = (
            ("1H", "1S", 12, (5, 3, 3, 2), "2D"),
            ("1H", "1S", 18, (5, 3, 3, 2), "3H"),
            ("1C", "1H", 12, (2, 5, 5, 1), "2D"),
            ("1C", "1S", 18, (5, 5, 2, 1), "2NT"),
            ("1C", "1H", 12, (2, 6, 3, 2), "4H"),
            ("1C", "1S", 18, (6, 2, 3, 2), "3S"),
            ("1C", "1H", 12, (4, 4, 5, 0), "2D"),
            ("1D", "1H", 12, (4, 4, 4, 1), "2D"),
            ("1C", "1S", 12, (5, 2, 3, 3), "2D"),
            ("1C", "1H", 12, (3, 4, 1, 5), "3C"),
            ("1C", "1S", 12, (4, 2, 5, 2), "3D"),
            ("1D", "1S", 18, (4, 3, 4, 2), "3D"),
            ("1C", "1S", 17, (4, 3, 3, 3), "3NT"),
            ("1C", "1S", 18, (4, 3, 3, 3), "2D"),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                self.assert_call(prefix(opening, response), HandProfile(hcp, shape), expected)

    def test_game_force_probe_and_major_fits(self) -> None:
        cases = (
            ("1C", "1H", (), 12, (3, 3, 4, 3), "2H"),
            ("1C", "1H", (), 12, (4, 2, 4, 3), "2S"),
            ("1C", "1H", (), 12, (3, 2, 4, 4), "2NT"),
            ("1C", "1S", (), 12, (3, 4, 3, 3), "2H"),
            ("1D", "1S", (), 12, (3, 3, 4, 3), "2S"),
            ("1D", "1S", (), 12, (2, 3, 5, 3), "2NT"),
            ("1H", "1S", (), 12, (3, 5, 3, 2), "2S"),
            ("1H", "1S", (), 12, (2, 5, 3, 3), "2H"),
            ("1C", "1H", ("2H",), 12, (3, 5, 3, 2), "3H"),
            ("1C", "1H", ("2H",), 12, (4, 4, 5, 0), "2S"),
            ("1C", "1H", ("2H",), 18, (2, 4, 4, 3), "2NT"),
            ("1C", "1H", ("2S",), 12, (4, 4, 5, 0), "3S"),
            ("1C", "1S", ("2H",), 12, (5, 4, 2, 2), "3H"),
            ("1C", "1S", ("2H",), 12, (5, 3, 3, 2), "2S"),
            ("1C", "1S", ("2H",), 18, (4, 3, 3, 3), "2NT"),
            ("1C", "1S", ("2S",), 12, (5, 3, 3, 2), "3S"),
            ("1C", "1H", ("2H", "2S"), 12, (4, 3, 3, 3), "3S"),
            ("1C", "1H", ("2H", "2S"), 12, (3, 3, 4, 3), "2NT"),
            ("1C", "1S", ("2H", "2S"), 12, (3, 4, 3, 3), "3S"),
            ("1C", "1H", ("2NT",), 12, (4, 4, 5, 0), "3D"),
            ("1C", "1H", ("2H", "2S", "2NT"), 12, (4, 4, 0, 5), "3C"),
            ("1D", "1H", ("2NT",), 12, (4, 4, 4, 1), "3D"),
        )
        for opening, response, continuation, hcp, shape, expected in cases:
            auction = (*prefix(opening, response), bid("2D"), PassCall.PASS)
            for call in continuation:
                auction += (bid(call), PassCall.PASS)
            with self.subTest(opening=opening, response=response, continuation=continuation, shape=shape):
                self.assert_call(auction, HandProfile(hcp, shape), expected)

    def test_two_suiter_relay_and_fit_confirmations(self) -> None:
        cases = (
            ("1H", (2, 5, 5, 1), "3D"),
            ("1H", (1, 5, 2, 5), "3H"),
            ("1H", (5, 6, 1, 1), "3S"),
            ("1S", (5, 2, 5, 1), "3D"),
            ("1S", (5, 1, 2, 5), "3S"),
            ("1S", (5, 5, 2, 1), "3H"),
        )
        for response, shape, expected in cases:
            auction = (*prefix("1C", response), bid("2NT"), PassCall.PASS,
                       bid("3C"), PassCall.PASS)
            with self.subTest(response=response, shape=shape):
                self.assert_call(auction, HandProfile(12, shape), expected)
        for response, shown, shape, expected in (
            ("1H", "3D", (3, 3, 4, 3), "3H"),
            ("1S", "3D", (3, 3, 4, 3), "3S"),
            ("1H", "3H", (3, 3, 4, 3), "4H"),
            ("1S", "3S", (3, 3, 4, 3), "4S"),
            ("1S", "3H", (3, 4, 3, 3), "3S"),
            ("1S", "3H", (2, 4, 4, 3), "4H"),
            ("1H", "3S", (4, 3, 3, 3), "4H"),
            ("1H", "3S", (4, 2, 4, 3), "4S"),
        ):
            auction = (*prefix("1C", response), bid("2NT"), PassCall.PASS,
                       bid("3C"), PassCall.PASS, bid(shown), PassCall.PASS)
            with self.subTest(response=response, shown=shown, shape=shape):
                self.assert_call(auction, HandProfile(12, shape), expected)

    def test_public_strength_fits_and_notrump_denial(self) -> None:
        hand = HandProfile(12, (4, 4, 5, 0))
        state = _context_with_public_signals(context(prefix("1C", "1H"), hand), (self.module,))
        self.assertEqual(state.fit_states[Denomination.HEARTS].partner_length.maximum, 3)
        self.assertEqual(state.fit_states[Denomination.HEARTS].private, PrivateFitState.NO_FIT)
        relay = (*prefix("1C", "1H"), bid("2NT"), PassCall.PASS)
        state = _context_with_public_signals(context(relay, HandProfile(12, (3, 3, 4, 3))), (self.module,))
        self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
        for continuation, expected_strength, fit in (
            (("2D",), AuctionStrength.GAME_FORCING, None),
            (("2D", "2S", "3S"), AuctionStrength.GAME_FORCING, Denomination.SPADES),
            (("3H",), AuctionStrength.SLAM_INTEREST, Denomination.HEARTS),
            (("2NT", "3C", "3D", "3H"), AuctionStrength.GAME_FORCING, Denomination.HEARTS),
        ):
            auction = prefix("1C", "1H")
            for call in continuation:
                auction += (bid(call), PassCall.PASS)
            state = _context_with_public_signals(context(auction, HandProfile(12, (3, 3, 4, 3))), (self.module,))
            with self.subTest(continuation=continuation):
                self.assertEqual(state.auction_strength, expected_strength)
                if fit is not None:
                    self.assertEqual(state.fit_states[fit].public, PublicFitState.FIT_ESTABLISHED)
        minor_auction = (*prefix("1D", "1S"), bid("3D"), PassCall.PASS)
        state = _context_with_public_signals(
            context(minor_auction, HandProfile(12, (3, 2, 5, 3))), (self.module,),
        )
        self.assertEqual(state.fit_states[Denomination.DIAMONDS].public, PublicFitState.FIT_ESTABLISHED)
        for major in (Denomination.HEARTS, Denomination.SPADES):
            self.assertEqual(state.fit_states[major].public, PublicFitState.FIT_REJECTED)

    def test_other_or_competitive_auctions_do_not_activate(self) -> None:
        original = context(prefix("1H", "1S"), HandProfile(9, (5, 4, 2, 2)))
        contested = list(original.auction)
        contested[1] = AuctionEntry(Seat.EAST, DoubleCall.DOUBLE)
        self.assertIsNone(self.module.choose(replace(original, auction=tuple(contested))))
        self.assert_call((bid("1D"), PassCall.PASS, bid("1S"), PassCall.PASS,
                          bid("2NT"), PassCall.PASS),
                         HandProfile(9, (5, 4, 2, 2)), None)
        self.assert_call((bid("1S"), PassCall.PASS, bid("1NT"), PassCall.PASS),
                         HandProfile(9, (5, 4, 2, 2)), None)

    def test_dealer_constraints_preserve_shape_dependent_ranges(self) -> None:
        initial = context(prefix("1C", "1S"), HandProfile(0, (4, 3, 3, 3)))
        condition = self.module.dealer_call_condition(initial, bid("2C"))
        self.assertTrue(condition.selects_call)
        for cards, expected in (
            ("SAKJ3, HQ82, D987, C765", False),
            ("SAKQ3, HQ82, D987, C765", True),
            ("SAKJ3, H82, D98, CQ7654", True),
            ("SAKQ3, H82, D98, C76543", False),
        ):
            with self.subTest(cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "xyn.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dealer_constraints_distinguish_shared_club_relay_and_slam_fit(self) -> None:
        cases = (
            ("1C", "2NT", "SAKQJT, HKQJT9, D98, C2", True),
            ("1C", "2NT", "SKQJ3, H82, D9, CQ98765", True),
            ("1C", "2NT", "SAKQ3, H82, D9, CK98765", False),
            ("1H", "3S", "SAKQJT9, HAKQ, D98, C76", False),
            ("1H", "3S", "SAKQJT9, HAK, DQ98, C76", True),
        )
        for opening, call, cards, expected in cases:
            initial = context(prefix(opening, "1S"), HandProfile(0, (4, 3, 3, 3)))
            condition = self.module.dealer_call_condition(initial, bid(call))
            self.assertTrue(condition.selects_call)
            with self.subTest(opening=opening, call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "xynt.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_notrump_signal_constrains_without_selecting_opener_rebid(self) -> None:
        opener = context(
            (bid("1H"), PassCall.PASS, bid("1S"), PassCall.PASS),
            HandProfile(0, (3, 5, 3, 2)),
        )
        signal = self.module.dealer_call_condition(opener, bid("1NT"))
        self.assertFalse(signal.selects_call)
        self.assertIn("(spades(north) <= 3)", signal.expressions)
        rebids = load_module(ROOT / "systems/modules/1M-1X.toml")
        for modules in ((self.module, rebids), (rebids, self.module)):
            system = CompositeBiddingSystem(
                "xynt-order", "1.0.0", "XYNT order", modules, PassCall.PASS,
            )
            condition = system.dealer_call_condition(opener, bid("1NT"))
            self.assertTrue(condition.selects_call)
            self.assertIn("(spades(north) <= 3)", condition.expressions)
            for cards, expected in (
                ("SA82, HKQJ98, DA42, C76", True),
                ("SAK2, HAKQ98, DQ42, C76", False),
            ):
                with self.subTest(modules=modules, cards=cards), tempfile.TemporaryDirectory() as directory:
                    script = _conditional_dealer_script(
                        Seat.NORTH, Vulnerability.NONE, condition.expressions,
                    ).replace("generate 100000000", "generate 1000").replace(
                        "vulnerable none", f"vulnerable none\npredeal north {cards}",
                    )
                    path = Path(directory) / "xynt-opener.dealer"
                    path.write_text(script, encoding="utf-8")
                    if expected:
                        self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                    else:
                        with self.assertRaises(NoDealsGeneratedError):
                            tuple(DealerProvider().generate(path, seed=3))

    def test_composed_auction_requires_cards_for_major_simulation(self) -> None:
        system = CompositeBiddingSystem(
            "xyn-test", "1.0.0", "XYNT test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/2-1-gf.toml"),
                load_module(ROOT / "systems/modules/1M-1X.toml"),
                self.module,
            ),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(12, (2, 5, 3, 3)),
            Seat.EAST: HandProfile(10, (3, 3, 4, 3)),
            Seat.SOUTH: HandProfile(6, (5, 2, 3, 3)),
            Seat.WEST: HandProfile(12, (3, 3, 3, 4)),
        })
        with self.assertRaisesRegex(RuntimeError, "requires a PBNBoard"):
            run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))

    def test_game_forcing_auction_requires_cards_for_major_simulation(self) -> None:
        system = CompositeBiddingSystem(
            "xynt-gf-test", "1.0.0", "XYNT GF test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/2-1-gf.toml"),
                load_module(ROOT / "systems/modules/1M-1X.toml"),
                self.module,
                load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml"),
            ),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(12, (3, 5, 3, 2)),
            Seat.EAST: HandProfile(8, (2, 3, 3, 5)),
            Seat.SOUTH: HandProfile(12, (5, 2, 4, 2)),
            Seat.WEST: HandProfile(8, (3, 3, 3, 4)),
        })
        with self.assertRaisesRegex(RuntimeError, "requires a PBNBoard"):
            run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))


if __name__ == "__main__":
    unittest.main()
