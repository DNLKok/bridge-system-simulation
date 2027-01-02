from dataclasses import replace
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from bridge_sim.auction import _legal_calls, _simulation_unconstrained_entries
from bridge_sim.auction_assistant import _auction_conditions
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, RedoubleCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength, DecisionContext, PublicFitState, _context_with_public_signals,
    _jump_to_game_in_gf, load_module, load_system,
)


ROOT = Path(__file__).resolve().parents[1]


def call(text):
    if text == "P":
        return PassCall.PASS
    if text == "X":
        return DoubleCall.DOUBLE
    if text == "XX":
        return RedoubleCall.REDOUBLE
    return Bid(int(text[0]), Denomination(text[1:]))


def context(auction, hcp, shape):
    seat = Seat.NORTH
    entries = []
    standing = bidder = None
    multiplier = 1
    for text in auction.split():
        bid = call(text)
        entries.append(AuctionEntry(seat, bid))
        if isinstance(bid, Bid):
            standing, bidder, multiplier = bid, seat, 1
        elif bid is DoubleCall.DOUBLE:
            multiplier = 2
        elif bid is RedoubleCall.REDOUBLE:
            multiplier = 4
        seat = seat.next
    return DecisionContext(
        hand=HandProfile(hcp, shape), auction=tuple(entries), seat=seat,
        dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
        legal_calls=_legal_calls(standing, bidder, multiplier, seat),
    )


def test_one_notrump_competition_rule_is_editable_in_toml(tmp_path):
    source = (ROOT / "systems/modules/one-notrump-competition.toml").read_text()
    rule_start = source.index('id = "1H-2C-takeout"')
    threshold = source.index('"min_hcp" = 13', rule_start)
    edited = source[:threshold] + source[threshold:].replace('"min_hcp" = 13', '"min_hcp" = 16', 1)
    path = tmp_path / "competition.toml"
    path.write_text(edited)
    decision = load_module(path).choose(context("1H P 1NT 2C", 13, (4, 5, 3, 1)))
    assert decision is not None
    assert decision.call is PassCall.PASS


def test_one_notrump_competition_legacy_flag_loads_toml(tmp_path):
    path = tmp_path / "legacy.toml"
    path.write_text(
        'schema_version = 1\nkind = "module"\nid = "legacy"\n'
        'version = "1.0.0"\nname = "Legacy"\n'
        'one_notrump_competition = true\nindex_exact_auctions = true\n'
    )
    legacy = load_module(path)
    module = load_module(ROOT / "systems/modules/one-notrump-competition.toml")
    assert legacy.rules == module.rules
    assert legacy.public_signals == module.public_signals
    assert legacy.activation_prefixes == module.activation_prefixes
    assert set(legacy.simulation_preserve_opponents) == set(module.simulation_preserve_opponents)


class CompetitiveOpenerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")
        cls.reopening = next(module for module in cls.system.modules if module.module_id == "opener-reopening")

    def test_one_notrump_competition_opener_rebids(self):
        for auction, hcp, shape, expected in (
            ("1C P 1NT 2D", 13, (3, 3, 1, 6), "X"),
            ("1D P 1NT 2H", 13, (4, 1, 5, 3), "X"),
            ("1H P 1NT 2C", 13, (4, 5, 3, 1), "X"),
            ("1H P 1NT 2C", 12, (4, 5, 3, 1), "P"),
            ("1H P 1NT 2C", 14, (4, 3, 4, 2), "P"),
            ("1H P 1NT 2C", 12, (2, 5, 4, 2), "2D"),
            ("1H P 1NT 2C", 12, (3, 6, 2, 2), "2H"),
            ("1H P 1NT 2C", 14, (4, 5, 2, 2), "P"),
            ("1H P 1NT 2C", 15, (4, 5, 2, 2), "2S"),
            ("1S P 1NT 3D", 14, (5, 4, 2, 2), "P"),
            ("1S P 1NT 3D", 15, (5, 4, 2, 2), "3H"),
            ("1H P 1NT 4C", 18, (4, 3, 4, 2), "X"),
            ("1H P 1NT 4C", 17, (4, 3, 4, 2), "P"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context(auction, hcp, shape)), call(expected))

        for stopped, expected in ((True, "3NT"), (False, "3D")):
            turn = context("1H P 1NT 2D", 18, (3, 5, 2, 3))
            turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "A" if stopped else "", "")))
            self.assertEqual(self.system.choose_call(turn), call(expected))
        continuation = context("1H P 1NT 2D 3D P", 8, (3, 3, 3, 4))
        state = _context_with_public_signals(
            continuation, self.system.modules, self.system.fallback,
        )
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_one_notrump_competition_game_level_cue_forces_response(self):
        turn = context("1H P 1NT 3S", 18, (2, 5, 3, 3))
        turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "", "")))
        self.assertEqual(self.system.choose_call(turn), call("4S"))
        responder = context("1H P 1NT 3S 4S P", 8, (2, 3, 4, 4))
        state = _context_with_public_signals(
            responder, self.system.modules, self.system.fallback,
        )
        self.assertTrue(state.one_round_forcing)
        evaluate = Mock(return_value=call("5D"))
        self.assertEqual(
            self.system.choose_call(replace(responder, simulation_evaluator=evaluate)),
            call("5D"),
        )
        self.assertEqual(set(evaluate.call_args.args[0]), set(map(call, ("5C", "5D", "5H"))))

    def test_one_notrump_competition_high_level_simulation(self):
        turn = context("1H P 1NT 4D", 14, (5, 5, 2, 1))
        evaluate = Mock(return_value=call("4S"))
        self.assertEqual(
            self.system.choose_call(replace(turn, simulation_evaluator=evaluate)),
            call("4S"),
        )
        evaluate.assert_called_once_with(tuple(map(call, ("P", "4H", "4S"))))
        no_suit = context("1H P 1NT 4D", 14, (4, 4, 3, 2))
        self.assertEqual(self.system.choose_call(no_suit), call("P"))

    def test_one_notrump_takeout_double_responder_simulates(self):
        turn = context("1H P 1NT 2C X P", 8, (2, 2, 5, 4))
        turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "", "A")))
        evaluate = Mock(return_value=call("2D"))
        self.assertEqual(
            self.system.choose_call(replace(turn, simulation_evaluator=evaluate)),
            call("2D"),
        )
        self.assertEqual(
            set(evaluate.call_args.args[0]),
            set(map(call, ("P", "2D", "5D", "3NT"))),
        )
        turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "", "")))
        evaluate.reset_mock()
        self.assertEqual(
            self.system.choose_call(replace(turn, simulation_evaluator=evaluate)),
            call("2D"),
        )
        self.assertNotIn(call("3NT"), evaluate.call_args.args[0])

    def test_one_notrump_doubled_sos_and_runout(self):
        turn = context("1S P 1NT X", 15, (5, 3, 3, 2))
        evaluate = Mock(return_value=call("2S"))
        self.assertEqual(
            self.system.choose_call(replace(turn, simulation_evaluator=evaluate)),
            call("XX"),
        )
        self.assertEqual(evaluate.call_args.args[0], (call("P"), call("2S")))
        responder = context("1S P 1NT X XX P", 7, (2, 3, 3, 5))
        self.assertEqual(self.system.choose_call(responder), call("2C"))
        opener = context("1S P 1NT X XX P 2C P", 15, (5, 3, 3, 2))
        self.assertEqual(self.system.choose_call(opener), call("2D"))
        responder = context("1S P 1NT X XX P 2C P 2D P", 7, (2, 3, 3, 5))
        evaluate_fit = Mock(return_value=call("2H"))
        self.assertEqual(
            self.system.choose_call(replace(responder, expected_fit_evaluator=evaluate_fit)),
            call("2H"),
        )
        self.assertEqual(evaluate_fit.call_args.args[0], tuple(map(call, ("P", "2H", "2S"))))

    def test_one_notrump_competition_excludes_cues_and_notrump(self):
        module = next(item for item in self.system.modules if item.module_id == "one-notrump-competition")
        for auction in ("1H P 1NT 2H", "1S P 1NT 2NT", "1S P 1NT 3NT"):
            with self.subTest(auction=auction):
                self.assertIsNone(module.choose(context(auction, 15, (4, 5, 2, 2))))

    def test_competitive_simple_major_raise_pass_blast_invite(self):
        auctions = (
            ("1H P 2H X", "H"), ("1H P 2H 2S", "H"),
            ("1H P 2H 2NT", "H"), ("1H P 2H 3C", "H"),
            ("1H P 2H 3D", "H"), ("1S P 2S X", "S"),
            ("1S P 2S 2NT", "S"), ("1S P 2S 3C", "S"),
            ("1S P 2S 3D", "S"), ("1S P 2S 3H", "S"),
        )
        for auction, major in auctions:
            shape = (3, 5, 3, 2) if major == "H" else (5, 3, 3, 2)
            for minimum, maximum, expected in (
                ("P", "P", "P"), ("P", f"4{major}", f"3{major}"),
                (f"4{major}", "P", f"4{major}"),
            ):
                with self.subTest(auction=auction, expected=expected):
                    evaluate = Mock(return_value=(call(minimum), call(maximum)))
                    turn = replace(
                        context(auction, 15, shape),
                        pass_blast_invite_evaluator=evaluate,
                    )
                    self.assertEqual(self.system.choose_call(turn), call(expected))
                    candidates, suit, _ = evaluate.call_args.args
                    self.assertEqual(candidates, (call("P"), call(f"4{major}")))
                    self.assertIs(suit, Denomination(major))

            turn = context(f"{auction} 3{major} P", 8, (3, 3, 3, 4))
            state = _context_with_public_signals(
                turn, self.system.modules, self.system.fallback,
            )
            self.assertTrue(state.invitation, auction)
            self.assertIs(
                state.fit_states[Denomination(major)].public,
                PublicFitState.FIT_ESTABLISHED,
            )
            evaluate = Mock(return_value=call(f"4{major}"))
            self.assertEqual(
                self.system.choose_call(replace(
                    turn, opposite_hcp_simulation_evaluator=evaluate,
                )),
                call(f"4{major}"),
            )

    def test_competitive_simple_major_raise_does_not_apply_above_invitation(self):
        module = next(
            module for module in self.system.modules
            if module.module_id == "pass-blast-invite"
        )
        for auction, shape in (
            ("1H P 2H 3H", (3, 5, 3, 2)),
            ("1S P 2S 3S", (5, 3, 3, 2)),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                state = _context_with_public_signals(
                    turn, self.system.modules, self.system.fallback,
                )
                self.assertIsNone(module.choose(state))

    def test_competitive_major_raise_above_invitation_compares_defense_and_game(self):
        auctions = (
            ("1H P 2H 3S", "4H"), ("1H P 2H 4C", "4H"),
            ("1H P 2H 4D", "4H"), ("1S P 2S 4C", "4S"),
            ("1S P 2S 4D", "4S"), ("1S P 2S 4H", "4S"),
            ("1H P 2H 4S", "5H"), ("1H P 2H 5C", "5H"),
            ("1H P 2H 5D", "5H"), ("1S P 2S 5C", "5S"),
            ("1S P 2S 5D", "5S"), ("1S P 2S 5H", "5S"),
        )
        for index, (auction, game) in enumerate(auctions):
            for suffix in ("", " P P"):
                chosen = ("P", "X", game)[index % 3]
                with self.subTest(auction=auction, suffix=suffix, chosen=chosen):
                    evaluate = Mock(return_value=call(chosen))
                    shape = (5, 3, 3, 2) if auction.startswith("1S") else (3, 5, 3, 2)
                    turn = replace(
                        context(auction + suffix, 15, shape),
                        simulation_evaluator=evaluate,
                    )
                    self.assertEqual(self.system.choose_call(turn), call(chosen))
                    self.assertEqual(
                        evaluate.call_args.args[0],
                        tuple(map(call, ("P", "X", game))),
                    )
                    self.assertEqual(
                        _simulation_unconstrained_entries(turn.auction, turn.seat, self.system),
                        (),
                    )

    def test_high_major_raise_does_not_override_lower_interference_or_cues(self):
        module = next(
            module for module in self.system.modules
            if module.module_id == "major-raise-high-interference"
        )
        for auction in ("1H P 2H 3D", "1H P 2H 3H", "1H P 2H 5S"):
            with self.subTest(auction=auction):
                self.assertIsNone(module.choose(context(auction, 15, (3, 5, 3, 2))))

    def test_weak_jump_response_keeps_uncontested_continuation_and_opponents(self):
        auctions = ("1C P 2H P", "1C 1D 2H P")
        for auction in auctions:
            with self.subTest(auction=auction):
                evaluate = Mock(return_value=(call("P"), call("4H")))
                turn = replace(
                    context(auction, 15, (2, 4, 3, 4)),
                    pass_blast_invite_evaluator=evaluate,
                )
                self.assertEqual(self.system.choose_call(turn), call("3H"))
                self.assertEqual(evaluate.call_args.args[2], (4, 8))
                if auction != auctions[0]:
                    self.assertEqual(
                        _simulation_unconstrained_entries(turn.auction, turn.seat, self.system),
                        (),
                    )

    def test_competitive_limited_minor_raise_preserves_actual_meaning(self):
        turn = context("1C 1H 2C P", 15, (3, 3, 3, 4))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertEqual(state.partner_hcp_range, (6, 9))
        self.assertIsNot(state.auction_strength, AuctionStrength.GAME_FORCING)
        evaluate = Mock(return_value=(False, False))
        self.assertEqual(
            self.system.choose_call(replace(turn, pass_blast_notrump_evaluator=evaluate)),
            call("2NT"),
        )
        self.assertEqual(evaluate.call_args.args[1], (6, 9))
        self.assertEqual(_simulation_unconstrained_entries(turn.auction, turn.seat, self.system), ())

    def test_opener_competes_when_responder_passed_and_both_opponents_bid(self):
        auctions = (
            ("1C 1H P 1S", 12, (2, 4, 3, 4), "X"),
            ("1C 1H P 1S", 14, (3, 1, 4, 5), "2D"),
            ("1C X P 1H", 14, (4, 3, 1, 5), "1S"),
            ("1C 1H P 1S", 13, (4, 3, 3, 3), "P"),
        )
        for auction, hcp, shape, chosen in auctions:
            with self.subTest(auction=auction, shape=shape):
                turn = context(auction, hcp, shape)
                self.assertEqual(self.system.choose_call(turn), call(chosen))
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

    def test_competitive_minor_raise_after_both_opponents_act(self):
        auctions = (
            ("1C 1H 2C 2S", (3, 3, 2, 5), (6, 9), "3C"),
            ("1C X 2C 3D", (3, 2, 3, 5), (6, 9), "4C"),
            ("1D X 2D 2H", (3, 2, 5, 3), (5, 9), "3D"),
            ("1D 1H 3D 3S", (2, 2, 5, 4), (6, 9), "4D"),
        )
        for auction, shape, strength, chosen in auctions:
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                evaluate = Mock(return_value=call(chosen))
                self.assertEqual(
                    self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                    call(chosen),
                )
                self.assertEqual(evaluate.call_args.args[1], strength)
                self.assertIn(call("P"), evaluate.call_args.args[0])
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

        module = next(
            module for module in self.system.modules
            if module.module_id == "competitive-limited-minor-raises"
        )
        for auction in ("1C 1H 2C 2H", "1D 1H 2D 2NT", "1C 1H 2C 3C"):
            with self.subTest(excluded=auction):
                self.assertIsNone(module.choose(context(auction, 15, (3, 3, 2, 5))))

    def test_major_raise_after_both_opponents_act_compares_pass_and_game(self):
        auctions = (
            ("1H X 2H 2S", "3H", "4H", (3, 5, 3, 2)),
            ("1H 1S 2H 3C", "3H", "4H", (3, 5, 3, 2)),
            ("1H 2C 2H X", "3H", "4H", (3, 5, 3, 2)),
            ("1S 2D 2S 3H", "3S", "4S", (5, 3, 3, 2)),
        )
        for auction, invitation, game, shape in auctions:
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                evaluate = Mock(return_value=(call("P"), call(game)))
                self.assertEqual(
                    self.system.choose_call(replace(turn, pass_blast_invite_evaluator=evaluate)),
                    call(invitation),
                )
                self.assertEqual(evaluate.call_args.args[0], (call("P"), call(game)))
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

    def test_weak_major_jump_after_both_opponents_act_keeps_weak_range(self):
        auctions = (
            ("1C 1D 2H 2S", "3H", "4H", (2, 3, 3, 5)),
            ("1C 1H 2S 3D", "3S", "4S", (3, 2, 3, 5)),
            ("1D 1H 2S X", "3S", "4S", (3, 2, 5, 3)),
        )
        for auction, invitation, game, shape in auctions:
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                evaluate = Mock(return_value=(call("P"), call(game)))
                self.assertEqual(
                    self.system.choose_call(replace(turn, pass_blast_invite_evaluator=evaluate)),
                    call(invitation),
                )
                self.assertEqual(evaluate.call_args.args[2], (4, 8))
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

    def test_competitive_weak_major_response_without_fit_uses_limited_simulation(self):
        for auction, shape in (
            ("1C 1D 2H 2S", (3, 1, 4, 5)),
            ("1C 1H 2S 3D", (1, 3, 4, 5)),
            ("1D 1H 2S 3C", (1, 3, 5, 4)),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                evaluate = Mock(return_value=call("P"))
                self.assertEqual(
                    self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                    call("P"),
                )
                self.assertEqual(evaluate.call_args.args[1], (4, 8))
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

    def test_doubled_major_raise_after_jump_overcall_uses_actual_range(self):
        for auction, shape, game in (
            ("1H 3C 3H X", (3, 5, 3, 2), "4H"),
            ("1S 3H 3S X", (5, 3, 3, 2), "4S"),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                evaluate = Mock(return_value=call(game))
                self.assertEqual(
                    self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                    call(game),
                )
                self.assertEqual(evaluate.call_args.args[1], (6, 9))
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

    def test_high_interference_after_competitive_raise_compares_game_or_five(self):
        auctions = (
            ("1H X 2H 3S", "4H", (3, 5, 3, 2)),
            ("1H 1S 3H 4C", "4H", (3, 5, 3, 2)),
            ("1H 3C 3H 3S", "4H", (3, 5, 3, 2)),
            ("1S 2C 2S 5H", "5S", (5, 3, 3, 2)),
            ("1S 2H 3S 5D", "5S", (5, 3, 3, 2)),
            ("1S 3H 3S 5D", "5S", (5, 3, 3, 2)),
        )
        for auction, contract, shape in auctions:
            for suffix in ("", " P P"):
                with self.subTest(auction=auction, suffix=suffix):
                    turn = context(auction + suffix, 15, shape)
                    evaluate = Mock(return_value=call("X"))
                    self.assertEqual(
                        self.system.choose_call(replace(turn, simulation_evaluator=evaluate)),
                        call("X"),
                    )
                    self.assertEqual(
                        evaluate.call_args.args[0], tuple(map(call, ("P", "X", contract))),
                    )
                    self.assertEqual(
                        _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                    )

        module = next(
            module for module in self.system.modules
            if module.module_id == "major-raise-high-interference"
        )
        for auction in ("1H 1S 2H 4S", "1S 2D 3S 5D", "1H X 2H 3NT"):
            with self.subTest(excluded=auction):
                self.assertIsNone(module.choose(context(auction, 15, (3, 5, 3, 2))))

    def test_high_interference_after_weak_major_jump(self):
        auctions = (
            ("1C 1D 2H 3S", "4H", (3, 2, 3, 5)),
            ("1C 1D 2H 4S", "5H", (3, 2, 3, 5)),
            ("1D 1H 2S 4C", "4S", (2, 3, 5, 3)),
            ("1C 1H 2S 5D", "5S", (2, 3, 3, 5)),
        )
        for auction, contract, shape in auctions:
            for suffix in ("", " P P"):
                with self.subTest(auction=auction, suffix=suffix):
                    turn = context(auction + suffix, 15, shape)
                    evaluate = Mock(return_value=call(contract))
                    self.assertEqual(
                        self.system.choose_call(replace(turn, simulation_evaluator=evaluate)),
                        call(contract),
                    )
                    self.assertEqual(
                        evaluate.call_args.args[0], tuple(map(call, ("P", "X", contract))),
                    )
                    self.assertEqual(
                        _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                    )

        module = next(
            module for module in self.system.modules
            if module.module_id == "major-raise-high-interference"
        )
        self.assertIsNone(module.choose(context("1C 1D 2H 3S", 15, (3, 1, 4, 5))))

    def test_interference_after_limited_conventional_raise(self):
        auctions = (
            ("1H P 2NT X", (3, 5, 3, 2), "3H", (10, 14)),
            ("1S P 2NT 3H", (5, 3, 3, 2), "3S", (10, 14)),
            ("1C P 2NT X", (2, 2, 3, 6), "3C", (0, 5)),
            ("1C P 2NT 3D", (2, 2, 3, 6), "4C", (0, 5)),
        )
        for auction, shape, chosen, strength in auctions:
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                evaluate = Mock(return_value=call(chosen))
                self.assertEqual(
                    self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                    call(chosen),
                )
                self.assertEqual(evaluate.call_args.args[1], strength)
                self.assertIn(call("P"), evaluate.call_args.args[0])
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

    def test_interference_after_two_over_one_retains_game_force(self):
        for auction in ("1D P 2C X", "1D P 2C 2H", "1H P 2C X"):
            with self.subTest(auction=auction):
                turn = context(auction, 15, (3, 3, 3, 4))
                state = _context_with_public_signals(
                    turn, self.system.modules, self.system.fallback,
                )
                self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
                evaluate = Mock(side_effect=lambda candidates: candidates[0])
                self.assertNotEqual(
                    self.system.choose_call(replace(turn, simulation_evaluator=evaluate)),
                    call("P"),
                )
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

    def test_interference_after_competitive_two_over_one_uses_actual_range(self):
        auctions = (
            ("1H 1S 2C 3D", (3, 5, 2, 3), (9, 37)),
            ("1H 2C 2D 2S", (3, 5, 3, 2), (9, 37)),
            ("1D 1H 2C X", (3, 2, 5, 3), (10, 37)),
            ("1C 1H 2D 2S", (3, 2, 3, 5), (10, 37)),
            ("1H X 2C 2D", (3, 5, 2, 3), (10, 37)),
            ("1D X 2C 2H", (3, 2, 5, 3), (10, 37)),
        )
        for auction, shape, strength in auctions:
            with self.subTest(auction=auction):
                turn = context(auction, 15, shape)
                state = _context_with_public_signals(
                    turn, self.system.modules, self.system.fallback,
                )
                self.assertIsNot(state.auction_strength, AuctionStrength.GAME_FORCING)
                evaluate = Mock(return_value=call("P"))
                self.assertEqual(
                    self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                    call("P"),
                )
                self.assertEqual(evaluate.call_args.args[1], strength)
                self.assertEqual(
                    _simulation_unconstrained_entries(turn.auction, turn.seat, self.system), (),
                )

        module = next(
            module for module in self.system.modules
            if module.module_id == "competitive-two-over-one-interference"
        )
        for auction in ("1H 1S 2C 2S", "1D 1H 2C 2NT", "1H P 2C 2D"):
            with self.subTest(excluded=auction):
                self.assertIsNone(module.choose(context(auction, 15, (3, 5, 2, 3))))

    def test_dutch_one_diamond_two_minor_opener_rebids(self):
        for overcall, hcp, shape, stopped, expected in (
            ("2C", 18, (3, 3, 3, 4), True, "2NT"),
            ("2C", 19, (3, 4, 3, 3), True, "2NT"),
            ("2C", 17, (3, 4, 3, 3), True, "P"),
            ("2C", 18, (4, 3, 4, 2), True, "X"),
            ("2C", 18, (4, 3, 3, 3), False, "X"),
            ("2C", 18, (4, 2, 4, 3), False, "P"),
            ("2C", 20, (4, 3, 3, 3), False, "P"),
            ("2D", 13, (4, 3, 2, 4), False, "X"),
            ("2D", 16, (4, 3, 0, 6), False, "X"),
            ("2D", 18, (4, 3, 0, 6), True, "X"),
            ("2D", 12, (4, 1, 2, 6), False, "P"),
            ("2D", 13, (4, 1, 2, 6), False, "2S"),
            ("2D", 18, (1, 4, 2, 6), True, "2H"),
            ("2D", 14, (2, 2, 3, 6), False, "P"),
            ("2D", 15, (2, 2, 3, 6), False, "3C"),
            ("2D", 17, (2, 2, 3, 6), False, "3C"),
            ("2D", 18, (2, 2, 3, 6), True, "3NT"),
            ("2D", 18, (2, 2, 3, 6), False, "3D"),
        ):
            with self.subTest(overcall=overcall, hcp=hcp, shape=shape, stopped=stopped):
                turn = context(f"1C P 1D {overcall}", hcp, shape)
                honors = ["", "", "", ""]
                honors[3 if overcall == "2C" else 2] = "A" if stopped else ""
                turn = replace(turn, hand=replace(turn.hand, suit_honors=tuple(honors)))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_two_minor_double_advances(self):
        for overcall, shape, expected in (
            ("2C", (4, 1, 4, 4), ("P", "2D", "2S", "3NT", "5D", "4S")),
            ("2C", (2, 3, 3, 5), ("P", "3NT")),
            ("2D", (4, 1, 5, 3), ("P", "3C", "2S", "3NT", "5C", "4S")),
            ("2D", (3, 4, 4, 2), ("P", "2H", "3NT", "4H")),
        ):
            with self.subTest(overcall=overcall, shape=shape):
                turn = context(f"1C P 1D {overcall} X P", 8, shape)
                evaluate = Mock(return_value=call("P"))
                self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call("P"))
                evaluate.assert_called_once_with(tuple(call(item) for item in expected))
                self.assertEqual(_simulation_unconstrained_entries(turn.auction, turn.seat, self.system), ())

        for overcall, winner in (("2C", "5D"), ("2D", "5C")):
            with self.subTest(overcall=overcall, winner=winner):
                turn = context(f"1C P 1D {overcall} X P", 8, (3, 3, 4, 3))
                evaluate = Mock(return_value=call(winner))
                self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call(winner))

    def test_dutch_one_diamond_two_minor_sampling_with_unconstrained_overcall(self):
        for overcall in ("2C", "2D"):
            with self.subTest(overcall=overcall), tempfile.TemporaryDirectory() as directory:
                turn = context(f"1C P 1D {overcall} X P", 8, (4, 2, 4, 3))
                conditions = _auction_conditions(
                    turn.seat, turn.auction, Seat.NORTH, self.system, self.system,
                    Vulnerability.NONE, frozenset({3}),
                )
                self.assertNotIn(f"west {overcall}", [label for label, _ in conditions])
                self.assertIn("north X", [label for label, _ in conditions])
                script = _conditional_dealer_script(
                    turn.seat, Vulnerability.NONE,
                    tuple(expression for _, expression in conditions), generate=1000000,
                )
                path = Path(directory) / "auction.dealer"
                path.write_text(script, encoding="utf-8")
                self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)

    def test_dutch_one_diamond_two_minor_public_meanings(self):
        for auction, hcp_range, gf, limited in (
            ("1C P 1D 2C 2NT P", (18, 19), False, True),
            ("1C P 1D 2D 3C P", (15, 17), False, True),
            ("1C P 1D 2D 3NT P", (18, 37), True, False),
            ("1C P 1D 2D 3D P", (18, 37), True, False),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 8, (3, 3, 3, 4))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.partner_hcp_range, hcp_range)
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, gf)
                self.assertEqual("limited_hand" in state.public_tags.get(Seat.NORTH, frozenset()), limited)
                if limited:
                    evaluate = Mock(return_value=call("P"))
                    self.assertEqual(
                        self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                        call("P"),
                    )
                    self.assertEqual(evaluate.call_args.args[1], hcp_range)

    def test_dutch_one_diamond_two_diamond_reverse_continuations(self):
        for rebid, hcp, shape, stopped, expected in (
            ("2H", 9, (4, 3, 4, 2), False, "2NT"),
            ("2H", 10, (4, 3, 4, 2), False, "3D"),
            ("2H", 10, (4, 3, 4, 2), True, "3NT"),
            ("2H", 10, (3, 3, 4, 3), False, "3C"),
            ("2H", 10, (3, 4, 4, 2), False, "3H"),
            ("2S", 9, (3, 3, 5, 2), False, "2NT"),
            ("2S", 10, (3, 3, 5, 2), False, "3NT"),
            ("2S", 10, (4, 2, 4, 3), False, "3S"),
            ("2H", 8, (5, 2, 4, 2), False, "2S"),
        ):
            with self.subTest(rebid=rebid, hcp=hcp, shape=shape, stopped=stopped):
                turn = context(f"1C P 1D 2D {rebid} P", hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "A" if stopped else "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

        for rebid, shape, partscore, game in (
            ("2H", (3, 4, 4, 2), "3H", "4H"),
            ("2S", (4, 2, 4, 3), "3S", "4S"),
        ):
            for winner, expected in ((partscore, "2NT"), (game, game)):
                with self.subTest(rebid=rebid, winner=winner):
                    turn = context(f"1C P 1D 2D {rebid} P", 9, shape)
                    evaluate = Mock(return_value=call(winner))
                    self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call(expected))
                    evaluate.assert_called_once_with((call(partscore), call(game)))

        for hcp, winner, expected in ((9, "4S", "4S"), (10, "4S", "3S")):
            with self.subTest(both_fits_hcp=hcp):
                turn = context("1C P 1D 2D 2H P", hcp, (8, 4, 0, 1))
                evaluate = Mock(return_value=call(winner))
                self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call(expected))
                self.assertIn(call("4H"), evaluate.call_args.args[0])
                self.assertIn(call("4S"), evaluate.call_args.args[0])

        for rebid in ("2H", "2S"):
            with self.subTest(relay_after=rebid):
                turn = context(f"1C P 1D 2D {rebid} P 2NT P", 16, (4, 2, 3, 4))
                self.assertEqual(self.system.choose_call(turn), call("3C"))

    def test_dutch_one_diamond_two_diamond_reverse_public_state(self):
        for rebid, response, gf, forcing in (
            ("2H", None, False, True),
            ("2S", None, False, True),
            ("2H", "2NT", False, True),
            ("2H", "3C", True, False),
            ("2H", "3D", True, False),
            ("2H", "3H", True, False),
            ("2S", "3S", True, False),
        ):
            with self.subTest(rebid=rebid, response=response):
                auction = f"1C P 1D 2D {rebid} P"
                if response:
                    auction += f" {response} P"
                turn = context(auction, 12, (3, 3, 3, 4))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, gf)
                self.assertEqual(state.one_round_forcing, forcing)

    def test_dutch_one_diamond_two_minor_dealer_priorities(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-two-minor")
        for overcall, rebid, cards, expected in (
            ("2C", "2NT", "SAKJ5, HKQ2, DK98, CQ98", True),
            ("2C", "2NT", "SAKJ5, HKQ2, DKQ8, C987", False),
            ("2C", "X", "SAKJ5, HKQ2, DKQ8, C987", True),
            ("2D", "3C", "SK5, HQ8, DAJ9, CKQJ987", True),
            ("2D", "3C", "SAKQJ, H2, D98, CKQJ987", False),
            ("2D", "2S", "SAKQJ, H2, D98, CKQJ987", True),
        ):
            with self.subTest(overcall=overcall, rebid=rebid, cards=cards), tempfile.TemporaryDirectory() as directory:
                turn = context(f"1C P 1D {overcall}", 16, (2, 2, 3, 6))
                condition = module.dealer_call_condition(turn, call(rebid))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "opener.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dutch_one_diamond_double_keeps_constructive_system(self):
        for suffix, hcp, shape in (
            ("", 12, (3, 3, 3, 4)),
            ("", 16, (2, 2, 4, 5)),
            ("", 18, (3, 3, 3, 4)),
            ("", 15, (2, 2, 3, 6)),
            (" 1NT P", 7, (5, 2, 3, 3)),
            (" 2C P", 12, (3, 3, 4, 3)),
            (" 2D P", 5, (2, 2, 4, 5)),
            (" 1H P 1S P", 12, (3, 3, 3, 4)),
        ):
            with self.subTest(suffix=suffix, hcp=hcp, shape=shape):
                normal = context(f"1C P 1D P{suffix}", hcp, shape)
                doubled = context(f"1C P 1D X{suffix}", hcp, shape)
                self.assertEqual(self.system.choose_call(doubled), self.system.choose_call(normal))

    def test_dutch_one_diamond_double_preserves_public_state(self):
        for suffix in (" 1H P 2H P", " 2C P 2H P", " 1NT P 2H P"):
            with self.subTest(suffix=suffix):
                normal = context(f"1C P 1D P{suffix}", 12, (3, 3, 3, 4))
                doubled = context(f"1C P 1D X{suffix}", 12, (3, 3, 3, 4))
                normal_state = _context_with_public_signals(normal, self.system.modules, self.system.fallback)
                doubled_state = _context_with_public_signals(doubled, self.system.modules, self.system.fallback)
                self.assertEqual(doubled_state.invitation, normal_state.invitation)
                self.assertEqual(doubled_state.auction_strength, normal_state.auction_strength)
                self.assertEqual(doubled_state.one_round_forcing, normal_state.one_round_forcing)
                self.assertEqual(doubled_state.partner_hcp_range, normal_state.partner_hcp_range)
                self.assertEqual(doubled_state.fit_states, normal_state.fit_states)
                self.assertEqual(_simulation_unconstrained_entries(doubled.auction, doubled.seat, self.system), ())

    def test_dutch_one_diamond_one_notrump_opener_rebids(self):
        for hcp, shape, expected in (
            (12, (2, 2, 3, 6), "P"),
            (13, (2, 2, 3, 6), "2C"),
            (15, (2, 2, 3, 6), "2C"),
            (16, (2, 2, 3, 6), "3C"),
            (17, (2, 2, 3, 6), "3C"),
            (18, (2, 2, 3, 6), "X"),
            (19, (2, 2, 3, 6), "X"),
            (15, (3, 3, 2, 5), "P"),
            (17, (3, 3, 2, 5), "P"),
            (18, (3, 3, 3, 4), "X"),
        ):
            with self.subTest(hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context("1C P 1D 1NT", hcp, shape)), call(expected))

    def test_dutch_one_diamond_one_notrump_responder_continuations(self):
        for hcp in (0, 10, 20):
            with self.subTest(double_hcp=hcp):
                self.assertEqual(self.system.choose_call(context("1C P 1D 1NT X P", hcp, (3, 3, 4, 3))), call("P"))

        for rebid, expected_range in (("2C", (13, 15)), ("3C", (16, 17))):
            with self.subTest(rebid=rebid):
                turn = context(f"1C P 1D 1NT {rebid} P", 8, (3, 3, 3, 4))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertIn("limited_hand", state.public_tags[Seat.NORTH])
                self.assertEqual(state.partner_hcp_range, expected_range)
                self.assertGreaterEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 6)
                self.assertEqual(_simulation_unconstrained_entries(turn.auction, turn.seat, self.system), ())
                limited = Mock(return_value=call("P"))
                notrump = Mock(return_value=(False, False))
                turn = replace(turn, opposite_hcp_simulation_evaluator=limited, pass_blast_notrump_evaluator=notrump)
                result = self.system.choose_call(turn)
                if rebid == "2C":
                    self.assertEqual(result, call("2NT"))
                    notrump.assert_called_once()
                    limited.assert_not_called()
                else:
                    self.assertEqual(result, call("P"))
                    self.assertEqual(limited.call_args.args[1], expected_range)
                    notrump.assert_not_called()

    def test_dutch_one_diamond_one_notrump_dealer_priorities(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-one-notrump")
        for rebid, cards, expected in (
            ("3C", "SK5, HQ8, DAJ9, CKQJ987", True),
            ("3C", "SK5, HK8, DAJ9, CKQJ987", True),
            ("3C", "SK5, HJ8, DAJ9, CKQJ987", False),
            ("3C", "SK5, HK8, DAQ9, CKQJ987", False),
            ("X", "SK5, HK8, DAQ9, CKQJ987", True),
        ):
            with self.subTest(rebid=rebid, cards=cards), tempfile.TemporaryDirectory() as directory:
                turn = context("1C P 1D 1NT", 18, (2, 2, 3, 6))
                condition = module.dealer_call_condition(turn, call(rebid))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "opener.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dutch_one_diamond_preempt_openers_actions(self):
        for overcall, hcp, shape, stopped, expected in (
            ("2H", 14, (4, 1, 4, 4), False, "P"),
            ("2H", 15, (4, 1, 4, 4), False, "X"),
            ("2S", 15, (1, 4, 4, 4), False, "X"),
            ("3H", 15, (3, 1, 5, 4), False, "X"),
            ("3S", 15, (1, 3, 4, 5), False, "X"),
            ("4D", 15, (4, 3, 1, 5), False, "X"),
            ("4H", 15, (4, 2, 3, 4), False, "X"),
            ("2H", 17, (3, 3, 3, 4), True, "P"),
            ("2H", 18, (4, 2, 2, 5), True, "2NT"),
            ("2S", 19, (2, 4, 2, 5), True, "2NT"),
            ("2H", 20, (3, 3, 3, 4), True, "P"),
            ("2H", 16, (2, 2, 3, 6), False, "3C"),
            ("2S", 18, (2, 2, 3, 6), True, "3C"),
            ("2H", 19, (2, 2, 3, 6), True, "3NT"),
            ("2H", 19, (2, 2, 3, 6), False, "3H"),
            ("2S", 19, (2, 2, 3, 6), False, "3S"),
            ("3C", 18, (2, 2, 3, 6), False, "P"),
            ("3C", 19, (2, 2, 3, 6), False, "3NT"),
            ("3H", 19, (2, 5, 3, 3), False, "P"),
        ):
            with self.subTest(overcall=overcall, hcp=hcp, shape=shape, stopped=stopped):
                turn = context(f"1C P 1D {overcall}", hcp, shape)
                honors = ["", "", "", ""]
                honors[1 if overcall.endswith("H") else 0] = "A" if stopped else ""
                turn = replace(turn, hand=replace(turn.hand, suit_honors=tuple(honors)))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_preempt_six_clubs_simulation(self):
        for overcall, expected in (
            ("3D", ("P", "3NT", "4C", "5C")),
            ("3H", ("P", "3NT", "4C", "5C")),
            ("3S", ("P", "3NT", "4C", "5C")),
            ("4C", ("P", "5C")),
            ("4D", ("P", "5C")),
            ("4H", ("P", "5C")),
            ("4S", ("P", "5C")),
        ):
            with self.subTest(overcall=overcall):
                turn = context(f"1C P 1D {overcall}", 16, (2, 2, 3, 6))
                evaluate = Mock(return_value=call("5C"))
                self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call("5C"))
                evaluate.assert_called_once_with(tuple(call(item) for item in expected))
                self.assertEqual(_simulation_unconstrained_entries(turn.auction, turn.seat, self.system), ())
                if overcall == "3H":
                    conditions = _auction_conditions(
                        turn.seat, turn.auction, Seat.NORTH, self.system, self.system,
                        Vulnerability.NONE, frozenset(),
                    )
                    self.assertIn("west 3H", [label for label, _ in conditions])

    def test_dutch_one_diamond_preempt_scope(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-preempt")
        for overcall in ("1H", "1S", "2NT", "3NT", "5C", "5H", "6H"):
            with self.subTest(overcall=overcall):
                turn = context(f"1C P 1D {overcall}", 15, (4, 1, 4, 4))
                self.assertIsNone(module.choose(turn))

    def test_dutch_one_diamond_preempt_double_shapes_match_opening_defence(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-preempt")
        original = next(m for m in self.system.modules if m.module_id == "bidding-over-preempts")
        doubles = tuple(
            rule for rule in original.rules
            if rule.preferred_calls == (DoubleCall.DOUBLE,)
            and not rule.rule_id.startswith("strong-double")
        )
        for overcall in ("2H", "2S", "3C", "3D", "3H", "3S", "4C", "4D", "4H", "4S"):
            for hcp in (15, 16, 19):
                direct = context(overcall, hcp, (4, 3, 3, 3))
                competitive = context(f"1C P 1D {overcall}", hcp, (4, 3, 3, 3))
                for spades, hearts, diamonds in product(range(8), repeat=3):
                    clubs = 13 - spades - hearts - diamonds
                    if not 0 <= clubs <= 5:
                        continue
                    hand = replace(
                        direct.hand, shape=(spades, hearts, diamonds, clubs),
                        suit_honors=("", "", "", ""),
                    )
                    decision = module.choose(replace(competitive, hand=hand))
                    self.assertIsNotNone(decision)
                    if decision.rule_id.startswith("notrump-"):
                        continue
                    expected = any(rule.condition.matches(replace(direct, hand=hand)) for rule in doubles)
                    self.assertEqual(decision.call is DoubleCall.DOUBLE, expected, (overcall, hcp, hand.shape))

    def test_dutch_one_diamond_preempt_public_meanings(self):
        for auction, gf, limited, clubs in (
            ("1C P 1D 2H 2NT P", False, True, False),
            ("1C P 1D 2H 3C P", False, True, True),
            ("1C P 1D 2H 3NT P", True, False, True),
            ("1C P 1D 2H 3H P", True, False, True),
            ("1C P 1D 3H 4C P", False, True, True),
            ("1C P 1D 3H 5C P", True, False, True),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 8, (3, 3, 4, 3))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, gf)
                self.assertEqual("limited_hand" in state.public_tags.get(Seat.NORTH, frozenset()), limited)
                self.assertFalse(state.one_round_forcing)
                if clubs:
                    self.assertGreaterEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 6)

    def test_dutch_one_diamond_preempt_limited_continuations(self):
        for auction, expected_range in (
            ("1C P 1D 2H 2NT P", (18, 19)),
            ("1C P 1D 2H 3C P", (16, 18)),
            ("1C P 1D 3H 4C P", (16, 37)),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 8, (3, 3, 3, 4))
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A", "", "")))
                evaluate = Mock(return_value=call("P"))
                self.assertEqual(
                    self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                    call("P"),
                )
                self.assertEqual(evaluate.call_args.args[1], expected_range)

    def test_dutch_one_diamond_preempt_double_continuations(self):
        for overcall, hcp, shape in (
            ("2H", 5, (4, 3, 3, 3)),
            ("2S", 6, (3, 4, 3, 3)),
        ):
            with self.subTest(overcall=overcall):
                direct = context(f"{overcall} X P", hcp, shape)
                competitive = context(f"1C P 1D {overcall} X P", hcp, shape)
                self.assertEqual(self.system.choose_call(competitive), self.system.choose_call(direct))

        direct = context("2H X P 2NT P", 16, (4, 2, 3, 4))
        competitive = context("1C P 1D 2H X P 2NT P", 16, (4, 2, 3, 4))
        self.assertEqual(self.system.choose_call(competitive), self.system.choose_call(direct))
        self.assertEqual(self.system.choose_call(competitive), call("3C"))

        for overcall in ("3H", "4D"):
            with self.subTest(overcall=overcall):
                direct = context(f"{overcall} X P", 6, (2, 2, 4, 5))
                competitive = context(f"1C P 1D {overcall} X P", 6, (2, 2, 4, 5))
                direct_evaluate = Mock(return_value=call("5C"))
                competitive_evaluate = Mock(return_value=call("5C"))
                self.assertEqual(
                    self.system.choose_call(replace(competitive, simulation_evaluator=competitive_evaluate)),
                    self.system.choose_call(replace(direct, simulation_evaluator=direct_evaluate)),
                )
                self.assertEqual(competitive_evaluate.call_args, direct_evaluate.call_args)

        for direct_auction, competitive_auction in (
            ("2H X 3H", "1C P 1D 2H X 3H"),
            ("P P 2H X 3H", "P P 1C P 1D 2H X 3H"),
            ("3H X XX", "1C P 1D 3H X XX"),
        ):
            with self.subTest(auction=competitive_auction):
                direct = context(direct_auction, 6, (2, 2, 4, 5))
                competitive = context(competitive_auction, 6, (2, 2, 4, 5))
                direct_evaluate = Mock(return_value=call("5C"))
                competitive_evaluate = Mock(return_value=call("5C"))
                self.assertEqual(
                    self.system.choose_call(replace(competitive, simulation_evaluator=competitive_evaluate)),
                    self.system.choose_call(replace(direct, simulation_evaluator=direct_evaluate)),
                )
                self.assertEqual(competitive_evaluate.call_args, direct_evaluate.call_args)
                self.assertIn(call("5C"), competitive_evaluate.call_args.args[0])

        direct = context("3D X P 4D P", 15, (3, 4, 2, 4))
        competitive = context("1C P 1D 3D X P 4D P", 15, (3, 4, 2, 4))
        self.assertEqual(self.system.choose_call(competitive), self.system.choose_call(direct))
        self.assertEqual(self.system.choose_call(competitive), call("4H"))

    def test_dutch_one_diamond_preempt_dealer_constraints(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-preempt")
        for response, cards, expected in (
            ("2NT", "SAK85, HA8, DQ2, CKQJ98", True),
            ("2NT", "SK5, HK8, DAQ9, CKQJ987", False),
            ("3C", "SK5, HK8, DAQ9, CKQJ987", True),
        ):
            with self.subTest(response=response, cards=cards), tempfile.TemporaryDirectory() as directory:
                turn = context("1C P 1D 2H", 18, (3, 2, 3, 5))
                condition = module.dealer_call_condition(turn, call(response))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "opener.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dutch_one_diamond_after_one_spade_opener_rebids(self):
        for hcp, shape, stopped, expected in (
            (12, (2, 4, 3, 4), False, "P"),
            (14, (4, 4, 0, 5), False, "P"),
            (16, (4, 4, 0, 5), False, "P"),
            (17, (4, 4, 0, 5), False, "2H"),
            (16, (2, 4, 2, 5), False, "X"),
            (17, (2, 4, 2, 5), False, "2H"),
            (18, (3, 4, 3, 3), True, "1NT"),
            (18, (3, 4, 3, 3), False, "X"),
            (17, (4, 2, 2, 5), True, "1NT"),
            (20, (4, 2, 2, 5), True, "3NT"),
            (20, (4, 2, 2, 5), False, "P"),
            (14, (3, 2, 2, 6), False, "2C"),
            (15, (3, 2, 2, 6), False, "3C"),
            (18, (3, 2, 2, 6), True, "2NT"),
            (18, (3, 2, 2, 6), False, "2S"),
            (15, (1, 3, 4, 5), False, "X"),
            (15, (2, 2, 4, 5), False, "P"),
            (16, (1, 3, 4, 5), False, "2D"),
        ):
            with self.subTest(hcp=hcp, shape=shape, stopped=stopped):
                turn = context("1C P 1D 1S", hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("A" if stopped else "", "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

        hand = CardHand(("AKJ", "A8", "87", "AKQ985"))
        turn = replace(context("1C P 1D 1S", hand.hcp, hand.shape), hand=hand.profile)
        self.assertEqual(self.system.choose_call(turn), call("2NT"))

    def test_dutch_one_diamond_after_one_spade_responder_after_pass(self):
        for hcp, shape, stopped, expected in (
            (12, (0, 4, 5, 4), False, "2H"),
            (12, (0, 4, 5, 4), True, "2H"),
            (9, (0, 4, 5, 4), False, "2C"),
            (10, (0, 4, 5, 4), False, "3C"),
            (9, (1, 2, 6, 4), False, "2C"),
            (10, (1, 2, 6, 4), False, "3C"),
            (10, (2, 2, 6, 3), False, "2D"),
            (12, (3, 3, 4, 3), False, "2S"),
            (12, (3, 3, 4, 3), True, "3NT"),
            (8, (2, 3, 4, 4), True, "X"),
            (9, (3, 3, 4, 3), True, "1NT"),
            (9, (3, 3, 4, 3), False, "P"),
            (10, (3, 3, 4, 3), False, "X"),
            (10, (3, 3, 4, 3), True, "2NT"),
        ):
            with self.subTest(hcp=hcp, shape=shape, stopped=stopped):
                turn = context("1C P 1D 1S P P", hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("A" if stopped else "", "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_after_one_spade_continuations(self):
        for auction, hcp, shape, stopped, expected in (
            ("1C P 1D 1S X P", 6, (2, 4, 3, 4), False, "2H"),
            ("1C P 1D 1S X P", 12, (2, 4, 3, 4), False, "2S"),
            ("1C P 1D 1S X P", 12, (5, 2, 3, 3), False, "P"),
            ("1C P 1D 1S X P 2S P", 13, (1, 3, 4, 5), False, "3C"),
            ("1C P 1D 1S 1NT P", 6, (3, 3, 4, 3), False, "2NT"),
            ("1C P 1D 1S 1NT P", 4, (2, 5, 3, 3), False, "2D"),
            ("1C P 1D 1S 1NT P", 4, (5, 2, 3, 3), False, "2H"),
            ("1C P 1D 1S 2C P", 12, (2, 3, 4, 4), False, "2H"),
            ("1C P 1D 1S 2C P", 10, (4, 2, 6, 1), True, "2D"),
            ("1C P 1D 1S 2D P", 4, (2, 5, 3, 3), False, "2H"),
            ("1C P 1D 1S 2D P", 3, (6, 5, 1, 1), False, "2H"),
            ("1C P 1D 1S 2D P", 4, (3, 3, 4, 3), False, "2NT"),
            ("1C P 1D 1S 2D P", 8, (4, 4, 3, 2), False, "3S"),
            ("1C P 1D 1S 2H P", 8, (4, 2, 4, 3), False, "3C"),
            ("1C P 1D 1S 2H P", 4, (4, 2, 4, 3), False, "2NT"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape, stopped=stopped):
                turn = context(auction, hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("A" if stopped else "", "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_after_one_spade_public_information(self):
        for rebid in ("2D", "2H"):
            with self.subTest(rebid=rebid):
                turn = context(f"1C P 1D 1S {rebid} P", 8, (4, 4, 3, 2))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertTrue(state.one_round_forcing)
        turn = context("1C P 1D 1S P P 2H P", 13, (3, 3, 3, 4))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertGreaterEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, 4)
        self.assertGreaterEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 5)
        turn = context("1C P 1D 1S 2D P 3S P", 17, (2, 2, 4, 5))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_dutch_one_diamond_one_spade_game_force_requires_stopper(self):
        turn = context("1C P 1D 1S 2S P", 8, (3, 3, 3, 4))
        turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "", "")))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        candidates = []

        def evaluate(calls):
            candidates.extend(calls)
            return calls[-1]

        result = _jump_to_game_in_gf(replace(state, simulation_evaluator=evaluate), "test")
        self.assertNotEqual(result, call("3NT"))
        self.assertNotEqual(result, call("4S"))
        self.assertNotIn(call("3NT"), candidates)
        self.assertNotIn(call("4S"), candidates)

    def test_dutch_one_diamond_one_spade_minimum_after_double_cue_is_limited(self):
        for rebid in ("3C", "3D"):
            with self.subTest(rebid=rebid):
                turn = context(f"1C P 1D 1S X P 2S P {rebid} P", 15, (3, 3, 3, 4))
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("A", "", "", "")))
                evaluate = Mock(return_value=call("3NT"))
                turn = replace(turn, opposite_hcp_simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call("3NT"))
                self.assertEqual(evaluate.call_args.args[1], (7, 13))

    def test_dutch_one_diamond_one_spade_three_clubs_is_limited(self):
        turn = context("1C P 1D 1S 3C P", 15, (3, 3, 3, 4))
        turn = replace(turn, hand=replace(turn.hand, suit_honors=("A", "", "", "")))
        evaluate = Mock(return_value=call("5C"))
        turn = replace(turn, opposite_hcp_simulation_evaluator=evaluate)
        self.assertEqual(self.system.choose_call(turn), call("5C"))
        evaluate.assert_called_once_with((call("P"), call("3NT"), call("5C")), (15, 17))

    def test_dutch_one_diamond_one_spade_simulation_preserves_interference(self):
        turn = context("1C P 1D 1S 2H P", 8, (3, 3, 3, 4))
        self.assertEqual(_simulation_unconstrained_entries(turn.auction, turn.seat, self.system), ())
        conditions = _auction_conditions(
            turn.seat, turn.auction, Seat.NORTH, self.system, self.system,
            Vulnerability.NONE, frozenset(),
        )
        self.assertIn("west 1S", [label for label, _ in conditions])

    def test_dutch_one_diamond_one_spade_dealer_priorities(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-one-spade")
        for response, cards, expected in (
            ("2H", "S2, HAKT9, DKQ987, C987", True),
            ("2S", "S2, HAKT9, DKQ987, C987", False),
            ("2C", "S2, HAKT9, DKQ987, C987", False),
        ):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as directory:
                turn = context("1C P 1D 1S P P", 12, (1, 4, 5, 3))
                condition = module.dealer_call_condition(turn, call(response))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "responder.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dutch_one_diamond_after_one_heart_opener_rebids(self):
        for hcp, shape, stopped, expected in (
            (12, (4, 3, 3, 3), False, "P"),
            (14, (2, 3, 3, 5), True, "P"),
            (18, (4, 3, 3, 3), True, "1NT"),
            (19, (4, 3, 3, 3), False, "X"),
            (18, (2, 3, 3, 5), False, "X"),
            (16, (4, 1, 3, 5), False, "1S"),
            (15, (3, 1, 4, 5), False, "X"),
            (15, (2, 2, 4, 5), False, "P"),
            (16, (3, 1, 4, 5), False, "2D"),
            (14, (0, 4, 4, 5), True, "P"),
            (19, (4, 4, 0, 5), True, "P"),
            (16, (2, 4, 2, 5), True, "P"),
            (17, (2, 4, 2, 5), True, "1NT"),
            (19, (2, 4, 2, 5), False, "P"),
            (20, (2, 4, 2, 5), True, "3NT"),
            (20, (2, 4, 2, 5), False, "P"),
            (14, (2, 3, 2, 6), False, "2C"),
            (15, (2, 3, 2, 6), False, "3C"),
            (17, (2, 3, 2, 6), True, "3C"),
            (18, (2, 3, 2, 6), True, "2NT"),
            (18, (2, 3, 2, 6), False, "2H"),
            (16, (2, 1, 4, 6), False, "3C"),
        ):
            with self.subTest(hcp=hcp, shape=shape, stopped=stopped):
                turn = context("1C P 1D 1H", hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A" if stopped else "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_strong_club_cue_establishes_game_force(self):
        turn = context("1C P 1D 1H 2H P", 8, (3, 3, 3, 4))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_dutch_one_diamond_three_clubs_uses_limited_continuation(self):
        turn = context("1C P 1D 1H 3C P", 15, (3, 3, 3, 4))
        turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A", "", "")))
        evaluate = Mock(return_value=call("5C"))
        turn = replace(turn, opposite_hcp_simulation_evaluator=evaluate)
        self.assertEqual(self.system.choose_call(turn), call("5C"))
        evaluate.assert_called_once_with((call("P"), call("3NT"), call("5C")), (15, 17))

    def test_dutch_one_diamond_double_cue_three_clubs_uses_limited_continuation(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                turn = context("1C P 1D 1H X P 2H P 3C P", 15, (3, 3, 3, 4))
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A" if stopped else "", "", "")))
                evaluate = Mock(return_value=call("5C"))
                turn = replace(turn, opposite_hcp_simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call("5C"))
                candidates = ("P", "3NT", "5C") if stopped else ("P", "5C")
                evaluate.assert_called_once_with(tuple(call(item) for item in candidates), (12, 13))

    def test_dutch_one_diamond_responder_after_opener_pass(self):
        for hcp, shape, stopped, expected in (
            (4, (4, 2, 3, 4), False, "P"),
            (5, (4, 2, 3, 4), False, "1S"),
            (12, (4, 1, 4, 4), True, "1S"),
            (4, (2, 2, 5, 4), False, "P"),
            (5, (2, 2, 5, 4), False, "2C"),
            (9, (1, 2, 6, 4), False, "2C"),
            (10, (1, 2, 6, 4), False, "3C"),
            (11, (2, 2, 5, 4), False, "3C"),
            (9, (2, 2, 6, 3), False, "2D"),
            (11, (2, 2, 6, 3), False, "2D"),
            (7, (3, 2, 4, 4), False, "P"),
            (8, (3, 2, 4, 4), True, "X"),
            (9, (3, 3, 4, 3), False, "P"),
            (9, (3, 3, 4, 3), True, "1NT"),
            (10, (3, 3, 4, 3), False, "X"),
            (10, (3, 3, 3, 4), True, "2NT"),
            (12, (3, 2, 4, 4), False, "2H"),
            (12, (3, 2, 4, 4), True, "3NT"),
        ):
            with self.subTest(hcp=hcp, shape=shape, stopped=stopped):
                turn = context("1C P 1D 1H P P", hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A" if stopped else "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_opener_pass_responder_signals(self):
        for response, bounds in (("2C", (5, 9)), ("2D", (9, 11)), ("3C", (10, 11))):
            with self.subTest(response=response):
                turn = context(f"1C P 1D 1H P P {response} P", 13, (3, 3, 3, 4))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertIn("limited_hand", state.public_tags[turn.seat.next.next])
                self.assertEqual(state.partner_hcp_range, bounds)
        for response in ("2H", "3NT"):
            with self.subTest(response=response):
                turn = context(f"1C P 1D 1H P P {response} P", 13, (3, 3, 3, 4))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
        turn = context("1C P 1D 1H P P 1S P", 13, (3, 3, 3, 4))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertGreaterEqual(state.fit_states[Denomination.SPADES].partner_length.minimum, 4)
        turn = context("1C P 1D 1H P P X P", 13, (3, 3, 3, 4))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertEqual(state.partner_hcp_range, (8, 11))

    def test_dutch_one_diamond_opener_pass_dealer_respects_priorities(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-one-heart")
        for response, cards, expected in (
            ("2C", "S9, H98, DAK9876, CQ987", True),
            ("2D", "S9, H98, DAK9876, CQ987", False),
            ("3C", "S9, H98, DAKJ987, CQ987", True),
            ("2D", "S9, H98, DAKJ987, CQ987", False),
            ("1S", "SAKQ9, H9, DAK987, C987", True),
            ("2H", "SAKQ9, H9, DAK987, C987", False),
        ):
            with self.subTest(response=response, cards=cards), tempfile.TemporaryDirectory() as directory:
                turn = context("1C P 1D 1H P P", 10, (3, 3, 4, 3))
                condition = module.dealer_call_condition(turn, call(response))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "responder.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dutch_one_diamond_opener_pass_nine_hcp_example(self):
        north = CardHand(("A54", "K43", "A96", "QJ96"))
        east = CardHand(("T863", "5", "QT", "AK8732"))
        south = CardHand(("KQ2", "872", "KJ83", "T54"))
        west = CardHand(("J97", "AQJT96", "7542", ""))
        cards = {(suit, rank) for hand in (north, east, south, west)
                 for suit, ranks in enumerate(hand.suits) for rank in ranks}
        self.assertEqual(len(cards), 52)
        self.assertEqual(south.hcp, 9)
        for auction, hand, expected in (
            ("", north, "1C"),
            ("1C P", south, "1D"),
            ("1C P 1D 1H", north, "P"),
            ("1C P 1D 1H P P", south, "P"),
        ):
            with self.subTest(auction=auction):
                turn = replace(context(auction, hand.hcp, hand.shape), hand=hand.profile)
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_after_one_heart_responder_continuations(self):
        for auction, hcp, shape, stopped, expected in (
            ("1C P 1D 1H X P", 6, (5, 2, 3, 3), False, "1S"),
            ("1C P 1D 1H X P", 6, (4, 2, 4, 3), False, "2D"),
            ("1C P 1D 1H X P", 12, (5, 2, 3, 3), False, "2H"),
            ("1C P 1D 1H X P 2H P", 13, (3, 1, 4, 5), False, "3C"),
            ("1C P 1D 1H X P 2H P", 18, (2, 3, 3, 5), False, "3H"),
            ("1C P 1D 1H 1S P", 12, (2, 3, 4, 4), False, "2H"),
            ("1C P 1D 1H 2C P", 12, (2, 3, 4, 4), False, "2H"),
            ("1C P 1D 1H 1S P", 8, (2, 3, 4, 4), True, "2C"),
            ("1C P 1D 1H 1S P", 8, (3, 3, 4, 3), True, "2C"),
            ("1C P 1D 1H 1S P", 8, (3, 3, 3, 4), False, "2C"),
            ("1C P 1D 1H 1NT P", 4, (5, 2, 3, 3), False, "2H"),
            ("1C P 1D 1H 1NT P", 4, (2, 5, 3, 3), False, "2D"),
            ("1C P 1D 1H 1NT P 2D P", 18, (2, 3, 3, 5), True, "2H"),
            ("1C P 1D 1H 2D P", 4, (2, 5, 3, 3), False, "2NT"),
            ("1C P 1D 1H 2D P", 4, (5, 2, 3, 3), False, "2S"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                turn = context(auction, hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A" if stopped else "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_club_rebid_after_game_force(self):
        for shape, stopped, expected in (
            ((2, 1, 4, 6), True, "2NT"),
            ((2, 2, 3, 6), True, "2NT"),
            ((2, 1, 4, 6), False, "3D"),
            ((3, 1, 3, 6), False, "3C"),
        ):
            with self.subTest(shape=shape, stopped=stopped):
                turn = context("1C P 1D 1H 2C P 2H P", 13, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A" if stopped else "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_dutch_one_diamond_club_game_force_uses_generic_continuation(self):
        hand = CardHand(("", "KQ3", "AKT964", "T982"))
        generic = next(m for m in self.system.modules if m.module_id == "jump-to-game-in-GF")
        for rebid in ("2NT", "3D", "3C"):
            with self.subTest(rebid=rebid):
                turn = context(f"1C P 1D 1H 2C P 2H P {rebid} P", hand.hcp, hand.shape)
                evaluate = Mock(return_value=call("5C"))
                turn = replace(turn, hand=hand.profile, simulation_evaluator=evaluate)
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertGreaterEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 6)
                if rebid == "3D":
                    self.assertGreaterEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 4)
                decision = generic.choose(state)
                self.assertIsNotNone(decision)
                self.assertEqual(decision.rule_id, "bid-game-after-public-game-force")
                self.assertEqual(self.system.choose_call(turn), call("5C"))
                self.assertIn(call("5C"), evaluate.call_args.args[0])

    def test_dutch_one_diamond_club_game_force_dealer_constraints(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-one-heart")
        for response, cards, expected in (
            ("2NT", "S9, HA8, DQJ98, CKQJ987", True),
            ("3D", "S9, HA8, DQJ98, CKQJ987", False),
            ("3D", "S9, H98, DKQ98, CAKJ987", True),
            ("3C", "S9, H98, DKQ98, CAKJ987", False),
            ("3C", "SQJ9, H2, DQ87, CAKJ765", True),
            ("2NT", "SQJ9, H2, DQ87, CAKJ765", False),
        ):
            with self.subTest(response=response, cards=cards), tempfile.TemporaryDirectory() as directory:
                turn = context("1C P 1D 1H 2C P 2H P", 13, (3, 1, 3, 6))
                condition = module.dealer_call_condition(turn, call(response))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "opener.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dutch_one_diamond_one_spade_club_rebid_after_game_force(self):
        for shape, stopped, expected in (
            ((2, 1, 4, 6), True, "2NT"),
            ((2, 2, 3, 6), True, "2NT"),
            ((2, 1, 4, 6), False, "3D"),
            ((2, 2, 3, 6), False, "3C"),
        ):
            with self.subTest(shape=shape, stopped=stopped):
                turn = context("1C P 1D 1S 2C P 2H P", 13, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("A" if stopped else "", "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

        hand = CardHand(("87", "32", "KQ9", "AKT975"))
        turn = context("1C P 1D 1S 2C P 2H P", hand.hcp, hand.shape)
        self.assertEqual(self.system.choose_call(replace(turn, hand=hand.profile)), call("3C"))

    def test_dutch_one_diamond_one_spade_club_game_force_continuation(self):
        hand = CardHand(("", "AKT9", "AJT85", "QJ62"))
        generic = next(m for m in self.system.modules if m.module_id == "jump-to-game-in-GF")
        for rebid in ("2NT", "3D", "3C"):
            with self.subTest(rebid=rebid):
                turn = context(f"1C P 1D 1S 2C P 2H P {rebid} P", hand.hcp, hand.shape)
                evaluate = Mock(return_value=call("5C"))
                turn = replace(turn, hand=hand.profile, simulation_evaluator=evaluate)
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertGreaterEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 6)
                if rebid == "3D":
                    self.assertGreaterEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 4)
                decision = generic.choose(state)
                self.assertIsNotNone(decision)
                self.assertEqual(decision.rule_id, "bid-game-after-public-game-force")
                self.assertEqual(self.system.choose_call(turn), call("5C"))
                if rebid == "3D":
                    candidates = evaluate.call_args.args[0]
                    self.assertIn(call("5C"), candidates)
                    self.assertIn(call("5D"), candidates)
                    self.assertNotIn(call("4S"), candidates)

    def test_dutch_one_diamond_one_spade_club_game_force_dealer_constraints(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-one-spade")
        for response, cards, expected in (
            ("2NT", "SA8, H9, DQJ98, CKQJ987", True),
            ("3D", "SA8, H9, DQJ98, CKQJ987", False),
            ("3D", "S98, H9, DKQ98, CAKJ987", True),
            ("3C", "S98, H9, DKQ98, CAKJ987", False),
            ("3C", "S87, H32, DKQ9, CAKT975", True),
            ("2NT", "S87, H32, DKQ9, CAKT975", False),
        ):
            with self.subTest(response=response, cards=cards), tempfile.TemporaryDirectory() as directory:
                turn = context("1C P 1D 1S 2C P 2H P", 13, (2, 1, 4, 6))
                condition = module.dealer_call_condition(turn, call(response))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(turn.seat, Vulnerability.NONE, condition.expressions)
                script = script.replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "opener.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dutch_one_diamond_notrump_dealer_constraint_includes_stopper(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-one-heart")
        for auction, bid_text in (("1C P 1D 1H 1S P", "1NT"), ("1C P 1D 1H 2C P", "2NT")):
            with self.subTest(auction=auction):
                turn = context(auction, 10, (3, 4, 4, 2))
                condition = module.dealer_call_condition(turn, call(bid_text))
                self.assertTrue(condition.selects_call)
                self.assertTrue(any("hascard(south, AH)" in expression for expression in condition.expressions))

    def test_dutch_one_diamond_game_force_excludes_unstopped_notrump_and_hearts(self):
        for auction in ("1C P 1D 1H 2H P", "1C P 1D 1H P P 2H P"):
            with self.subTest(auction=auction):
                turn = context(auction, 8, (2, 3, 3, 5))
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "", "")))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                candidates = []

                def evaluate(calls):
                    candidates.extend(calls)
                    return calls[-1]

                result = _jump_to_game_in_gf(replace(state, simulation_evaluator=evaluate), "test")
                self.assertNotEqual(result, call("3NT"))
                self.assertNotEqual(result, call("4H"))
                self.assertNotIn(call("3NT"), candidates)
                self.assertNotIn(call("4H"), candidates)

    def test_dutch_one_diamond_simulation_preserves_interference(self):
        for auction, opponent_call in (
            ("1C P 1D 1H 1S P", "1H"),
            ("1C P 1D 1S 2C P", "1S"),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 8, (3, 3, 3, 4))
                self.assertEqual(_simulation_unconstrained_entries(turn.auction, turn.seat, self.system), ())
                conditions = _auction_conditions(
                    turn.seat, turn.auction, Seat.NORTH, self.system, self.system,
                    Vulnerability.NONE, frozenset(),
                )
                self.assertIn(f"west {opponent_call}", [label for label, _ in conditions])

        heart_module = next(
            module for module in self.system.modules
            if module.module_id == "dutch-one-diamond-over-one-heart"
        )
        heart_only = replace(self.system, modules=(heart_module,))
        spade_turn = context("1C P 1D 1S 2C P", 8, (3, 3, 3, 4))
        self.assertEqual(_simulation_unconstrained_entries(spade_turn.auction, spade_turn.seat, heart_only), (1, 3, 5))

    def test_dutch_one_diamond_reverse_remaps_both_relay_paths(self):
        module = next(m for m in self.system.modules if m.module_id == "dutch-one-diamond-over-one-heart")
        for rebid in ("3C", "3D"):
            with self.subTest(rebid=rebid):
                turn = context(f"1C P 1D 1H 2D P 2NT P {rebid} P", 3, (2, 3, 3, 5))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                decision = module.choose(state)
                self.assertIsNotNone(decision)
                self.assertEqual(decision.rule_id, "after-diamonds-club-reverse-pass-relay-acceptance")

    def test_dutch_one_diamond_strong_two_notrump_simulation_checks_stopper(self):
        for stopped in (False, True):
            with self.subTest(stopped=stopped):
                turn = context("1C P 1D 1H 2NT P", 6, (3, 3, 3, 4))
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A" if stopped else "", "", "")))
                candidates = []

                def evaluate(calls):
                    candidates.extend(calls)
                    return call("3C")

                self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call("3C"))
                expected = ("P", "3C", "3NT", "5C") if stopped else ("P", "3C", "5C")
                self.assertEqual(candidates, [call(item) for item in expected])

        for rebid in ("1S", "2C"):
            turn = context(f"1C P 1D 1H {rebid} P 2H P", 16, (3, 1, 4, 5))
            state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
            self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_dutch_one_diamond_continuation_notrump_requires_heart_stopper(self):
        for auction, hcp, shape, stopped, expected in (
            ("1C P 1D 1H 1S P", 8, (3, 4, 4, 2), True, "1NT"),
            ("1C P 1D 1H 1S P", 8, (3, 4, 4, 2), False, "P"),
            ("1C P 1D 1H 2C P", 10, (3, 4, 5, 1), True, "2NT"),
            ("1C P 1D 1H 2C P", 10, (3, 4, 5, 1), False, "P"),
            ("1C P 1D 1H 1NT P", 6, (3, 3, 4, 3), True, "2NT"),
            ("1C P 1D 1H 1NT P", 6, (3, 3, 4, 3), False, "2NT"),
            ("1C P 1D 1H 1NT P", 7, (3, 3, 4, 3), False, "3NT"),
        ):
            with self.subTest(auction=auction, stopped=stopped):
                turn = context(auction, hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "A" if stopped else "", "", "")))
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_competitive_limited_raises_use_generic_limited_continuation(self):
        for auction, shape, hcp_range, game in (
            ("1D 1H 3D P", (3, 3, 4, 3), (6, 9), "5D"),
            ("1D 1S 3D P", (3, 3, 4, 3), (6, 9), "5D"),
            ("1H 1S 3H P", (3, 5, 3, 2), (0, 5), "4H"),
            ("1H 2D 3H P", (3, 5, 3, 2), (0, 5), "4H"),
            ("1H X 3H P", (3, 5, 3, 2), (0, 5), "4H"),
            ("1S 2D 3S P", (5, 3, 3, 2), (0, 5), "4S"),
            ("1S 2H 3S P", (5, 3, 3, 2), (0, 5), "4S"),
            ("1S X 3S P", (5, 3, 3, 2), (0, 5), "4S"),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 14, shape)
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.partner_hcp_range, hcp_range)
                self.assertIn("limited_hand", state.public_tags[turn.seat.next.next])
                self.assertEqual(state.fit_states[call(game).denomination].public, PublicFitState.FIT_ESTABLISHED)
                evaluate = Mock(return_value=call(game))
                turn = replace(turn, opposite_hcp_simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(game))
                evaluate.assert_called_once_with((call("P"), call("3NT"), call(game)), hcp_range)

    def test_competitive_major_game_raises_pass_explicitly(self):
        module = next(m for m in self.system.modules if m.module_id == "competitive-opener-rebids")
        for auction in (
            "1H 1S 4H P", "1H 2C 4H P", "1H 2D 4H P",
            "1H 3C 4H P", "1H 3D 4H P", "1H 3S 4H P",
            "1S 1NT 4S P", "1S 2H 4S P", "1S 3C 4S P",
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 20, (5, 5, 2, 1))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                decision = module.choose(state)
                self.assertIsNotNone(decision)
                self.assertEqual(decision.call, call("P"))
                self.assertTrue(decision.rule_id.startswith("pass-"))
                self.assertEqual(self.system.choose_call(turn), call("P"))
                self.assertTrue(self.system.dealer_call_condition(turn, call("P")).selects_call)

    def test_competitive_three_notrump_uses_generic_game_force(self):
        module = next(m for m in self.system.modules if m.module_id == "jump-to-game-in-GF")
        for auction, shape, game in (
            ("1C 1H 3NT P", (7, 2, 2, 2), "4S"),
            ("1D 1S 3NT P", (7, 2, 4, 0), "4S"),
            ("1H 3C 3NT P", (3, 7, 2, 1), "4H"),
        ):
            with self.subTest(auction=auction):
                evaluate = Mock(return_value=call(game))
                turn = replace(context(auction, 14, shape), simulation_evaluator=evaluate)
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                decision = module.choose(state)
                self.assertIsNotNone(decision)
                self.assertEqual(decision.rule_id, "bid-game-after-public-game-force")
                evaluate.reset_mock()
                self.assertEqual(self.system.choose_call(turn), call(game))
                evaluate.assert_called_once_with([call("P"), call(game)])

    def test_opener_compares_defending_one_notrump_doubled_with_suit_contracts(self):
        for auction, shape, winner, candidates in (
            ("1C 1NT X P", (4, 4, 3, 2), "2H", ("P", "2H", "2S", "4H", "4S")),
            ("1C 1NT X P", (2, 3, 4, 4), "2C", ("P", "2C", "2D", "5C", "5D")),
            ("1D 1NT X P", (3, 3, 4, 3), "5D", ("P", "2D", "5D")),
            ("1H 1NT X P", (3, 5, 3, 2), "4H", ("P", "2H", "4H")),
            ("1S 1NT X P", (5, 3, 3, 2), "P", ("P", "2S", "4S")),
        ):
            with self.subTest(auction=auction, shape=shape):
                evaluate = Mock(return_value=call(winner))
                turn = replace(context(auction, 14, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(winner))
                evaluate.assert_called_once_with(tuple(map(call, candidates)))

    def test_doubled_notrump_suit_bids_advertise_length_to_dealer(self):
        turn = context("1C 1NT X P", 14, (3, 3, 4, 3))
        for bid, suit in (
            ("2C", "clubs"), ("5C", "clubs"), ("2D", "diamonds"), ("5D", "diamonds"),
            ("2H", "hearts"), ("4H", "hearts"), ("2S", "spades"), ("4S", "spades"),
        ):
            with self.subTest(bid=bid):
                condition = self.system.dealer_call_condition(turn, call(bid))
                self.assertTrue(condition.selects_call)
                self.assertIn(f"({suit}(north) >= 4)", condition.expressions)
        self.assertTrue(self.system.dealer_call_condition(turn, call("P")).selects_call)
        continuation = context("1C 1NT X P 2C P", 10, (3, 3, 4, 3))
        state = _context_with_public_signals(continuation, self.system.modules, self.system.fallback)
        self.assertGreaterEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 4)

    def test_fourth_seat_notrump_preserves_normal_replies_and_continuations(self):
        for auction, hcp, shape, expected in (
            ("1NT P 2C 2D", 15, (4, 3, 3, 3), "2S"),
            ("1NT P 2C 2H", 16, (4, 4, 3, 2), "P"),
            ("1NT P 2D 2H", 15, (3, 4, 3, 3), "P"),
            ("1NT P 2D 2H", 15, (3, 4, 4, 2), "3H"),
            ("1NT P 2C 2D 2H P", 8, (3, 4, 3, 3), "3H"),
            ("1NT P 2H 2S 2NT P", 8, (5, 3, 3, 2), "3H"),
        ):
            with self.subTest(auction=auction, shape=shape):
                turn = context(auction, hcp, shape)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                self.assertTrue(self.system.dealer_call_condition(turn, call(expected)).selects_call)

    def test_fourth_seat_notrump_stayman_after_a_blocked_reply(self):
        for auction, hcp, shape, expected in (
            ("1NT P 2C 2S P P", 8, (4, 5, 2, 2), "P"),
            ("1NT P 2C 2S P P", 9, (4, 5, 2, 2), "3H"),
            ("1NT P 2C 2S P P", 9, (5, 4, 2, 2), "3S"),
            ("1NT P 2C 2S P P", 9, (4, 4, 2, 3), "3H"),
            ("1NT P 2C 3H P P", 9, (3, 4, 3, 3), "3NT"),
            ("1NT P 2C 3S P P", 9, (4, 4, 2, 3), "X"),
            ("1NT P 2C 3S P P X P", 15, (4, 4, 3, 2), "4H"),
            ("1NT P 2C 2S P P 3H P", 15, (4, 2, 4, 3), "3S"),
            ("1NT P 2C 2S P P 3H P", 15, (3, 3, 4, 3), "3NT"),
        ):
            with self.subTest(auction=auction, shape=shape):
                turn = context(auction, hcp, shape)
                self.assertEqual(self.system.choose_call(turn), call(expected))
        turn = context("1NT P 2C 3S P P X P", 15, (4, 3, 3, 3))
        evaluate = Mock(return_value=call("3NT"))
        self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call("3NT"))
        evaluate.assert_called_once_with((call("P"), call("3NT")))

    def test_fourth_seat_notrump_jacoby_after_a_blocked_reply(self):
        for auction, hcp, shape, winner, candidates in (
            ("1NT P 2D 2H P P", 6, (2, 6, 3, 2), "P", ()),
            ("1NT P 2D 2H P P", 7, (2, 6, 3, 2), "3H", ("3H", "4H")),
            ("1NT P 2D 2H P P", 9, (2, 6, 3, 2), "4H", ()),
            ("1NT P 2D 3H P P", 8, (2, 6, 3, 2), "P", ("P", "4H")),
            ("1NT P 2D 3H P P", 9, (2, 6, 3, 2), "4H", ("P", "4H")),
            ("1NT P 2D 2H P P", 9, (4, 5, 0, 4), "3S", ()),
            ("1NT P 2D 2H P P", 9, (4, 4, 0, 5), "3C", ()),
            ("1NT P 2H 3H P P", 9, (5, 2, 3, 3), "3NT", ()),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                turn = context(auction, hcp, shape)
                evaluate = Mock(return_value=call(winner))
                self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call(winner))
                if candidates:
                    evaluate.assert_called_once_with(tuple(map(call, candidates)))
                else:
                    evaluate.assert_not_called()
        turn = context("1NT P 2D 2H P P 3H P", 16, (3, 3, 4, 3))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertEqual(state.partner_hcp_range, (7, 8))
        self.assertIn("limited_hand", state.public_tags[turn.seat.next.next])

    def test_fourth_seat_notrump_higher_responses_simulate_only_legal_contracts(self):
        for auction, winner, candidates, invitational in (
            ("1NT P 3H 4C", "5D", ("4S", "5C", "5D"), False),
            ("1NT P 3S 5C", "5D", ("5D",), False),
            ("1NT P 3S 5D", "P", (), False),
            ("1NT P 4D 4H", "P", (), False),
            ("1NT P 2NT 3C", "3NT", ("P", "3NT"), True),
            ("1NT P 2NT 3NT", "P", (), True),
            ("1NT P 3D 4S", "5D", ("P", "5D"), True),
            ("1NT P 3D 5D", "P", (), True),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 17, (3, 3, 4, 3))
                evaluate = Mock(return_value=call(winner))
                turn = replace(turn, simulation_evaluator=evaluate, opposite_hcp_simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(winner))
                if candidates:
                    calls = tuple(map(call, candidates))
                    if invitational:
                        evaluate.assert_called_once_with(calls, (8, 8))
                    else:
                        evaluate.assert_called_once_with(calls)
                else:
                    evaluate.assert_not_called()

    def test_fourth_seat_notrump_minor_transfers_keep_the_intended_reply(self):
        for auction, clubs, expected in (
            ("1NT P 2S 2NT", "Q54", "P"),
            ("1NT P 2S 2NT", "J54", "3C"),
            ("1NT P 3C 3D", "J54", "P"),
        ):
            with self.subTest(auction=auction, clubs=clubs):
                hand = CardHand(("AQ3", "K73", "KQ98", clubs)).profile
                turn = replace(context(auction, hand.hcp, hand.shape), hand=hand)
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_fourth_seat_notrump_responder_simulates_after_blocked_minor_transfer(self):
        for auction, shape, winner, candidates in (
            ("1NT P 2S 2NT P P", (2, 2, 2, 7), "3NT", ("P", "3NT", "5C")),
            ("1NT P 3C 3H P P", (2, 2, 7, 2), "5D", ("P", "3NT", "5D")),
            ("1NT P 2S 4H P P", (2, 2, 2, 7), "5C", ("P", "5C")),
            ("1NT P 3C 5D P P", (2, 2, 7, 2), "P", ()),
        ):
            with self.subTest(auction=auction):
                evaluate = Mock(return_value=call(winner))
                turn = replace(context(auction, 8, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(winner))
                if candidates:
                    evaluate.assert_called_once_with(tuple(map(call, candidates)))
                else:
                    evaluate.assert_not_called()

    def test_opener_reopening_suit_choices(self):
        for auction, cards, expected in (
            ("1S 2C P P", ("KJ9753", "Q873", "A8", "4"), "2H"),
            ("1S 2C P P", ("AKJ753", "Q873", "A8", "4"), "2H"),
            ("1H 2S P P", ("4", "AJ953", "KQ874", "A6"), "3D"),
            ("1H 2S P P", ("4", "AJ953", "KQ8", "A762"), "3C"),
            ("1D 1S P P", ("4", "72", "AJ9853", "KQ87"), "2D"),
            ("1H 3S P P", ("4", "AJ953", "KQ874", "76"), "P"),
            ("1H 3S P P", ("4", "AK953", "KQ874", "76"), "4D"),
            ("1H 3S P P", ("42", "AQJ53", "KQ87", "76"), "4D"),
            ("1H 3S P P", ("4", "AK953", "QJ87", "A76"), "X"),
            ("1H 3S P P", ("42", "KJ953", "QJ87", "AK"), "P"),
            ("1H 3S P P", ("42", "KQ9532", "AJ8", "K7"), "4H"),
            ("1H 3S P P", ("42", "KJ9532", "AQ8", "K7"), "P"),
            ("1H 3S P P", ("KQ4", "AQ953", "A874", "7"), "P"),
            ("1H 3S P P", ("KQ4", "AK953", "AJ87", "7"), "3NT"),
        ):
            with self.subTest(auction=auction, cards=cards):
                hand = CardHand(cards).profile
                turn = replace(context(auction, hand.hcp, hand.shape), hand=hand)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                decision = self.reopening.choose(turn)
                assert decision is not None
                self.assertEqual(decision.call, call(expected))

    def test_fourth_seat_reopening_matches_direct_intervention(self):
        for direct, fourth, shape, winner, expected, candidates in (
            ("1D 1S P P", "1D P P 1S", (1, 2, 6, 4), None, "2D", ()),
            ("1S X P P", "1S P P X", (5, 4, 3, 1), "2H", "XX", ("P", "2H")),
            ("1C 1NT P P", "1C P P 1NT", (3, 2, 2, 6), "5C", "3C", ("P", "2C", "5C")),
            ("1H 4D P P", "1H P P 4D", (4, 6, 0, 3), None, "X", ()),
            ("1H 4D P P", "1H P P 4D", (2, 7, 1, 3), "4H", "4H", ("P", "4H")),
            ("1H 5D P P", "1H P P 5D", (1, 6, 1, 5), "6C", "6C", ("P", "5H", "6C")),
            ("1C 5C P P", "1C P P 5C", (4, 4, 3, 2), None, "X", ()),
        ):
            for auction in (direct, fourth):
                with self.subTest(auction=auction, shape=shape):
                    evaluate = Mock(return_value=call(winner) if winner else None)
                    turn = replace(context(auction, 12, shape), simulation_evaluator=evaluate)
                    self.assertEqual(self.system.choose_call(turn), call(expected))
                    if candidates:
                        evaluate.assert_called_once_with(tuple(map(call, candidates)))
                    else:
                        evaluate.assert_not_called()

    def test_fourth_seat_reopening_covers_historical_witnesses(self):
        for auction, hcp, shape in (
            ("1C P P 1NT", 13, (2, 3, 4, 4)),
            ("1C P P X", 14, (3, 3, 2, 5)),
            ("1D P P 1NT", 11, (1, 4, 5, 3)),
            ("1D P P 1S", 20, (4, 3, 5, 1)),
            ("1D P P X", 16, (3, 2, 6, 2)),
            ("1H P P 1S", 14, (2, 6, 2, 3)),
            ("1H P P 2D", 14, (3, 5, 2, 3)),
            ("1S P P 2D", 15, (5, 2, 2, 4)),
            ("1S P P 2H", 18, (5, 1, 2, 5)),
            ("1S P P X", 13, (7, 2, 3, 1)),
        ):
            with self.subTest(auction=auction):
                turn = replace(
                    context(auction, hcp, shape),
                    simulation_evaluator=lambda candidates: candidates[0],
                )
                decision = self.reopening.choose(turn)
                self.assertIsNotNone(decision)
                self.assertEqual(self.system.choose_call(turn), decision.call)

    def test_fourth_seat_reopening_continuations_and_public_information(self):
        for auction, shape, expected in (
            ("1S P P X XX P", (2, 4, 4, 3), "2D"),
            ("1S P P X XX P 2C P", (5, 4, 3, 1), "2D"),
            ("1S P P X XX P 2C P", (5, 3, 2, 3), "P"),
            ("1C P P 1S 1NT P", (3, 5, 3, 2), "2D"),
            ("1C P P 2S 2NT P", (3, 5, 4, 1), "3D"),
        ):
            with self.subTest(auction=auction):
                self.assertEqual(self.system.choose_call(context(auction, 8, shape)), call(expected))
        turn = context("1S P P X XX P 2C P 2D P", 3, (2, 3, 3, 5))
        evaluate = Mock(return_value=call("2H"))
        self.assertEqual(self.system.choose_call(replace(turn, expected_fit_evaluator=evaluate)), call("2H"))
        evaluate.assert_called_once_with(tuple(map(call, ("P", "2H", "2S"))))
        with self.assertRaisesRegex(RuntimeError, "unconfigured call"):
            self.system.choose_call(replace(turn, expected_fit_evaluator=Mock(return_value=call("3C"))))

        for auction, hcp, suit, length in (
            ("1H P P 4D X P", 12, Denomination.HEARTS, 3),
            ("1H P P 4D 4H P", 12, Denomination.HEARTS, 5),
            ("1C P P 1NT 3C P", 17, Denomination.CLUBS, 5),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 5, (3, 3, 3, 4))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.partner_hcp_range[0], hcp)
                self.assertGreaterEqual(state.fit_states[suit].partner_length.minimum, length)

        turn = context("1C P P 1NT 3C P", 5, (3, 3, 3, 4))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertIn("limited_hand", state.public_tags[turn.seat.next.next])
        evaluate = Mock(return_value=call("P"))
        self.assertEqual(
            self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
            call("P"),
        )
        self.assertEqual(evaluate.call_args.args[1], state.partner_hcp_range)

        evaluate = Mock(return_value=call("4H"))
        turn = replace(context("1H P P 4D X P", 3, (4, 3, 2, 4)), simulation_evaluator=evaluate)
        self.assertEqual(self.system.choose_call(turn), call("4H"))
        evaluate.assert_called_once_with(tuple(map(call, ("P", "4H", "4S"))))

    def test_opener_reopening_balanced_exceptions(self):
        for auction, cards, expected in (
            ("1C 1D P P", ("AK32", "K73", "876", "K54"), "X"),
            ("1C 2D P P", ("AK32", "K73", "87", "KJ54"), "X"),
            ("1C 2D P P", ("A932", "K73", "K7", "KJ54"), "P"),
            ("1C 1S P P", ("J32", "AQ73", "876", "KQ4"), "P"),
            ("1C 2S P P", ("J2", "AQ73", "K76", "KJ54"), "X"),
            ("1C 2S P P", ("Q2", "AQ73", "K76", "KJ54"), "P"),
            ("1C 3S P P", ("J2", "AQ73", "K76", "KJ54"), "P"),
            ("1D 2S P P", ("82", "AQ73", "KJ76", "K54"), "P"),
            ("1C 1S P P", ("AQ3", "K73", "KQ8", "A754"), "1NT"),
            ("1C 2S P P", ("AQ3", "K73", "KQ8", "A754"), "2NT"),
            ("1C 3S P P", ("AQ3", "K73", "KQ8", "A754"), "3NT"),
            ("1D 2S P P", ("832", "AKJ", "KQJ8", "A75"), "X"),
        ):
            with self.subTest(auction=auction, cards=cards):
                hand = CardHand(cards).profile
                turn = replace(context(auction, hand.hcp, hand.shape), hand=hand)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                decision = self.reopening.choose(turn)
                assert decision is not None
                self.assertEqual(decision.call, call(expected))

    def test_reopening_notrump_reuses_shifted_stayman_and_transfers(self):
        for auction, cards, expected in (
            ("1C 1S P P 1NT P", ("Q52", "KJ732", "876", "54"), "2D"),
            ("1C 1S P P 1NT P", ("QJ52", "K873", "876", "54"), "2C"),
            ("1C 2S P P 2NT P", ("Q52", "KJ732", "J876", "4"), "3D"),
            ("1C 2S P P 2NT P", ("QJ52", "KJ73", "K876", "4"), "3C"),
        ):
            with self.subTest(auction=auction, cards=cards):
                hand = CardHand(cards).profile
                turn = replace(context(auction, hand.hcp, hand.shape), hand=hand)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.partner_hcp_range, (17, 19))

    def test_reopening_scope_and_dealer_honor_requirement(self):
        for auction in ("1H 2H P P", "1D 2C X P", "1C 3S P P 3NT P"):
            with self.subTest(auction=auction):
                self.assertIsNone(self.reopening.choose(context(auction, 13, (2, 4, 3, 4))))

        replay = context("1H 3S P P", 13, (3, 3, 3, 4))
        condition = self.system.dealer_call_condition(replay, call("4D"))
        self.assertTrue(condition.selects_call)
        self.assertIn("hascard(north, KD) && hascard(north, QD)", " ".join(condition.expressions))

    def test_four_level_reopening_covers_all_different_suits(self):
        order = ("S", "H", "D", "C")
        for own in order:
            for enemy in order:
                if own == enemy:
                    continue
                available = [suit for suit in order if suit not in (own, enemy)]
                lengths = {own: 5, enemy: 1, available[0]: 4, available[1]: 3}
                shape = tuple(lengths[suit] for suit in order)
                auction = f"1{own} 4{enemy} P P"
                with self.subTest(auction=auction):
                    self.assertEqual(self.system.choose_call(context(auction, 10, shape)), call("X"))

    def test_four_level_reopening_shape_and_competition(self):
        for auction, shape, winner, expected, candidates in (
            ("1H 4D P P", (2, 5, 3, 3), None, "P", ()),
            ("1H 4D P P", (4, 6, 0, 3), None, "X", ()),
            ("1H 4D P P", (2, 7, 1, 3), "P", "P", ("P", "4H")),
            ("1H 4D P P", (2, 7, 1, 3), "4H", "4H", ("P", "4H")),
            ("1H 4S P P", (2, 6, 2, 3), "5H", "5H", ("P", "5H")),
            ("1H 4S P P", (1, 5, 5, 2), "5D", "5D", ("P", "5D", "5H")),
            ("1H 4S P P", (1, 6, 5, 1), "5D", "5D", ("P", "5D", "5H")),
        ):
            with self.subTest(auction=auction, shape=shape, winner=winner):
                evaluate = Mock(return_value=call(winner) if winner else None)
                turn = replace(context(auction, 10, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                if candidates:
                    evaluate.assert_called_once_with(tuple(map(call, candidates)))
                else:
                    evaluate.assert_not_called()

    def test_four_level_takeout_response_and_opener_pass(self):
        for auction, shape, winner, candidates in (
            ("1H 4D P P X P", (4, 3, 2, 4), "4H", ("P", "4H", "4S")),
            ("1H 4S P P X P", (1, 4, 5, 3), "5D", ("P", "5D", "5H")),
            ("1C 4H P P X P", (4, 2, 3, 4), "4S", ("P", "4S")),
            ("1C 4S P P X P", (2, 4, 4, 3), "P", ("P",)),
        ):
            with self.subTest(auction=auction, shape=shape):
                evaluate = Mock(return_value=call(winner))
                turn = replace(context(auction, 0, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(winner))
                if len(candidates) > 1:
                    evaluate.assert_called_once_with(tuple(map(call, candidates)))
                else:
                    evaluate.assert_not_called()
        self.assertEqual(
            self.system.choose_call(context("1H 4S P P X P 5D P", 20, (1, 5, 4, 3))),
            call("P"),
        )

    def test_four_level_reopening_public_strength_and_shape(self):
        for auction, minimum, suit, length in (
            ("1H 4D P P X P", 12, Denomination.DIAMONDS, 0),
            ("1H 4D P P 4H P", 12, Denomination.HEARTS, 5),
            ("1H 4S P P 5H P", 13, Denomination.HEARTS, 5),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 8, (3, 3, 3, 4))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.partner_hcp_range[0], minimum)
                self.assertEqual(state.fit_states[suit].partner_length.minimum, length)
        replay = context("1H 4D P P", 12, (3, 3, 3, 4))
        condition = self.system.dealer_call_condition(replay, call("X"))
        self.assertTrue(condition.selects_call)
        self.assertIn("hcp(north) >= 12", " ".join(condition.expressions))
        self.assertIn("diamonds(north) <= 2", " ".join(condition.expressions))
        self.assertIn("spades(north) >= 4", " ".join(condition.expressions))
        self.assertIn("hearts(north) >= 4", " ".join(condition.expressions))
        self.assertIn("clubs(north) >= 4", " ".join(condition.expressions))

    def test_five_minor_reopening_including_same_suit(self):
        order = ("S", "H", "D", "C")
        for own in order:
            for enemy in ("C", "D"):
                if own == enemy:
                    continue
                available = [suit for suit in order if suit not in (own, enemy)]
                lengths = {own: 5, enemy: 1, available[0]: 4, available[1]: 3}
                shape = tuple(lengths[suit] for suit in order)
                auction = f"1{own} 5{enemy} P P"
                with self.subTest(auction=auction):
                    self.assertEqual(self.system.choose_call(context(auction, 10, shape)), call("X"))
        self.assertEqual(self.system.choose_call(context("1C 5C P P", 13, (4, 4, 3, 2))), call("X"))
        self.assertEqual(self.system.choose_call(context("1D 5D P P", 13, (4, 4, 4, 1))), call("P"))

    def test_five_minor_reopening_and_response_can_bid_six(self):
        evaluate = Mock(return_value=call("6C"))
        turn = replace(context("1H 5D P P", 10, (1, 6, 1, 5)), simulation_evaluator=evaluate)
        self.assertEqual(self.system.choose_call(turn), call("6C"))
        evaluate.assert_called_once_with(tuple(map(call, ("P", "5H", "6C"))))

        evaluate = Mock(return_value=call("6C"))
        turn = replace(context("1H 5D P P X P", 3, (3, 4, 1, 5)), simulation_evaluator=evaluate)
        self.assertEqual(self.system.choose_call(turn), call("6C"))
        evaluate.assert_called_once_with(tuple(map(call, ("P", "5H", "6C"))))
        self.assertEqual(
            self.system.choose_call(context("1H 5D P P X P 6C P", 13, (4, 5, 1, 3))),
            call("P"),
        )

        turn = context("1H 5D P P 6C P", 5, (3, 3, 3, 4))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertEqual(state.partner_hcp_range[0], 13)
        self.assertEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 5)

    def test_reopening_after_one_notrump_compares_long_suits(self):
        for auction, shape, winner, expected, candidates in (
            ("1C 1NT P P", (3, 2, 2, 6), "P", "P", ("P", "2C", "5C")),
            ("1C 1NT P P", (3, 2, 2, 6), "5C", "3C", ("P", "2C", "5C")),
            ("1D 1NT P P", (1, 1, 6, 5), "2C", "2C", ("P", "2C", "2D", "5C", "5D")),
            ("1H 1NT P P", (1, 6, 5, 1), "4H", "3H", ("P", "2D", "2H", "4H", "5D")),
            ("1H 1NT P P", (1, 6, 5, 1), "5D", "3D", ("P", "2D", "2H", "4H", "5D")),
            ("1H 1NT P P", (1, 7, 3, 2), "4H", "4H", ("P", "2H", "4H")),
            ("1S 1NT P P", (5, 5, 2, 1), "4H", "3H", ("P", "2H", "2S", "4H", "4S")),
            ("1S 1NT P P", (7, 1, 3, 2), "4S", "4S", ("P", "2S", "4S")),
        ):
            with self.subTest(auction=auction, shape=shape, winner=winner):
                evaluate = Mock(return_value=call(winner))
                turn = replace(context(auction, 12, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                evaluate.assert_called_once_with(tuple(map(call, candidates)))

    def test_reopening_after_one_notrump_passes_without_qualifying_shape(self):
        for auction, shape in (
            ("1C 1NT P P", (2, 3, 3, 5)),
            ("P P 1D 1NT P P", (2, 4, 5, 2)),
            ("P 1H 1NT P P", (3, 5, 4, 1)),
            ("P 1S 1NT P P", (5, 4, 4, 0)),
            ("1C 1NT P P", (1, 6, 2, 4)),
            ("1S 1NT P P", (5, 4, 2, 2)),
        ):
            with self.subTest(auction=auction, shape=shape):
                evaluate = Mock()
                turn = replace(context(auction, 12, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call("P"))
                decision = self.reopening.choose(turn)
                self.assertIsNotNone(decision)
                self.assertEqual(decision.call, call("P"))
                evaluate.assert_not_called()

    def test_reopening_three_level_uses_limited_hand_with_seventeen_plus(self):
        for auction, shape in (
            ("1C 1NT P P 3C P", (3, 3, 3, 4)),
            ("1S 1NT P P 3H P", (2, 3, 4, 4)),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 5, shape)
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertIn("limited_hand", state.public_tags[turn.seat.next.next])
                self.assertEqual(state.partner_hcp_range[0], 17)
                evaluate = Mock(return_value=call("P"))
                self.assertEqual(
                    self.system.choose_call(replace(turn, opposite_hcp_simulation_evaluator=evaluate)),
                    call("P"),
                )
                self.assertEqual(evaluate.call_args.args[1], state.partner_hcp_range)

    def test_reopening_after_double_compares_partscores(self):
        for auction, shape, winner, expected, candidates in (
            ("1S X P P", (7, 2, 2, 2), None, "P", ()),
            ("1S X P P", (6, 4, 2, 1), "2H", "2H", ("P", "2H")),
            ("1S X P P", (5, 2, 4, 2), "2D", "2D", ("P", "2D")),
            ("1S X P P", (5, 4, 3, 1), "P", "P", ("P", "2H")),
            ("1S X P P", (5, 4, 3, 1), "2H", "XX", ("P", "2H")),
            ("1C X P P", (4, 4, 3, 2), "1S", "XX", ("1H", "1S")),
        ):
            with self.subTest(auction=auction, shape=shape, winner=winner):
                evaluate = Mock(return_value=call(winner) if winner else None)
                turn = replace(context(auction, 12, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                if candidates:
                    evaluate.assert_called_once_with(tuple(map(call, candidates)))
                else:
                    evaluate.assert_not_called()

    def test_reopening_after_double_redouble_runout(self):
        for auction, shape, expected in (
            ("1S X P P XX P", (2, 4, 4, 3), "2D"),
            ("1S X P P XX P 2C P", (5, 4, 3, 1), "2D"),
            ("1S X P P XX P 2C P", (5, 3, 2, 3), "P"),
            ("1C X P P XX P 2C P", (4, 4, 3, 2), "P"),
        ):
            with self.subTest(auction=auction, shape=shape):
                self.assertEqual(self.system.choose_call(context(auction, 12, shape)), call(expected))
        turn = context("1S X P P XX P 2C P 2D P", 3, (2, 3, 3, 5))
        evaluate = Mock(return_value=call("2H"))
        self.assertEqual(self.system.choose_call(replace(turn, expected_fit_evaluator=evaluate)), call("2H"))
        evaluate.assert_called_once_with(tuple(map(call, ("P", "2H", "2S"))))

    def test_three_level_jump_double_compares_all_qualifying_suits(self):
        turn = context("1S 3D X P", 14, (6, 4, 2, 1))
        evaluate = Mock(return_value=call("4S"))
        self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call("4S"))
        evaluate.assert_called_once_with(tuple(map(call, ("3H", "4H", "3S", "4S"))))

    def test_three_level_jump_double_defense_and_fallbacks(self):
        for auction, cards, candidates, winner in (
            ("1S 3C X XX", ("AQJ84", "K7", "862", "QJ7"), ("P", "3NT"), "P"),
            ("1S 3C X P", ("AQJ84", "K73", "Q86", "72"), (), "3S"),
            ("1S 3C X P", ("AQJ84", "K7", "Q986", "72"), ("3D", "5D"), "5D"),
            ("1D 3C X P", ("Q63", "K73", "AQJ84", "72"), (), "3D"),
            ("1H 3S X P", ("72", "AQJ842", "K73", "Q8"), (), "4H"),
        ):
            with self.subTest(auction=auction, cards=cards):
                hand = CardHand(cards).profile
                evaluate = Mock(return_value=call(winner))
                turn = replace(context(auction, hand.hcp, hand.shape), hand=hand, simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(winner))
                if candidates:
                    evaluate.assert_called_once_with(tuple(map(call, candidates)))
                else:
                    evaluate.assert_not_called()
                if auction.startswith("1H"):
                    state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                    self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_three_level_jump_double_translates_the_simulated_winner(self):
        for advancer, expected in (("XX", "4H"), ("4H", "X"), ("4S", "P")):
            with self.subTest(advancer=advancer):
                turn = context(f"1S 3D X {advancer}", 14, (6, 4, 2, 1))
                evaluate = Mock(return_value=call("4H"))
                turn = replace(
                    turn,
                    simulation_evaluator=evaluate if advancer == "XX" else None,
                    hypothetical_contract_evaluator=evaluate if advancer != "XX" else None,
                )
                self.assertEqual(self.system.choose_call(turn), call(expected))
                evaluate.assert_called_once_with(tuple(map(call, ("3H", "4H", "3S", "4S"))))

        replay = context("1S 3D X 4H", 14, (5, 2, 3, 3))
        condition = self.system.dealer_call_condition(replay, call("X"))
        self.assertTrue(condition.selects_call)
        self.assertTrue(any("hearts(north) >= 4" in expr for expr in condition.expressions))
        for auction, minimum in (("1S 3D X 4H X P", 4), ("1S 3D X 4S P P", 0)):
            turn = context(auction, 11, (1, 4, 3, 5))
            state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
            self.assertEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, minimum)

    def test_jump_double_expansions_are_indexed_for_multiple_openings(self):
        module = next(
            module for module in self.system.modules
            if module.module_id == "opener-after-three-level-jump-double"
        )
        for auction in ("1S 3D X 4H", "1D 3C X XX"):
            self.assertIn(tuple(map(call, auction.split())), module.activation_prefixes)
        self.assertNotIn(tuple(map(call, "1S 2D X P".split())), module.activation_prefixes)

    def test_major_fit_uses_actual_responder_promise(self):
        for auction, hcp, shape, expected in (
            ("1C 1H 1S P", 14, (3, 2, 3, 5), "2S"),
            ("1C 1H X P", 14, (3, 2, 3, 5), "1NT"),
            ("1C 1H X P", 16, (4, 1, 3, 5), "2H"),
            ("1D 1S X P", 19, (3, 4, 4, 2), "2S"),
            ("1C 1D X P", 16, (4, 4, 1, 4), "3H"),
            ("1C 1D X P", 18, (4, 3, 2, 4), "4S"),
        ):
            with self.subTest(auction=auction, hcp=hcp):
                self.assertEqual(self.system.choose_call(context(auction, hcp, shape)), call(expected))

    def test_cue_below_and_above_two_of_the_agreed_major(self):
        below = context("1C 1H X P 2H P", 8, (4, 3, 3, 3))
        evaluate = Mock(return_value=(call("2S"), call("4S")))
        self.assertEqual(self.system.choose_call(replace(below, pass_blast_invite_evaluator=evaluate)), call("3S"))
        candidates, fit, hcp_range = evaluate.call_args.args
        self.assertEqual(candidates, (call("2S"), call("4S")))
        self.assertIs(fit, Denomination.SPADES)
        self.assertEqual(hcp_range[0], 15)
        state = _context_with_public_signals(below, self.system.modules, self.system.fallback)
        self.assertTrue(state.one_round_forcing)
        above = context("1D 1S X P 2S P", 8, (3, 4, 3, 3))
        evaluate = Mock(return_value=call("3H"))
        self.assertEqual(self.system.choose_call(replace(above, simulation_evaluator=evaluate)), call("3H"))
        evaluate.assert_called_once_with((call("3H"), call("4H")))

    def test_competitive_fourth_suit_and_club_rebids(self):
        for auction, hcp, shape, expected in (
            ("1C 1D 1H P", 13, (4, 2, 3, 4), "1S"),
            ("1C X 1H P", 13, (4, 2, 3, 4), "1S"),
            ("1D X 1H P", 13, (4, 2, 4, 3), "1S"),
            ("1C 1D 1H P 1S P", 12, (2, 5, 3, 3), "2D"),
            ("1D 1H 1S P", 17, (2, 1, 5, 5), "2C"),
            ("1D 1H 1S P", 18, (2, 1, 5, 5), "3C"),
            ("1D 1H 1S P 2C P", 12, (5, 3, 2, 3), "2H"),
            ("1D 1S X P 2C P", 12, (3, 4, 3, 3), "2S"),
        ):
            with self.subTest(auction=auction, hcp=hcp):
                system = self.system
                if auction.endswith("2C P"):
                    system = replace(system, modules=tuple(
                        module for module in system.modules if module.module_id != "minor-rebid-responses"
                    ))
                self.assertEqual(system.choose_call(context(auction, hcp, shape)), call(expected))
        state = _context_with_public_signals(
            context("1D 1H 1S P 2C P", 10, (5, 2, 3, 3)), self.system.modules, self.system.fallback,
        )
        self.assertEqual(state.partner_hcp_range[1], 17)

    def test_weak_responder_continuations_apply_only_after_the_double(self):
        for auction, hcp, shape, expected in (
            ("1C X 1H P 1S P", 7, (1, 5, 4, 3), "1NT"),
            ("1D X 1H P 1S P", 6, (3, 4, 2, 4), "1NT"),
            ("1C X 1H P 1S P", 6, (4, 4, 3, 2), "2S"),
            ("1D X 1H P 1S P", 7, (4, 5, 2, 2), "2S"),
            ("1C X 1H P 1S P", 8, (3, 4, 2, 4), "2C"),
            ("1C P 1H P 1S P", 7, (1, 5, 4, 3), "P"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                turn = context(auction, hcp, shape)
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_doubled_diamond_opening_keeps_the_competitive_auction(self):
        for auction, hcp, shape, expected in (
            ("1D X 1H P", 13, (2, 3, 5, 3), "1NT"),
            ("1D X 1S P", 17, (1, 4, 4, 4), "2C"),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, hcp, shape)
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertTrue(state.one_round_forcing)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                self.assertTrue(self.system.dealer_call_condition(turn, call(expected)).selects_call)

    def test_club_reverse_is_only_forcing_one_round(self):
        self.assertEqual(self.system.choose_call(context("1C 1D 1S P", 16, (2, 4, 1, 6))), call("2H"))
        next_turn = context("1C 1D 1S P 2H P", 7, (4, 2, 4, 3))
        state = _context_with_public_signals(next_turn, self.system.modules, self.system.fallback)
        self.assertTrue(state.one_round_forcing)
        self.assertIsNot(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertEqual(self.system.choose_call(next_turn), call("2NT"))
        self.assertEqual(
            self.system.choose_call(context("1C 1D 1S P 2H P", 7, (5, 2, 4, 2))),
            call("2S"),
        )
        fit = replace(
            context("1C 1D 1S P 2H P", 7, (4, 4, 3, 2)),
            simulation_evaluator=Mock(return_value=call("3H")),
        )
        self.assertEqual(self.system.choose_call(fit), call("2NT"))
        fit.simulation_evaluator.assert_called_once_with((call("3H"), call("4H")))
        self.assertEqual(
            self.system.choose_call(context("1C 1D 1S P 2H P 2NT P 3C P", 7, (4, 4, 3, 2))),
            call("3H"),
        )

    def test_strong_five_card_minor_pass_is_an_explicit_last_resort(self):
        unresolved = Mock()
        for auction, shape, suits in (
            ("1C 1D X P", (1, 3, 4, 5), "clubs"),
            ("1D 1H 1S P", (1, 4, 5, 3), "diamonds"),
        ):
            for hcp, expected in ((14, "2" + suits[0].upper()), (15, "P"), (18, "P")):
                with self.subTest(auction=auction, hcp=hcp):
                    turn = replace(context(auction, hcp, shape), on_unresolved_forcing_pass=unresolved)
                    self.assertEqual(self.system.choose_call(turn), call(expected))
            replay = self.system.dealer_call_condition(turn, PassCall.PASS)
            self.assertTrue(replay.selects_call)
            self.assertIn(
                f"(hcp(north) >= 15) && ({suits}(north) >= 5) && ({suits}(north) <= 5)",
                replay.expressions,
            )
        unresolved.assert_not_called()

    def test_opener_rebid_priorities_after_forcing_two_level_new_suit(self):
        for auction, hcp, shape, expected in (
            ("1D 2C 2H P", 14, (3, 3, 4, 3), "3H"),
            ("1D 2C 2H P", 15, (4, 3, 5, 1), "3C"),
            ("1H 2C 2S P", 14, (3, 5, 3, 2), "3S"),
            ("1C 1S 2D P", 14, (2, 4, 3, 4), "2NT"),
            ("1C 1S 2D P", 18, (2, 4, 3, 4), "3NT"),
            ("1C 1S 2D P", 16, (1, 4, 3, 5), "2H"),
            ("1H 2C 2D P", 14, (4, 5, 3, 1), "2H"),
            ("1H 1S 2C P", 14, (1, 5, 4, 3), "2D"),
            ("1D 2C 2S P", 13, (1, 4, 6, 2), "3D"),
            ("1D 2C 2S P", 14, (1, 4, 6, 2), "3H"),
            ("1H 2C 2D P", 15, (4, 5, 3, 1), "2S"),
            ("1C 1S 2D P", 15, (1, 3, 3, 6), "2S"),
            ("1C 1S 2D P", 15, (2, 3, 2, 6), "3NT"),
            ("1D 2C 2S P", 15, (1, 3, 6, 3), "3NT"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context(auction, hcp, shape)), call(expected))

    def test_new_suit_rebids_show_fit_and_forcing_status(self):
        for auction, suit, gf, forcing in (
            ("1C 1S 2D P 2S P", Denomination.DIAMONDS, True, False),
            ("1D 2C 2S P 3H P", None, True, False),
            ("1D 2C 2H P 3C P", Denomination.HEARTS, False, True),
            ("1D 2C 2H P 3H P", Denomination.HEARTS, False, False),
        ):
            with self.subTest(auction=auction):
                turn = context(auction, 10, (3, 5, 4, 1))
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, gf)
                self.assertEqual(state.one_round_forcing, forcing)
                if suit is not None:
                    self.assertIs(state.fit_states[suit].public, PublicFitState.FIT_ESTABLISHED)
        cue = context("1D 2C 2H P 3C P", 10, (3, 5, 4, 1))
        evaluate = Mock(return_value=call("4H"))
        self.assertEqual(self.system.choose_call(replace(cue, simulation_evaluator=evaluate)), call("4H"))
        evaluate.assert_called_once_with((call("3H"), call("4H")))

    def test_minor_fit_cue_hands_off_to_generic_game_forcing_logic(self):
        cue = context("1C 1S 2D P 2S P", 10, (3, 3, 5, 2))
        evaluate = Mock(return_value=call("5D"))
        self.assertEqual(self.system.choose_call(replace(cue, simulation_evaluator=evaluate)), call("5D"))
        evaluate.assert_called_once_with([call("3NT"), call("5D")])

    def test_club_over_diamonds_jump_raises_compare_only_partscore_and_game(self):
        for major in ("H", "S"):
            for winner in ("P", f"4{major}"):
                with self.subTest(major=major, winner=winner):
                    turn = context(f"1C 1D X P 3{major} P", 7, (4, 4, 2, 3))
                    state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                    self.assertIsNot(state.auction_strength, AuctionStrength.GAME_FORCING)
                    evaluate = Mock(return_value=call(winner))
                    reply = replace(turn, opposite_hcp_simulation_evaluator=evaluate)
                    self.assertEqual(self.system.choose_call(reply), call(winner))
                    evaluate.assert_called_once_with((PassCall.PASS, call(f"4{major}")), (15, 17))

    def test_club_over_diamonds_game_forcing_rebids_use_generic_continuation(self):
        generic = next(module for module in self.system.modules if module.module_id == "jump-to-game-in-GF")
        for response, rebid, shape, expected in (
            ("X", "2NT", (4, 4, 3, 2), "3H"),
            ("1H", "2NT", (2, 4, 4, 3), "3NT"),
            ("1S", "2NT", (4, 2, 4, 3), "3NT"),
            ("2D", "3D", (3, 3, 2, 5), "5C"),
            ("2D", "3NT", (3, 3, 2, 5), "P"),
        ):
            with self.subTest(response=response, rebid=rebid):
                turn = context(f"1C 1D {response} P {rebid} P", 10, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "A", "")))
                evaluate = Mock(return_value=call(expected))
                limited = Mock()
                turn = replace(turn, simulation_evaluator=evaluate, opposite_hcp_simulation_evaluator=limited)
                state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
                self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
                decision = generic.choose(state)
                self.assertIsNotNone(decision)
                if decision is not None:
                    self.assertEqual(decision.call, call(expected))
                evaluate.reset_mock()
                self.assertEqual(self.system.choose_call(turn), call(expected))
                limited.assert_not_called()
                if rebid == "3D":
                    evaluate.assert_called_once_with([call("3NT"), call("5C")])

    def test_club_over_diamonds_minimum_cue_rebids_use_public_ranges(self):
        for rebid, expected_range in (("2NT", (12, 14)), ("3C", (7, 14))):
            with self.subTest(rebid=rebid):
                turn = context(f"1C 1D 2D P {rebid} P", 10, (3, 3, 2, 5))
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "A", "")))
                evaluate = Mock(return_value=PassCall.PASS)
                reply = replace(turn, opposite_hcp_simulation_evaluator=evaluate)
                self.assertIs(self.system.choose_call(reply), PassCall.PASS)
                candidates, hcp_range = evaluate.call_args.args
                self.assertIn(call("5C"), candidates)
                self.assertIn(call("3NT"), candidates)
                self.assertIn(PassCall.PASS, candidates)
                self.assertEqual(hcp_range, expected_range)

    def test_club_over_diamonds_cue_raise_major_rebids_are_game_forcing_from_fourteen(self):
        for major, shape in (("2H", (1, 4, 2, 6)), ("2S", (4, 1, 2, 6))):
            with self.subTest(major=major):
                auction = "1C 1D 2D P"
                self.assertEqual(self.system.choose_call(context(auction, 13, shape)), call("3C"))
                self.assertEqual(self.system.choose_call(context(auction, 14, shape)), call(major))
                reply = context(f"{auction} {major} P", 10, (3, 3, 2, 5))
                reply = replace(reply, hand=replace(reply.hand, suit_honors=("", "", "A", "")))
                state = _context_with_public_signals(reply, self.system.modules, self.system.fallback)
                self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertEqual(state.partner_hcp_range[0], 14)
                evaluate = Mock(return_value=call("5C"))
                self.assertEqual(self.system.choose_call(replace(reply, simulation_evaluator=evaluate)), call("5C"))
                self.assertIn(call("5C"), evaluate.call_args.args[0])

    def test_club_cue_raise_first_notrump_requires_a_diamond_stopper(self):
        for auction, evaluator, winner, needs_stopper in (
            ("1C 1D 2D P 2H P", "simulation_evaluator", "5C", True),
            ("1C 1D 2D P 2H 3D", "simulation_evaluator", "5C", True),
            ("1C 1D 2D P 3C X", "opposite_hcp_simulation_evaluator", "P", True),
            ("1C 1D 2D P 3C 3D", "opposite_hcp_simulation_evaluator", "P", True),
            ("1C 1D 2D P 2NT X", "opposite_hcp_simulation_evaluator", "P", False),
        ):
            for honors in ("A", "K", "Q"):
                with self.subTest(auction=auction, honors=honors):
                    turn = context(auction, 10, (3, 3, 2, 5))
                    turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", honors, "")))
                    evaluate = Mock(return_value=call(winner))
                    self.assertEqual(self.system.choose_call(replace(turn, **{evaluator: evaluate})), call(winner))
                    candidates = evaluate.call_args.args[0]
                    self.assertEqual(call("3NT") in candidates, not needs_stopper or honors in ("A", "K"))
                    condition = self.system.dealer_call_condition(turn, call("3NT"))
                    self.assertTrue(condition.selects_call)
                    stopper = f"hascard({turn.seat.name.lower()}, AD)"
                    self.assertEqual(any(stopper in expr for expr in condition.expressions), needs_stopper)
                    if needs_stopper:
                        seat = turn.seat.name.lower()
                        self.assertIn(f"(diamonds({seat}) >= 2) && hascard({seat}, KD)", " ".join(condition.expressions))

    def test_opener_rebids_on_all_two_level_minor_cue_raises(self):
        for auction, stopper_index, minor, cue in (
            ("1C 1D 2D P", 2, "3C", "3D"),
            ("1C 1H 2H P", 1, "3C", "3H"),
            ("1C 1S 2S P", 0, "3C", "3S"),
            ("1D 1H 2H P", 1, "3D", "3H"),
            ("1D 1S 2S P", 0, "3D", "3S"),
        ):
            for hcp, stopped, expected in (
                (14, True, "2NT"), (14, False, minor),
                (18, True, "3NT"), (19, False, cue),
            ):
                with self.subTest(auction=auction, hcp=hcp, stopped=stopped):
                    turn = context(auction, hcp, (3, 3, 4, 3))
                    honors = tuple("A" if stopped and i == stopper_index else "" for i in range(4))
                    turn = replace(turn, hand=replace(turn.hand, suit_honors=honors))
                    self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_two_level_minor_cue_raise_keeps_natural_suit_priority_and_gf_fallback(self):
        auction = "1C 1H 2H P"
        self.assertEqual(self.system.choose_call(context(auction, 15, (4, 1, 2, 6))), call("2S"))
        self.assertEqual(self.system.choose_call(context(auction, 15, (2, 1, 3, 7))), call("3H"))
        state = _context_with_public_signals(
            context(auction + " 3H P", 10, (3, 3, 2, 5)), self.system.modules, self.system.fallback,
        )
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIs(state.fit_states[Denomination.CLUBS].public, PublicFitState.FIT_ESTABLISHED)

    def test_opener_rebids_after_three_club_diamond_raise(self):
        auction = "1D 2C 3C P"
        for hcp, shape, stopped, expected in (
            (14, (4, 4, 4, 1), True, "3D"),
            (15, (4, 4, 4, 1), True, "3H"),
            (15, (5, 4, 3, 1), True, "3S"),
            (15, (3, 3, 5, 2), True, "3NT"),
            (15, (3, 3, 5, 2), False, "4D"),
        ):
            with self.subTest(hcp=hcp, expected=expected):
                turn = context(auction, hcp, shape)
                turn = replace(turn, hand=replace(
                    turn.hand, suit_honors=("", "", "", "A" if stopped else ""),
                ))
                self.assertEqual(self.system.choose_call(turn), call(expected))
                reply = context(auction + f" {expected} P", 10, (3, 3, 3, 4))
                state = _context_with_public_signals(reply, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, expected != "3D")

    def test_opener_rebids_after_negative_double_of_two_clubs(self):
        auction = "1D 2C X P"
        for hcp, shape, clubs, expected in (
            (13, (4, 4, 4, 1), "", "2H"),
            (14, (4, 4, 4, 1), "", "3H"),
            (13, (5, 4, 4, 0), "", "2S"),
            (14, (4, 3, 6, 0), "", "3S"),
            (13, (2, 3, 6, 2), "", "2D"),
            (17, (2, 3, 6, 2), "", "3D"),
            (14, (3, 2, 5, 3), "K", "2NT"),
            (14, (3, 2, 5, 3), "", "2D"),
            (18, (3, 2, 5, 3), "K", "3NT"),
            (19, (3, 2, 5, 3), "", "3C"),
        ):
            with self.subTest(hcp=hcp, shape=shape, clubs=clubs):
                turn = context(auction, hcp, shape)
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "", clubs)))
                self.assertEqual(self.system.choose_call(turn), call(expected))

        turn = context(auction, 13, (1, 4, 4, 4))
        for winner in ("P", "3NT"):
            with self.subTest(winner=winner):
                evaluate = Mock(return_value=call(winner))
                self.assertEqual(self.system.choose_call(replace(turn, simulation_evaluator=evaluate)), call(winner))
                evaluate.assert_called_once_with((call("P"), call("3NT")))
        dealer = self.system.dealer_call_condition(turn, PassCall.PASS)
        self.assertTrue(dealer.selects_call)
        self.assertTrue(any("clubs(north) >= 4" in constraint for constraint in dealer.expressions))

    def test_responder_after_rebids_on_negative_double_of_two_clubs(self):
        for rebid, hcp, shape, clubs, winner, expected in (
            ("2H", 10, (4, 4, 3, 2), "", None, "P"),
            ("2H", 10, (4, 2, 4, 3), "", None, "2S"),
            ("2H", 11, (4, 4, 3, 2), "", None, "3H"),
            ("2S", 12, (4, 4, 3, 2), "", None, "4S"),
            ("2S", 11, (2, 4, 3, 4), "K", None, "3D"),
            ("2S", 11, (2, 5, 2, 4), "K", None, "2NT"),
            ("2S", 12, (2, 4, 3, 4), "K", None, "3NT"),
            ("2S", 12, (2, 4, 3, 4), "", None, "3D"),
            ("3H", 8, (3, 4, 4, 2), "", None, "4H"),
            ("3H", 8, (4, 3, 4, 2), "", None, "3S"),
            ("3S", 11, (2, 4, 3, 4), "K", "3NT", "3NT"),
            ("3S", 11, (2, 4, 3, 4), "K", "5D", "4D"),
            ("3S", 11, (2, 4, 3, 4), "", "3NT", "4D"),
            ("2D", 10, (4, 2, 3, 4), "K", None, "P"),
            ("2D", 11, (4, 2, 3, 4), "K", None, "3D"),
            ("2D", 11, (5, 2, 2, 4), "K", None, "2NT"),
            ("2D", 11, (5, 2, 2, 4), "", None, "P"),
            ("2D", 12, (4, 2, 3, 4), "K", "3NT", "3NT"),
            ("2D", 12, (4, 2, 3, 4), "", "3NT", "3C"),
            ("2D", 12, (4, 2, 3, 4), "", "5D", "5D"),
            ("3D", 8, (4, 3, 4, 2), "", "3NT", "3NT"),
            ("3D", 8, (4, 3, 4, 2), "", "5D", "5D"),
        ):
            with self.subTest(rebid=rebid, hcp=hcp, expected=expected):
                turn = context(f"1D 2C X P {rebid} P", hcp, shape)
                evaluate = Mock(return_value=call(winner)) if winner is not None else None
                turn = replace(turn, hand=replace(turn.hand, suit_honors=("", "", "", clubs)),
                               simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                if evaluate is not None:
                    evaluate.assert_called_once_with((call("3NT"), call("5D")))

        turn = context("1D 2C X P 3H P", 10, (4, 3, 3, 3))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIsNot(state.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_ESTABLISHED)

        turn = context("1D 2C X P 3S P 4D P", 15, (4, 3, 5, 1))
        state = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        self.assertIs(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_opener_keeps_or_translates_intended_rebid_after_advancer_acts(self):
        for advancer, hcp, shape, expected in (
            ("XX", 13, (3, 4, 5, 1), "2H"),
            ("2H", 13, (4, 3, 5, 1), "2S"),
            ("2H", 13, (4, 4, 4, 1), "X"),
            ("2S", 13, (4, 4, 4, 1), "P"),
            ("3H", 14, (4, 4, 4, 1), "X"),
            ("3S", 14, (4, 4, 4, 1), "P"),
        ):
            with self.subTest(advancer=advancer, hcp=hcp):
                turn = context(f"1D 2C X {advancer}", hcp, shape)
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_responder_continues_after_interference_or_a_stolen_bid_double(self):
        for auction, hcp, shape, expected in (
            ("1D 2C X XX 2H P", 11, (4, 4, 3, 2), "3H"),
            ("1D 2C X 2D 2H P", 11, (4, 4, 3, 2), "3H"),
            ("1D 2C X 2H X P", 11, (4, 4, 3, 2), "3H"),
            ("1D 2C X 3H X P", 8, (3, 4, 4, 2), "4H"),
            ("1D 2C X 3D X P", 8, (4, 3, 4, 2), "5D"),
        ):
            with self.subTest(auction=auction):
                evaluate = Mock(return_value=call("5D"))
                turn = replace(context(auction, hcp, shape), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(turn), call(expected))
                if expected == "5D":
                    evaluate.assert_called_once_with((call("3NT"), call("5D")))

        turn = context("1D 2C X 3H X P", 8, (3, 4, 4, 2))
        signals = _context_with_public_signals(turn, self.system.modules, self.system.fallback)
        hearts = signals.fit_states[Denomination.HEARTS]
        self.assertIs(signals.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIsNot(hearts.public, PublicFitState.FIT_ESTABLISHED)
        self.assertEqual(hearts.partner_length.minimum, 4)
        dealer = self.system.dealer_call_condition(context("1D 2C X 3H", 14, (3, 4, 5, 1)), DoubleCall.DOUBLE)
        self.assertTrue(dealer.selects_call)
        self.assertTrue(any("hearts(north) >= 4" in constraint for constraint in dealer.expressions))

    def test_club_simulation_preserves_both_candidates_after_advancer_acts(self):
        for advancer, winner, expected, hypothetical in (
            ("XX", "P", "P", False),
            ("XX", "3NT", "3NT", False),
            ("2H", "P", "P", False),
            ("3NT", "P", "P", True),
            ("3NT", "3NT", "X", True),
            ("4C", "3NT", "P", True),
        ):
            with self.subTest(advancer=advancer, winner=winner):
                evaluate = Mock(return_value=call(winner))
                turn = replace(
                    context(f"1D 2C X {advancer}", 13, (1, 4, 4, 4)),
                    simulation_evaluator=None if hypothetical else evaluate,
                    hypothetical_contract_evaluator=evaluate if hypothetical else None,
                )
                self.assertEqual(self.system.choose_call(turn), call(expected))
                evaluate.assert_called_once_with((call("P"), call("3NT")))

    def test_natural_two_level_major_after_jump_overcall_uses_shared_rebid(self):
        for auction, shape, expected in (
            ("1C 2D 2H P", (2, 3, 2, 6), "3H"),
            ("1C 2D 2S P", (3, 2, 2, 6), "3S"),
            ("1C 2H 2S P", (2, 2, 2, 7), "3C"),
            ("1D 2H 2S P", (3, 2, 6, 2), "3S"),
        ):
            with self.subTest(auction=auction):
                self.assertEqual(self.system.choose_call(context(auction, 14, shape)), call(expected))
        auction = "1C 2D 2S P"
        shape = (1, 4, 2, 6)
        self.assertEqual(self.system.choose_call(context(auction, 14, shape)), call("3C"))
        self.assertEqual(self.system.choose_call(context(auction, 15, shape)), call("3H"))

    def test_overcaller_rebids_on_previously_unresolved_boards(self):
        for board, auction, cards, expected in (
            (122, "P P 1D 1H P 1S P", ("9", "A9872", "QJ4", "QJ32"), "2C"),
            (442, "P 1C 1H X 1S P", ("A3", "JT432", "532", "AK5"), "1NT"),
            (472, "P P 1C 1H P 1S P", ("AJ94", "AKJT75", "4", "A5"), "2C"),
            (487, "1C 1S P 2D P", ("KJ654", "Q986", "6", "Q96"), "2H"),
        ):
            with self.subTest(board=board):
                hand = CardHand(cards).profile
                turn = replace(context(auction, hand.hcp, hand.shape), hand=hand)
                self.assertEqual(self.system.choose_call(turn), call(expected))

    def test_overcaller_fit_threshold_and_last_resort(self):
        for auction, hcp, shape, expected in (
            ("1D 1H P 1S P", 12, (4, 5, 1, 3), "2S"),
            ("1D 1H P 1S P", 13, (4, 5, 1, 3), "2D"),
            ("1D 1H P 1S P", 13, (3, 5, 2, 3), "1NT"),
            ("1C 1S P 2D P", 13, (6, 2, 2, 3), "2S"),
            ("1D P 1NT 2C P 2H P", 12, (2, 3, 3, 5), "3H"),
        ):
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context(auction, hcp, shape)), call(expected))

    def test_overcaller_minor_cue_is_forcing_only_to_three_of_the_minor(self):
        auction = "1C 1S P 2D P"
        self.assertEqual(self.system.choose_call(context(auction, 13, (5, 2, 4, 2))), call("3C"))
        reply = context(auction + " 3C P", 8, (1, 3, 5, 4))
        state = _context_with_public_signals(reply, self.system.modules, self.system.fallback)
        self.assertTrue(state.one_round_forcing)
        self.assertIsNot(state.auction_strength, AuctionStrength.GAME_FORCING)
        self.assertIs(state.fit_states[Denomination.DIAMONDS].public, PublicFitState.FIT_ESTABLISHED)
        self.assertEqual(self.system.choose_call(reply), call("3D"))
        after_reply = context(auction + " 3C P 3D P", 13, (5, 2, 4, 2))
        self.assertFalse(
            _context_with_public_signals(after_reply, self.system.modules, self.system.fallback).one_round_forcing
        )
