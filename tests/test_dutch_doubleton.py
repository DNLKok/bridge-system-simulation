import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, PBNBoard, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.model_assistant import CallRating
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/dutch-doubleton.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(hand: HandProfile) -> DecisionContext:
    return DecisionContext(
        hand=hand,
        auction=(AuctionEntry(Seat.NORTH, bid("1C")), AuctionEntry(Seat.EAST, PassCall.PASS)),
        legal_calls=_legal_calls(bid("1C"), Seat.NORTH, 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def one_notrump_rebid_context(hand: HandProfile) -> DecisionContext:
    return replace(
        context(hand),
        auction=(
            AuctionEntry(Seat.NORTH, bid("1C")), AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, bid("1NT")), AuctionEntry(Seat.WEST, PassCall.PASS),
        ),
        legal_calls=_legal_calls(bid("1NT"), Seat.SOUTH, 1, Seat.NORTH),
        seat=Seat.NORTH,
    )


class DutchDoubletonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_composed_system_uses_opening_responses_and_competitive_calls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for opening, hand, expected in (
            ("1NT", HandProfile(8, (2, 5, 3, 3)), "2D"),
            ("2NT", HandProfile(4, (2, 5, 3, 3)), "3D"),
            ("2C", HandProfile(4, (3, 3, 3, 4)), "2D"),
        ):
            with self.subTest(opening=opening):
                initial = replace(
                    context(hand),
                    auction=(AuctionEntry(Seat.NORTH, bid(opening)),
                             AuctionEntry(Seat.EAST, PassCall.PASS)),
                    legal_calls=_legal_calls(bid(opening), Seat.NORTH, 1, Seat.SOUTH),
                )
                self.assertEqual(system.choose_call(initial), bid(expected))

        for hand, expected in (
            (HandProfile(10, (2, 5, 3, 3)), bid("1H")),
            (HandProfile(13, (4, 3, 3, 3)), DoubleCall.DOUBLE),
        ):
            with self.subTest(hand=hand):
                initial = replace(
                    context(hand),
                    auction=(AuctionEntry(Seat.NORTH, bid("1C")),),
                    legal_calls=_legal_calls(bid("1C"), Seat.NORTH, 1, Seat.EAST),
                    seat=Seat.EAST,
                )
                self.assertEqual(system.choose_call(initial), expected)

        preempt = CardHand(("32", "AKJ987", "532", "42")).profile
        initial = replace(
            context(preempt), auction=(),
            legal_calls=_legal_calls(None, None, 1, Seat.NORTH), seat=Seat.NORTH,
        )
        self.assertEqual(system.choose_call(initial), bid("2H"))

    def test_unpassed_one_notrump_rebids(self) -> None:
        for hcp in (7, 12, 13):
            for selected in (PassCall.PASS, bid("2C")):
                seen = []

                def evaluate(candidates: Sequence[Call]) -> Call:
                    seen.append(tuple(candidates))
                    return selected

                with self.subTest(hcp=hcp, selected=selected):
                    decision = self.module.choose(replace(
                        one_notrump_rebid_context(HandProfile(hcp, (2, 2, 4, 5))),
                        simulation_evaluator=evaluate,
                    ))
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(decision.call, selected)
                    self.assertEqual(seen, [(PassCall.PASS, bid("2C"))])

        for hcp, shape, expected in (
            (14, (2, 3, 3, 5), "2NT"),
            (14, (2, 2, 4, 5), "2D"),
            (14, (4, 4, 1, 4), "2H"),
            (14, (4, 2, 1, 6), "2S"),
            (14, (2, 2, 2, 7), "3C"),
            (18, (2, 2, 4, 5), "2D"),
        ):
            with self.subTest(hcp=hcp, shape=shape):
                decision = self.module.choose(one_notrump_rebid_context(HandProfile(hcp, shape)))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

        base = one_notrump_rebid_context(HandProfile(13, (2, 2, 4, 5)))
        with self.assertRaisesRegex(RuntimeError, "requires a simulation evaluator"):
            self.module.choose(base)
        passed_auction = (
            AuctionEntry(Seat.NORTH, PassCall.PASS), AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, bid("1C")), AuctionEntry(Seat.WEST, PassCall.PASS),
            AuctionEntry(Seat.NORTH, bid("1NT")), AuctionEntry(Seat.EAST, PassCall.PASS),
        )
        self.assertIsNone(self.module.choose(replace(base, auction=passed_auction, seat=Seat.SOUTH)))
        contested = list(base.auction)
        contested[1] = AuctionEntry(Seat.EAST, DoubleCall.DOUBLE)
        self.assertIsNone(self.module.choose(replace(base, auction=tuple(contested))))

    def test_unpassed_one_notrump_two_clubs_responder_passes(self) -> None:
        for hcp in (9, 10, 11):
            base = one_notrump_rebid_context(HandProfile(hcp, (3, 3, 2, 5)))
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("2C")),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                legal_calls=_legal_calls(bid("2C"), Seat.NORTH, 1, Seat.SOUTH),
                seat=Seat.SOUTH,
            )
            decision = self.module.choose(after)
            self.assertIsNotNone(decision)
            assert decision is not None
            self.assertEqual(decision.call, PassCall.PASS)

        passed = replace(
            after,
            auction=(
                AuctionEntry(Seat.NORTH, PassCall.PASS),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, bid("1C")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
                AuctionEntry(Seat.NORTH, bid("1NT")),
                AuctionEntry(Seat.EAST, PassCall.PASS),
                AuctionEntry(Seat.SOUTH, bid("2C")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
            seat=Seat.NORTH,
            legal_calls=_legal_calls(bid("2C"), Seat.SOUTH, 1, Seat.NORTH),
        )
        self.assertIsNone(self.module.choose(passed))

    def test_unpassed_one_notrump_game_force_and_dealer_constraints(self) -> None:
        opener = one_notrump_rebid_context(HandProfile(0, (3, 3, 3, 4)))
        for call, game_force in (
            (PassCall.PASS, False), (bid("2C"), False),
            (bid("2D"), True), (bid("2H"), True), (bid("2S"), True),
            (bid("2NT"), True), (bid("3C"), True),
        ):
            after = replace(
                opener, auction=(*opener.auction, AuctionEntry(Seat.NORTH, call),
                                 AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
            )
            state = _context_with_public_signals(after, (self.module,))
            with self.subTest(call=call):
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, game_force)

        for call, cards, expected in (
            (PassCall.PASS, "SAK2, HKQ3, DJ98, C9876", True),
            (bid("2C"), "SAK2, HKQ3, DJ98, C9876", True),
            (PassCall.PASS, "SAK2, HKQ3, DQ98, C9876", False),
            (bid("2C"), "SAK2, HKQ3, DQ98, C9876", False),
            (bid("2NT"), "SAK2, HKQ3, DJ98, C9876", False),
            (bid("2NT"), "SAK2, HKQ3, DQ98, C9876", True),
        ):
            condition = self.module.dealer_call_condition(opener, call)
            self.assertTrue(condition.selects_call)
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "one-notrump.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_unpassed_one_notrump_game_force_auction(self) -> None:
        system = CompositeBiddingSystem(
            "one-notrump-test", "1.0.0", "One notrump test",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                self.module,
                load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml"),
            ),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(14, (2, 3, 3, 5)),
            Seat.EAST: HandProfile(8, (4, 3, 4, 2)),
            Seat.SOUTH: HandProfile(10, (3, 3, 2, 5)),
            Seat.WEST: HandProfile(8, (4, 4, 4, 1)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1C", "PASS", "1NT", "PASS", "2NT", "PASS", "3NT",
             "PASS", "PASS", "PASS"),
        )

    def test_unpassed_one_notrump_simulation_auction(self) -> None:
        system = CompositeBiddingSystem(
            "one-notrump-test", "1.0.0", "One notrump test",
            (load_module(ROOT / "systems/modules/standard-openings.toml"), self.module),
            PassCall.PASS,
        )
        board = PBNBoard(1, Seat.NORTH, Vulnerability.NONE, {
            Seat.NORTH: CardHand(("AK2", "KQ3", "J98", "9876")),
            Seat.EAST: CardHand(("QT98", "JT97", "AKQ5", "A")),
            Seat.SOUTH: CardHand(("J43", "A82", "76", "KQJ32")),
            Seat.WEST: CardHand(("765", "654", "T432", "T54")),
        })
        with patch(
            "bridge_sim.model_assistant.rate_candidate_calls",
            return_value=(CallRating(PassCall.PASS, 0.0), CallRating(bid("2C"), 1.0)),
        ) as rate_calls:
            result = run_auction(
                board, system, load_system(ROOT / "systems/always-pass.toml"),
                simulation_n=1, simulation_seed=3,
            )
        self.assertEqual(rate_calls.call_args.kwargs["candidates"], (PassCall.PASS, bid("2C")))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1C", "PASS", "1NT", "PASS", "2C", "PASS", "PASS", "PASS"),
        )

    def test_response_priorities_and_boundaries(self) -> None:
        cases = (
            (4, (6, 6, 0, 1), "2S"),
            (8, (4, 6, 1, 2), "2H"),
            (6, (4, 2, 6, 1), "2D"),
            (7, (4, 2, 6, 1), "1D"),
            (8, (4, 2, 6, 1), "1S"),
            (8, (3, 3, 6, 1), "2D"),
            (12, (4, 4, 0, 5), "2C"),
            (5, (2, 2, 4, 5), "2NT"),
            (4, (3, 2, 2, 6), "2NT"),
            (6, (3, 3, 2, 5), "3C"),
            (8, (3, 3, 2, 5), "3C"),
            (8, (4, 4, 0, 5), "1D"),
            (11, (4, 4, 3, 2), "1D"),
            (12, (4, 4, 3, 2), "1H"),
            (8, (5, 4, 3, 1), "1S"),
            (8, (4, 5, 3, 1), "1H"),
            (9, (5, 5, 2, 1), "1S"),
            (9, (5, 6, 1, 1), "1H"),
            (9, (6, 5, 1, 1), "1S"),
            (9, (1, 4, 7, 1), "1H"),
            (9, (4, 1, 7, 1), "1S"),
            (4, (3, 3, 3, 4), "PASS"),
            (5, (3, 3, 3, 4), "1D"),
            (9, (3, 3, 2, 5), "1NT"),
            (11, (3, 3, 2, 5), "1NT"),
            (12, (3, 3, 2, 5), "2C"),
            (0, (3, 3, 4, 3), "1D"),
            (12, (3, 3, 6, 1), "1D"),
            (9, (3, 3, 3, 4), "1D"),
        )
        for hcp, shape, expected in cases:
            with self.subTest(hcp=hcp, shape=shape):
                decision = self.module.choose(context(HandProfile(hcp, shape)))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_every_shape_and_hcp_has_a_response(self) -> None:
        missing = []
        for spades in range(14):
            for hearts in range(14 - spades):
                for diamonds in range(14 - spades - hearts):
                    clubs = 13 - spades - hearts - diamonds
                    shape = (spades, hearts, diamonds, clubs)
                    for hcp in range(38):
                        if self.module.choose(context(HandProfile(hcp, shape))) is None:
                            missing.append((hcp, shape))
        self.assertEqual(missing, [])

    def test_passed_hand_invitational_clubs_replaces_one_notrump(self) -> None:
        auction = (
            AuctionEntry(Seat.NORTH, PassCall.PASS), AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, bid("1C")), AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        for hcp, shape, expected in (
            (9, (3, 3, 2, 5), "2C"),
            (11, (3, 2, 2, 6), "2C"),
            (12, (3, 3, 2, 5), "2C"),
            (9, (4, 3, 1, 5), "1S"),
            (9, (4, 4, 0, 5), "1D"),
            (8, (3, 3, 2, 5), "3C"),
        ):
            hand = HandProfile(hcp, shape)
            decision = self.module.choose(replace(context(hand), auction=auction, seat=Seat.NORTH))
            with self.subTest(hcp=hcp, shape=shape):
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

        for spades in range(14):
            for hearts in range(14 - spades):
                for diamonds in range(14 - spades - hearts):
                    shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                    for hcp in range(38):
                        decision = self.module.choose(
                            replace(context(HandProfile(hcp, shape)), auction=auction, seat=Seat.NORTH),
                        )
                        self.assertIsNotNone(decision, (hcp, shape))
                        assert decision is not None
                        self.assertNotEqual(decision.call, bid("1NT"), (hcp, shape))

    def test_public_signals_distinguish_game_force_and_club_fit(self) -> None:
        for call, strength, club_fit in (
            ("2C", AuctionStrength.GAME_FORCING, PublicFitState.FIT_UNKNOWN),
            ("2NT", AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE, PublicFitState.FIT_ESTABLISHED),
            ("3C", AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE, PublicFitState.FIT_UNKNOWN),
            ("1D", AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE, PublicFitState.FIT_UNKNOWN),
        ):
            base = context(HandProfile(12, (3, 3, 3, 4)))
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                         AuctionEntry(Seat.WEST, PassCall.PASS)),
                seat=Seat.NORTH,
            )
            with self.subTest(call=call):
                state = _context_with_public_signals(after, (self.module,))
                self.assertEqual(state.auction_strength, strength)
                self.assertEqual(state.fit_states[Denomination.CLUBS].public, club_fit)
                if call == "1D":
                    self.assertEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 0)

    def test_only_uncontested_partner_club_openings(self) -> None:
        base = context(HandProfile(10, (4, 3, 3, 3)))
        auctions = (
            (AuctionEntry(Seat.NORTH, bid("1D")), AuctionEntry(Seat.EAST, PassCall.PASS)),
            (AuctionEntry(Seat.NORTH, bid("1C")), AuctionEntry(Seat.EAST, DoubleCall.DOUBLE)),
            (AuctionEntry(Seat.NORTH, PassCall.PASS), AuctionEntry(Seat.EAST, bid("1C"))),
        )
        for auction in auctions:
            with self.subTest(auction=auction):
                self.assertIsNone(self.module.choose(replace(base, auction=auction)))
        passed_hand = (
            AuctionEntry(Seat.NORTH, PassCall.PASS), AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, bid("1C")), AuctionEntry(Seat.WEST, PassCall.PASS),
        )
        decision = self.module.choose(replace(base, auction=passed_hand, seat=Seat.NORTH))
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("1S"))

    def test_dealer_constraints_preserve_diamond_and_major_priorities(self) -> None:
        cases = (
            ("2D", "SKQ98, H82, DJ98765, C2", True),
            ("2D", "SKQ98, H82, DQ98765, C2", False),
            ("1D", "SKQ98, H82, DQ98765, C2", True),
            ("1H", "SKQJ98, HKJ987, D32, C2", False),
            ("1S", "SKQJ98, HKJ987, D32, C2", True),
        )
        initial = context(HandProfile(0, (3, 3, 3, 4)))
        for call, cards, expected in cases:
            condition = self.module.dealer_call_condition(initial, bid(call))
            self.assertTrue(condition.selects_call)
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "dutch-doubleton.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_composed_system_uses_response(self) -> None:
        system = CompositeBiddingSystem(
            "dutch-test", "1.0.0", "Dutch Doubleton test",
            (load_module(ROOT / "systems/modules/standard-openings.toml"), self.module),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(13, (3, 3, 3, 4)),
            Seat.EAST: HandProfile(10, (2, 4, 4, 3)),
            Seat.SOUTH: HandProfile(10, (5, 4, 2, 2)),
            Seat.WEST: HandProfile(7, (3, 2, 4, 4)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1C", "PASS", "1S", "PASS", "PASS", "PASS"),
        )


if __name__ == "__main__":
    unittest.main()
