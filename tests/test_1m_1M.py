import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import CardHand, DealerProvider, NoDealsGeneratedError, PBNBoard, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Deal, Denomination, DoubleCall, HandProfile, PassCall, Seat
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
MODULE_PATH = ROOT / "systems/modules/1m-1M.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(opening: str, response: str, hand: HandProfile) -> DecisionContext:
    return DecisionContext(
        hand=hand,
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)), AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, bid(response)), AuctionEntry(Seat.WEST, PassCall.PASS),
        ),
        legal_calls=_legal_calls(bid(response), Seat.SOUTH, 1, Seat.NORTH),
        seat=Seat.NORTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class OneMinorOneMajorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_support_priorities_and_splinters(self) -> None:
        cases = (
            ("1C", "1H", 14, (2, 4, 3, 4), None, "2H"),
            ("1D", "1S", 15, (4, 2, 4, 3), None, "3S"),
            ("1D", "1H", 17, (1, 4, 4, 4), None, "3H"),
            ("1C", "1H", 18, (2, 4, 3, 4), None, "2NT"),
            ("1C", "1H", 18, (1, 4, 1, 7), (0, 8, 1, 9), "4C"),
            ("1D", "1S", 18, (4, 2, 1, 6), (6, 2, 1, 9), "4C"),
            ("1C", "1H", 18, (1, 4, 1, 7), (1, 10, 0, 7), "3S"),
            ("1D", "1S", 18, (4, 1, 7, 1), (10, 0, 7, 1), "4C"),
            ("1C", "1S", 18, (4, 2, 1, 6), (7, 2, 2, 7), "4D"),
            ("1D", "1S", 18, (4, 1, 4, 4), (7, 2, 5, 4), "4H"),
            ("1C", "1H", 19, (1, 4, 2, 6), (4, 7, 3, 5), "4H"),
        )
        for opening, response, hcp, shape, suit_hcp, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                decision = self.module.choose(context(opening, response, HandProfile(hcp, shape, suit_hcp)))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_notrump_and_unbalanced_rebids(self) -> None:
        cases = (
            ("1C", "1H", 12, (3, 2, 3, 5), "1NT"),
            ("1D", "1S", 14, (2, 3, 5, 3), "1NT"),
            ("1D", "1H", 19, (2, 3, 5, 3), "2NT"),
            ("1C", "1H", 14, (2, 3, 2, 6), "2H"),
            ("1D", "1S", 14, (3, 1, 7, 2), "2S"),
            ("1C", "1H", 16, (4, 1, 4, 4), "1S"),
            ("1D", "1S", 17, (1, 4, 4, 4), "2C"),
            ("1D", "1S", 18, (1, 4, 4, 4), "3C"),
            ("1C", "1S", 16, (0, 4, 4, 5), "2H"),
            ("1C", "1H", 16, (2, 2, 4, 5), "2D"),
            ("1C", "1S", 16, (2, 2, 4, 5), "2D"),
            ("1C", "1S", 15, (2, 4, 2, 5), "2C"),
            ("1D", "1S", 18, (2, 4, 5, 2), "2H"),
            ("1D", "1S", 18, (2, 2, 5, 4), "3C"),
            ("1D", "1S", 17, (2, 2, 6, 3), "3D"),
            ("1D", "1S", 18, (2, 2, 7, 2), "3NT"),
            ("1C", "1H", 18, (2, 2, 2, 7), "2D"),
            ("1C", "1S", 18, (3, 2, 2, 6), "2D"),
            ("1C", "1H", 21, (2, 3, 2, 6), "2D"),
            ("1C", "1H", 18, (4, 1, 2, 6), "1S"),
            ("1C", "1S", 18, (2, 4, 1, 6), "2H"),
            ("1C", "1S", 10, (2, 1, 4, 6), "2C"),
            ("1C", "1H", 7, (0, 0, 6, 7), "2C"),
            ("1D", "1S", 10, (2, 3, 7, 1), "2D"),
            ("1D", "1H", 7, (0, 0, 7, 6), "2C"),
            ("1D", "1H", 7, (0, 0, 10, 3), "2D"),
            ("1C", "1S", 14, (2, 2, 2, 7), "2C"),
            ("1C", "1S", 15, (2, 2, 2, 7), "3C"),
        )
        for opening, response, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                decision = self.module.choose(context(opening, response, HandProfile(hcp, shape)))
                self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_one_diamond_one_heart_one_spade_responder_priorities(self) -> None:
        cases = (
            (6, (4, 5, 2, 2), None, "2S"),
            (9, (4, 6, 2, 1), None, "2S"),
            (10, (4, 5, 2, 2), None, "3S"),
            (11, (4, 5, 2, 2), None, "3S"),
            (12, (4, 5, 3, 1), (4, 5, 1, 2), "4C"),
            (12, (4, 5, 3, 1), (4, 4, 1, 3), "2C"),
            (12, (4, 5, 4, 0), (4, 5, 3, 0), "4C"),
            (12, (4, 5, 2, 2), None, "2C"),
            (9, (2, 6, 3, 2), None, "2H"),
            (11, (2, 6, 3, 2), None, "2H"),
            (8, (2, 6, 3, 2), None, "2D"),
            (10, (2, 5, 3, 3), None, "3D"),
            (11, (2, 5, 3, 3), None, "3D"),
            (10, (3, 5, 2, 3), None, "2NT"),
            (11, (3, 5, 2, 3), None, "2NT"),
            (6, (2, 5, 3, 3), None, "2D"),
            (9, (2, 5, 3, 3), None, "2D"),
            (6, (3, 5, 2, 3), None, "1NT"),
            (9, (3, 5, 2, 3), None, "1NT"),
            (12, (2, 6, 3, 2), None, "2C"),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for hcp, shape, suit_hcp, expected in cases:
                with self.subTest(system=system_name, hcp=hcp, shape=shape, suit_hcp=suit_hcp):
                    base = context("1D", "1H", HandProfile(hcp, shape, suit_hcp))
                    responder = replace(
                        base,
                        auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("1S")),
                                 AuctionEntry(Seat.EAST, PassCall.PASS)),
                        seat=Seat.SOUTH,
                        legal_calls=_legal_calls(bid("1S"), Seat.NORTH, 1, Seat.SOUTH),
                    )
                    self.assertEqual(system.choose_call(responder), bid(expected))

    def test_one_diamond_one_heart_one_spade_invitations(self) -> None:
        cases = (
            (8, (4, 5, 2, 2), "2S", (4, 2, 5, 2), ("PASS", "3NT", "4S")),
            (10, (4, 5, 2, 2), "3S", (4, 2, 5, 2), ("PASS", "3NT", "4S")),
            (9, (2, 6, 3, 2), "2H", (4, 2, 5, 2), ("PASS", "3NT", "4H")),
            (10, (2, 5, 3, 3), "3D", (4, 2, 5, 2), ("PASS", "3NT", "5D")),
            (10, (3, 5, 2, 3), "2NT", (4, 2, 5, 2), ("PASS", "3NT")),
            (8, (3, 5, 2, 3), "1NT", (4, 2, 5, 2), ("PASS", "3NT")),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules if module.module_id != "pass-blast-invite"
            ))
            for hcp, shape, call, opener_shape, expected in cases:
                for passed in (False, True):
                    with self.subTest(system=system_name, call=call, passed=passed):
                        base = context("1D", "1H", HandProfile(hcp, shape))
                        prefix = ((AuctionEntry(Seat.SOUTH, PassCall.PASS),
                                   AuctionEntry(Seat.WEST, PassCall.PASS)) if passed else ())
                        responder = replace(
                            base, auction=(*prefix, *base.auction, AuctionEntry(Seat.NORTH, bid("1S")),
                                           AuctionEntry(Seat.EAST, PassCall.PASS)),
                            seat=Seat.SOUTH, dealer=Seat.SOUTH if passed else Seat.NORTH,
                            legal_calls=_legal_calls(bid("1S"), Seat.NORTH, 1, Seat.SOUTH),
                        )
                        self.assertEqual(system.choose_call(responder), bid(call))
                        seen: list[tuple[str, ...]] = []

                        def evaluate(candidates: Sequence[Call]) -> Call:
                            seen.append(tuple(str(candidate) for candidate in candidates))
                            return candidates[-1]

                        opener = replace(
                            responder, hand=HandProfile(16, opener_shape),
                            auction=(*responder.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            seat=Seat.NORTH, legal_calls=_legal_calls(bid(call), Seat.SOUTH, 1, Seat.NORTH),
                            opposite_hcp_simulation_evaluator=lambda calls, _bounds: evaluate(calls),
                        )
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertTrue(state.invitation)
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                        if call in ("2S", "3S"):
                            self.assertEqual(state.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)
                        self.assertEqual(str(system.choose_call(opener)), expected[-1])
                        self.assertEqual(seen, [expected])

    def test_one_diamond_one_heart_one_spade_game_force(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            generic = next(module for module in system.modules if module.module_id == "jump-to-game-in-GF")
            for shape, call in (
                ((5, 2, 6, 0), "2S"),
                ((4, 3, 6, 0), "2H"),
                ((4, 1, 6, 2), "2D"),
                ((4, 0, 5, 4), "3C"),
                ((4, 2, 5, 2), "2NT"),
            ):
                with self.subTest(system=system_name, shape=shape):
                    base = context("1D", "1H", HandProfile(16, shape))
                    self.assertEqual(system.choose_call(base), bid("1S"))
                    opener = replace(
                        base, auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("1S")),
                                       AuctionEntry(Seat.EAST, PassCall.PASS),
                                       AuctionEntry(Seat.SOUTH, bid("2C")),
                                       AuctionEntry(Seat.WEST, PassCall.PASS)),
                        legal_calls=_legal_calls(bid("2C"), Seat.SOUTH, 1, Seat.NORTH),
                    )
                    state = _context_with_public_signals(opener, system.modules, system.fallback)
                    self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                    self.assertEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 0)
                    self.assertEqual(system.choose_call(opener), bid(call))
                    responder = replace(
                        opener, hand=HandProfile(12, (2, 5, 4, 2)), seat=Seat.SOUTH,
                        auction=(*opener.auction, AuctionEntry(Seat.NORTH, bid(call)),
                                 AuctionEntry(Seat.EAST, PassCall.PASS)),
                        legal_calls=_legal_calls(bid(call), Seat.NORTH, 1, Seat.SOUTH),
                        simulation_evaluator=lambda candidates: candidates[-1],
                    )
                    responder_state = _context_with_public_signals(responder, system.modules, system.fallback)
                    if call == "2S":
                        self.assertGreaterEqual(
                            responder_state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 6,
                        )
                    if call == "3C":
                        for suit, length in zip(
                            (Denomination.SPADES, Denomination.HEARTS,
                             Denomination.DIAMONDS, Denomination.CLUBS),
                            shape, strict=True,
                        ):
                            known = responder_state.fit_states[suit].partner_length
                            self.assertEqual((known.minimum, known.maximum), (length, length))
                    decision = generic.choose(responder_state)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(system.choose_call(responder), decision.call)

            splinter = replace(
                context("1D", "1H", HandProfile(16, (4, 2, 5, 2))),
                auction=(AuctionEntry(Seat.NORTH, bid("1D")), AuctionEntry(Seat.EAST, PassCall.PASS),
                         AuctionEntry(Seat.SOUTH, bid("1H")), AuctionEntry(Seat.WEST, PassCall.PASS),
                         AuctionEntry(Seat.NORTH, bid("1S")), AuctionEntry(Seat.EAST, PassCall.PASS),
                         AuctionEntry(Seat.SOUTH, bid("4C")), AuctionEntry(Seat.WEST, PassCall.PASS)),
                legal_calls=_legal_calls(bid("4C"), Seat.SOUTH, 1, Seat.NORTH),
            )
            state = _context_with_public_signals(splinter, system.modules, system.fallback)
            self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
            self.assertEqual(state.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)
            self.assertEqual(system.choose_call(splinter), bid("4S"))

    def test_one_diamond_one_heart_one_spade_scope_and_rebid_priority(self) -> None:
        base = context("1D", "1H", HandProfile(16, (5, 3, 5, 0)))
        opener = replace(
            base, auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("1S")),
                           AuctionEntry(Seat.EAST, PassCall.PASS),
                           AuctionEntry(Seat.SOUTH, bid("2C")),
                           AuctionEntry(Seat.WEST, PassCall.PASS)),
            legal_calls=_legal_calls(bid("2C"), Seat.SOUTH, 1, Seat.NORTH),
        )
        decision = self.module.choose(opener)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("2S"))

        for opening, opponent in (("1C", PassCall.PASS), ("1D", DoubleCall.DOUBLE)):
            with self.subTest(opening=opening, opponent=opponent):
                initial = context(opening, "1H", HandProfile(10, (4, 5, 2, 2)))
                responder = replace(
                    initial, auction=(*initial.auction, AuctionEntry(Seat.NORTH, bid("1S")),
                                      AuctionEntry(Seat.EAST, opponent)),
                    seat=Seat.SOUTH,
                    legal_calls=_legal_calls(bid("1S"), Seat.NORTH, 1, Seat.SOUTH),
                )
                self.assertIsNone(self.module.choose(responder))

    def test_one_diamond_one_heart_one_spade_dealer_splinter_priority(self) -> None:
        base = context("1D", "1H", HandProfile(12, (4, 5, 3, 1), (4, 5, 1, 2)))
        responder = replace(
            base, auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("1S")),
                           AuctionEntry(Seat.EAST, PassCall.PASS)),
            seat=Seat.SOUTH, legal_calls=_legal_calls(bid("1S"), Seat.NORTH, 1, Seat.SOUTH),
        )
        for call, cards, expected in (
            ("4C", "SAKQJ, HAKQJ9, D987, C2", True),
            ("2C", "SAKQJ, HAKQJ9, D987, C2", False),
            ("4C", "SAKQJ, HAKQJ9, D987, CK", False),
            ("2C", "SAKQJ, HAKQJ9, D987, CK", True),
        ):
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                condition = self.module.dealer_call_condition(responder, bid(call))
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "diamond-heart-spade.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_responder_after_three_of_opening_minor(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            generic = next(module for module in system.modules if module.module_id == "jump-to-game-in-GF")
            for opening, rebid in (("1C", "3C"), ("1D", "3D")):
                cases = (
                    ("1H", 8, (2, 6, 3, 2), "3H", (0, 6)),
                    ("1S", 8, (6, 3, 2, 2), "3S", (6, 0)),
                    ("1S", 8, (5, 4, 2, 2), "3H", (5, 4)),
                    ("1S", 8, (6, 4, 2, 1), "3S", (6, 0)),
                    ("1H", 7, (2, 6, 3, 2), "3NT", None),
                    ("1S", 7, (5, 4, 2, 2), "3NT", None),
                    ("1H", 8, (3, 5, 3, 2), "3NT", None),
                    ("1S", 8, (5, 3, 3, 2), "3NT", None),
                )
                for response, hcp, shape, expected, lengths in cases:
                    with self.subTest(system=system_name, opening=opening, response=response, hcp=hcp, shape=shape):
                        base = context(opening, response, HandProfile(hcp, shape))
                        responder = replace(
                            base,
                            auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(rebid)),
                                     AuctionEntry(Seat.EAST, PassCall.PASS)),
                            seat=Seat.SOUTH,
                            legal_calls=_legal_calls(bid(rebid), Seat.NORTH, 1, Seat.SOUTH),
                            opposite_hcp_simulation_evaluator=lambda candidates, _hcp: bid("3NT"),
                        )
                        self.assertEqual(system.choose_call(responder), bid(expected))
                        if lengths is None:
                            continue
                        opener_hand = HandProfile(
                            16, (2, 2, 2, 7) if opening == "1C" else (2, 2, 7, 2),
                        )
                        opener = replace(
                            responder,
                            hand=opener_hand,
                            auction=(*responder.auction, AuctionEntry(Seat.SOUTH, bid(expected)),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            seat=Seat.NORTH,
                            legal_calls=_legal_calls(bid(expected), Seat.SOUTH, 1, Seat.NORTH),
                            simulation_evaluator=lambda candidates: candidates[0],
                        )
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                        self.assertEqual(state.fit_states[Denomination.SPADES].partner_length.minimum, lengths[0])
                        self.assertEqual(state.fit_states[Denomination.HEARTS].partner_length.minimum, lengths[1])
                        self.assertEqual(state.partner_hcp_range, (8, 37))
                        generic_decision = generic.choose(state)
                        self.assertIsNotNone(generic_decision)
                        assert generic_decision is not None
                        self.assertEqual(system.choose_call(opener), generic_decision.call)

    def test_four_clubs_after_three_diamonds_activates_game_force(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for response, responder_shape, opener_shape in (
                ("1H", (0, 4, 1, 8), (3, 2, 6, 2)),
                ("1S", (4, 0, 1, 8), (2, 3, 6, 2)),
            ):
                for passed in (False, True):
                    with self.subTest(system=system_name, response=response, passed=passed):
                        base = context("1D", response, HandProfile(6, responder_shape))
                        prefix = (
                            (AuctionEntry(Seat.SOUTH, PassCall.PASS),
                             AuctionEntry(Seat.WEST, PassCall.PASS))
                            if passed else ()
                        )
                        base = replace(
                            base, auction=(*prefix, *base.auction),
                            dealer=Seat.SOUTH if passed else Seat.NORTH,
                        )
                        opener_hand = HandProfile(15, opener_shape)
                        self.assertEqual(system.choose_call(replace(base, hand=opener_hand)), bid("3D"))
                        seen: list[tuple[Call, ...]] = []

                        def evaluate(candidates: Sequence[Call], _hcp: tuple[int, int]) -> Call:
                            seen.append(tuple(candidates))
                            return bid("4C")

                        responder = replace(
                            base,
                            auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("3D")),
                                     AuctionEntry(Seat.EAST, PassCall.PASS)),
                            seat=Seat.SOUTH,
                            legal_calls=_legal_calls(bid("3D"), Seat.NORTH, 1, Seat.SOUTH),
                            opposite_hcp_simulation_evaluator=evaluate,
                        )
                        self.assertEqual(system.choose_call(responder), bid("4C"))
                        self.assertIn(bid("4C"), seen[0])
                        opener = replace(
                            responder,
                            hand=opener_hand,
                            auction=(*responder.auction, AuctionEntry(Seat.SOUTH, bid("4C")),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            seat=Seat.NORTH,
                            legal_calls=_legal_calls(bid("4C"), Seat.SOUTH, 1, Seat.NORTH),
                        )
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                        self.assertEqual(
                            state.fit_states[Denomination.CLUBS].public,
                            PublicFitState.FIT_ESTABLISHED,
                        )
                        self.assertEqual(system.choose_call(opener), bid("5C"))
                        responder_after_game = replace(
                            responder,
                            auction=(*opener.auction, AuctionEntry(Seat.NORTH, bid("5C")),
                                     AuctionEntry(Seat.EAST, PassCall.PASS)),
                            legal_calls=_legal_calls(bid("5C"), Seat.NORTH, 1, Seat.SOUTH),
                        )
                        self.assertEqual(system.choose_call(responder_after_game), PassCall.PASS)

    def test_four_club_game_force_is_limited_to_diamond_jump_rebid(self) -> None:
        system = load_system(ROOT / "systems" / "standard-2-1-gf.toml")
        for opening, rebid, interference in (
            ("1C", "3C", PassCall.PASS),
            ("1D", "2D", PassCall.PASS),
            ("1D", "3D", DoubleCall.DOUBLE),
        ):
            with self.subTest(opening=opening, rebid=rebid, interference=interference):
                base = context(opening, "1H", HandProfile(15, (3, 2, 6, 2)))
                opener = replace(
                    base,
                    auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(rebid)),
                             AuctionEntry(Seat.EAST, interference),
                             AuctionEntry(Seat.SOUTH, bid("4C")),
                             AuctionEntry(Seat.WEST, PassCall.PASS)),
                    legal_calls=_legal_calls(bid("4C"), Seat.SOUTH, 1, Seat.NORTH),
                )
                state = _context_with_public_signals(opener, system.modules, system.fallback)
                self.assertEqual(
                    state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                )
                self.assertNotEqual(
                    state.fit_states[Denomination.CLUBS].public,
                    PublicFitState.FIT_ESTABLISHED,
                )

    def test_limited_major_raise_allows_responder_to_invite(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for opening, response, short_shape, long_shape, opener_shape in (
                ("1C", "1H", (3, 4, 3, 3), (2, 5, 3, 3), (2, 3, 2, 6)),
                ("1C", "1S", (4, 2, 3, 4), (5, 2, 3, 3), (3, 2, 2, 6)),
                ("1D", "1H", (3, 4, 3, 3), (2, 5, 3, 3), (2, 3, 6, 2)),
                ("1D", "1S", (4, 2, 3, 4), (5, 2, 3, 3), (3, 2, 6, 2)),
                ("1H", "1S", (4, 1, 4, 4), (5, 1, 4, 3), (3, 6, 2, 2)),
            ):
                major = bid(response).denomination
                raise_call = bid("2" + major.value)
                invite = bid("3" + major.value)
                game = bid("4" + major.value)
                for passed in (False, True):
                    with self.subTest(system=system_name, opening=opening, response=response, passed=passed):
                        base = context(opening, response, HandProfile(10, short_shape))
                        initial = replace(
                            base, auction=(*base.auction, AuctionEntry(Seat.NORTH, raise_call),
                                           AuctionEntry(Seat.EAST, PassCall.PASS)),
                            seat=Seat.SOUTH,
                            legal_calls=_legal_calls(raise_call, Seat.NORTH, 1, Seat.SOUTH),
                        )
                        if passed:
                            initial = replace(
                                initial, auction=(AuctionEntry(Seat.WEST, PassCall.PASS), *initial.auction),
                                dealer=Seat.WEST,
                            )
                        state = _context_with_public_signals(initial, system.modules, system.fallback)
                        self.assertFalse(state.invitation)
                        self.assertEqual(state.fit_states[major].partner_length.minimum, 3)
                        self.assertEqual(state.fit_states[major].public, PublicFitState.FIT_UNKNOWN)
                        self.assertEqual(system.choose_call(replace(
                            initial, pass_blast_notrump_evaluator=lambda _majors, _hcp: (False, False),
                        )), bid("2NT"))

                        with_fit = replace(
                            initial, hand=HandProfile(10, long_shape),
                            pass_blast_invite_evaluator=lambda calls, _suit, _hcp: (calls[0], calls[1]),
                        )
                        self.assertEqual(system.choose_call(with_fit), invite)
                        opener = replace(
                            initial, hand=HandProfile(13, opener_shape), seat=Seat.NORTH,
                            auction=(*initial.auction, AuctionEntry(Seat.SOUTH, invite),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            legal_calls=_legal_calls(invite, Seat.SOUTH, 1, Seat.NORTH),
                        )
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertTrue(state.invitation)
                        seen: list[tuple[Call, ...]] = []

                        def evaluate(candidates: Sequence[Call]) -> Call:
                            seen.append(tuple(candidates))
                            return game

                        self.assertEqual(system.choose_call(replace(
                            opener, opposite_hcp_simulation_evaluator=lambda calls, _bounds: evaluate(calls),
                        )), game)
                        self.assertEqual(seen, [(PassCall.PASS, bid("3NT"), game)])

    def test_dealer_respects_six_spade_priority_over_three_hearts(self) -> None:
        base = context("1C", "1S", HandProfile(8, (5, 4, 2, 2)))
        responder = replace(
            base,
            auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("3C")),
                     AuctionEntry(Seat.EAST, PassCall.PASS)),
            seat=Seat.SOUTH,
            legal_calls=_legal_calls(bid("3C"), Seat.NORTH, 1, Seat.SOUTH),
        )
        condition = self.module.dealer_call_condition(responder, bid("3H"))
        self.assertTrue(condition.selects_call)
        for cards, expected in (
            ("SAKQJT, HAKQ9, D98, C76", True),
            ("SAKQJT9, HAKQ9, D98, C7", False),
        ):
            with self.subTest(cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "minor-major.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_public_signals_and_advertised_lengths(self) -> None:
        for opening, response, call, force, fit in (
            ("1C", "1H", "2H", False, None),
            ("1D", "1S", "3S", True, Denomination.SPADES),
            ("1C", "1H", "3S", True, Denomination.HEARTS),
            ("1C", "1S", "4D", True, Denomination.SPADES),
            ("1D", "1H", "2NT", True, None),
            ("1D", "1S", "3C", True, None),
            ("1C", "1H", "2D", True, None),
            ("1C", "1S", "2H", True, None),
            ("1D", "1S", "2H", False, None),
        ):
            base = context(opening, response, HandProfile(10, (3, 3, 3, 4)))
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(call)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
            )
            state = _context_with_public_signals(after, (self.module,))
            with self.subTest(opening=opening, response=response, call=call):
                self.assertEqual(state.auction_strength is AuctionStrength.GAME_FORCING, force)
                if fit is not None:
                    self.assertEqual(state.fit_states[fit].public, PublicFitState.FIT_ESTABLISHED)
                if opening == "1C" and call in ("2D", "2H") and force:
                    self.assertGreaterEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 5)
                if opening == "1D" and call == "2H":
                    self.assertGreaterEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 5)

        base = context("1C", "1H", HandProfile(10, (3, 4, 3, 3)))
        after = replace(
            base,
            auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("1NT")),
                     AuctionEntry(Seat.EAST, PassCall.PASS)),
            seat=Seat.SOUTH,
        )
        state = _context_with_public_signals(after, (self.module,))
        self.assertEqual(state.fit_states[Denomination.HEARTS].partner_length.maximum, 3)

    def test_strong_club_rebid_does_not_promise_diamonds(self) -> None:
        for response in ("1H", "1S"):
            base = context("1C", response, HandProfile(9, (3, 3, 3, 4)))
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("2D")),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
            )
            state = _context_with_public_signals(after, (self.module,))
            with self.subTest(response=response):
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertGreaterEqual(state.fit_states[Denomination.CLUBS].partner_length.minimum, 5)
                self.assertEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 0)

    def test_dealer_strong_club_rebid_and_priority(self) -> None:
        cases = (
            ("1H", "SAK9, HKQ, D98, CKQJ987", True),
            ("1H", "SAK9, HKJ, D98, CKQJ987", False),
            ("1S", "SA9, HAKQ9, D2, CKQ9876", False),
        )
        for response, cards, expected in cases:
            initial = context("1C", response, HandProfile(0, (3, 3, 3, 4)))
            condition = self.module.dealer_call_condition(initial, bid("2D"))
            self.assertTrue(condition.selects_call)
            with self.subTest(response=response, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "strong-clubs.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_minor_major_raises_and_splinters_are_game_forcing(self) -> None:
        generic = load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml")
        for opening, response, call, fit, expected in (
            ("1C", "1H", "3H", Denomination.HEARTS, "4H"),
            ("1C", "1H", "3S", Denomination.HEARTS, "4H"),
            ("1C", "1H", "4C", Denomination.HEARTS, "4H"),
            ("1C", "1H", "4D", Denomination.HEARTS, "4H"),
            ("1C", "1H", "4H", Denomination.HEARTS, "PASS"),
            ("1C", "1S", "3S", Denomination.SPADES, "4S"),
            ("1C", "1S", "4C", Denomination.SPADES, "4S"),
            ("1C", "1S", "4D", Denomination.SPADES, "4S"),
            ("1C", "1S", "4H", Denomination.SPADES, "4S"),
            ("1C", "1S", "4S", Denomination.SPADES, "PASS"),
            ("1D", "1H", "3H", Denomination.HEARTS, "4H"),
            ("1D", "1H", "3S", Denomination.HEARTS, "4H"),
            ("1D", "1H", "4C", Denomination.HEARTS, "4H"),
            ("1D", "1H", "4D", Denomination.HEARTS, "4H"),
            ("1D", "1H", "4H", Denomination.HEARTS, "PASS"),
            ("1D", "1S", "3S", Denomination.SPADES, "4S"),
            ("1D", "1S", "4C", Denomination.SPADES, "4S"),
            ("1D", "1S", "4D", Denomination.SPADES, "4S"),
            ("1D", "1S", "4H", Denomination.SPADES, "4S"),
            ("1D", "1S", "4S", Denomination.SPADES, "PASS"),
        ):
            hand = HandProfile(9, (3, 4, 3, 3) if response == "1H" else (4, 3, 3, 3))
            base = context(opening, response, hand)
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(call)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                legal_calls=_legal_calls(bid(call), Seat.NORTH, 1, Seat.SOUTH),
                seat=Seat.SOUTH,
            )
            state = _context_with_public_signals(after, (self.module, generic))
            with self.subTest(opening=opening, response=response, call=call):
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertEqual(state.fit_states[fit].public, PublicFitState.FIT_ESTABLISHED)
                decision = generic.choose(state)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

        for opening, call in (("1C", "2H"), ("1D", "2H")):
            base = context(opening, "1H", HandProfile(9, (3, 4, 3, 3)))
            after = replace(
                base,
                auction=(*base.auction, AuctionEntry(Seat.NORTH, bid(call)),
                         AuctionEntry(Seat.EAST, PassCall.PASS)),
                seat=Seat.SOUTH,
            )
            state = _context_with_public_signals(after, (self.module,))
            with self.subTest(opening=opening, call=call):
                self.assertNotEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_dutch_major_raise_auction_reaches_game(self) -> None:
        system = CompositeBiddingSystem(
            "dutch-major", "1.0.0", "Dutch major raise",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/dutch-doubleton.toml"),
                self.module,
                load_module(ROOT / "systems/modules/jump-to-game-in-GF.toml"),
            ),
            PassCall.PASS,
        )
        deal = Deal({
            Seat.NORTH: HandProfile(15, (2, 4, 1, 6)),
            Seat.EAST: HandProfile(8, (4, 2, 5, 2)),
            Seat.SOUTH: HandProfile(9, (2, 4, 3, 4)),
            Seat.WEST: HandProfile(8, (5, 3, 4, 1)),
        })
        result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"))
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1C", "PASS", "1H", "PASS", "3H", "PASS",
             "4H", "PASS", "PASS", "PASS"),
        )

    def test_diamond_heart_reverse_does_not_establish_or_cancel_game_force(self) -> None:
        base = context("1D", "1S", HandProfile(10, (3, 3, 3, 4)))
        after = replace(
            base,
            auction=(*base.auction, AuctionEntry(Seat.NORTH, bid("2H")),
                     AuctionEntry(Seat.EAST, PassCall.PASS)),
            seat=Seat.SOUTH,
        )
        standard = load_system(ROOT / "systems/standard-2-1-gf.toml")
        for strength in (
            AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
            AuctionStrength.GAME_FORCING,
        ):
            with self.subTest(strength=strength):
                state = _context_with_public_signals(
                    replace(after, auction_strength=strength), standard.modules,
                )
                self.assertEqual(state.auction_strength, strength)

    def test_reverse_boundaries_and_priorities(self) -> None:
        cases = (
            ("1C", 14, (3, 4, 1, 5), "2S"),
            ("1C", 15, (3, 4, 1, 5), "2H"),
            ("1C", 15, (3, 4, 0, 6), "2H"),
            ("1C", 16, (3, 4, 1, 5), "2H"),
            ("1C", 15, (2, 4, 2, 5), "2C"),
            ("1D", 14, (3, 4, 5, 1), "2S"),
            ("1D", 14, (3, 4, 6, 0), "2S"),
            ("1D", 15, (3, 4, 5, 1), "2H"),
            ("1D", 15, (3, 4, 6, 0), "2H"),
            ("1D", 15, (2, 4, 5, 2), "2D"),
            ("1D", 15, (2, 4, 6, 1), "3D"),
            ("1D", 16, (3, 4, 5, 1), "2H"),
            ("1D", 16, (3, 4, 6, 0), "2H"),
            ("1D", 18, (3, 4, 5, 1), "2H"),
            ("1D", 16, (0, 4, 5, 4), "2H"),
            ("1D", 16, (1, 4, 4, 4), "2C"),
            ("1D", 16, (3, 3, 6, 1), "3D"),
            ("1D", 16, (4, 4, 5, 0), "3S"),
        )
        for opening, hcp, shape, expected in cases:
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                decision = self.module.choose(context(opening, "1S", HandProfile(hcp, shape)))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_dealer_selects_reverse_boundaries(self) -> None:
        for opening, cards, expected in (
            ("1C", "SKQ9, HAK97, D2, CQJ987", True),
            ("1C", "SKQ9, HAK97, CQJ9876", True),
            ("1C", "SKQ9, HAK97, D2, CQ9876", False),
            ("1D", "SKQ9, HAK97, DQJ987, CJ", True),
            ("1D", "SKQ9, HAK97, DQJ987, C2", True),
            ("1D", "SKQ9, HAK97, DQJ9876", True),
            ("1D", "SKQ9, HAK97, DQ9876, C2", False),
        ):
            initial = context(opening, "1S", HandProfile(0, (3, 3, 3, 4)))
            condition = self.module.dealer_call_condition(initial, bid("2H"))
            self.assertTrue(condition.selects_call)
            with self.subTest(opening=opening, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "reverse.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_dealer_respects_good_minor_before_splinter(self) -> None:
        initial = context("1C", "1S", HandProfile(0, (3, 3, 3, 4)))
        for call, cards, expected in (
            ("4C", "SAKQ9, H98, D2, CAKQ987", True),
            ("4D", "SAKQ9, H98, D2, CAKQ987", False),
            ("4D", "SAKQ9, HAK, D2, CQJ9876", True),
        ):
            condition = self.module.dealer_call_condition(initial, bid(call))
            self.assertTrue(condition.selects_call)
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal north {cards}",
                )
                path = Path(directory) / "minor-rebid.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_contested_and_other_openings_do_not_activate(self) -> None:
        base = context("1C", "1H", HandProfile(13, (2, 2, 4, 5)))
        contested = list(base.auction)
        contested[1] = AuctionEntry(Seat.EAST, DoubleCall.DOUBLE)
        self.assertIsNone(self.module.choose(replace(base, auction=tuple(contested))))
        self.assertIsNone(self.module.choose(context("1H", "1S", base.hand)))
        self.assertIsNone(self.module.choose(context("1C", "1D", base.hand)))

    def test_standard_system_uses_module_and_dutch_auction_reaches_xynt(self) -> None:
        standard = load_system(ROOT / "systems/standard-2-1-gf.toml")
        self.assertEqual(str(standard.choose_call(context("1D", "1S", HandProfile(13, (2, 3, 5, 3))))), "1NT")
        for opening, hcp, shape, expected in (
            ("1C", 15, (3, 4, 1, 5), "2H"),
            ("1C", 15, (3, 4, 0, 6), "2H"),
            ("1D", 15, (3, 4, 5, 1), "2H"),
            ("1D", 15, (3, 4, 6, 0), "2H"),
            ("1D", 16, (3, 4, 5, 1), "2H"),
        ):
            with self.subTest(opening=opening, hcp=hcp, shape=shape):
                self.assertEqual(
                    str(standard.choose_call(context(opening, "1S", HandProfile(hcp, shape)))),
                    expected,
                )
        system = CompositeBiddingSystem(
            "minor-xynt", "1.0.0", "Minor and XYNT",
            (
                load_module(ROOT / "systems/modules/standard-openings.toml"),
                load_module(ROOT / "systems/modules/dutch-doubleton.toml"),
                self.module,
                load_module(ROOT / "systems/modules/XYNT.toml"),
            ),
            PassCall.PASS,
        )
        deal = PBNBoard(7, Seat.SOUTH, Vulnerability.ALL, {
            Seat.NORTH: CardHand(("AQT32", "K3", "9432", "83")),
            Seat.EAST: CardHand(("86", "Q8", "QT75", "AQ764")),
            Seat.SOUTH: CardHand(("974", "J52", "AKJ6", "KT5")),
            Seat.WEST: CardHand(("KJ5", "AT9764", "8", "J92")),
        })
        with patch("bridge_sim.model_assistant.rate_xynt_majors", return_value=(False, True)):
            result = run_auction(deal, system, load_system(ROOT / "systems/always-pass.toml"),
                                 dealer=deal.dealer, vulnerability=deal.vulnerability)
        self.assertEqual(
            tuple(str(entry.call) for entry in result.entries),
            ("1C", "PASS", "1S", "PASS", "1NT", "PASS", "2S",
             "PASS", "PASS", "PASS"),
        )


if __name__ == "__main__":
    unittest.main()
