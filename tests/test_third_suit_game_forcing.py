import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Denomination, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength,
    CompositeBiddingSystem,
    DecisionContext,
    RuleCondition,
    _context_with_public_signals,
    _parse_suit_length_comparisons,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "systems/modules"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(opening: str, response: str, rebid: str, hand: HandProfile) -> DecisionContext:
    return DecisionContext(
        hand=hand,
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)), AuctionEntry(Seat.EAST, PassCall.PASS),
            AuctionEntry(Seat.SOUTH, bid(response)), AuctionEntry(Seat.WEST, PassCall.PASS),
            AuctionEntry(Seat.NORTH, bid(rebid)), AuctionEntry(Seat.EAST, PassCall.PASS),
        ),
        legal_calls=_legal_calls(bid(rebid), Seat.NORTH, 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class ThirdSuitGameForcingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULES / "third-suit-game-forcing.toml")
        cls.invitation = load_module(MODULES / "respond-to-invitational-only.toml")
        cls.game_force = load_module(MODULES / "jump-to-game-in-GF.toml")
        cls.system = CompositeBiddingSystem(
            "test", "1.0.0", "test",
            (cls.module, cls.invitation, cls.game_force), PassCall.PASS,
        )

    def test_priority_and_hcp_boundaries(self) -> None:
        cases = (
            ("1C", "1S", "2C", 8, (5, 4, 2, 2), "2H"),
            ("1C", "1S", "2C", 11, (6, 4, 1, 2), "2H"),
            ("1C", "1S", "2C", 7, (5, 4, 2, 2), "PASS"),
            ("1C", "1S", "2C", 8, (5, 3, 3, 2), "PASS"),
            ("1C", "1S", "2C", 12, (5, 4, 2, 2), "2D"),
            ("1C", "1H", "2C", 12, (4, 5, 2, 2), "2S"),
            ("1C", "1H", "2C", 12, (4, 4, 3, 2), "2D"),
            ("1C", "1H", "2C", 11, (4, 5, 2, 2), "3C"),
        )
        for opening, response, rebid, hcp, shape, expected in cases:
            with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                decision = self.module.choose(context(opening, response, rebid, HandProfile(hcp, shape)))
                self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_all_auction_families(self) -> None:
        for opening, response, rebid, six_shape, raise_shape, no_support, third in (
            ("1C", "1D", "2C", (2, 2, 6, 3), (4, 4, 3, 2), (4, 4, 4, 1), "2H"),
            ("1C", "1H", "2C", (2, 6, 3, 2), (4, 4, 3, 2), (4, 4, 4, 1), "2D"),
            ("1C", "1S", "2C", (6, 2, 3, 2), (4, 4, 3, 2), (4, 4, 4, 1), "2D"),
            ("1D", "1H", "2D", (2, 6, 3, 2), (4, 4, 2, 3), (4, 4, 1, 4), "2S"),
            ("1D", "1S", "2D", (6, 2, 3, 2), (4, 4, 2, 3), (4, 4, 1, 4), "2H"),
        ):
            for hcp, shape, expected in (
                (9, six_shape, "2" + response[1:]),
                (11, six_shape, "2" + response[1:]),
                (9, raise_shape, "3" + opening[1:]),
                (11, no_support, "2NT"),
                (12, raise_shape, third),
                (0, raise_shape, "PASS"),
                (8, raise_shape, "PASS"),
            ):
                with self.subTest(opening=opening, response=response, hcp=hcp, shape=shape):
                    initial = context(opening, response, rebid, HandProfile(hcp, shape))
                    decision = self.module.choose(initial)
                    self.assertEqual(None if decision is None else str(decision.call), expected)
                    if expected != "PASS":
                        opener = replace(
                            initial, seat=Seat.NORTH,
                            auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(expected)),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            legal_calls=_legal_calls(bid(expected), Seat.SOUTH, 1, Seat.NORTH),
                        )
                        state = _context_with_public_signals(opener, self.system.modules, self.system.fallback)
                        self.assertEqual(state.invitation, hcp < 12)
                        self.assertEqual(
                            state.auction_strength,
                            AuctionStrength.GAME_FORCING if hcp >= 12 else AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                        )

    def test_unrelated_or_contested_auctions_do_not_match(self) -> None:
        for opening, response, rebid in (
            ("1C", "1H", "2D"),
            ("1C", "1NT", "2C"), ("1D", "1S", "3D"),
        ):
            with self.subTest(opening=opening, response=response, rebid=rebid):
                self.assertIsNone(self.module.choose(context(opening, response, rebid, HandProfile(10, (2, 6, 3, 2)))))
        initial = context("1C", "1S", "2C", HandProfile(10, (5, 4, 2, 2)))
        contested = replace(initial, auction=(
            *initial.auction[:1], AuctionEntry(Seat.EAST, bid("1D")), *initial.auction[2:],
        ))
        self.assertIsNone(self.module.choose(contested))
        passed = replace(initial, auction=(AuctionEntry(Seat.WEST, PassCall.PASS), *initial.auction), dealer=Seat.WEST)
        decision = self.module.choose(passed)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("2H"))

    def test_one_diamond_clubs_responder_priorities(self) -> None:
        for major in ("H", "S"):
            def shape(major_length: int, other_length: int, diamonds: int, clubs: int) -> tuple[int, int, int, int]:
                return ((other_length, major_length, diamonds, clubs) if major == "H"
                        else (major_length, other_length, diamonds, clubs))

            cases = (
                (9, shape(6, 1, 3, 3), "2" + major),
                (11, shape(6, 0, 3, 4), "2" + major),
                (8, shape(6, 1, 3, 3), "2D"),
                (6, shape(5, 3, 2, 3), "2D"),
                (9, shape(5, 2, 2, 4), "PASS"),
                (6, shape(6, 4, 1, 2), "2D"),
                (8, shape(8, 4, 0, 1), "2D"),
                (10, shape(5, 1, 3, 4), "3D"),
                (11, shape(5, 2, 2, 4), "3C"),
                (10, shape(5, 3, 2, 3), "2NT"),
                (12, shape(6, 0, 3, 4), "2S" if major == "H" else "2H"),
            )
            for hcp, hand_shape, expected in cases:
                with self.subTest(major=major, hcp=hcp, shape=hand_shape):
                    initial = context("1D", "1" + major, "2C", HandProfile(hcp, hand_shape))
                    decision = self.module.choose(initial)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), expected)
                    for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
                        system = load_system(ROOT / "systems" / system_name)
                        system = replace(system, modules=tuple(
                            module for module in system.modules if module.module_id != "minor-rebid-responses"
                        ))
                        self.assertEqual(system.choose_call(initial), decision.call)

    def test_one_diamond_clubs_invitations_use_simulation(self) -> None:
        cases = (
            ("H", 9, (1, 6, 3, 3), "2H", (2, 2, 5, 4), ("PASS", "3NT", "4H")),
            ("S", 9, (6, 1, 3, 3), "2S", (2, 2, 5, 4), ("PASS", "3NT", "4S")),
            ("H", 10, (1, 5, 3, 4), "3D", (2, 2, 5, 4), ("PASS", "3NT", "5D")),
            ("S", 11, (5, 2, 2, 4), "3C", (2, 2, 5, 4), ("PASS", "3NT", "5C")),
            ("H", 10, (3, 5, 2, 3), "2NT", (2, 2, 5, 4), ("PASS", "3NT")),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules
                if module.module_id not in {"pass-blast-invite", "minor-rebid-responses"}
            ))
            for major, hcp, hand_shape, call, opener_shape, expected in cases:
                for passed in (False, True):
                    with self.subTest(system=system_name, major=major, call=call, passed=passed):
                        initial = context("1D", "1" + major, "2C", HandProfile(hcp, hand_shape))
                        if passed:
                            initial = replace(
                                initial, auction=(AuctionEntry(Seat.SOUTH, PassCall.PASS),
                                                  AuctionEntry(Seat.WEST, PassCall.PASS), *initial.auction),
                                dealer=Seat.SOUTH,
                            )
                        self.assertEqual(system.choose_call(initial), bid(call))
                        seen: list[tuple[str, ...]] = []

                        def evaluate(candidates: Sequence[Call], _hcp: tuple[int, int]) -> Call:
                            seen.append(tuple(str(candidate) for candidate in candidates))
                            return candidates[-1]

                        opener = replace(
                            initial, hand=HandProfile(16, opener_shape), seat=Seat.NORTH,
                            auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            legal_calls=_legal_calls(bid(call), Seat.SOUTH, 1, Seat.NORTH),
                            opposite_hcp_simulation_evaluator=evaluate,
                        )
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertTrue(state.invitation)
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                        self.assertEqual(str(system.choose_call(opener)), expected[-1])
                        self.assertEqual(seen, [expected])

    def test_weak_diamond_preference_uses_limited_hand_simulation(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules
                if module.module_id not in {"pass-blast-invite", "minor-rebid-responses"}
            ))
            for major, shape in (("H", (2, 5, 3, 3)), ("S", (5, 2, 3, 3))):
                initial = context("1D", "1" + major, "2C", HandProfile(8, shape))
                self.assertEqual(system.choose_call(initial), bid("2D"))
                for passed in (False, True):
                    if passed:
                        initial = replace(
                            initial,
                            auction=(AuctionEntry(Seat.SOUTH, PassCall.PASS),
                                     AuctionEntry(Seat.WEST, PassCall.PASS), *initial.auction),
                            dealer=Seat.SOUTH,
                        )
                    seen: list[tuple[tuple[Call, ...], tuple[int, int]]] = []

                    def evaluate(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
                        seen.append((tuple(candidates), hcp))
                        return PassCall.PASS

                    opener = replace(
                        initial, hand=HandProfile(14, (2, 2, 5, 4)), seat=Seat.NORTH,
                        auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid("2D")),
                                 AuctionEntry(Seat.WEST, PassCall.PASS)),
                        legal_calls=_legal_calls(bid("2D"), Seat.SOUTH, 1, Seat.NORTH),
                        opposite_hcp_simulation_evaluator=evaluate,
                    )
                    with self.subTest(system=system_name, major=major, passed=passed):
                        state = _context_with_public_signals(opener, system.modules, system.fallback)
                        self.assertFalse(state.invitation)
                        self.assertEqual(system.choose_call(opener), PassCall.PASS)
                        self.assertEqual(len(seen), 1)
                        self.assertEqual(seen[0][1], (6, 9))
                        self.assertIn(bid("3NT"), seen[0][0])

    def test_one_diamond_clubs_game_force_rebids_and_handoff(self) -> None:
        cases = (
            ("H", (1, 2, 5, 5), "3C"),
            ("H", (0, 3, 5, 5), "3C"),
            ("H", (1, 3, 5, 4), "3H"),
            ("H", (2, 1, 6, 4), "3D"),
            ("H", (2, 2, 5, 4), "2NT"),
            ("S", (1, 2, 5, 5), "3C"),
            ("S", (3, 0, 5, 5), "3C"),
            ("S", (3, 1, 5, 4), "3S"),
            ("S", (2, 2, 5, 4), "2S"),
            ("S", (2, 1, 6, 4), "2S"),
            ("S", (1, 2, 6, 4), "3D"),
            ("S", (1, 3, 5, 4), "2NT"),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules if module.module_id != "minor-rebid-responses"
            ))
            generic = next(module for module in system.modules if module.module_id == "jump-to-game-in-GF")
            for major, hand_shape, call in cases:
                with self.subTest(system=system_name, major=major, shape=hand_shape):
                    response_shape = (2, 5, 4, 2) if major == "H" else (5, 2, 4, 2)
                    initial = context("1D", "1" + major, "2C", HandProfile(12, response_shape))
                    rebid_context = replace(
                        initial, auction=initial.auction[:4], hand=HandProfile(16, hand_shape),
                        seat=Seat.NORTH,
                        legal_calls=_legal_calls(bid("1" + major), Seat.SOUTH, 1, Seat.NORTH),
                    )
                    self.assertEqual(system.choose_call(rebid_context), bid("2C"))
                    artificial = bid("2S" if major == "H" else "2H")
                    self.assertEqual(system.choose_call(initial), artificial)
                    opener = replace(
                        initial, hand=HandProfile(16, hand_shape), seat=Seat.NORTH,
                        auction=(*initial.auction, AuctionEntry(Seat.SOUTH, artificial),
                                 AuctionEntry(Seat.WEST, PassCall.PASS)),
                        legal_calls=_legal_calls(artificial, Seat.SOUTH, 1, Seat.NORTH),
                    )
                    state = _context_with_public_signals(opener, system.modules, system.fallback)
                    self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                    self.assertEqual(state.fit_states[artificial.denomination].partner_length.minimum, 0)
                    self.assertEqual(system.choose_call(opener), bid(call))
                    responder = replace(
                        initial,
                        auction=(*opener.auction, AuctionEntry(Seat.NORTH, bid(call)),
                                 AuctionEntry(Seat.EAST, PassCall.PASS)),
                        legal_calls=_legal_calls(bid(call), Seat.NORTH, 1, Seat.SOUTH),
                        simulation_evaluator=lambda candidates: candidates[-1],
                    )
                    state = _context_with_public_signals(responder, system.modules, system.fallback)
                    decision = generic.choose(state)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(system.choose_call(responder), decision.call)

    def test_one_diamond_clubs_dealer_suit_difference(self) -> None:
        initial = context("1D", "1H", "2C", HandProfile(8, (3, 5, 2, 3)))
        for call, cards, expected in (
            ("2D", "SKQJ, H98765, D98, CJ98", True),
            ("PASS", "SKQJ, H98765, D98, CJ98", False),
            ("2D", "SKQ, H98765, D98, CJ987", False),
            ("PASS", "SKQ, H98765, D98, CJ987", True),
        ):
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                observed = PassCall.PASS if call == "PASS" else bid(call)
                condition = self.module.dealer_call_condition(initial, observed)
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "diamond-clubs.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_suit_comparison_offset_and_unadjusted_threshold(self) -> None:
        comparison = {
            "suit": "diamonds", "comparison": ">=", "other_suit": "clubs",
            "other_offset": 1, "other_min_length": 3,
        }
        condition = RuleCondition(suit_length_comparisons=_parse_suit_length_comparisons([comparison], 0))
        for hand_shape, expected in (
            ((3, 5, 3, 2), True),
            ((2, 5, 3, 3), False),
            ((1, 5, 4, 3), True),
        ):
            with self.subTest(shape=hand_shape):
                initial = context("1D", "1H", "2C", HandProfile(8, hand_shape))
                self.assertEqual(condition.matches(initial), expected)
        expression = condition.dealer_expression(Seat.SOUTH)
        self.assertIsNotNone(expression)
        assert expression is not None
        self.assertIn("clubs(south) + 1", expression)
        self.assertIn("clubs(south) < 3", expression)
        for invalid in (-14, 14, True, 1.5, "1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _parse_suit_length_comparisons([{**comparison, "other_offset": invalid}], 0)

    def test_dealer_respects_invitation_priority(self) -> None:
        initial = context("1C", "1S", "2C", HandProfile(11, (6, 4, 2, 1)))
        for call, cards, expected in (
            (bid("2H"), "SAKQJT9, HJ987, D32, C2", True),
            (bid("2S"), "SAKQJT9, HJ987, D32, C2", False),
            (bid("2S"), "SAKQJT9, HJ98, D32, C32", True),
            (PassCall.PASS, "SAKJT9, H9876, D32, C32", False),
            (PassCall.PASS, "SAKJT98, H987, D32, C32", True),
        ):
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                condition = self.module.dealer_call_condition(initial, call)
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "third-suit.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_invitation_and_game_force_continuations(self) -> None:
        for opening, response, rebid, hcp, shape, call, is_invitation in (
            ("1C", "1S", "2C", 8, (5, 4, 2, 2), "2H", True),
            ("1C", "1H", "2C", 12, (4, 5, 2, 2), "2S", False),
            ("1C", "1D", "2C", 10, (2, 2, 6, 3), "2D", True),
            ("1C", "1H", "2C", 10, (2, 6, 3, 2), "2H", True),
            ("1C", "1S", "2C", 10, (6, 2, 3, 2), "2S", True),
            ("1D", "1H", "2D", 10, (2, 6, 3, 2), "2H", True),
            ("1D", "1S", "2D", 10, (6, 2, 3, 2), "2S", True),
            ("1C", "1H", "2C", 10, (4, 4, 3, 2), "3C", True),
            ("1D", "1H", "2D", 10, (4, 4, 2, 3), "3D", True),
            ("1C", "1H", "2C", 10, (4, 4, 4, 1), "2NT", True),
            ("1D", "1H", "2D", 10, (4, 4, 1, 4), "2NT", True),
            ("1C", "1D", "2C", 12, (4, 4, 3, 2), "2H", False),
            ("1C", "1H", "2C", 12, (3, 4, 4, 2), "2D", False),
            ("1C", "1S", "2C", 12, (4, 3, 4, 2), "2D", False),
            ("1D", "1H", "2D", 12, (3, 4, 2, 4), "2S", False),
            ("1D", "1S", "2D", 12, (4, 3, 2, 4), "2H", False),
        ):
            with self.subTest(opening=opening, response=response, call=call):
                initial = context(opening, response, rebid, HandProfile(hcp, shape))
                self.assertEqual(self.system.choose_call(initial), bid(call))
                seen: list[tuple[Call, ...]] = []

                def evaluate(candidates: Sequence[Call]) -> Call:
                    seen.append(tuple(candidates))
                    return candidates[-1]

                opener = replace(
                    initial, hand=HandProfile(14, (2, 2, 3, 6)), seat=Seat.NORTH,
                    auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                             AuctionEntry(Seat.WEST, PassCall.PASS)),
                    legal_calls=_legal_calls(bid(call), Seat.SOUTH, 1, Seat.NORTH),
                    simulation_evaluator=evaluate,
                    opposite_hcp_simulation_evaluator=lambda candidates, _bounds: evaluate(candidates),
                )
                state = _context_with_public_signals(opener, self.system.modules, self.system.fallback)
                self.assertEqual(state.invitation, is_invitation)
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE if is_invitation else AuctionStrength.GAME_FORCING,
                )
                handler = self.invitation if is_invitation else self.game_force
                decision = handler.choose(state)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(self.system.choose_call(opener), decision.call)
                if is_invitation:
                    self.assertTrue(seen)

    def test_artificial_third_suit_does_not_show_length(self) -> None:
        for opening, response, rebid, call in (
            ("1C", "1D", "2C", "2H"), ("1C", "1H", "2C", "2D"),
            ("1C", "1S", "2C", "2D"), ("1D", "1H", "2D", "2S"),
            ("1D", "1S", "2D", "2H"),
        ):
            with self.subTest(opening=opening, response=response):
                initial = context(opening, response, rebid, HandProfile(12, (4, 4, 3, 2)))
                opener = replace(
                    initial, seat=Seat.NORTH,
                    auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                             AuctionEntry(Seat.WEST, PassCall.PASS)),
                    legal_calls=_legal_calls(bid(call), Seat.SOUTH, 1, Seat.NORTH),
                )
                state = _context_with_public_signals(opener, self.system.modules, self.system.fallback)
                self.assertEqual(state.fit_states[bid(call).denomination].partner_length.minimum, 0)

    def test_enabled_systems_route_all_invitations_and_game_forces(self) -> None:
        cases = (
            ("1C", "1D", "2C", 10, (2, 2, 6, 3), "2D", True),
            ("1C", "1D", "2C", 10, (4, 4, 3, 2), "3C", True),
            ("1C", "1D", "2C", 10, (4, 4, 4, 1), "2NT", True),
            ("1C", "1H", "2C", 10, (2, 6, 3, 2), "2H", True),
            ("1C", "1H", "2C", 10, (3, 4, 4, 2), "3C", True),
            ("1C", "1H", "2C", 10, (3, 5, 4, 1), "2NT", True),
            ("1C", "1S", "2C", 8, (5, 4, 2, 2), "2H", True),
            ("1C", "1S", "2C", 10, (6, 2, 3, 2), "2S", True),
            ("1C", "1S", "2C", 10, (4, 3, 4, 2), "3C", True),
            ("1C", "1S", "2C", 10, (5, 3, 4, 1), "2NT", True),
            ("1D", "1H", "2D", 10, (2, 6, 3, 2), "2H", True),
            ("1D", "1H", "2D", 10, (3, 4, 2, 4), "3D", True),
            ("1D", "1H", "2D", 10, (3, 5, 1, 4), "2NT", True),
            ("1D", "1S", "2D", 10, (6, 2, 3, 2), "2S", True),
            ("1D", "1S", "2D", 10, (5, 3, 2, 3), "3D", True),
            ("1D", "1S", "2D", 10, (5, 3, 1, 4), "2NT", True),
            ("1C", "1D", "2C", 12, (2, 3, 4, 4), "2H", False),
            ("1C", "1H", "2C", 12, (3, 4, 4, 2), "2D", False),
            ("1C", "1H", "2C", 12, (4, 5, 2, 2), "2S", False),
            ("1C", "1S", "2C", 12, (5, 4, 2, 2), "2D", False),
            ("1D", "1H", "2D", 12, (3, 4, 2, 4), "2S", False),
            ("1D", "1S", "2D", 12, (4, 3, 2, 4), "2H", False),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules if module.module_id != "pass-blast-invite"
            ))
            for opening, response, rebid, hcp, shape, call, is_invitation in cases:
                with self.subTest(system=system_name, opening=opening, response=response, call=call):
                    initial = context(opening, response, rebid, HandProfile(hcp, shape))
                    self.assertEqual(system.choose_call(initial), bid(call))
                    seen: list[tuple[Call, ...]] = []

                    def evaluate(candidates: Sequence[Call]) -> Call:
                        seen.append(tuple(candidates))
                        return candidates[-1]

                    opener = replace(
                        initial, hand=HandProfile(14, (2, 2, 3, 6)), seat=Seat.NORTH,
                        auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                                 AuctionEntry(Seat.WEST, PassCall.PASS)),
                        legal_calls=_legal_calls(bid(call), Seat.SOUTH, 1, Seat.NORTH),
                        simulation_evaluator=evaluate,
                        opposite_hcp_simulation_evaluator=lambda candidates, _bounds: evaluate(candidates),
                    )
                    state = _context_with_public_signals(opener, system.modules, system.fallback)
                    self.assertEqual(state.invitation, is_invitation)
                    handler = next(
                        module for module in system.modules
                        if module.module_id == (
                            "respond-to-invitational-only" if is_invitation else "jump-to-game-in-GF"
                        )
                    )
                    decision = handler.choose(state)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    seen.clear()
                    self.assertEqual(system.choose_call(opener), decision.call)
                    if is_invitation:
                        self.assertEqual(len(seen), 1)

    def test_one_club_spade_heart_invitation_includes_partscore_choices(self) -> None:
        initial = context("1C", "1S", "2C", HandProfile(9, (5, 5, 1, 2)))
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules if module.module_id != "pass-blast-invite"
            ))
            for shape, expected in (
                ((2, 2, 4, 5), ("PASS", "2S", "3C", "3NT")),
                ((3, 2, 3, 5), ("PASS", "2S", "3C", "3NT", "4S")),
                ((2, 4, 2, 5), ("PASS", "2S", "3C", "3NT", "4H")),
            ):
                for selected in expected:
                    with self.subTest(system=system_name, shape=shape, selected=selected):
                        seen: list[tuple[str, ...]] = []

                        def evaluate(candidates: Sequence[Call], bounds: tuple[int, int]) -> Call:
                            self.assertEqual(bounds, (8, 11))
                            seen.append(tuple(map(str, candidates)))
                            return PassCall.PASS if selected == "PASS" else bid(selected)

                        opener = replace(
                            initial, hand=HandProfile(12, shape), seat=Seat.NORTH,
                            auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid("2H")),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            legal_calls=_legal_calls(bid("2H"), Seat.SOUTH, 1, Seat.NORTH),
                            opposite_hcp_simulation_evaluator=evaluate,
                        )
                        self.assertEqual(str(system.choose_call(opener)), selected)
                        self.assertEqual(seen, [expected])

    def test_dutch_weaker_hands_have_defined_pass(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        for response, hand in (
            ("1D", HandProfile(7, (2, 3, 4, 4))),
            ("1H", HandProfile(8, (2, 4, 4, 3))),
            ("1S", HandProfile(8, (4, 3, 3, 3))),
        ):
            with self.subTest(response=response):
                initial = context("1C", response, "2C", hand)
                response_context = replace(
                    initial, auction=initial.auction[:2],
                    legal_calls=_legal_calls(bid("1C"), Seat.NORTH, 1, Seat.SOUTH),
                )
                self.assertEqual(system.choose_call(response_context), bid(response))
                rebid_context = replace(
                    initial, auction=initial.auction[:4], seat=Seat.NORTH,
                    hand=HandProfile(13, (2, 2, 3, 6)),
                    legal_calls=_legal_calls(bid(response), Seat.SOUTH, 1, Seat.NORTH),
                )
                self.assertEqual(system.choose_call(rebid_context), bid("2C"))
                decision = self.module.choose(initial)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, PassCall.PASS)
                self.assertEqual(system.choose_call(initial), PassCall.PASS)


if __name__ == "__main__":
    unittest.main()
