from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.standard_test import _conditional_dealer_script
from bridge_sim.systems import (
    AuctionStrength, DecisionContext, _context_with_public_signals, load_module, load_system,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "systems/modules/responder-rebids-on-2-lower-ranking-suit.toml"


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


class ResponderRebidsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE)

    def test_suit_rebids_and_strength_boundaries(self) -> None:
        for opening, response, rebids, shape in (
            ("1D", "1H", ("2C",), (2, 6, 3, 2)),
            ("1D", "1S", ("2C",), (6, 2, 3, 2)),
            ("1H", "1S", ("2C", "2D"), (6, 2, 3, 2)),
        ):
            for rebid in rebids:
                for hcp, expected in ((8, "2H" if opening == "1H" else None), (9, "2" + response[1:]),
                                      (11, "2" + response[1:])):
                    with self.subTest(opening=opening, response=response, rebid=rebid, hcp=hcp):
                        decision = self.module.choose(context(opening, response, rebid, HandProfile(hcp, shape)))
                        self.assertEqual(None if decision is None else str(decision.call), expected)

    def test_fourth_suit_is_artificial_and_game_forcing(self) -> None:
        for opening, response, rebid, fourth in (
            ("1D", "1H", "2C", "2S"),
            ("1D", "1S", "2C", "2H"),
            ("1H", "1S", "2C", "2D"),
            ("1H", "1S", "2D", "3C"),
        ):
            for hcp, shape in ((11, (2, 4, 3, 4)), (12, (2, 4, 3, 4)),
                               (16, (1, 4, 5, 3))):
                initial = context(opening, response, rebid, HandProfile(hcp, shape))
                with self.subTest(opening=opening, response=response, rebid=rebid, hcp=hcp, shape=shape):
                    decision = self.module.choose(initial)
                    self.assertEqual(
                        None if decision is None else str(decision.call),
                        fourth if hcp >= 12 else ("3D" if opening == "1D" else "3H"),
                    )
            for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
                system = load_system(ROOT / "systems" / system_name)
                if opening == "1D":
                    system = replace(system, modules=tuple(
                        module for module in system.modules if module.module_id != "minor-rebid-responses"
                    ))
                initial = context(opening, response, rebid, HandProfile(12, (2, 4, 3, 4)))
                with self.subTest(system=system_name, opening=opening, rebid=rebid):
                    self.assertEqual(system.choose_call(initial), bid(fourth))
                    before = _context_with_public_signals(
                        replace(initial, seat=Seat.NORTH), system.modules, system.fallback,
                    )
                    opener = replace(
                        initial, seat=Seat.NORTH,
                        auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(fourth)),
                                 AuctionEntry(Seat.WEST, PassCall.PASS)),
                        legal_calls=_legal_calls(bid(fourth), Seat.SOUTH, 1, Seat.NORTH),
                    )
                    state = _context_with_public_signals(opener, system.modules, system.fallback)
                    self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                    length = state.fit_states[bid(fourth).denomination].partner_length
                    self.assertEqual(length, before.fit_states[bid(fourth).denomination].partner_length)
                    limited = next(m for m in system.modules if m.module_id == "after-partner-limited-the-hand")
                    self.assertIsNone(limited.choose(state))

    def test_fourth_suit_excludes_notrump_and_repeated_opening_suit(self) -> None:
        for opening, response, rebid in (
            ("1S", "1NT", "2D"), ("1H", "1NT", "2C"), ("1D", "1NT", "2C"),
            ("1C", "1H", "2C"), ("1D", "1S", "2D"), ("1H", "1S", "2H"),
        ):
            with self.subTest(opening=opening, response=response, rebid=rebid):
                self.assertIsNone(self.module.choose(context(opening, response, rebid, HandProfile(12, (3, 3, 3, 4)))))

    def test_invitational_raises_and_notrump_across_auction_families(self) -> None:
        systems = tuple(
            load_system(ROOT / "systems" / name)
            for name in ("standard-2-1-gf.toml", "dutch-doubleton.toml")
        )
        cases = (
            ("1D", "1H", "2C", "3D", "3C", (3, 3, 3, 4), (3, 4, 2, 4), (4, 4, 2, 3), (2, 2, 5, 4)),
            ("1D", "1S", "2C", "3D", "3C", (3, 3, 3, 4), (3, 4, 2, 4), (4, 4, 2, 3), (2, 2, 5, 4)),
            ("1D", "1NT", "2C", "3D", "3C", (3, 3, 3, 4), (3, 4, 2, 4), (4, 4, 2, 3), (2, 2, 5, 4)),
            ("1H", "1S", "2C", "3H", "3C", (3, 3, 3, 4), (4, 2, 3, 4), (4, 2, 4, 3), (2, 5, 2, 4)),
            ("1H", "1S", "2D", "3H", "3D", (3, 3, 4, 3), (4, 2, 4, 3), (4, 2, 3, 4), (2, 5, 4, 2)),
            ("1H", "1NT", "2C", "3H", "3C", (3, 3, 3, 4), (4, 2, 3, 4), (4, 2, 4, 3), (2, 5, 2, 4)),
            ("1H", "1NT", "2D", "3H", "3D", (3, 3, 4, 3), (4, 2, 4, 3), (4, 2, 3, 4), (2, 5, 4, 2)),
            ("1S", "1NT", "2C", "3S", "3C", (3, 3, 3, 4), (2, 4, 3, 4), (2, 4, 4, 3), (5, 1, 3, 4)),
            ("1S", "1NT", "2D", "3S", "3D", (3, 3, 4, 3), (2, 4, 4, 3), (2, 4, 3, 4), (5, 2, 4, 2)),
            ("1S", "1NT", "2H", "3S", "3H", (3, 4, 3, 3), (2, 4, 4, 3), (2, 3, 4, 4), (5, 4, 2, 2)),
        )
        for opening, response, rebid, raise_opening, raise_second, shape_opening, shape_second, shape_nt, opener_shape in cases:
            for hcp in (10, 11):
                for shape, call in ((shape_opening, raise_opening), (shape_second, raise_second), (shape_nt, "2NT")):
                    initial = context(opening, response, rebid, HandProfile(hcp, shape))
                    with self.subTest(opening=opening, response=response, rebid=rebid, hcp=hcp, call=call):
                        decision = self.module.choose(initial)
                        self.assertIsNotNone(decision)
                        assert decision is not None
                        self.assertEqual(str(decision.call), call)
                        for system in systems:
                            if opening == "1D":
                                system = replace(system, modules=tuple(
                                    module for module in system.modules if module.module_id != "minor-rebid-responses"
                                ))
                            self.assertEqual(system.choose_call(initial), bid(call))
                            seen: list[tuple[Call, ...]] = []

                            def evaluate(candidates: tuple[Call, ...], _hcp: tuple[int, int]) -> Call:
                                seen.append(tuple(candidates))
                                return candidates[0]

                            opener = replace(
                                initial, hand=HandProfile(14, opener_shape), seat=Seat.NORTH,
                                auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                                         AuctionEntry(Seat.WEST, PassCall.PASS)),
                                legal_calls=_legal_calls(bid(call), Seat.SOUTH, 1, Seat.NORTH),
                                opposite_hcp_simulation_evaluator=evaluate,
                            )
                            state = _context_with_public_signals(opener, system.modules, system.fallback)
                            self.assertTrue(state.invitation)
                            self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                            self.assertEqual(system.choose_call(opener), PassCall.PASS)
                            self.assertEqual(len(seen), 1)

    def test_weak_major_responder_rebids_and_validated_gaps(self) -> None:
        cases = (
            ("1S", "1NT", "2C", (2, 5, 3, 3), "2H"),
            ("1S", "1NT", "2D", (2, 5, 3, 3), "2H"),
            ("1S", "1NT", "2C", (2, 1, 7, 3), "2D"),
            ("1S", "1NT", "2D", (2, 1, 3, 7), "3C"),
            ("1S", "1NT", "2H", (1, 0, 6, 6), "3C"),
            ("1S", "1NT", "2C", (2, 3, 4, 4), "2S"),
            ("1S", "1NT", "2C", (1, 4, 5, 3), "2D"),
            ("1S", "1NT", "2D", (1, 4, 3, 5), "PASS"),
            ("1S", "1NT", "2H", (0, 3, 5, 5), "PASS"),
            ("1S", "1NT", "2H", (1, 2, 5, 5), "PASS"),
            ("1S", "1NT", "2H", (1, 3, 4, 5), "PASS"),
            ("1S", "1NT", "2H", (1, 3, 5, 4), "PASS"),
            ("1H", "1NT", "2C", (1, 1, 7, 4), "2D"),
            ("1H", "1S", "2C", (4, 0, 7, 2), "PASS"),
            ("1H", "1S", "2D", (4, 0, 3, 6), "PASS"),
            ("1H", "1S", "2D", (4, 2, 3, 4), "2H"),
        )
        systems = tuple(load_system(ROOT / "systems" / name) for name in (
            "standard-2-1-gf.toml", "dutch-doubleton.toml",
        ))
        for opening, response, rebid, shape, expected in cases:
            for hcp in (6, 9):
                initial = context(opening, response, rebid, HandProfile(hcp, shape))
                with self.subTest(opening=opening, response=response, rebid=rebid, shape=shape, hcp=hcp):
                    decision = self.module.choose(initial)
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(str(decision.call), expected)
                    for system in systems:
                        self.assertEqual(str(system.choose_call(initial)), expected)

    def test_weak_minor_fit_simulates_pass_notrump_and_minor_game(self) -> None:
        cases = (
            ("1S", "1NT", "2C", (2, 3, 2, 6), "5C"),
            ("1S", "1NT", "2D", (2, 3, 6, 2), "5D"),
            ("1H", "1NT", "2C", (2, 2, 3, 6), "5C"),
            ("1H", "1NT", "2D", (2, 2, 6, 3), "5D"),
            ("1H", "1S", "2C", (4, 1, 2, 6), "5C"),
            ("1H", "1S", "2D", (4, 1, 6, 2), "5D"),
        )
        for opening, response, rebid, shape, game in cases:
            for hcp in (6, 9):
                initial = context(opening, response, rebid, HandProfile(hcp, shape))
                candidates = (PassCall.PASS, bid("3NT"), bid(game))
                for selected in candidates:
                    seen: list[tuple[Call, ...]] = []

                    def evaluate(choices: tuple[Call, ...]) -> Call:
                        seen.append(choices)
                        return selected

                    for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
                        with self.subTest(opening=opening, response=response, rebid=rebid, hcp=hcp, selected=selected, system=system_name):
                            system = load_system(ROOT / "systems" / system_name)
                            self.assertEqual(system.choose_call(replace(initial, simulation_evaluator=evaluate)), selected)
                            self.assertEqual(seen.pop(), candidates)

        initial = context("1S", "1NT", "2C", HandProfile(8, (1, 5, 1, 6)))
        decision = self.module.choose(initial)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("2H"))

    def test_heart_fit_simulates_standing_contract_and_game(self) -> None:
        initial = context("1S", "1NT", "2H", HandProfile(9, (1, 5, 4, 3)))
        for expected in (PassCall.PASS, bid("4H")):
            seen: list[tuple[Call, ...]] = []

            def evaluate(candidates: tuple[Call, ...]) -> Call:
                seen.append(candidates)
                return expected

            for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
                with self.subTest(system=system_name, expected=expected):
                    system = load_system(ROOT / "systems" / system_name)
                    self.assertEqual(system.choose_call(replace(initial, simulation_evaluator=evaluate)), expected)
                    self.assertEqual(seen.pop(), (PassCall.PASS, bid("4H")))
        with self.assertRaisesRegex(RuntimeError, "requires a simulation evaluator"):
            self.module.choose(initial)

    def test_opener_simulates_after_weak_heart_rebid(self) -> None:
        initial = context("1S", "1NT", "2D", HandProfile(11, (5, 4, 4, 0)))
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules if module.module_id != "pass-blast-invite"
            ))
            seen: list[tuple[tuple[Call, ...], tuple[int, int]]] = []

            def evaluate(candidates: tuple[Call, ...], hcp: tuple[int, int]) -> Call:
                seen.append((candidates, hcp))
                return bid("4H")

            opener = replace(
                initial, seat=Seat.NORTH,
                auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid("2H")),
                         AuctionEntry(Seat.WEST, PassCall.PASS)),
                legal_calls=_legal_calls(bid("2H"), Seat.SOUTH, 1, Seat.NORTH),
                opposite_hcp_simulation_evaluator=evaluate,
            )
            with self.subTest(system=system_name):
                self.assertEqual(system.choose_call(opener), bid("3H"))
                self.assertEqual(seen, [((PassCall.PASS, bid("3NT"), bid("4H")), (6, 9))])

    def test_weak_major_continuations_cover_all_shapes(self) -> None:
        for opening, response, rebid in (
            ("1S", "1NT", "2C"), ("1S", "1NT", "2D"), ("1S", "1NT", "2H"),
            ("1H", "1NT", "2C"), ("1H", "1NT", "2D"),
            ("1H", "1S", "2C"), ("1H", "1S", "2D"),
        ):
            for spades in range(14):
                for hearts in range(14 - spades):
                    for diamonds in range(14 - spades - hearts):
                        shape = (spades, hearts, diamonds, 13 - spades - hearts - diamonds)
                        initial = replace(
                            context(opening, response, rebid, HandProfile(8, shape)),
                            simulation_evaluator=lambda candidates: candidates[0],
                        )
                        with self.subTest(opening=opening, response=response, rebid=rebid, shape=shape):
                            self.assertIsNotNone(self.module.choose(initial))

    def test_six_card_rebids_are_invitational_for_passed_and_unpassed_hands(self) -> None:
        cases = (
            ("1D", "1H", "2C", "2H", (1, 6, 3, 3), (2, 2, 5, 4)),
            ("1D", "1S", "2C", "2S", (6, 1, 3, 3), (2, 2, 5, 4)),
            ("1H", "1S", "2C", "2S", (6, 1, 3, 3), (2, 5, 2, 4)),
            ("1H", "1S", "2D", "2S", (6, 1, 3, 3), (2, 5, 4, 2)),
        )
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            system = replace(system, modules=tuple(
                module for module in system.modules
                if module.module_id not in {"pass-blast-invite", "minor-rebid-responses"}
            ))
            for opening, response, rebid, call, shape, opener_shape in cases:
                for passed in (False, True):
                    initial = context(opening, response, rebid, HandProfile(9, shape))
                    if passed:
                        initial = replace(
                            initial,
                            auction=(AuctionEntry(Seat.SOUTH, PassCall.PASS),
                                     AuctionEntry(Seat.WEST, PassCall.PASS), *initial.auction),
                            dealer=Seat.SOUTH,
                        )
                    with self.subTest(system=system_name, opening=opening, rebid=rebid, passed=passed):
                        self.assertEqual(system.choose_call(initial), bid(call))
                        seen: list[tuple[Call, ...]] = []

                        def evaluate(candidates: tuple[Call, ...], _hcp: tuple[int, int]) -> Call:
                            seen.append(tuple(candidates))
                            return candidates[0]

                        opener = replace(
                            initial, hand=HandProfile(14, opener_shape), seat=Seat.NORTH,
                            auction=(*initial.auction, AuctionEntry(Seat.SOUTH, bid(call)),
                                     AuctionEntry(Seat.WEST, PassCall.PASS)),
                            legal_calls=_legal_calls(bid(call), Seat.SOUTH, 1, Seat.NORTH),
                            opposite_hcp_simulation_evaluator=evaluate,
                        )
                        self.assertTrue(_context_with_public_signals(opener, system.modules, system.fallback).invitation)
                        self.assertEqual(system.choose_call(opener), PassCall.PASS)
                        self.assertEqual(len(seen), 1)

    def test_dealer_conditions_respect_raise_priorities(self) -> None:
        initial = context("1D", "1NT", "2C", HandProfile(10, (4, 4, 2, 3)))
        cases = (
            ("3D", "SQJ, HKJ, DA32, CT98765", True),
            ("3C", "SQJ, HKJ, DA32, CT98765", False),
            ("3C", "SKQJ, HKJ, D32, CT98765", True),
            ("2NT", "SKQJ, HKJ, D32, CT98765", False),
            ("2NT", "SKQJ9, HKJ95, D32, CT98", True),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "responder.dealer"
            for call, cards, accepted in cases:
                with self.subTest(call=call, cards=cards):
                    condition = self.module.dealer_call_condition(initial, bid(call))
                    script = _conditional_dealer_script(
                        Seat.NORTH, Vulnerability.NONE, condition.expressions,
                    ).replace("generate 100000000", "generate 1000").replace(
                        "vulnerable none", f"vulnerable none\npredeal south {cards}",
                    )
                    path.write_text(script, encoding="utf-8")
                    if accepted:
                        self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                    else:
                        with self.assertRaises(NoDealsGeneratedError):
                            tuple(DealerProvider().generate(path, seed=3))

    def test_dealer_conditions_respect_weak_fit_simulation(self) -> None:
        initial = context("1S", "1NT", "2C", HandProfile(8, (2, 2, 3, 6)))
        rule = next(rule for rule in self.module.rules if rule.rule_id == "weak-club-fit-after-spade-notrump")
        legacy = replace(rule, dealer_constraint_from_when=False)
        self.assertEqual(legacy.dealer_call_condition(initial, bid("3NT")).expressions, ())
        self.assertEqual(legacy.dealer_call_condition(initial, bid("2S")).expressions, ())
        for call, cards, accepted in (
            ("3NT", "SQJ, HKJ, D987, CT98765", True),
            ("3NT", "SQJ, HKJ, D9876, CT9876", False),
            ("2S", "SQJ, HKJ, D987, CT98765", False),
            ("2S", "SQJ, HKJ, D9876, CT9876", True),
        ):
            condition = self.module.dealer_call_condition(initial, bid(call))
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal south {cards}",
            )
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "weak-fit.dealer"
                path.write_text(script, encoding="utf-8")
                if accepted:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_short_suit_notrump_higher_rebid_and_interference_do_not_match(self) -> None:
        for opening, response, rebid, shape in (
            ("1C", "1S", "2H", (6, 2, 3, 2)),
            ("1D", "1S", "3D", (6, 2, 3, 2)),
        ):
            with self.subTest(opening=opening, response=response, rebid=rebid):
                self.assertIsNone(self.module.choose(context(opening, response, rebid, HandProfile(10, shape))))
        for opening, response, rebid in (
            ("1C", "1D", "2C"), ("1C", "1H", "2C"), ("1D", "1S", "2D"), ("1H", "1S", "2H"),
        ):
            for hcp in (9, 10, 11, 12):
                with self.subTest(opening=opening, response=response, rebid=rebid, hcp=hcp):
                    self.assertIsNone(self.module.choose(context(opening, response, rebid, HandProfile(hcp, (6, 2, 3, 2)))))
        initial = context("1H", "1S", "2D", HandProfile(10, (6, 2, 3, 2)))
        contested = replace(
            initial,
            auction=(*initial.auction[:1], AuctionEntry(Seat.EAST, DoubleCall.DOUBLE), *initial.auction[2:]),
        )
        self.assertIsNone(self.module.choose(contested))
        passed = replace(
            initial,
            auction=(AuctionEntry(Seat.SOUTH, PassCall.PASS), AuctionEntry(Seat.WEST, PassCall.PASS), *initial.auction),
            dealer=Seat.SOUTH,
        )
        decision = self.module.choose(passed)
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.call, bid("2S"))

    def test_both_systems_preserve_specialized_priority(self) -> None:
        for system_name in ("standard-2-1-gf.toml", "dutch-doubleton.toml"):
            system = load_system(ROOT / "systems" / system_name)
            for initial, expected in (
                (context("1H", "1S", "2D", HandProfile(10, (6, 2, 3, 2))), "2S"),
                (context("1C", "1S", "2C", HandProfile(10, (6, 4, 1, 2))), "2H"),
            ):
                with self.subTest(system=system_name, auction=initial.auction):
                    self.assertEqual(system.choose_call(initial), bid(expected))


if __name__ == "__main__":
    unittest.main()
