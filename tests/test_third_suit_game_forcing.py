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
    _context_with_public_signals,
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
            ("1C", "1H", "2D"), ("1D", "1H", "2C"),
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
