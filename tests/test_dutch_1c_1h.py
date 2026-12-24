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
    DecisionContext,
    PublicFitState,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: tuple[Call, ...], hand: HandProfile) -> DecisionContext:
    seat = Seat.NORTH
    auction = []
    current_bid = None
    bidder = None
    for call in calls:
        auction.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            current_bid = call
            bidder = seat
        seat = seat.next
    return DecisionContext(
        hand=hand, auction=tuple(auction),
        legal_calls=_legal_calls(current_bid, bidder, 1, seat),
        seat=seat, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
    )


def sequence(*calls: str) -> tuple[Call, ...]:
    result: tuple[Call, ...] = (bid("1C"), PassCall.PASS, bid("1H"), PassCall.PASS)
    for call in calls:
        result += (bid(call), PassCall.PASS)
    return result


class DutchOneClubOneHeartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/dutch-doubleton.toml")
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def test_responder_bids_and_priorities(self) -> None:
        cases = (
            (8, (4, 5, 2, 2), None, "2S"),
            (9, (5, 6, 1, 1), None, "2S"),
            (10, (4, 5, 2, 2), None, "3S"),
            (11, (5, 6, 1, 1), None, "3S"),
            (12, (4, 5, 1, 3), (4, 6, 2, 0), "4D"),
            (12, (4, 5, 1, 3), (4, 5, 3, 0), "2D"),
            (12, (4, 5, 3, 1), (4, 6, 2, 0), "4C"),
            (12, (4, 5, 3, 1), (4, 3, 2, 3), "2D"),
            (12, (4, 7, 1, 1), (4, 7, 1, 0), "4D"),
            (12, (5, 6, 1, 1), (4, 7, 1, 0), "4D"),
            (12, (4, 5, 2, 2), None, "2D"),
            (9, (2, 6, 2, 3), None, "2H"),
            (11, (2, 6, 2, 3), None, "2H"),
            (8, (2, 6, 2, 3), None, "2C"),
            (8, (2, 5, 3, 3), None, "2C"),
            (9, (2, 5, 3, 3), None, "2C"),
            (10, (2, 5, 3, 3), None, "3C"),
            (11, (2, 5, 3, 3), None, "3C"),
            (8, (2, 5, 4, 2), None, "1NT"),
            (9, (2, 5, 4, 2), None, "1NT"),
            (10, (2, 5, 4, 2), None, "2NT"),
            (11, (2, 5, 4, 2), None, "2NT"),
            (12, (2, 5, 4, 2), None, "2D"),
        )
        for hcp, shape, suit_hcp, expected in cases:
            with self.subTest(hcp=hcp, shape=shape, suit_hcp=suit_hcp):
                initial = context(sequence("1S"), HandProfile(hcp, shape, suit_hcp))
                decision = self.module.choose(initial)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)
                self.assertEqual(self.system.choose_call(initial), decision.call)

    def test_invitation_signals_and_simulation(self) -> None:
        system = replace(self.system, modules=tuple(
            module for module in self.system.modules if module.module_id != "pass-blast-invite"
        ))
        for hcp, shape, call, expected_candidates, expected_call in (
            (8, (4, 5, 2, 2), "2S", ("PASS", "3NT", "4S"), "4S"),
            (10, (4, 5, 2, 2), "3S", ("PASS", "3NT", "4S"), "4S"),
            (9, (2, 6, 2, 3), "2H", ("PASS", "3NT", "4H"), "4H"),
            (10, (2, 5, 3, 3), "3C", ("PASS", "3NT", "5C"), "5C"),
            (8, (2, 5, 3, 3), "2C", ("PASS", "3NT", "5C"), "3C"),
            (10, (2, 5, 4, 2), "2NT", ("PASS", "3NT"), "3NT"),
            (9, (2, 5, 4, 2), "1NT", ("PASS", "3NT"), "3NT"),
            (8, (2, 5, 4, 2), "1NT", ("PASS", "3NT"), "3NT"),
        ):
            with self.subTest(call=call):
                self.assertEqual(
                    system.choose_call(context(sequence("1S"), HandProfile(hcp, shape))),
                    bid(call),
                )
                seen: list[tuple[str, ...]] = []

                def evaluate(candidates: Sequence[Call]) -> Call:
                    seen.append(tuple(str(candidate) for candidate in candidates))
                    return candidates[-1]

                opener_hand = HandProfile(16, (4, 2, 2, 5))
                if call == "2H":
                    opener_hand = HandProfile(16, (4, 3, 2, 4))
                opener = replace(
                    context(sequence("1S", call), opener_hand),
                    opposite_hcp_simulation_evaluator=lambda calls, _bounds: evaluate(calls),
                )
                state = _context_with_public_signals(opener, system.modules, system.fallback)
                self.assertTrue(state.invitation)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE)
                if call in ("2S", "3S"):
                    self.assertEqual(state.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)
                self.assertEqual(str(system.choose_call(opener)), expected_call)
                self.assertEqual(seen, [expected_candidates])

    def test_splinters_establish_spade_fit_and_game_force(self) -> None:
        for call in ("4C", "4D"):
            with self.subTest(call=call):
                opener = context(sequence("1S", call), HandProfile(16, (4, 2, 2, 5)))
                state = _context_with_public_signals(opener, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertEqual(state.fit_states[Denomination.SPADES].public, PublicFitState.FIT_ESTABLISHED)
                self.assertEqual(self.system.choose_call(opener), bid("4S"))

    def test_opener_rebids_after_artificial_game_force(self) -> None:
        for shape, call in (
            ((5, 1, 1, 6), "2S"),
            ((5, 3, 1, 4), "2S"),
            ((4, 3, 2, 4), "2H"),
            ((4, 0, 4, 5), "3D"),
            ((4, 1, 4, 4), "3D"),
            ((4, 1, 2, 6), "3C"),
            ((4, 2, 2, 5), "2NT"),
        ):
            with self.subTest(shape=shape):
                opener = context(sequence("1S", "2D"), HandProfile(16, shape))
                state = _context_with_public_signals(opener, self.system.modules, self.system.fallback)
                self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                self.assertEqual(state.fit_states[Denomination.DIAMONDS].partner_length.minimum, 0)
                self.assertEqual(self.system.choose_call(opener), bid(call))
                responder = replace(
                    context(sequence("1S", "2D", call), HandProfile(12, (2, 5, 4, 2))),
                    simulation_evaluator=lambda candidates: candidates[-1],
                )
                responder_state = _context_with_public_signals(
                    responder, self.system.modules, self.system.fallback,
                )
                generic = next(
                    module for module in self.system.modules
                    if module.module_id == "jump-to-game-in-GF"
                )
                decision = generic.choose(responder_state)
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(self.system.choose_call(responder), decision.call)

    def test_dealer_respects_splinter_priority_and_suit_hcp(self) -> None:
        initial = context(sequence("1S"), HandProfile(12, (4, 7, 1, 1), (4, 7, 1, 0)))
        for call, cards, expected in (
            (bid("4D"), "SAKQJ, HAKQJ987, D2, C2", True),
            (bid("4C"), "SAKQJ, HAKQJ987, D2, C2", False),
            (bid("4D"), "SAKQJ, HAKJ987, DK, C32", False),
        ):
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                condition = self.module.dealer_call_condition(initial, call)
                self.assertTrue(condition.selects_call)
                script = _conditional_dealer_script(
                    Seat.NORTH, Vulnerability.NONE, condition.expressions,
                ).replace("generate 100000000", "generate 1000").replace(
                    "vulnerable none", f"vulnerable none\npredeal south {cards}",
                )
                path = Path(directory) / "dutch-one-heart.dealer"
                path.write_text(script, encoding="utf-8")
                if expected:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))


if __name__ == "__main__":
    unittest.main()
