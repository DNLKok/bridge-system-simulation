import unittest
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError, Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Call, Denomination, HandProfile, PassCall, Seat
from bridge_sim.systems import (
    AuctionStrength, DecisionContext, PublicFitState, _context_with_public_signals,
    load_system,
)
from bridge_sim.standard_test import _conditional_dealer_script


ROOT = Path(__file__).resolve().parents[1]


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(bids: tuple[str, ...], hand: HandProfile) -> DecisionContext:
    entries = []
    seat = Seat.NORTH
    for text in bids:
        entries.append(AuctionEntry(seat, bid(text)))
        seat = seat.next
        entries.append(AuctionEntry(seat, PassCall.PASS))
        seat = seat.next
    return DecisionContext(
        hand=hand, auction=tuple(entries), seat=seat, dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
        legal_calls=_legal_calls(bid(bids[-1]), seat.next.next, 1, seat),
    )


class ReverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def test_opener_rebids_after_responder_shows_a_five_card_major(self) -> None:
        cases = (
            (("1D", "1S", "2H", "2S"), 15, (3, 4, 5, 1), "3S"),
            (("1D", "1S", "2H", "2S"), 18, (3, 4, 5, 1), "4S"),
            (("1D", "1S", "2H", "2S"), 18, (1, 5, 6, 1), "3H"),
            (("1D", "1S", "2H", "2S"), 16, (1, 4, 7, 1), "3D"),
            (("1D", "1S", "2H", "2S"), 18, (1, 4, 7, 1), "3NT"),
            (("1D", "1S", "2H", "2S"), 16, (0, 4, 5, 4), "2NT"),
            (("1D", "1S", "2H", "2S"), 18, (0, 4, 5, 4), "3C"),
            (("1D", "1S", "2H", "2S"), 16, (1, 4, 4, 4), "2NT"),
            (("1D", "1S", "2H", "2S"), 18, (1, 4, 4, 4), "3C"),
            (("1D", "1S", "2H", "2S"), 18, (2, 4, 5, 2), "3NT"),
            (("1C", "1D", "2D", "2H"), 16, (1, 3, 4, 5), "3H"),
            (("1C", "1D", "2D", "2H"), 18, (1, 3, 4, 5), "4H"),
            (("1C", "1D", "2D", "2H"), 18, (4, 1, 4, 4), "3S"),
            (("1C", "1D", "2D", "2H"), 18, (0, 2, 5, 6), "3D"),
            (("1C", "1D", "2D", "2S"), 18, (1, 4, 4, 4), "3H"),
            (("1C", "1D", "2D", "2S"), 16, (2, 1, 4, 6), "3C"),
            (("1C", "1D", "2D", "2S"), 18, (2, 1, 4, 6), "3NT"),
            (("1C", "1D", "1H", "1S", "2H", "2S"), 16, (0, 4, 4, 5), "2NT"),
            (("1C", "1D", "1H", "1S", "2H", "2S"), 18, (0, 4, 4, 5), "3D"),
            (("1C", "1D", "1H", "1S", "2H", "2S"), 18, (1, 4, 4, 4), "3D"),
        )
        for auction, hcp, shape, expected in cases:
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context(auction, HandProfile(hcp, shape))), bid(expected))

    def test_opener_rebids_in_a_game_force(self) -> None:
        module = next(module for module in self.system.modules if module.module_id == "reverses")
        cases = (
            (("1D", "1S", "2H", "2S"), 18, (3, 4, 5, 1), "3S"),
            (("1D", "1S", "2H", "2S"), 18, (1, 5, 6, 1), "3H"),
            (("1D", "1S", "2H", "2S"), 18, (1, 4, 7, 1), "3D"),
            (("1D", "1S", "2H", "2S"), 16, (0, 4, 5, 4), "3C"),
            (("1D", "1S", "2H", "2S"), 16, (1, 4, 4, 4), "3C"),
            (("1D", "1S", "2H", "2S"), 18, (2, 4, 5, 2), "2NT"),
            (("1C", "1D", "2D", "2H"), 16, (4, 1, 4, 4), "3S"),
            (("1C", "1D", "2D", "2H"), 18, (0, 2, 5, 6), "3D"),
            (("1C", "1D", "2D", "2S"), 16, (1, 4, 4, 4), "3H"),
            (("1C", "1D", "2D", "2S"), 18, (2, 1, 4, 6), "3C"),
            (("1C", "1D", "1H", "1S", "2H", "2S"), 16, (0, 4, 4, 5), "3D"),
            (("1C", "1D", "1H", "1S", "2H", "2S"), 16, (1, 4, 4, 4), "3D"),
        )
        for auction, hcp, shape, expected in cases:
            decision = module.choose(replace(
                context(auction, HandProfile(hcp, shape)),
                auction_strength=AuctionStrength.GAME_FORCING,
            ))
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(decision.call, bid(expected))

    def test_opener_major_raises_publish_the_fit(self) -> None:
        cases = (
            (("1D", "1S", "2H", "2S"), "S"),
            (("1C", "1D", "2D", "2H"), "H"),
            (("1C", "1D", "2D", "2S"), "S"),
            (("1C", "1D", "1H", "1S", "2H", "2S"), "S"),
        )
        for auction, suit in cases:
            for level in (3, 4):
                with self.subTest(auction=auction, level=level):
                    state = _context_with_public_signals(
                        context((*auction, f"{level}{suit}"), HandProfile(8, (5, 5, 2, 1))),
                        self.system.modules, self.system.fallback,
                    )
                    self.assertEqual(state.fit_states[Denomination(suit)].public, PublicFitState.FIT_ESTABLISHED)
                    if level == 3:
                        forcing_state = _context_with_public_signals(
                            replace(
                                context((*auction, f"{level}{suit}"), HandProfile(8, (5, 5, 2, 1))),
                                auction_strength=AuctionStrength.GAME_FORCING,
                            ),
                            self.system.modules, self.system.fallback,
                        )
                        self.assertGreaterEqual(forcing_state.partner_hcp_range[1], 18)
                    else:
                        self.assertGreaterEqual(state.partner_hcp_range[0], 18)

    def test_major_fit_simulation_and_public_claims(self) -> None:
        cases = (
            (("1D", "1S", "2H"), (4, 4, 3, 2), "H", 10),
            (("1C", "1D", "1H", "1S", "2H"), (3, 4, 3, 3), "H", 9),
            (("1C", "1D", "1H", "1S", "2S"), (3, 4, 3, 3), "H", 9),
        )
        for auction, shape, suit, claim in cases:
            for winning, expected in ((f"3{suit}", "2NT"), (f"4{suit}", f"3{suit}")):
                seen: list[tuple[Call, ...]] = []

                def evaluate(candidates: Sequence[Call]) -> Call:
                    seen.append(tuple(candidates))
                    return bid(winning)

                decision = replace(context(auction, HandProfile(8, shape)), simulation_evaluator=evaluate)
                with self.subTest(auction=auction, winning=winning):
                    self.assertEqual(self.system.choose_call(decision), bid(expected))
                    self.assertEqual(seen, [(bid(f"3{suit}"), bid(f"4{suit}"))])
                    if winning.startswith("4"):
                        after = context((*auction, expected), HandProfile(16, (2, 4, 5, 2)))
                        state = _context_with_public_signals(after, self.system.modules, self.system.fallback)
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                        self.assertEqual(state.partner_hcp_range, (claim, claim))
                        self.assertEqual(state.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_ESTABLISHED)

    def test_long_major_over_club_diamond_bids_game_directly(self) -> None:
        auction = ("1C", "1D", "2D")
        for suit, shape in (("H", (2, 8, 2, 1)), ("S", (8, 2, 2, 1))):
            for winning, expected in ((f"3{suit}", "2NT"), (f"4{suit}", f"4{suit}")):
                decision = replace(
                    context(auction, HandProfile(3, shape)),
                    simulation_evaluator=lambda _calls, winner=winning: bid(winner),
                )
                with self.subTest(suit=suit, winning=winning):
                    self.assertEqual(self.system.choose_call(decision), bid(expected))
                    if winning.startswith("4"):
                        state = _context_with_public_signals(
                            context((*auction, expected), HandProfile(16, (2, 2, 4, 5))),
                            self.system.modules, self.system.fallback,
                        )
                        self.assertEqual(state.fit_states[Denomination(suit)].public, PublicFitState.FIT_ESTABLISHED)
                        self.assertNotEqual(state.partner_hcp_range, (9, 9))

    def test_dealer_constraints_preserve_mapped_simulation_priorities(self) -> None:
        initial = context(("1C", "1D", "2D"), HandProfile(3, (2, 8, 1, 2)))
        module = next(module for module in self.system.modules if module.module_id == "reverses")
        mapped = next(rule for rule in module.rules if rule.rule_id == "club-diamond-heart-fit")
        pass_condition = mapped.dealer_call_condition(initial, PassCall.PASS)
        self.assertFalse(pass_condition.selects_call)
        self.assertTrue(pass_condition.expressions[0].startswith("!("))
        for call, cards, accepted in (
            ("2NT", "S98, HQJ987654, D9, C98", True),
            ("4H", "S98, HQJ987654, D9, C98", True),
            ("2S", "S98, HQJ987654, D9, C98", False),
            ("2S", "SQJ987, H987, D98, C987", True),
        ):
            condition = module.dealer_call_condition(initial, bid(call))
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal south {cards}",
            )
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "reverse.dealer"
                path.write_text(script, encoding="utf-8")
                if accepted:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

    def test_special_spade_fit_bids_game_not_three_spades(self) -> None:
        auction = ("1C", "1D", "1H", "1S", "2S")
        for winning, expected in (("3S", "2NT"), ("4S", "4S")):
            decision = replace(
                context(auction, HandProfile(6, (4, 2, 4, 3))),
                simulation_evaluator=lambda _calls: bid(winning),
            )
            with self.subTest(winning=winning):
                self.assertEqual(self.system.choose_call(decision), bid(expected))

    def test_no_fit_bids_and_combined_hcp_thresholds(self) -> None:
        cases = (
            (("1D", "1S", "2H"), 7, (5, 2, 3, 3), "2S"),
            (("1C", "1D", "2D"), 7, (3, 5, 3, 2), "2H"),
            (("1C", "1D", "2D"), 7, (5, 3, 3, 2), "2S"),
            (("1C", "1D", "2D"), 7, (5, 5, 2, 1), "2H"),
            (("1C", "1D", "2D"), 7, (6, 5, 1, 1), "2S"),
            (("1C", "1D", "2D"), 7, (5, 6, 1, 1), "2H"),
            (("1C", "1D", "1H", "1S", "2H"), 7, (5, 2, 3, 3), "2S"),
            (("1D", "1S", "2H"), 9, (4, 3, 3, 3), "2NT"),
            (("1D", "1S", "2H"), 10, (4, 3, 3, 3), "3D"),
            (("1D", "1S", "2H"), 10, (4, 3, 2, 4), "3NT"),
            (("1C", "1D", "2D"), 8, (4, 3, 3, 3), "2NT"),
            (("1C", "1D", "2D"), 9, (4, 3, 3, 3), "3C"),
            (("1C", "1D", "2D"), 9, (4, 3, 4, 2), "3D"),
            (("1C", "1D", "2D"), 9, (4, 4, 3, 2), "3NT"),
            (("1C", "1D", "1H", "1S", "2S"), 9, (3, 3, 4, 3), "3C"),
        )
        for auction, hcp, shape, expected in cases:
            with self.subTest(auction=auction, hcp=hcp, shape=shape):
                self.assertEqual(self.system.choose_call(context(auction, HandProfile(hcp, shape))), bid(expected))
                if expected in ("3C", "3D"):
                    state = _context_with_public_signals(
                        context((*auction, expected), HandProfile(16, (3, 4, 5, 1))),
                        self.system.modules, self.system.fallback,
                    )
                    self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_relay_threshold_and_fit_continuation(self) -> None:
        for auction, threshold, minor in (
            (("1D", "1S", "2H"), 18, "3D"),
            (("1C", "1D", "2D"), 19, "3C"),
            (("1C", "1D", "1H", "1S", "2H"), 19, "3C"),
            (("1C", "1D", "1H", "1S", "2S"), 19, "3C"),
        ):
            for hcp, expected in ((threshold - 1, minor), (threshold, "3NT")):
                with self.subTest(auction=auction, hcp=hcp):
                    decision = context((*auction, "2NT"), HandProfile(hcp, (2, 4, 5, 2)))
                    self.assertEqual(self.system.choose_call(decision), bid(expected))
            if auction[0] == "1D" or auction[-1] in ("2H", "2S"):
                shape = (3, 4, 3, 3) if auction[-1] == "2S" else (4, 4, 3, 2)
                responder = context((*auction, "2NT", minor), HandProfile(7, shape))
                if auction[1] == "1D" and auction[-1] == "2D":
                    continue
                self.assertEqual(self.system.choose_call(responder), bid("3H"))
                state = _context_with_public_signals(
                    context((*auction, "2NT", minor, "3H"), HandProfile(16, (2, 4, 5, 2))),
                    self.system.modules, self.system.fallback,
                )
                self.assertEqual(state.fit_states[Denomination.HEARTS].public, PublicFitState.FIT_ESTABLISHED)
                self.assertNotEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                correction = context((*auction, "2NT", "3NT"), HandProfile(7, shape))
                self.assertEqual(self.system.choose_call(correction), bid("4H"))

        spade_relay = context(
            ("1C", "1D", "1H", "1S", "2S", "2NT", "3C"),
            HandProfile(6, (4, 2, 4, 3)),
        )
        self.assertEqual(self.system.choose_call(spade_relay), bid("3S"))

    def test_diamond_relay_uses_limited_hand_simulation_without_major_fit(self) -> None:
        auction = ("1D", "1S", "2H", "2NT", "3D")
        seen: list[tuple[tuple[Call, ...], tuple[int, int]]] = []

        def evaluate(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
            seen.append((tuple(candidates), hcp))
            return bid("5D")

        responder = replace(
            context(auction, HandProfile(7, (4, 3, 3, 3))),
            opposite_hcp_simulation_evaluator=evaluate,
        )
        self.assertEqual(self.system.choose_call(responder), bid("5D"))
        self.assertEqual(seen, [((PassCall.PASS, bid("3NT"), bid("5D")), (15, 17))])

        major_fit = replace(responder, hand=HandProfile(7, (4, 4, 3, 2)))
        self.assertEqual(self.system.choose_call(major_fit), bid("3H"))
        self.assertEqual(len(seen), 1)

    def test_one_diamond_one_notrump_reverse_continuations(self) -> None:
        for rebid in ("2H", "2S"):
            auction = ("1D", "1NT", rebid)
            for hcp, shape, expected in (
                (6, (2, 3, 3, 5), "2NT"),
                (8, (2, 3, 3, 5), "2NT"),
                (9, (2, 3, 3, 5), "3D"),
                (11, (3, 3, 2, 5), "3NT"),
            ):
                with self.subTest(rebid=rebid, hcp=hcp, shape=shape):
                    decision = context(auction, HandProfile(hcp, shape))
                    self.assertEqual(self.system.choose_call(decision), bid(expected))
                    if expected == "3D":
                        state = _context_with_public_signals(
                            context((*auction, "3D"), HandProfile(16, (4, 3, 5, 1))),
                            self.system.modules, self.system.fallback,
                        )
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

            for hcp, expected in ((18, "3D"), (19, "3NT")):
                with self.subTest(rebid=rebid, opener_hcp=hcp):
                    opener = context((*auction, "2NT"), HandProfile(hcp, (4, 3, 5, 1)))
                    self.assertEqual(self.system.choose_call(opener), bid(expected))

            seen: list[tuple[tuple[Call, ...], tuple[int, int]]] = []

            def evaluate(candidates: Sequence[Call], hcp: tuple[int, int]) -> Call:
                seen.append((tuple(candidates), hcp))
                return PassCall.PASS

            responder = replace(
                context((*auction, "2NT", "3D"), HandProfile(7, (2, 3, 3, 5))),
                opposite_hcp_simulation_evaluator=evaluate,
            )
            self.assertEqual(self.system.choose_call(responder), PassCall.PASS)
            self.assertEqual(seen, [((PassCall.PASS, bid("3NT")), (16, 18))])

    def test_notrump_reverse_major_fit_priority_and_relay(self) -> None:
        for rebid, suit, shape in (
            ("2H", "H", (3, 4, 3, 3)),
            ("2S", "S", (4, 3, 3, 3)),
        ):
            auction = ("1D", "1NT", rebid)
            for winner, expected in ((f"3{suit}", "2NT"), (f"4{suit}", f"3{suit}")):
                responder = replace(
                    context(auction, HandProfile(8, shape)),
                    simulation_evaluator=lambda _calls, winner=winner: bid(winner),
                )
                with self.subTest(rebid=rebid, winner=winner):
                    self.assertEqual(self.system.choose_call(responder), bid(expected))
                    if winner.startswith("4"):
                        state = _context_with_public_signals(
                            context((*auction, expected), HandProfile(16, (4, 4, 4, 1))),
                            self.system.modules, self.system.fallback,
                        )
                        self.assertEqual(state.partner_hcp_range, (9, 9))
                        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
                        self.assertEqual(state.fit_states[Denomination(suit)].public, PublicFitState.FIT_ESTABLISHED)

            relay = context((*auction, "2NT", "3D"), HandProfile(8, shape))
            self.assertEqual(self.system.choose_call(relay), bid(f"3{suit}"))
            correction = context((*auction, "2NT", "3NT"), HandProfile(8, shape))
            self.assertEqual(self.system.choose_call(correction), bid(f"4{suit}"))

        for rebid, shape in (("2H", (8, 4, 1, 0)), ("2S", (4, 8, 1, 0))):
            auction = ("1D", "1NT", rebid)
            seen: list[tuple[Call, ...]] = []

            def evaluate(candidates: Sequence[Call]) -> Call:
                seen.append(tuple(candidates))
                return bid("3S")

            responder = replace(context(auction, HandProfile(8, shape)), simulation_evaluator=evaluate)
            self.assertEqual(self.system.choose_call(responder), bid("2NT"))
            self.assertEqual(seen.pop(), tuple(map(bid, ("3H", "4H", "3S", "4S"))))
            relay = replace(context((*auction, "2NT", "3D"), HandProfile(8, shape)), simulation_evaluator=evaluate)
            self.assertEqual(self.system.choose_call(relay), bid("3S"))
            self.assertEqual(seen.pop(), (bid("3H"), bid("3S")))

        five_spades = context(("1D", "1NT", "2H"), HandProfile(7, (5, 3, 3, 2)))
        self.assertEqual(self.system.choose_call(five_spades), bid("2S"))

    def test_both_fits_are_compared_and_recompared_after_relay(self) -> None:
        auction = ("1C", "1D", "1H", "1S", "2S")
        hand = HandProfile(7, (4, 4, 3, 2))
        seen: list[tuple[Call, ...]] = []

        def evaluate(candidates: Sequence[Call]) -> Call:
            seen.append(tuple(candidates))
            return bid("3S")

        self.assertEqual(self.system.choose_call(replace(context(auction, hand), simulation_evaluator=evaluate)), bid("2NT"))
        self.assertEqual(seen.pop(), tuple(map(bid, ("3H", "4H", "3S", "4S"))))
        self.assertEqual(
            self.system.choose_call(replace(context((*auction, "2NT", "3C"), hand), simulation_evaluator=evaluate)),
            bid("3S"),
        )
        self.assertEqual(seen.pop(), (bid("3H"), bid("3S")))

        def game_evaluate(candidates: Sequence[Call]) -> Call:
            seen.append(tuple(candidates))
            return bid("4S")

        self.assertEqual(
            self.system.choose_call(replace(context((*auction, "2NT", "3NT"), hand), simulation_evaluator=game_evaluate)),
            bid("4S"),
        )
        self.assertEqual(seen.pop(), (bid("4H"), bid("4S")))


if __name__ == "__main__":
    unittest.main()
