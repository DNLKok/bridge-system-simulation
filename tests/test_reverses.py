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
CLUB_DIAMOND = ("1C", "1D", "2D")
CLUB_HEART = ("1C", "1D", "1H", "1S", "2H")
CLUB_SPADE = ("1C", "1D", "1H", "1S", "2S")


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

    def test_club_reverse_fit_simulation_overrides_actual_hcp_but_announces_the_range(self) -> None:
        for auction, suit, shape in (
            (CLUB_DIAMOND, Denomination.HEARTS, (2, 8, 1, 2)),
            (CLUB_HEART, Denomination.HEARTS, (5, 4, 3, 1)),
            (CLUB_SPADE, Denomination.HEARTS, (3, 4, 3, 3)),
            (CLUB_SPADE, Denomination.SPADES, (4, 2, 4, 3)),
        ):
            major = f"3{suit.value}"
            game = f"4{suit.value}"
            for hcp, winner in ((7, major), (6, game)):
                with self.subTest(auction=auction, suit=suit, winner=winner):
                    seen: list[tuple[Call, ...]] = []

                    def evaluate(candidates: Sequence[Call]) -> Call:
                        seen.append(tuple(candidates))
                        return bid(winner)

                    hand = HandProfile(hcp, shape)
                    decision = replace(context(auction, hand), simulation_evaluator=evaluate)
                    expected = "2NT" if winner == major else game if auction == CLUB_DIAMOND else major
                    self.assertEqual(self.system.choose_call(decision), bid(expected))
                    self.assertEqual(seen, [(bid(major), bid(game))])
                    prefix = (*auction, expected)
                    if winner == major:
                        prefix = (*prefix, "3C", major)
                        self.assertEqual(self.system.choose_call(context(prefix[:-1], hand)), bid(major))
                    state = _context_with_public_signals(
                        context(prefix, HandProfile(16, (1, 4, 2, 6))),
                        self.system.modules, self.system.fallback,
                    )
                    self.assertEqual(
                        state.auction_strength == AuctionStrength.GAME_FORCING,
                        winner == game,
                    )
                    self.assertEqual(state.fit_states[suit].public, PublicFitState.FIT_ESTABLISHED)
                    if winner == game:
                        self.assertEqual(state.partner_hcp_range[0], 7)
                    else:
                        self.assertEqual(state.partner_hcp_range[1], 6)

    def test_club_reverse_five_card_majors_are_one_round_forcing(self) -> None:
        for auction, call, shape in (
            (CLUB_DIAMOND, "2H", (2, 7, 2, 2)),
            (CLUB_DIAMOND, "2S", (5, 3, 3, 2)),
            (CLUB_HEART, "2S", (5, 3, 3, 2)),
        ):
            with self.subTest(auction=auction, call=call):
                self.assertEqual(self.system.choose_call(context(auction, HandProfile(3, shape))), bid(call))
                state = _context_with_public_signals(
                    context((*auction, call), HandProfile(16, (1, 4, 2, 6))),
                    self.system.modules, self.system.fallback,
                )
                self.assertTrue(state.one_round_forcing)
                self.assertNotEqual(state.auction_strength, AuctionStrength.GAME_FORCING)

    def test_dealer_replays_the_announced_relay_range(self) -> None:
        module = next(module for module in self.system.modules if module.module_id == "reverses")
        responder = context(CLUB_DIAMOND, HandProfile(3, (2, 8, 1, 2)))
        opener = context((*CLUB_DIAMOND, "2NT"), HandProfile(20, (1, 1, 5, 6)))
        for decision, call, cards, accepted in (
            (responder, "2NT", "S98, HQJ987654, D9, C98", True),
            (responder, "2NT", "S98, HQJ98765, D98, C98", False),
            (responder, "2NT", "S987, H987, DQJ98, C987", True),
            (responder, "2NT", "SA87, HK87, DQJ98, C987", False),
            (opener, "3D", "SA, HA, DAKQJ9, CKQ9876", True),
            (opener, "3NT", "SA, HA, DAKQJ9, CKQ9876", False),
            (opener, "3NT", "SA, HA9, DAKQJ, CKQ9876", True),
        ):
            condition = module.dealer_call_condition(decision, bid(call))
            script = _conditional_dealer_script(
                Seat.NORTH, Vulnerability.NONE, condition.expressions,
            ).replace("generate 100000000", "generate 1000").replace(
                "vulnerable none", f"vulnerable none\npredeal {decision.seat.name.lower()} {cards}",
            )
            with self.subTest(call=call, cards=cards), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "reverse.dealer"
                path.write_text(script, encoding="utf-8")
                if accepted:
                    self.assertEqual(len(tuple(DealerProvider().generate(path, seed=3))), 1)
                else:
                    with self.assertRaises(NoDealsGeneratedError):
                        tuple(DealerProvider().generate(path, seed=3))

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
            (CLUB_DIAMOND, 6, (4, 3, 3, 3), "2NT"),
            (CLUB_DIAMOND, 7, (4, 3, 3, 3), "3C"),
            (CLUB_DIAMOND, 7, (4, 3, 4, 2), "3D"),
            (CLUB_DIAMOND, 7, (4, 4, 3, 2), "3NT"),
            (CLUB_HEART, 7, (4, 3, 4, 2), "3D"),
            (CLUB_SPADE, 6, (3, 3, 4, 3), "2NT"),
            (CLUB_SPADE, 7, (3, 3, 4, 3), "3C"),
            (CLUB_SPADE, 7, (3, 3, 5, 2), "3D"),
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

    def test_club_reverse_relay_acceptances_and_minor_signoffs(self) -> None:
        for auction, shape, expected in (
            (CLUB_DIAMOND, (1, 1, 5, 6), "3D"),
            (CLUB_DIAMOND, (1, 2, 4, 6), "3C"),
            (CLUB_DIAMOND, (1, 2, 5, 5), "3C"),
            (CLUB_HEART, (1, 4, 3, 5), "3C"),
            (CLUB_SPADE, (4, 4, 1, 4), "3C"),
        ):
            with self.subTest(auction=auction, shape=shape):
                relay = (*auction, "2NT")
                opener = HandProfile(19, shape)
                state = _context_with_public_signals(
                    context(relay, opener), self.system.modules, self.system.fallback,
                )
                self.assertEqual(state.partner_hcp_range, (0, 6))
                self.assertTrue(state.one_round_forcing)
                self.assertEqual(self.system.choose_call(context(relay, opener)), bid(expected))
                self.assertEqual(
                    self.system.choose_call(context(relay, HandProfile(20, shape))),
                    bid("3D" if expected == "3D" else "3NT"),
                )
                accepted = (*relay, expected)
                weak_clubs = HandProfile(6, (3, 3, 4, 3))
                weak_diamonds = HandProfile(6, (3, 3, 5, 2))
                self.assertIs(self.system.choose_call(context(accepted, weak_clubs)), PassCall.PASS)
                self.assertEqual(
                    self.system.choose_call(context(accepted, weak_diamonds)),
                    bid("3D") if expected == "3C" else PassCall.PASS,
                )

    def test_club_reverse_relay_break_replays_twenty_plus_and_preserves_the_fit(self) -> None:
        for auction, shape, expected in (
            (CLUB_DIAMOND, (1, 8, 2, 2), bid("4H")),
            (CLUB_DIAMOND, (3, 3, 5, 2), PassCall.PASS),
            (CLUB_HEART, (3, 4, 3, 3), bid("4H")),
            (CLUB_SPADE, (4, 3, 3, 3), bid("4S")),
        ):
            with self.subTest(auction=auction, shape=shape):
                decision = context((*auction, "2NT", "3NT"), HandProfile(6, shape))
                state = _context_with_public_signals(decision, self.system.modules, self.system.fallback)
                self.assertEqual(state.partner_hcp_range[0], 20)
                self.assertEqual(self.system.choose_call(decision), expected)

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

    def test_one_diamond_one_spade_reverse_keeps_its_own_strength_thresholds(self) -> None:
        auction = ("1D", "1S", "2H")
        fit = context(auction, HandProfile(8, (4, 4, 3, 2)))
        for winner, expected in (("3H", "2NT"), ("4H", "3H")):
            decision = replace(fit, simulation_evaluator=lambda _calls: bid(winner))
            self.assertEqual(self.system.choose_call(decision), bid(expected))
        state = _context_with_public_signals(
            context((*auction, "3H"), HandProfile(16, (2, 4, 5, 2))),
            self.system.modules, self.system.fallback,
        )
        self.assertEqual(state.partner_hcp_range, (10, 10))
        self.assertEqual(state.auction_strength, AuctionStrength.GAME_FORCING)
        for hcp, expected in ((17, "3D"), (18, "3NT")):
            opener = context((*auction, "2NT"), HandProfile(hcp, (2, 4, 5, 2)))
            self.assertEqual(self.system.choose_call(opener), bid(expected))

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

    def test_both_fits_are_compared_and_recompared_after_the_relay(self) -> None:
        auction = CLUB_SPADE
        hand = HandProfile(7, (5, 4, 3, 1))
        for prefix, candidates, winner, expected in (
            (auction, ("3H", "4H", "3S", "4S"), "3S", "2NT"),
            ((*auction, "2NT", "3C"), ("3H", "3S"), "3S", "3S"),
            ((*auction, "2NT", "3NT"), ("4H", "4S"), "4S", "4S"),
        ):
            with self.subTest(prefix=prefix):
                seen: list[tuple[Call, ...]] = []

                def evaluate(calls: Sequence[Call]) -> Call:
                    seen.append(tuple(calls))
                    return bid(winner)

                decision = replace(context(prefix, hand), simulation_evaluator=evaluate)
                self.assertEqual(self.system.choose_call(decision), bid(expected))
                self.assertEqual(seen, [tuple(map(bid, candidates))])


if __name__ == "__main__":
    unittest.main()
