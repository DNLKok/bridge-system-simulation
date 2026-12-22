import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.systems import (
    AuctionStateGenerator,
    AuctionStrength,
    DecisionContext,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def response_context(opening: str, interference: str = "PASS") -> DecisionContext:
    overcall = (
        PassCall.PASS if interference == "PASS"
        else DoubleCall.DOUBLE if interference == "X"
        else bid(interference)
    )
    standing = bid(interference) if isinstance(overcall, Bid) else bid(opening)
    bidder = Seat.EAST if isinstance(overcall, Bid) else Seat.NORTH
    return DecisionContext(
        hand=HandProfile(6, (5, 5, 2, 1)),
        auction=(AuctionEntry(Seat.NORTH, bid(opening)), AuctionEntry(Seat.EAST, overcall)),
        legal_calls=_legal_calls(standing, bidder, 2 if interference == "X" else 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class RespondingToPreemptsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/responding-to-preempts.toml")
        cls.system = load_system(ROOT / "systems/dutch-doubleton.toml")

    def test_three_level_candidates_and_all_selected_strains(self) -> None:
        for opening, own_game, expected in (
            ("3C", "5C", {"PASS", "3NT", "5C", "4H", "4S"}),
            ("3D", "5D", {"PASS", "3NT", "5D", "4H", "4S"}),
            ("3H", "4H", {"PASS", "3NT", "4H", "4S"}),
            ("3S", "4S", {"PASS", "3NT", "4S", "4H"}),
        ):
            for winner in expected:
                with self.subTest(opening=opening, winner=winner):
                    seen = []

                    def evaluate(candidates):
                        seen.append({str(call) for call in candidates})
                        return PassCall.PASS if winner == "PASS" else bid(winner)

                    context = replace(response_context(opening), simulation_evaluator=evaluate)
                    result = self.module.choose(context)
                    self.assertIsNotNone(result)
                    assert result is not None
                    if winner in ("PASS", "3NT", own_game):
                        self.assertEqual(str(result.call), winner)
                    else:
                        level = 3 if bid("3" + winner[1:]).order > bid(opening).order else 4
                        self.assertEqual(str(result.call), f"{level}{winner[1:]}")
                    self.assertEqual(seen, [expected])

    def test_minor_game_maps_to_cheapest_level_and_allows_weak_actual_hand(self) -> None:
        for opening, game, response in (
            ("3C", "5D", "3D"),
            ("3D", "5C", "4C"),
            ("3H", "5D", "4D"),
            ("3S", "5C", "4C"),
        ):
            with self.subTest(opening=opening):
                def evaluate(candidates):
                    self.assertIn(bid(game), candidates)
                    return bid(game)

                context = replace(
                    response_context(opening), hand=HandProfile(6, (1, 1, 5, 6)),
                    simulation_evaluator=evaluate,
                )
                self.assertEqual(str(self.system.choose_call(context)), response)

    def test_interference_filters_illegal_games_and_maps_to_cheapest_legal_bid(self) -> None:
        for interference, winner, expected_response, expected_candidates in (
            ("3S", "4H", "4H", {"PASS", "3NT", "5C", "4H", "4S"}),
            ("4H", "4S", "4S", {"PASS", "5C", "4S"}),
            ("X", "4S", "3S", {"PASS", "3NT", "5C", "4H", "4S"}),
        ):
            with self.subTest(interference=interference):
                def evaluate(candidates):
                    self.assertEqual({str(call) for call in candidates}, expected_candidates)
                    return bid(winner)

                result = self.module.choose(replace(
                    response_context("3C", interference), simulation_evaluator=evaluate,
                ))
                assert result is not None
                self.assertEqual(str(result.call), expected_response)

    def test_four_minor_candidates_and_high_opening_passes(self) -> None:
        for opening in ("4C", "4D"):
            def evaluate(candidates):
                self.assertEqual({str(call) for call in candidates}, {"PASS", f"5{opening[1]}", "4S"})
                return bid("4S")

            context = replace(
                response_context(opening), hand=HandProfile(20, (5, 4, 2, 2)),
                simulation_evaluator=evaluate,
            )
            result = self.module.choose(context)
            assert result is not None
            self.assertEqual(str(result.call), "4S")
        for opening in ("4H", "4S", "5C", "5D"):
            for interference in ("PASS", "X"):
                with self.subTest(opening=opening, interference=interference):
                    result = self.module.choose(response_context(opening, interference))
                    assert result is not None
                    self.assertIs(result.call, PassCall.PASS)

    def test_public_promises_and_generic_game_forcing_continuation(self) -> None:
        for interference, response, suit in (
            ("PASS", "3S", Denomination.SPADES),
            ("X", "3S", Denomination.SPADES),
            ("3H", "3S", Denomination.SPADES),
            ("3S", "4D", Denomination.DIAMONDS),
            ("PASS", "3NT", None),
        ):
            with self.subTest(interference=interference, response=response):
                context = response_context("3C", interference)
                auction = (
                    *context.auction,
                    AuctionEntry(Seat.SOUTH, bid(response)),
                    AuctionEntry(Seat.WEST, PassCall.PASS),
                )
                opener = replace(
                    context, hand=HandProfile(8, (3, 2, 1, 7)),
                    auction=auction, seat=Seat.NORTH,
                    legal_calls=_legal_calls(bid(response), Seat.SOUTH, 1, Seat.NORTH),
                )
                replayed = _context_with_public_signals(opener, self.system.modules)
                self.assertIs(replayed.auction_strength, AuctionStrength.GAME_FORCING)
                assert replayed.partner_hcp_range is not None
                self.assertGreaterEqual(replayed.partner_hcp_range[0], 14)
                if suit is not None:
                    self.assertGreaterEqual(replayed.fit_states[suit].partner_length.minimum, 5)
                generator = AuctionStateGenerator(self.system.modules, fallback=self.system.fallback)
                for index, entry in enumerate(auction):
                    generator.advance(entry, replace(opener, auction=auction[:index], seat=entry.seat))
                incremental = generator.context_for(opener)
                self.assertEqual(incremental.partner_hcp_range, replayed.partner_hcp_range)
                self.assertEqual(incremental.auction_strength, replayed.auction_strength)
                if response == "3S":
                    def evaluate(candidates):
                        self.assertIn(bid("4S"), candidates)
                        return bid("4S")

                    for system in (
                        self.system,
                        load_system(ROOT / "systems/six-card-preempts.toml"),
                        load_system(ROOT / "systems/traditional-preempts.toml"),
                    ):
                        chosen = system.choose_call(replace(opener, simulation_evaluator=evaluate))
                        self.assertEqual(chosen, bid("4S"))

    def test_four_minor_major_game_shows_length_without_fourteen_hcp(self) -> None:
        for opening, response in (("4C", "4H"), ("4D", "4S")):
            with self.subTest(opening=opening):
                initial = response_context(opening)
                continuation = replace(
                    initial,
                    auction=(
                        *initial.auction,
                        AuctionEntry(Seat.SOUTH, bid(response)),
                        AuctionEntry(Seat.WEST, PassCall.PASS),
                    ),
                    seat=Seat.NORTH,
                )
                public = _context_with_public_signals(continuation, self.system.modules)
                self.assertEqual(
                    public.fit_states[bid(response).denomination].partner_length.minimum,
                    5,
                )
                self.assertIsNotNone(public.partner_hcp_range)
                assert public.partner_hcp_range is not None
                self.assertEqual(public.partner_hcp_range[0], 0)

    def test_module_does_not_repeat_the_initial_response_on_later_rounds(self) -> None:
        context = response_context("3C")
        later = replace(
            context,
            auction=(
                *context.auction,
                AuctionEntry(Seat.SOUTH, bid("3S")),
                AuctionEntry(Seat.WEST, PassCall.PASS),
            ),
            seat=Seat.NORTH,
        )
        self.assertIsNone(self.module.choose(later))

    def test_both_preempt_modules_import_responses_and_two_level_is_unchanged(self) -> None:
        for name in ("six-card-preempts", "traditional-preempts"):
            module = load_module(ROOT / f"systems/modules/{name}.toml")
            result = module.choose(response_context("4H"))
            assert result is not None
            self.assertIs(result.call, PassCall.PASS)
            self.assertIsNone(module.choose(response_context("2H")))


if __name__ == "__main__":
    unittest.main()
