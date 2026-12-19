import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from bridge_sim.auction import _legal_calls, run_auction
from bridge_sim.deals import NoDealsGeneratedError, Vulnerability, parse_pbn
from bridge_sim.model import AuctionEntry, Bid, Denomination, DoubleCall, HandProfile, PassCall, Seat
from bridge_sim.model_assistant import CallRating, rate_pass_blast_invite, run_model_assistant
from bridge_sim.systems import (
    AuctionStrength,
    BiddingModule,
    BiddingRule,
    CompositeBiddingSystem,
    DecisionContext,
    PrivateFitState,
    PublicFitState,
    RuleCondition,
    SuitFitAssessment,
    SuitLengthRange,
    _context_with_public_signals,
    load_module,
    load_system,
)


ROOT = Path(__file__).resolve().parents[1]
H = Denomination.HEARTS
S = Denomination.SPADES
P = PassCall.PASS


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def context(calls: tuple, shape: tuple[int, int, int, int] = (3, 3, 3, 4)) -> DecisionContext:
    seat = Seat.NORTH
    entries = []
    current_bid = None
    bidder = None
    multiplier = 1
    for call in calls:
        entries.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            current_bid, bidder, multiplier = call, seat, 1
        elif call is DoubleCall.DOUBLE:
            multiplier = 2
        seat = seat.next
    return DecisionContext(
        hand=HandProfile(10, shape), auction=tuple(entries),
        legal_calls=_legal_calls(current_bid, bidder, multiplier, seat),
        seat=seat, dealer=Seat.NORTH, vulnerability=Vulnerability.NONE,
    )


class PassBlastInviteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(ROOT / "systems/modules/pass-blast-invite.toml")
        cls.openings = load_module(ROOT / "systems/modules/standard-openings.toml")

    def test_outcomes_and_standing_partscore(self) -> None:
        for opening, expected_partscore in (("1H", bid("2H")), ("2H", P)):
            initial = context((bid(opening), P))
            fits = dict(initial.fit_states)
            fits[H] = SuitFitAssessment(
                private=PrivateFitState.FIT, partner_length=SuitLengthRange(5, 6),
            )
            for minimum, maximum, expected in (
                (bid("4H"), bid("4H"), bid("4H")),
                (bid("4H"), expected_partscore, bid("4H")),
                (expected_partscore, expected_partscore, expected_partscore),
                (expected_partscore, bid("4H"), bid("3H")),
            ):
                seen = []

                def evaluate(candidates, major, hcp):
                    seen.append((candidates, major, hcp))
                    return minimum, maximum

                with self.subTest(opening=opening, minimum=minimum, maximum=maximum):
                    decision = self.module.choose(replace(
                        initial, fit_states=fits, partner_hcp_range=(12, 15),
                        pass_blast_invite_evaluator=evaluate,
                    ))
                    self.assertIsNotNone(decision)
                    assert decision is not None
                    self.assertEqual(decision.call, expected)
                    self.assertEqual(seen, [((expected_partscore, bid("4H")), H, (12, 15))])

    def test_major_choice_and_eligibility(self) -> None:
        initial = context((bid("1D"), P), (4, 4, 3, 2))
        fits = dict(initial.fit_states)
        fits[H] = SuitFitAssessment(private=PrivateFitState.FIT, partner_length=SuitLengthRange(4, 6))
        fits[S] = SuitFitAssessment(private=PrivateFitState.FIT, partner_length=SuitLengthRange(4, 6))
        seen = []

        def evaluate(candidates, major, _hcp):
            seen.append(major)
            return candidates[0], candidates[0]

        self.module.choose(replace(initial, fit_states=fits, pass_blast_invite_evaluator=evaluate))
        self.assertEqual(seen, [H])
        fits[S] = replace(fits[S], partner_length=SuitLengthRange(5, 6))
        self.module.choose(replace(initial, fit_states=fits, pass_blast_invite_evaluator=evaluate))
        self.assertEqual(seen[-1], S)
        for item in (
            initial,
            replace(initial, fit_states=fits, auction_strength=AuctionStrength.GAME_FORCING),
            replace(initial, fit_states=fits, game_reached=True),
            replace(context((bid("1D"), DoubleCall.DOUBLE)), fit_states=fits),
            replace(context((bid("1D"), bid("1H"), P, P)), fit_states=fits),
            replace(context((bid("2S"), P)), fit_states={**fits, S: SuitFitAssessment()}),
            replace(context((bid("2NT"), P)), fit_states=fits),
        ):
            with self.subTest(auction=item.auction, strength=item.auction_strength):
                self.assertIsNone(self.module.choose(item))

    def test_public_signals_dealer_constraints_and_replay(self) -> None:
        system = CompositeBiddingSystem("test", "1", "test", (self.openings, self.module), P)
        initial = context((bid("1H"), P), (3, 3, 3, 4))
        before = _context_with_public_signals(initial, system.modules, P)
        self.assertEqual(before.partner_hcp_range, (0, 37))
        self.assertEqual(before.fit_states[H].partner_length.minimum, 5)
        decision = system.choose_call(replace(
            initial, pass_blast_invite_evaluator=lambda calls, _s, _h: (calls[0], calls[1]),
        ))
        self.assertEqual(decision, bid("3H"))
        condition = system.dealer_call_condition(initial, bid("3H"))
        self.assertIn("(hearts(south) >= 3)", condition.expressions)
        replay = context((bid("1H"), P, bid("3H"), P))
        replayed = _context_with_public_signals(replay, system.modules, P)
        self.assertIs(replayed.fit_states[H].public, PublicFitState.FIT_ESTABLISHED)
        self.assertTrue(replayed.invitation)
        self.assertGreaterEqual(replayed.fit_states[H].partner_length.minimum, 3)

        # A pass, including the fallback when there is no fit, conveys no new fit.
        after_pass = context((bid("2H"), P, P, P))
        state = _context_with_public_signals(after_pass, (self.module,), P)
        self.assertIs(state.fit_states[H].public, PublicFitState.FIT_UNKNOWN)

    def test_existing_auction_logic_blocks_even_when_hand_does_not_match(self) -> None:
        prior = BiddingModule("prior", "1", "prior", (
            BiddingRule("strong", RuleCondition(no_contract_bid=False, min_hcp=30), (bid("2H"),)),
        ))
        system = CompositeBiddingSystem("test", "1", "test", (self.openings, prior, self.module), P)
        initial = context((bid("1H"), P))
        self.assertEqual(system.choose_call(initial), P)
        replay = context((bid("1H"), P, bid("2H"), P))
        state = _context_with_public_signals(replay, system.modules, P)
        self.assertIs(state.fit_states[H].public, PublicFitState.FIT_UNKNOWN)

    def test_enabled_last_in_both_systems(self) -> None:
        for filename in ("dutch-doubleton.toml", "standard-2-1-gf.toml"):
            self.assertEqual(load_system(ROOT / "systems" / filename).modules[-1].module_id,
                             "pass-blast-invite")


class PassBlastSimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        with (ROOT / "dealer/output2.txt").open(encoding="utf-8") as file:
            self.board = next(parse_pbn(file))
        self.auction = (AuctionEntry(Seat.NORTH, bid("1H")), AuctionEntry(Seat.EAST, P))
        self.candidates = (bid("2H"), bid("4H"))
    def rate(self, partner_hcp_range):
        return rate_pass_blast_invite(
            perspective=Seat.SOUTH, hand=self.board.hands[Seat.SOUTH], auction=self.auction,
            partner_system=str(ROOT / "systems/passout-cheapest-call.toml"),
            opponent_system=str(ROOT / "systems/passout-cheapest-call.toml"),
            dealer=Seat.NORTH, vulnerability=Vulnerability.NONE, candidates=self.candidates,
            major=H, n=5, seed=7, partner_hcp_range=partner_hcp_range,
        )

    def test_exact_hcp_endpoints(self) -> None:
        ratings = (CallRating(self.candidates[0], 1), CallRating(self.candidates[1], 2))
        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
            self.assertEqual(self.rate((12, 15)),
                             (self.candidates[1], self.candidates[1]))
        self.assertEqual([call.kwargs["opposite_hcp_range"] for call in rate.call_args_list],
                         [(12, 12), (15, 15)])
        with patch("bridge_sim.model_assistant.rate_candidate_calls", return_value=ratings) as rate:
            self.assertEqual(self.rate((12, 12)), (self.candidates[1], self.candidates[1]))
            self.assertEqual(rate.call_count, 1)

    def test_unknown_and_missing_endpoint_split_by_declarer_tricks(self) -> None:
        boards = (self.board,) * 5
        tables = tuple({H: {Seat.NORTH: tricks, Seat.SOUTH: 13 - tricks}}
                       for tricks in (10, 7, 9, 8, 11))
        seen = []

        def rate(_boards, sampled_tables, _calls, _standing, _seat, _auction):
            seen.append(tuple(table[H][Seat.NORTH] for table in sampled_tables))
            return (CallRating(self.candidates[0], 1), CallRating(self.candidates[1], 0))

        with patch("bridge_sim.model_assistant._sample_auction_boards", return_value=(boards, tables)), \
             patch("bridge_sim.model_assistant._rate_calls", side_effect=rate):
            self.assertEqual(self.rate(None),
                             (self.candidates[0], self.candidates[0]))
        self.assertEqual(seen, [(7, 8, 9), (9, 10, 11)])
        seen.clear()
        ratings = (CallRating(self.candidates[0], 0), CallRating(self.candidates[1], 1))
        with patch("bridge_sim.model_assistant.rate_candidate_calls",
                   side_effect=(NoDealsGeneratedError("none"), ratings)), \
             patch("bridge_sim.model_assistant._sample_auction_boards", return_value=(boards, tables)), \
             patch("bridge_sim.model_assistant._rate_calls", side_effect=rate), \
             self.assertWarnsRegex(RuntimeWarning, "12 HCP"):
            self.assertEqual(self.rate((12, 15)),
                             (self.candidates[0], self.candidates[1]))
        self.assertEqual(seen, [(7, 8, 9)])
        with patch("bridge_sim.model_assistant.rate_candidate_calls",
                   side_effect=RuntimeError("solver failed")):
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                self.rate((12, 15))

    def test_both_entry_points_invoke_endpoint_evaluator(self) -> None:
        opening = BiddingModule("opening", "1", "opening", (
            BiddingRule(
                "open", RuleCondition(
                    no_contract_bid=True, min_hcp=12, max_hcp=15,
                    suit_lengths=((S, 5, None),),
                ), (bid("1S"),),
            ),
        ))
        module = load_module(ROOT / "systems/modules/pass-blast-invite.toml")
        system = CompositeBiddingSystem("test", "1", "test", (opening, module), P)
        opponents = CompositeBiddingSystem("pass", "1", "pass", (), P)
        with patch("bridge_sim.model_assistant.rate_pass_blast_invite",
                   return_value=(bid("2S"), bid("4S"))) as evaluate:
            result = run_auction(
                self.board, opponents, system, dealer=Seat.WEST,
                vulnerability=self.board.vulnerability, simulation_n=1, simulation_seed=7,
            )
        self.assertEqual(result.entries[2].call, bid("3S"))
        self.assertEqual(evaluate.call_args.kwargs["partner_hcp_range"], (12, 15))

        auction = (AuctionEntry(Seat.WEST, bid("1S")), AuctionEntry(Seat.NORTH, P))
        ratings = (CallRating(bid("2S"), 0), CallRating(bid("4S"), 1))
        with patch("bridge_sim.model_assistant._sample_auction_boards",
                   return_value=((self.board,), ({},))), \
             patch("bridge_sim.model_assistant._rate_calls", return_value=ratings), \
             patch("bridge_sim.model_assistant.rate_pass_blast_invite",
                   return_value=(bid("2S"), bid("4S"))) as evaluate:
            assistant = run_model_assistant(
                perspective=Seat.EAST, hand=self.board.hands[Seat.EAST], auction=auction,
                partner_system=system, opponent_system=opponents, dealer=Seat.WEST,
                vulnerability=self.board.vulnerability, n=1, seed=7,
            )
        self.assertEqual(assistant.system_call, bid("3S"))
        self.assertEqual(evaluate.call_args.kwargs["partner_hcp_range"], (12, 15))


if __name__ == "__main__":
    unittest.main()
