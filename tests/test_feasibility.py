import unittest
from unittest.mock import patch

from bridge_sim.auction_assistant import build_dealer_constraints
from bridge_sim.deals import CardHand, NoDealsGeneratedError, Vulnerability
from bridge_sim.feasibility import (
    InfeasibleConstraintsError,
    verify_constraints_feasible,
)
from bridge_sim.model import AuctionEntry, Bid, Denomination, PassCall, Seat
from bridge_sim.model_assistant import CallRating, rate_pass_blast_invite
from pathlib import Path

DUTCH_DOUBLETON = Path(__file__).resolve().parents[1] / "systems" / "dutch-doubleton.toml"
NORTH_HAND = CardHand(("AK762", "KJ75", "983", "9"))


def _auction(*, responder_raises: bool = True) -> tuple[AuctionEntry, ...]:
    calls = (
        (Seat.EAST, PassCall.PASS),
        (Seat.SOUTH, PassCall.PASS),
        (Seat.WEST, PassCall.PASS),
        (Seat.NORTH, Bid(1, Denomination.SPADES)),
        (Seat.EAST, Bid(2, Denomination.CLUBS)),
        (Seat.SOUTH, Bid(2, Denomination.SPADES) if responder_raises else PassCall.PASS),
        (Seat.WEST, PassCall.PASS),
    )
    return tuple(AuctionEntry(seat, call) for seat, call in calls)


def _conditions(south_hcp: int) -> list[str]:
    return [
        condition
        for _, condition in build_dealer_constraints(
            perspective=Seat.NORTH,
            auction=_auction(),
            partner_system=DUTCH_DOUBLETON,
            opponent_system=DUTCH_DOUBLETON,
            dealer=Seat.EAST,
            vulnerability=Vulnerability.EAST_WEST,
            opposite_hcp_range=(south_hcp, south_hcp),
        )
    ]


class FeasibilityTests(unittest.TestCase):
    def test_total_hcp_that_cannot_reach_40_is_rejected(self) -> None:
        # East passed then overcalled 2C (10-11 HCP) and West passed (at most 11):
        # with North 11 and South 5 the four hands cannot add up to 40 HCP.
        with self.assertRaisesRegex(InfeasibleConstraintsError, r"at most \d+ HCP"):
            verify_constraints_feasible(
                _conditions(5), predeal=("north", NORTH_HAND),
            )

    def test_reachable_total_is_accepted(self) -> None:
        verify_constraints_feasible(_conditions(8), predeal=("north", NORTH_HAND))

    def test_infeasible_pass_blast_endpoint_falls_back_to_sampling(self) -> None:
        for error in (InfeasibleConstraintsError("no deal"), TimeoutError("slow")):
            with self.subTest(error=type(error).__name__), \
                    patch("bridge_sim.model_assistant.rate_candidate_calls",
                          side_effect=[error, error]) as endpoint, \
                    patch("bridge_sim.model_assistant._sample_auction_boards",
                          return_value=((), ())) as sample, \
                    patch("bridge_sim.model_assistant._rate_calls") as rate, \
                    self.assertWarns(RuntimeWarning):
                candidates = (Bid(2, Denomination.SPADES), Bid(4, Denomination.SPADES))
                rate.return_value = (
                    CallRating(candidates[0], 1.0), CallRating(candidates[1], 0.0),
                )
                result = rate_pass_blast_invite(
                    perspective=Seat.NORTH, hand=NORTH_HAND, auction=_auction(responder_raises=False),
                    partner_system=DUTCH_DOUBLETON, opponent_system=DUTCH_DOUBLETON,
                    dealer=Seat.EAST, vulnerability=Vulnerability.EAST_WEST,
                    candidates=candidates, fit_suit=Denomination.SPADES,
                    partner_hcp_range=(5, 6), n=1, seed=1,
                )
                self.assertEqual(result, candidates[:1] * 2)
                self.assertEqual(
                    [call.kwargs["opposite_hcp_range"] for call in endpoint.call_args_list],
                    [(5, 5), (6, 6)],
                )
                sample.assert_called_once()
                self.assertEqual(rate.call_count, 2)

    def test_infeasibility_is_a_no_deals_error(self) -> None:
        self.assertTrue(issubclass(InfeasibleConstraintsError, NoDealsGeneratedError))


if __name__ == "__main__":
    unittest.main()
