import unittest
from pathlib import Path

from bridge_sim.deals import Vulnerability
from bridge_sim.model import (
    AuctionEntry,
    Bid,
    Call,
    Denomination,
    DoubleCall,
    HandProfile,
    PassCall,
    Seat,
)
from bridge_sim.systems import (
    AuctionStrength,
    DecisionContext,
    _context_with_public_signals,
    load_module,
)


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems" / "modules" / "2-1-gf.toml"
LEGAL_CALLS = frozenset(
    {
        PassCall.PASS,
        DoubleCall.DOUBLE,
        *(
            Bid(level, denomination)
            for level in range(1, 8)
            for denomination in Denomination
        ),
    }
)


def _context(calls: tuple[Call, ...]) -> DecisionContext:
    seat = Seat.NORTH
    auction: list[AuctionEntry] = []
    for call in calls:
        auction.append(AuctionEntry(seat, call))
        seat = seat.next
    return DecisionContext(
        hand=HandProfile(10, (4, 3, 3, 3)),
        auction=tuple(auction),
        legal_calls=LEGAL_CALLS,
        seat=seat,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


def _bid(value: str) -> Bid:
    denomination = next(
        denomination
        for denomination in Denomination
        if denomination.value == value[1:]
    )
    return Bid(int(value[0]), denomination)


class TwoOverOneGFTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = load_module(MODULE_PATH)

    def test_new_suit_two_level_responses_establish_game_force(self) -> None:
        cases = (
            ("1D", "2C"),
            ("1D", "2H"),
            ("1D", "2S"),
            ("1H", "2C"),
            ("1H", "2D"),
            ("1H", "2S"),
            ("1S", "2C"),
            ("1S", "2D"),
            ("1S", "2H"),
        )
        for opening, response in cases:
            with self.subTest(opening=opening, response=response):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid(response),
                        PassCall.PASS,
                    )
                )
                state = _context_with_public_signals(
                    context,
                    (self.module,),
                )
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_FORCING,
                )

    def test_same_suit_two_level_raises_do_not_establish_game_force(self) -> None:
        for opening in ("1D", "1H", "1S"):
            response = f"2{opening[1]}"
            with self.subTest(opening=opening, response=response):
                context = _context(
                    (
                        _bid(opening),
                        PassCall.PASS,
                        _bid(response),
                        PassCall.PASS,
                    )
                )
                state = _context_with_public_signals(
                    context,
                    (self.module,),
                )
                self.assertEqual(
                    state.auction_strength,
                    AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
                )

    def test_game_force_signal_excludes_competitive_auctions(self) -> None:
        context = _context(
            (
                _bid("1H"),
                DoubleCall.DOUBLE,
                _bid("2C"),
                PassCall.PASS,
            )
        )
        state = _context_with_public_signals(context, (self.module,))
        self.assertEqual(
            state.auction_strength,
            AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
        )

    def test_game_force_signal_excludes_a_previously_passed_responder(self) -> None:
        context = _context(
            (
                PassCall.PASS,
                PassCall.PASS,
                _bid("1S"),
                PassCall.PASS,
                _bid("2C"),
                PassCall.PASS,
            )
        )
        state = _context_with_public_signals(context, (self.module,))
        self.assertEqual(
            state.auction_strength,
            AuctionStrength.GAME_MIGHT_STILL_BE_POSSIBLE,
        )


if __name__ == "__main__":
    unittest.main()
