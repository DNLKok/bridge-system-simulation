import unittest
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, HandProfile, PassCall, Seat
from bridge_sim.systems import DecisionContext, load_module, load_system


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/responding-after-1m-1M-overcall.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def respond(
    opening: str,
    overcall: str,
    hcp: int,
    shape: tuple[int, int, int, int],
    stopper: bool = False,
) -> DecisionContext:
    honors = ["", "", "", ""]
    if stopper:
        honors[0 if overcall == "1S" else 1] = "K"
    return DecisionContext(
        hand=HandProfile(
            hcp, shape, suit_honors=tuple(honors), suit_intermediates=("", "", "", ""),
        ),
        auction=(
            AuctionEntry(Seat.NORTH, bid(opening)),
            AuctionEntry(Seat.EAST, bid(overcall)),
        ),
        legal_calls=_legal_calls(bid(overcall), Seat.EAST, 1, Seat.SOUTH),
        seat=Seat.SOUTH,
        dealer=Seat.NORTH,
        vulnerability=Vulnerability.NONE,
    )


class RespondingAfterMinorMajorOvercallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_module_is_enabled_before_general_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertLess(
            module_ids.index("responding-after-1m-1M-overcall"),
            module_ids.index("simple-overcalls"),
        )

    def test_only_minor_opening_and_one_major_overcall_activate(self) -> None:
        for opening, overcall in (("1H", "1S"), ("1C", "1D"), ("1D", "2C"), ("1D", "1NT")):
            with self.subTest(opening=opening, overcall=overcall):
                self.assertIsNone(
                    self.module.choose(respond(opening, overcall, 10, (4, 4, 3, 2)))
                )

    def test_calls_and_priorities(self) -> None:
        cases = (
            ("1D", "1H", 4, (6, 2, 3, 2), False, "2S"),
            ("1D", "1H", 8, (6, 2, 3, 2), False, "2S"),
            ("1D", "1H", 9, (6, 2, 3, 2), False, "1S"),
            ("1C", "1H", 6, (5, 2, 3, 3), False, "1S"),
            ("1C", "1H", 3, (6, 2, 3, 2), False, "PASS"),
            ("1C", "1H", 7, (4, 2, 3, 4), False, "X"),
            ("1C", "1H", 7, (5, 2, 3, 3), False, "1S"),
            ("1D", "1S", 10, (2, 5, 3, 3), False, "2H"),
            ("1D", "1S", 9, (2, 6, 2, 3), False, "PASS"),
            ("1D", "1S", 9, (2, 5, 3, 3), True, "X"),
            ("1D", "1S", 8, (2, 6, 2, 3), True, "X"),
            ("1D", "1S", 9, (4, 3, 3, 3), True, "1NT"),
            ("1D", "1S", 7, (2, 4, 3, 4), False, "X"),
        )
        for opening, overcall, hcp, shape, stopper, expected in cases:
            with self.subTest(opening=opening, overcall=overcall, hcp=hcp, shape=shape):
                decision = self.module.choose(respond(opening, overcall, hcp, shape, stopper))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_other_minor_cuebid_notrump_and_raises(self) -> None:
        cases = (
            ("1C", "1H", 10, (3, 2, 5, 3), False, "2D"),
            ("1D", "1S", 10, (3, 2, 3, 5), False, "2C"),
            ("1D", "1H", 10, (3, 2, 4, 4), False, "2H"),
            ("1C", "1S", 11, (2, 2, 3, 6), False, "2S"),
            ("1D", "1H", 10, (3, 3, 4, 3), True, "2H"),
            ("1D", "1H", 10, (3, 4, 2, 4), True, "1NT"),
            ("1D", "1H", 6, (3, 3, 2, 5), True, "1NT"),
            ("1D", "1S", 11, (4, 3, 2, 4), True, "3NT"),
            ("1D", "1H", 7, (3, 3, 2, 5), False, "PASS"),
            ("1D", "1H", 7, (3, 3, 3, 4), False, "2D"),
            ("1D", "1H", 7, (3, 2, 4, 4), False, "3D"),
            ("1C", "1H", 7, (3, 3, 2, 5), False, "2C"),
            ("1C", "1H", 7, (3, 2, 2, 6), False, "3C"),
            ("1D", "1H", 5, (3, 2, 4, 4), False, "2NT"),
            ("1C", "1S", 5, (3, 2, 2, 6), False, "2NT"),
        )
        for opening, overcall, hcp, shape, stopper, expected in cases:
            with self.subTest(opening=opening, overcall=overcall, hcp=hcp, shape=shape):
                decision = self.module.choose(respond(opening, overcall, hcp, shape, stopper))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_opener_compares_contracts_over_two_notrump(self) -> None:
        for opening, overcall, winner in (
            ("1C", "1H", "5C"), ("1C", "1S", "3C"),
            ("1D", "1H", "3NT"), ("1D", "1S", "5D"),
        ):
            def evaluate(candidates):
                self.assertEqual(tuple(map(str, candidates)), ("3" + opening[1], "5" + opening[1], "3NT"))
                return bid(winner)

            context = DecisionContext(
                hand=HandProfile(
                    13, (3, 3, 4, 3),
                    suit_honors=("", "", "", ""), suit_intermediates=("", "", "", ""),
                ),
                auction=(
                    AuctionEntry(Seat.NORTH, bid(opening)),
                    AuctionEntry(Seat.EAST, bid(overcall)),
                    AuctionEntry(Seat.SOUTH, bid("2NT")),
                    AuctionEntry(Seat.WEST, PassCall.PASS),
                ),
                legal_calls=_legal_calls(bid("2NT"), Seat.SOUTH, 1, Seat.NORTH),
                seat=Seat.NORTH,
                dealer=Seat.NORTH,
                vulnerability=Vulnerability.NONE,
                simulation_evaluator=evaluate,
            )
            decision = self.module.choose(context)
            assert decision is not None
            self.assertEqual(str(decision.call), winner)
