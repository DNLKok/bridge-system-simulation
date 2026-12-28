import unittest
from pathlib import Path

from bridge_sim.auction import _legal_calls
from bridge_sim.deals import Vulnerability
from bridge_sim.model import AuctionEntry, Bid, Denomination, HandProfile, PassCall, Seat
from bridge_sim.systems import DecisionContext, load_module, load_system


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "systems/modules/responding-after-1D-2C-overcall.toml"


def bid(text: str) -> Bid:
    return Bid(int(text[0]), Denomination(text[1:]))


def respond(
    opening: str, overcall: str, hcp: int, shape: tuple[int, int, int, int]
) -> DecisionContext:
    return DecisionContext(
        hand=HandProfile(
            hcp,
            shape,
            suit_honors=("", "", "", ""),
            suit_intermediates=("", "", "", ""),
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


class RespondingAfterOneDiamondTwoClubsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = load_module(MODULE_PATH)

    def test_module_is_enabled_before_general_overcalls(self) -> None:
        system = load_system(ROOT / "systems/dutch-doubleton.toml")
        module_ids = [module.module_id for module in system.modules]
        self.assertLess(
            module_ids.index("responding-after-1D-2C-overcall"),
            module_ids.index("simple-overcalls"),
        )

    def test_only_one_diamond_two_clubs_activates(self) -> None:
        for opening, overcall in (("1C", "1D"), ("1D", "1H"), ("1D", "2H")):
            with self.subTest(opening=opening, overcall=overcall):
                self.assertIsNone(
                    self.module.choose(respond(opening, overcall, 10, (4, 4, 3, 2)))
                )

    def test_calls_and_priorities(self) -> None:
        cases = (
            (10, (5, 2, 3, 3), "2S"),
            (10, (5, 5, 1, 2), "2H"),
            (10, (6, 5, 1, 1), "2S"),
            (9, (5, 2, 3, 3), "2D"),
            (10, (5, 2, 4, 2), "2S"),
            (8, (4, 3, 4, 2), "X"),
            (8, (3, 4, 4, 2), "X"),
            (8, (4, 3, 3, 3), "2D"),
            (8, (4, 2, 4, 3), "3D"),
            (8, (4, 3, 2, 4), "PASS"),
            (10, (4, 2, 3, 4), "X"),
            (10, (4, 2, 2, 5), "PASS"),
            (10, (2, 4, 3, 4), "X"),
            (10, (3, 3, 4, 3), "3C"),
            (10, (3, 3, 3, 4), "3C"),
            (10, (2, 2, 3, 6), "3C"),
            (6, (3, 3, 4, 3), "3D"),
            (9, (2, 3, 5, 3), "3D"),
            (6, (3, 3, 3, 4), "2D"),
            (9, (3, 2, 3, 5), "2D"),
            (5, (3, 3, 4, 3), "2NT"),
            (0, (3, 2, 5, 3), "2NT"),
            (5, (3, 3, 3, 4), "PASS"),
            (7, (3, 3, 2, 5), "PASS"),
        )
        for hcp, shape, expected in cases:
            with self.subTest(hcp=hcp, shape=shape):
                decision = self.module.choose(respond("1D", "2C", hcp, shape))
                self.assertIsNotNone(decision)
                assert decision is not None
                self.assertEqual(str(decision.call), expected)

    def test_opener_compares_contracts_over_two_notrump(self) -> None:
        def evaluate(candidates):
            self.assertEqual(tuple(map(str, candidates)), ("3D", "5D", "3NT"))
            return bid("3NT")

        for hcp in (11, 17):
            context = DecisionContext(
                hand=HandProfile(
                    hcp, (3, 3, 4, 3),
                    suit_honors=("", "", "", ""), suit_intermediates=("", "", "", ""),
                ),
                auction=(
                    AuctionEntry(Seat.NORTH, bid("1D")),
                    AuctionEntry(Seat.EAST, bid("2C")),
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
            self.assertEqual(str(decision.call), "3NT")
