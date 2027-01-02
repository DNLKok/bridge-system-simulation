import pickle
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

from bridge_sim import (
    HandProfile,
    Seat,
    Vulnerability,
    load_system,
    parse_pbn,
    run_auction,
)
from bridge_sim.deals import DealerProvider, NoDealsGeneratedError


ROOT = Path(__file__).resolve().parents[1]
PBN_SAMPLE = ROOT / "dealer" / "output2.txt"
SYSTEM_FILE = ROOT / "systems" / "one-no-trump-15-17.toml"


class PBNTests(unittest.TestCase):
    def test_pbn_board_round_trips_between_processes(self) -> None:
        with PBN_SAMPLE.open(encoding="utf-8") as sample:
            board = next(parse_pbn(sample))
        restored = pickle.loads(pickle.dumps(board))
        self.assertEqual(restored, board)
        self.assertIsInstance(restored.hands, MappingProxyType)

    def test_parse_multi_board_dealer_output(self) -> None:
        with PBN_SAMPLE.open(encoding="utf-8") as sample:
            boards = list(parse_pbn(sample))

        self.assertEqual(len(boards), 3)
        self.assertEqual([board.board_number for board in boards], [1, 2, 3])
        self.assertTrue(all(board.seed == 42069 for board in boards))
        self.assertTrue(all(board.dealer is Seat.WEST for board in boards))
        self.assertTrue(
            all(board.vulnerability is Vulnerability.ALL for board in boards)
        )
        self.assertEqual(
            boards[0].hand_for(Seat.NORTH),
            HandProfile(
                5,
                (3, 4, 6, 0),
                (2, 0, 3, 0),
                ("Q", "", "QJ", ""),
                ("", "9", "T9", ""),
            ),
        )
        self.assertEqual(
            boards[0].hands[Seat.NORTH].suits,
            ("Q54", "9762", "QJT972", ""),
        )

    def test_parse_dealer_progress_marker_before_first_pbn_tag(self) -> None:
        pbn_lines = PBN_SAMPLE.read_text(encoding="utf-8").splitlines()
        for marker in ("F", "O"):
            lines = [f"{marker}{pbn_lines[0]}", *pbn_lines[1:]]
            with self.subTest(marker=marker):
                boards = list(parse_pbn(lines))

                self.assertEqual(len(boards), 3)
                self.assertTrue(all(board.seed == 42069 for board in boards))

    def test_pbn_board_can_be_used_directly_for_auction(self) -> None:
        with PBN_SAMPLE.open(encoding="utf-8") as sample:
            board = next(parse_pbn(sample))
        system = load_system(SYSTEM_FILE)

        result = run_auction(board, system, system, dealer=board.dealer)

        self.assertTrue(result.passed_out)
        self.assertEqual(len(result.entries), 4)

    def test_dealer_reports_when_no_deals_match(self) -> None:
        with TemporaryDirectory() as directory:
            script = Path(directory) / "no-deals.dealer"
            script.write_text(
                "generate 10\n"
                "produce 1\n"
                "condition (hcp(north) >= 38)\n"
                "action printpbn\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                NoDealsGeneratedError,
                "produced no PBN boards",
            ):
                tuple(DealerProvider().generate(script, seed=3))

    def test_dealer_timeout_terminates_process_with_timeout_error(self) -> None:
        with TemporaryDirectory() as directory:
            script = Path(directory) / "slow-dealer.py"
            script.write_text(
                "import time\n"
                "time.sleep(10)\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(TimeoutError, "dealer timed out"):
                tuple(
                    DealerProvider(sys.executable, timeout=0.1).generate(
                        script,
                    )
                )


if __name__ == "__main__":
    unittest.main()
