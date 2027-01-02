import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bridge_sim.deals import parse_pbn
from bridge_sim.model import Denomination, Seat
from bridge_sim.report_reader import ReportBoard, _parse_call, _replay, read_report
from bridge_sim.standard_test import BoardAuction, _board_html, _render_pdf
from bridge_sim.weird_deals import analyse, load_rules

# N: 5 spades, 13 HCP; S: 3 spades, 13 HCP.
_PBN = """[Board "1"]
[Dealer "N"]
[Vulnerable "None"]
[Deal "N:AKJ52.K43.Q32.32 T9.AQ98.J54.KQJ4 Q87.J52.AK6.A765 643.T76.T987.T98"]
"""


def _board(*auctions: str) -> ReportBoard:
    board = next(parse_pbn(_PBN.splitlines()))
    # North-South take ten tricks in spades; everything else takes six.
    trick_table = {
        strain: {
            seat: 10 if strain is Denomination.SPADES and seat in (Seat.NORTH, Seat.SOUTH) else 6
            for seat in Seat
        }
        for strain in Denomination
    }
    return ReportBoard(board, trick_table, tuple(
        _replay(board, [_parse_call(call) for call in auction.split()]) for auction in auctions
    ))


class WeirdDealTests(unittest.TestCase):
    def test_groups_findings_under_the_worst_flag(self) -> None:
        auction = "1NT PASS PASS PASS"
        analysis = analyse(
            [_board(auction, auction)],
            load_rules(),
            {(1, table, 2): "no_rule_selected" for table in (1, 2)},
        )

        findings = {finding.flag: finding for finding in analysis.findings}
        self.assertEqual(findings["G3"].tables, (1, 2))
        self.assertNotIn("G1", findings)
        # South passes 13 HCP, but partner has bid.
        self.assertEqual(findings["D"].context, "1NT → P")
        self.assertNotIn("N", findings)
        self.assertEqual(analysis.primary_flags[1], "D")
        self.assertEqual({g.flag.id for g in analysis.groups if g.listed}, {"D"})

    def test_pass_rules_are_skipped_without_the_pass_record(self) -> None:
        analysis = analyse([_board("1NT PASS PASS PASS")], load_rules(), None)

        self.assertFalse(analysis.passes_checked)
        self.assertNotIn("D", {finding.flag for finding in analysis.findings})

    def test_short_new_suit_passed_out_depends_on_partners_length(self) -> None:
        # North introduces clubs holding two; South holds four.
        boards = [_board("1S PASS 1NT PASS 2C PASS PASS PASS")]
        rules = load_rules()

        self.assertIn("B", {f.flag for f in analyse(boards, rules, None).findings})
        self.assertNotIn("B", {
            f.flag
            for f in analyse(boards, replace(rules, long_partner_suit=4), None).findings
        })

    def test_uncontested_missed_fit_needs_an_opening_and_a_response(self) -> None:
        boards = [_board("1C PASS PASS PASS")]
        rules = load_rules()

        def flags(**changes: int) -> set[str]:
            changed = replace(rules, flags=tuple(
                replace(flag, params={**flag.params, **changes}) if flag.id == "G1" else flag
                for flag in rules.flags
            ))
            return {f.flag for f in analyse(boards, changed, None).findings}

        # North has 13 HCP and 5-3 shape (rule of 21); South has 14.
        self.assertIn("G1", flags())
        self.assertIn("G1", flags(opening_hcp=30, opening_rule_of=21, partner_min_hcp=14))
        self.assertNotIn("G1", flags(opening_hcp=30, opening_rule_of=22))
        self.assertNotIn("G1", flags(partner_min_hcp=15))

    def test_reads_back_a_rendered_report(self) -> None:
        expected = _board("1S PASS 4S PASS PASS PASS")
        page = _board_html(
            BoardAuction(expected.board, expected.auctions[0]),
            first=True,
            trick_table=expected.trick_table,
        )
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "report.pdf"
            _render_pdf(f"<html><body>{page}</body></html>", pdf)
            pdf.with_suffix(".pbn").write_text(_PBN, encoding="utf-8")
            (actual,) = read_report(pdf)

        self.assertEqual(actual.trick_table, expected.trick_table)
        self.assertEqual(actual.auctions[0].entries, expected.auctions[0].entries)


if __name__ == "__main__":
    unittest.main()
