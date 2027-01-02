"""Read a finished standard report back from its PDF, PBN and sidecar files."""

from __future__ import annotations

import html
import json
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .auction import _legal_calls, _make_contract
from .deals import PBNBoard, parse_pbn
from .model import (
    AuctionEntry,
    AuctionResult,
    Bid,
    Call,
    Denomination,
    DoubleCall,
    PassCall,
    RedoubleCall,
    Seat,
)

TrickTable = Mapping[Denomination, Mapping[Seat, int]]

# Column order of the report's double-dummy table.
_TABLE_STRAINS = (
    Denomination.NOTRUMP,
    Denomination.SPADES,
    Denomination.HEARTS,
    Denomination.DIAMONDS,
    Denomination.CLUBS,
)
_SEAT_NAMES = ("North", "East", "South", "West")
_SEATS = (Seat.NORTH, Seat.EAST, Seat.SOUTH, Seat.WEST)
_CALL_PATTERN = re.compile(r"PASS|XX|X|[1-7](?:NT|[CDHS])")
_WORD_PATTERN = re.compile(
    r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="[\d.]+">(.*?)</word>'
)
_LINE_TOLERANCE = 2.0


@dataclass(frozen=True)
class ReportBoard:
    board: PBNBoard
    trick_table: TrickTable
    auctions: tuple[AuctionResult, ...]


@dataclass(frozen=True)
class _Word:
    x: float
    y: float
    text: str


_Line = list[_Word]


def read_report(pdf_path: str | Path, pbn_path: str | Path | None = None) -> tuple[ReportBoard, ...]:
    pdf_path = Path(pdf_path)
    pbn_path = Path(pbn_path) if pbn_path else pdf_path.with_suffix(".pbn")
    with pbn_path.open(encoding="utf-8") as pbn_file:
        deals = {board.board_number: board for board in parse_pbn(pbn_file)}

    sections: dict[int, list[_Line]] = {}
    current: list[_Line] | None = None
    for line in _pdf_lines(pdf_path):
        texts = [word.text for word in line]
        if len(texts) == 2 and texts[0] == "Board" and texts[1].isdigit():
            number = int(texts[1])
            if number in sections:
                raise ValueError(f"Board {number} appears twice in {pdf_path}.")
            current = sections[number] = []
        elif current is not None:
            current.append(line)

    if set(sections) != set(deals):
        raise ValueError(
            f"{pdf_path.name} has {len(sections)} boards and {pbn_path.name} has "
            f"{len(deals)}; board numbers must match."
        )
    return tuple(_read_board(deals[number], lines) for number, lines in sections.items())


def read_default_passes(
    path: str | Path, boards: Sequence[ReportBoard],
) -> dict[tuple[int, int, int], str]:
    """Return ``(board, table, call index) -> reason`` for fallback passes."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not document.get("complete", False):
        raise ValueError(f"Default-pass record is incomplete: {path}")
    by_number = {board.board.board_number: board for board in boards}
    reasons: dict[tuple[int, int, int], str] = {}
    for record in document["passes"]:
        number, table = record["board"], record["table"]
        index = len(record["auction_before_pass"])
        try:
            entries = by_number[number].auctions[table - 1].entries
        except (KeyError, IndexError):
            entries = ()
        expected = [f"{entry.seat.value}:{entry.call}" for entry in entries[:index]]
        if (
            index >= len(entries)
            or expected != record["auction_before_pass"]
            or entries[index].call is not PassCall.PASS
        ):
            raise ValueError(
                f"Default-pass record does not match the report: board {number}, table {table}."
            )
        reasons[number, table, index] = record["reason"]
    return reasons


def _pdf_lines(path: Path) -> Iterator[_Line]:
    try:
        output = subprocess.run(
            ["pdftotext", "-bbox", str(path), "-"],
            check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout
    except FileNotFoundError as error:
        raise RuntimeError("pdftotext is required; install poppler-utils.") from error
    for page in output.split("<page ")[1:]:
        words = sorted(
            (
                _Word((float(left) + float(right)) / 2, float(top), html.unescape(text))
                for left, top, right, text in _WORD_PATTERN.findall(page)
            ),
            key=lambda word: word.y,
        )
        line: _Line = []
        for word in words:
            if line and word.y - line[0].y > _LINE_TOLERANCE:
                yield sorted(line, key=lambda item: item.x)
                line = []
            line.append(word)
        if line:
            yield sorted(line, key=lambda item: item.x)


def _read_board(board: PBNBoard, lines: Sequence[_Line]) -> ReportBoard:
    number = board.board_number
    rows: dict[Seat, list[int]] = {}
    columns: list[float] = []
    calls: list[list[Call]] = []
    results: list[str] = []
    in_auction = False
    for line in lines:
        texts = [word.text for word in line]
        if texts and all(text in _SEAT_NAMES for text in texts) and len(texts) in (4, 8):
            columns = [word.x for word in line]
            calls = [[] for _ in range(len(texts) // 4)]
            in_auction = True
        elif texts and texts[0] == "Result:":
            results = [part.strip() for part in " ".join(texts).split("Result:")[1:]]
            in_auction = False
        elif in_auction:
            row: list[list[Call]] = [[] for _ in calls]
            for word in line:
                if not _CALL_PATTERN.fullmatch(word.text):
                    raise ValueError(f"Board {number}: unexpected auction text {word.text!r}.")
                column = min(range(len(columns)), key=lambda index: abs(columns[index] - word.x))
                row[column // 4].append(_parse_call(word.text))
            for table, table_calls in zip(calls, row):
                table.extend(table_calls)
        else:
            # The double-dummy row can share its line with a hand diagram.
            for index, text in enumerate(texts[:-5]):
                values = texts[index + 1:index + 6]
                if text in "NESW" and len(text) == 1 and all(
                    value.isdigit() and int(value) <= 13 for value in values
                ):
                    rows[Seat(text)] = [int(value) for value in values]
                    break

    if set(rows) != set(Seat) or not calls or len(results) != len(calls):
        raise ValueError(f"Board {number}: could not read the double-dummy table and auctions.")
    trick_table = {
        strain: {seat: rows[seat][column] for seat in Seat}
        for column, strain in enumerate(_TABLE_STRAINS)
    }
    auctions = tuple(_replay(board, table_calls) for table_calls in calls)
    for auction, result in zip(auctions, results):
        expected = "Passed out" if auction.contract is None else str(auction.contract)
        if expected != result:
            raise ValueError(f"Board {number}: auction gives {expected}, report says {result}.")
    return ReportBoard(board, trick_table, auctions)


def _parse_call(text: str) -> Call:
    if text == "PASS":
        return PassCall.PASS
    if text == "X":
        return DoubleCall.DOUBLE
    if text == "XX":
        return RedoubleCall.REDOUBLE
    return Bid(int(text[0]), Denomination(text[1:]))


def _replay(board: PBNBoard, calls: Sequence[Call]) -> AuctionResult:
    entries: list[AuctionEntry] = []
    seat = board.dealer
    bid: Bid | None = None
    bidder: Seat | None = None
    multiplier = 1
    for call in calls:
        if call not in _legal_calls(bid, bidder, multiplier, seat):
            raise ValueError(f"Board {board.board_number}: illegal call {call} by {seat.value}.")
        entries.append(AuctionEntry(seat, call))
        if isinstance(call, Bid):
            bid, bidder, multiplier = call, seat, 1
        elif call is DoubleCall.DOUBLE:
            multiplier = 2
        elif call is RedoubleCall.REDOUBLE:
            multiplier = 4
        seat = seat.next
    closing = 4 if bid is None else 3
    if len(entries) < closing or any(e.call is not PassCall.PASS for e in entries[-closing:]):
        raise ValueError(f"Board {board.board_number}: auction is not complete.")
    contract = None if bid is None else _make_contract(bid, entries, multiplier)
    return AuctionResult(tuple(entries), contract)
