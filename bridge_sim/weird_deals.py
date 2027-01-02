"""Find, group and rank unexpected results in a finished standard report.

Usage: ``python -m bridge_sim.weird_deals reports/NAME.pdf``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import sys
import tomllib
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from weasyprint import HTML

from .deals import CardHand
from .imps import calculate_imps
from .model import (
    AuctionEntry,
    AuctionResult,
    Bid,
    Contract,
    Denomination,
    PassCall,
    Seat,
)
from .par import calculate_par_result
from .report_reader import ReportBoard, read_default_passes, read_report
from .scoring import calculate_score_ns

_DEFAULT_RULES = Path(__file__).resolve().parents[1] / "analysis" / "red-flags.toml"
_SIDES = ((Seat.NORTH, Seat.SOUTH), (Seat.EAST, Seat.WEST))
_SUITS = (Denomination.SPADES, Denomination.HEARTS, Denomination.DIAMONDS, Denomination.CLUBS)
_MAJORS = (Denomination.SPADES, Denomination.HEARTS)
_PASS_CHECKS = {"forced_pass", "nomatch_strong", "nomatch_other"}
_CONTEXT_TOKENS = 3


@dataclass(frozen=True)
class Flag:
    id: str
    tier: int
    check: str
    title: str
    explanation: str
    worklist: bool = False
    params: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Rules:
    flags: tuple[Flag, ...]
    tier_weights: Mapping[int, int]
    artificial_auctions: frozenset[str]
    short_suit_max: int
    long_partner_suit: int
    examples_per_group: int
    worklist_rows: int


@dataclass(frozen=True)
class Finding:
    flag: str
    board: int
    context: str
    auction: str
    contract: str
    detail: str
    tables: tuple[int, ...]
    hcp: int | None = None


@dataclass(frozen=True)
class Group:
    id: str
    flag: Flag
    context: str
    score: int
    boards: tuple[int, ...]
    listed: tuple[Finding, ...]


@dataclass(frozen=True)
class Analysis:
    rules: Rules
    deal_count: int
    findings: tuple[Finding, ...]
    groups: tuple[Group, ...]
    primary_flags: Mapping[int, str]
    passes_checked: bool


def load_rules(path: str | Path = _DEFAULT_RULES) -> Rules:
    with Path(path).open("rb") as rules_file:
        data = tomllib.load(rules_file)
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported red-flag schema in {path}.")
    weights = {int(tier): weight for tier, weight in data["tier_weights"].items()}
    core = {"id", "tier", "check", "title", "explanation", "worklist"}
    flags = tuple(
        Flag(
            **{key: value for key, value in entry.items() if key in core},
            params={key: value for key, value in entry.items() if key not in core},
        )
        for entry in data["flags"]
    )
    if len({flag.id for flag in flags}) != len(flags):
        raise ValueError("Red-flag ids must be unique.")
    for flag in flags:
        if flag.check not in _CHECKS:
            raise ValueError(f"Flag {flag.id}: unknown check {flag.check!r}.")
        if flag.tier not in weights:
            raise ValueError(f"Flag {flag.id}: tier {flag.tier} has no weight.")
    report = data.get("report", {})
    return Rules(
        flags,
        weights,
        frozenset(data["artificial"]["auctions"]),
        data["artificial"]["short_suit_max"],
        data["artificial"]["long_partner_suit"],
        report.get("examples_per_group", 6),
        report.get("worklist_rows", 60),
    )


def notation(
    entries: Sequence[AuctionEntry], side: tuple[Seat, Seat], *, generalise: bool = True,
) -> list[str]:
    """Write an auction from one side: their calls bracketed, their passes omitted."""
    names: dict[Denomination, str] = {}
    tokens: list[str] = []
    started = False
    for entry in entries:
        call = entry.call
        started = started or call is not PassCall.PASS
        ours = entry.seat in side
        if not started or (call is PassCall.PASS and not ours):
            continue
        if call is PassCall.PASS:
            text = "P"
        elif isinstance(call, Bid) and generalise and call.denomination in _SUITS:
            if call.denomination not in names:
                base = "M" if call.denomination in _MAJORS else "m"
                names[call.denomination] = f"o{base}" if base in names.values() else base
            text = f"{call.level}{names[call.denomination]}"
        else:
            text = str(call)
        tokens.append(text if ours else f"({text})")
    return tokens


def _side_of(seat: Seat) -> tuple[Seat, Seat]:
    return _SIDES[0] if seat in _SIDES[0] else _SIDES[1]


def _other(side: tuple[Seat, Seat]) -> tuple[Seat, Seat]:
    return _SIDES[1] if side == _SIDES[0] else _SIDES[0]


def _name(side: tuple[Seat, Seat]) -> str:
    return side[0].value + side[1].value


def _hand_text(hand: CardHand) -> str:
    return f"{'.'.join(suit or '-' for suit in hand.suits)} ({hand.hcp})"


@dataclass(frozen=True)
class _Table:
    """Facts about one played auction, shared by the checks."""

    report: ReportBoard
    number: int
    auction: AuctionResult
    default_passes: Mapping[int, str]
    rules: Rules

    @property
    def contract(self) -> Contract | None:
        return self.auction.contract

    def hand(self, seat: Seat) -> CardHand:
        return self.report.board.hands[seat]

    def hcp(self, side: tuple[Seat, Seat]) -> int:
        return sum(self.hand(seat).hcp for seat in side)

    def length(self, side: tuple[Seat, Seat], suit: Denomination) -> int:
        return sum(len(self.hand(seat).suits[_SUITS.index(suit)]) for seat in side)

    def tricks(self, contract: Contract) -> int:
        return self.report.trick_table[contract.denomination][contract.declarer]

    def score_ns(self) -> int:
        contract = self.contract
        if contract is None:
            return 0
        return calculate_score_ns(
            contract, self.report.board.vulnerability, self.tricks(contract) - contract.level - 6,
        )

    def par(self):
        board = self.report.board
        return calculate_par_result(self.report.trick_table, board.dealer, board.vulnerability)

    def imps_vs_par(self, side: tuple[Seat, Seat]) -> int:
        imps = calculate_imps(self.score_ns() - self.par().score_ns)
        return imps if side == _SIDES[0] else -imps

    def active_sides(self) -> tuple[tuple[Seat, Seat], ...]:
        return tuple(
            side for side in _SIDES
            if any(e.seat in side and e.call is not PassCall.PASS for e in self.auction.entries)
        )

    def hands_text(self, side: tuple[Seat, Seat]) -> str:
        return " / ".join(f"{seat.value} {_hand_text(self.hand(seat))}" for seat in side)

    def opening_context(self) -> str:
        opener = next((e for e in self.auction.entries if e.call is not PassCall.PASS), None)
        if opener is None:
            return "passed out"
        tokens = notation(self.auction.entries, _side_of(opener.seat))
        while tokens and tokens[-1] == "P":
            tokens.pop()
        suffix = " …" if len(tokens) > _CONTEXT_TOKENS else ""
        return " ".join(tokens[:_CONTEXT_TOKENS]) + suffix

    def pass_context(self, index: int) -> str:
        entries = self.auction.entries
        tokens = notation(entries[:index], _side_of(entries[index].seat))
        if not tokens:
            ordinal = ("1st", "2nd", "3rd", "4th")[index % 4]
            return f"opening pass, {ordinal} seat"
        return " ".join(tokens) + " → P"


# Each check yields (context, detail, hcp) for every way a table triggers it.
_Hit = tuple[str, str, "int | None"]


def _fallback_passes(table: _Table, reason: str) -> Iterator[tuple[int, Seat, bool]]:
    """Yield fallback passes with whether partner had already acted."""
    entries = table.auction.entries
    for index, found in sorted(table.default_passes.items()):
        if found == reason:
            seat = entries[index].seat
            partner = seat.next.next
            acted = any(
                e.seat is partner and e.call is not PassCall.PASS for e in entries[:index]
            )
            yield index, seat, acted


def _pass_hit(table: _Table, index: int, seat: Seat) -> _Hit:
    hand = table.hand(seat)
    return table.pass_context(index), f"{seat.value} passes with {_hand_text(hand)}", hand.hcp


def _check_forced_pass(table: _Table, flag: Flag) -> Iterator[_Hit]:
    for index, seat, _ in _fallback_passes(table, "unresolved_forcing"):
        yield _pass_hit(table, index, seat)


def _is_strong_fallback(table: _Table, seat: Seat, acted: bool) -> bool:
    flag = next((f for f in table.rules.flags if f.check == "nomatch_strong"), None)
    return flag is not None and acted and table.hand(seat).hcp >= flag.params["min_hcp"]


def _check_nomatch_strong(table: _Table, flag: Flag) -> Iterator[_Hit]:
    for index, seat, acted in _fallback_passes(table, "no_rule_selected"):
        if acted and table.hand(seat).hcp >= flag.params["min_hcp"]:
            yield _pass_hit(table, index, seat)


def _check_nomatch_other(table: _Table, flag: Flag) -> Iterator[_Hit]:
    for index, seat, acted in _fallback_passes(table, "no_rule_selected"):
        if not _is_strong_fallback(table, seat, acted):
            yield _pass_hit(table, index, seat)


def _check_artificial_passed(table: _Table, flag: Flag) -> Iterator[_Hit]:
    contract = table.contract
    if contract is None:
        return
    entries = table.auction.entries
    final = max(i for i, e in enumerate(entries) if isinstance(e.call, Bid))
    bidder, bid = entries[final].seat, entries[final].call
    side = _side_of(bidder)
    bids = [i for i, e in enumerate(entries) if isinstance(e.call, Bid)]
    opening_side = _side_of(entries[bids[0]].seat)
    reasons = []
    sequence = " ".join(notation(entries[: final + 1], opening_side, generalise=False))
    if sequence in table.rules.artificial_auctions:
        reasons.append(f"{sequence} is a listed conventional call")
    first_mention = not any(
        e.seat in side and isinstance(e.call, Bid) and e.call.denomination is bid.denomination
        for e in entries[:final]
    )
    one_level_opening = final == bids[0] and bid.level == 1
    if bid.denomination in _SUITS and first_mention and not one_level_opening:
        length = len(table.hand(bidder).suits[_SUITS.index(bid.denomination)])
        partner_length = len(table.hand(bidder.next.next).suits[_SUITS.index(bid.denomination)])
        # A long suit opposite means a transfer completion or pass-or-correct.
        if length <= table.rules.short_suit_max and partner_length < table.rules.long_partner_suit:
            reasons.append(f"{bidder.value} introduced {bid} holding {length}")
    if reasons:
        yield (
            table.opening_context(),
            f"{'; '.join(reasons)}. {table.hands_text(side)}",
            None,
        )


def _check_short_fit(table: _Table, flag: Flag) -> Iterator[_Hit]:
    contract = table.contract
    if contract is None or contract.denomination not in _SUITS:
        return
    side = _side_of(contract.declarer)
    trumps = table.length(side, contract.denomination)
    if flag.params.get("min_trumps", 0) <= trumps <= flag.params["max_trumps"]:
        yield (
            table.opening_context(),
            f"{trumps} trumps, {table.tricks(contract)} tricks. {table.hands_text(side)}",
            table.hcp(side),
        )


def _check_strong_silent(table: _Table, flag: Flag) -> Iterator[_Hit]:
    entries = table.auction.entries
    for seat in Seat:
        turns = [i for i, e in enumerate(entries) if e.seat is seat]
        hand = table.hand(seat)
        if (
            turns and hand.hcp >= flag.params["min_hcp"]
            and all(entries[i].call is PassCall.PASS for i in turns)
        ):
            yield (
                table.pass_context(turns[0]),
                f"{seat.value} never acts with {_hand_text(hand)}",
                hand.hcp,
            )


def _auction_situation(table: _Table, side: tuple[Seat, Seat]) -> str:
    if len(table.active_sides()) > 1:
        return "contested"
    calls = [
        str(e.call) for e in table.auction.entries
        if e.seat in side and e.call is not PassCall.PASS
    ]
    if calls in (["1NT"], ["1NT", "3NT"], ["2NT", "3NT"]):
        return "notrump_raise"
    return "uncontested"


def _has_opening_and_support(table: _Table, side: tuple[Seat, Seat], flag: Flag) -> bool:
    for seat, partner in (side, side[::-1]):
        hand = table.hand(seat)
        two_longest = sum(sorted(map(len, hand.suits))[-2:])
        if (
            hand.hcp >= flag.params["opening_hcp"]
            or hand.hcp + two_longest >= flag.params["opening_rule_of"]
        ) and table.hand(partner).hcp >= flag.params["partner_min_hcp"]:
            return True
    return False


def _check_missed_major_fit(table: _Table, flag: Flag) -> Iterator[_Hit]:
    contract = table.contract
    for side in table.active_sides():
        if _auction_situation(table, side) != flag.params["situation"]:
            continue
        if "opening_hcp" in flag.params and not _has_opening_and_support(table, side, flag):
            continue
        fits = [s for s in _MAJORS if table.length(side, s) >= flag.params["min_fit"]]
        if not fits or (
            contract is not None and contract.declarer in side and contract.denomination in fits
        ):
            continue
        imps = table.imps_vs_par(side)
        if imps < 0:
            fit_text = ", ".join(f"{table.length(side, s)} {s.name.lower()}" for s in fits)
            yield (
                table.opening_context(),
                f"{_name(side)} have {fit_text}; {imps:+d} IMPs vs par. {table.hands_text(side)}",
                table.hcp(side),
            )


def _game_level(denomination: Denomination) -> int:
    if denomination is Denomination.NOTRUMP:
        return 3
    return 4 if denomination in _MAJORS else 5


def _best_making_score(table: _Table, side: tuple[Seat, Seat]) -> int:
    best = 0
    for denomination in Denomination:
        for seat in side:
            level = table.report.trick_table[denomination][seat] - 6
            if level >= 1:
                score = calculate_score_ns(
                    Contract(level, denomination, seat), table.report.board.vulnerability, 0,
                )
                best = max(best, abs(score))
    return best


def _check_bad_doubled(table: _Table, flag: Flag) -> Iterator[_Hit]:
    contract = table.contract
    if contract is None or contract.multiplier == 1:
        return
    down = contract.level + 6 - table.tricks(contract)
    penalty = abs(table.score_ns())
    side = _side_of(contract.declarer)
    theirs = _best_making_score(table, _other(side))
    if down >= flag.params["min_down"] and penalty >= theirs:
        yield (
            table.opening_context(),
            f"down {down} for {penalty}; opponents' best is worth {theirs}. "
            f"{table.hands_text(side)}",
            table.hcp(side),
        )


def _cashable_losers(table: _Table, contract: Contract) -> str | None:
    side = _side_of(contract.declarer)
    defenders = _other(side)
    aces: list[str] = []
    ace_king: list[str] = []
    for index, suit in enumerate(_SUITS):
        held = "".join(table.hand(seat).suits[index] for seat in defenders)
        shortest = min(len(table.hand(seat).suits[index]) for seat in side)
        ruffable = contract.denomination not in (Denomination.NOTRUMP, suit)
        if "A" not in held or (ruffable and shortest == 0):
            continue
        aces.append(suit.value)
        if "K" in held and not (ruffable and shortest <= 1):
            ace_king.append(suit.value)
    if ace_king:
        return f"AK of {', '.join(ace_king)} missing"
    if len(aces) >= 2:
        return f"aces of {', '.join(aces)} missing"
    return None


def _check_slam_missing_controls(table: _Table, flag: Flag) -> Iterator[_Hit]:
    contract = table.contract
    if contract is None or contract.level < 6:
        return
    losers = _cashable_losers(table, contract)
    if losers:
        side = _side_of(contract.declarer)
        yield table.opening_context(), f"{losers}. {table.hands_text(side)}", table.hcp(side)


def _par_kind(table: _Table) -> tuple[str, tuple[Seat, Seat] | None]:
    contract = table.par().contract
    if contract is None or contract.multiplier != 1:
        return "other", None
    if contract.level >= 6:
        return "slam", _side_of(contract.declarer)
    if contract.level >= _game_level(contract.denomination):
        return "game", _side_of(contract.declarer)
    return "other", None


def _matches_par_rule(table: _Table, flag: Flag) -> bool:
    kind, side = _par_kind(table)
    return (
        side is not None
        and kind == flag.params["par"]
        and table.hcp(side) >= flag.params["min_hcp"]
        and -table.imps_vs_par(side) >= flag.params["min_imps"]
    )


def _check_par_gap(table: _Table, flag: Flag) -> Iterator[_Hit]:
    par = table.par()
    if flag.params["par"] == "other":
        specific = (
            f for f in table.rules.flags
            if f.check == "par_gap" and f.params["par"] != "other"
        )
        imps = table.imps_vs_par(_SIDES[0])
        if abs(imps) < flag.params["min_imps"] or any(
            _matches_par_rule(table, f) for f in specific
        ):
            return
        side = _SIDES[0] if imps < 0 else _SIDES[1]
    elif _matches_par_rule(table, flag):
        side = _par_kind(table)[1]
    else:
        return
    par_text = "; ".join(str(c) for c in par.contracts) or "pass out"
    yield (
        table.opening_context(),
        f"{_name(side)} {table.imps_vs_par(side):+d} IMPs; par {par.score_ns:+d} NS "
        f"({par_text}), got {table.score_ns():+d}. {table.hands_text(side)}",
        table.hcp(side),
    )


def _check_undoubled_down(table: _Table, flag: Flag) -> Iterator[_Hit]:
    contract = table.contract
    if contract is None or contract.multiplier != 1:
        return
    down = contract.level + 6 - table.tricks(contract)
    if down >= flag.params["min_down"]:
        side = _side_of(contract.declarer)
        yield table.opening_context(), f"down {down}. {table.hands_text(side)}", table.hcp(side)


_CHECKS = {
    "forced_pass": _check_forced_pass,
    "artificial_passed": _check_artificial_passed,
    "short_fit": _check_short_fit,
    "nomatch_strong": _check_nomatch_strong,
    "nomatch_other": _check_nomatch_other,
    "strong_silent": _check_strong_silent,
    "missed_major_fit": _check_missed_major_fit,
    "bad_doubled": _check_bad_doubled,
    "slam_missing_controls": _check_slam_missing_controls,
    "par_gap": _check_par_gap,
    "undoubled_down": _check_undoubled_down,
}


def find_red_flags(
    boards: Sequence[ReportBoard],
    rules: Rules,
    default_passes: Mapping[tuple[int, int, int], str] | None,
) -> tuple[Finding, ...]:
    """Apply every flag to every table; identical hits at both tables are merged."""
    passes: defaultdict[tuple[int, int], dict[int, str]] = defaultdict(dict)
    for (board, table, index), reason in (default_passes or {}).items():
        passes[board, table][index] = reason
    merged: dict[tuple, Finding] = {}
    for report in boards:
        number = report.board.board_number
        for table_number, auction in enumerate(report.auctions, start=1):
            table = _Table(report, table_number, auction, passes[number, table_number], rules)
            calls = " ".join("P" if e.call is PassCall.PASS else str(e.call) for e in auction.entries)
            auction_text = f"{report.board.dealer.value}: {calls}"
            contract = "Passed out" if auction.contract is None else str(auction.contract)
            for flag in rules.flags:
                if default_passes is None and flag.check in _PASS_CHECKS:
                    continue
                for context, detail, hcp in _CHECKS[flag.check](table, flag):
                    key = (flag.id, number, context, auction_text, detail)
                    previous = merged.get(key)
                    tables = (*previous.tables, table_number) if previous else (table_number,)
                    merged[key] = Finding(
                        flag.id, number, context, auction_text, contract, detail, tables, hcp,
                    )
    return tuple(merged.values())


def analyse(
    boards: Sequence[ReportBoard],
    rules: Rules,
    default_passes: Mapping[tuple[int, int, int], str] | None,
) -> Analysis:
    findings = find_red_flags(boards, rules, default_passes)
    flags = {flag.id: flag for flag in rules.flags}
    order = {flag.id: (flag.tier, flag.worklist, index) for index, flag in enumerate(rules.flags)}
    primary: dict[int, str] = {}
    for finding in findings:
        if not flags[finding.flag].worklist and (
            finding.board not in primary
            or order[finding.flag] < order[primary[finding.board]]
        ):
            primary[finding.board] = finding.flag
    grouped: defaultdict[tuple[str, str], list[Finding]] = defaultdict(list)
    for finding in findings:
        grouped[finding.flag, finding.context].append(finding)
    groups = []
    for (flag_id, context), members in grouped.items():
        flag = flags[flag_id]
        numbers = tuple(sorted({member.board for member in members}))
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()[:6]
        listed = tuple(
            member for member in sorted(members, key=lambda item: item.board)
            if flag.worklist or primary[member.board] == flag_id
        )
        groups.append(Group(
            f"{flag_id}-{digest}", flag, context,
            rules.tier_weights[flag.tier] * len(numbers), numbers, listed,
        ))
    groups.sort(key=lambda g: (-g.score, order[g.flag.id], g.context))
    return Analysis(
        rules, len(boards), findings, tuple(groups), primary, default_passes is not None,
    )


def load_notes(path: str | Path, analysis: Analysis) -> dict[str, str]:
    with Path(path).open("rb") as notes_file:
        notes = tomllib.load(notes_file).get("notes", {})
    unknown = set(notes) - {group.id for group in analysis.groups}
    if unknown:
        _warn(f"Notes for groups that no longer exist: {', '.join(sorted(unknown))}")
    return notes


def write_csv(analysis: Analysis, path: Path) -> None:
    group_ids = {(g.flag.id, g.context): g.id for g in analysis.groups}
    tiers = {flag.id: flag.tier for flag in analysis.rules.flags}
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow((
            "group", "flag", "tier", "board", "tables", "context", "auction", "contract", "detail",
        ))
        for item in sorted(analysis.findings, key=lambda f: (tiers[f.flag], f.flag, f.board)):
            writer.writerow((
                group_ids[item.flag, item.context], item.flag, tiers[item.flag], item.board,
                "+".join(map(str, item.tables)), item.context, item.auction,
                item.contract, item.detail,
            ))


def _numbers(boards: Sequence[int], limit: int | None = None) -> str:
    shown = boards if limit is None else boards[:limit]
    more = "" if len(shown) == len(boards) else f" +{len(boards) - len(shown)} more"
    return ", ".join(map(str, shown)) + more


def _table_html(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(analysis: Analysis, source: str, notes: Mapping[str, str]) -> str:
    rules = analysis.rules
    flags_by_board: defaultdict[int, set[str]] = defaultdict(set)
    for finding in analysis.findings:
        flags_by_board[finding.board].add(finding.flag)
    total = analysis.deal_count

    summary = []
    for flag in sorted(rules.flags, key=lambda f: f.tier):
        hit = [b for b, ids in flags_by_board.items() if flag.id in ids]
        if flag.check in _PASS_CHECKS and not analysis.passes_checked:
            count, share, listed = "not checked", "", ""
        else:
            count, share = len(hit), f"{100 * len(hit) / total:.1f}%"
            listed = "worklist" if flag.worklist else sum(
                analysis.primary_flags[b] == flag.id for b in hit
            )
        summary.append((flag.tier, flag.id, flag.title, count, share, listed))
    parts = [
        "<h1>Weird-deal analysis</h1>",
        f"<p>{html.escape(source)} · {total} deals · {len(analysis.primary_flags)} deals "
        f"flagged (worklist flags excluded) · {len(flags_by_board)} including them</p>",
        _table_html(
            ("Tier", "Flag", "Rule", "Deals", "Share", "Worst flag for"), summary,
        ),
        "<p class='small'>Groups are ranked by tier weight × deals. Each deal is listed "
        "once, under its worst flag. Par and double-dummy checks see all four hands, so "
        "treat them as prompts to review. Notation: (call) is an opponent's call, "
        "M/oM and m/om are the first and second major or minor named. "
        "The full list of findings is in the CSV file.</p>",
    ]
    if not analysis.passes_checked:
        parts.append(
            "<p><strong>No default-pass record: rules that depend on why a pass "
            "happened were skipped.</strong></p>"
        )

    top = [g for g in analysis.groups if not g.flag.worklist and len(g.boards) > 1]
    parts.append("<h2>Largest common causes</h2>")
    parts.append(_table_html(
        ("Group", "Rule", "Auction pattern", "Deals", "Score"),
        [(g.id, g.flag.title, g.context, len(g.boards), g.score) for g in top[:20]],
    ))

    for tier in sorted(rules.tier_weights):
        flags = [f for f in rules.flags if f.tier == tier and not f.worklist]
        parts.append(f"<h2 class='page'>Tier {tier}</h2>")
        for flag in flags:
            groups = [g for g in analysis.groups if g.flag.id == flag.id]
            if not groups:
                continue
            parts.append(
                f"<h3>{html.escape(flag.id)}. {html.escape(flag.title)}</h3>"
                f"<p>{html.escape(flag.explanation)}</p>"
            )
            singles = []
            for group in groups:
                diagnosed = group.id in notes
                if len(group.boards) == 1 and not diagnosed:
                    singles.extend(group.listed)
                    continue
                parts.append(
                    f"<h4>{html.escape(group.context)} — {len(group.boards)} deals "
                    f"<span class='small'>[{group.id}]</span></h4>"
                )
                if diagnosed:
                    parts.append(
                        f"<p class='note'><strong>Diagnosis:</strong> "
                        f"{html.escape(notes[group.id])}</p>"
                    )
                elsewhere = sorted(set(group.boards) - {f.board for f in group.listed})
                if elsewhere:
                    parts.append(
                        "<p class='small'>Also in this pattern, listed under a worse flag: "
                        f"{_numbers(elsewhere)}</p>"
                    )
                if group.listed:
                    parts.append(_findings_html(
                        group.listed[:rules.examples_per_group], flags_by_board, flag.id,
                    ))
                    rest = sorted(
                        {f.board for f in group.listed[rules.examples_per_group:]}
                    )
                    if rest:
                        parts.append(f"<p class='small'>Further boards: {_numbers(rest)}</p>")
            if singles:
                parts.append("<h4>One-off cases</h4>")
                parts.append(_findings_html(
                    sorted(singles, key=lambda f: f.board), flags_by_board, flag.id,
                ))

    for flag in (f for f in rules.flags if f.worklist):
        groups = [g for g in analysis.groups if g.flag.id == flag.id]
        if not groups:
            continue
        parts.append(
            f"<h2 class='page'>Worklist {html.escape(flag.id)}. {html.escape(flag.title)}</h2>"
            f"<p>Tier {flag.tier}. {html.escape(flag.explanation)}</p>"
            f"<p>{len(groups)} positions; the {min(len(groups), rules.worklist_rows)} most "
            "frequent are shown.</p>"
        )
        rows = []
        for group in groups[:rules.worklist_rows]:
            points = [f.hcp for f in group.listed if f.hcp is not None]
            note = f" — {notes[group.id]}" if group.id in notes else ""
            rows.append((
                group.id, group.context + note, len(group.boards),
                f"{min(points)}–{max(points)}", _numbers(group.boards, 6),
            ))
        parts.append(_table_html(
            ("Group", "Auction before the pass", "Deals", "HCP", "Boards"), rows,
        ))

    style = (
        "@page{size:A4;margin:12mm}body{font:9pt/1.3 Arial,sans-serif;color:#17212b}"
        "h1,h2,h3{color:#123b5d}h3{margin-bottom:1mm}h4{margin:3mm 0 1mm;break-after:avoid}"
        ".page{break-before:page}.small{color:#536978;font-size:7.5pt}"
        ".note{background:#fff6df;border-left:3px solid #d39b00;padding:1.5mm 2mm}"
        "table{border-collapse:collapse;width:100%;font-size:7.5pt}"
        "th,td{border:1px solid #aebdc7;padding:.6mm 1.2mm;text-align:left;vertical-align:top}"
        "th{background:#edf3f6}tr{break-inside:avoid}p{margin:1mm 0}"
    )
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><style>{style}</style></head>"
        f"<body>{''.join(parts)}</body></html>"
    )


def _findings_html(
    findings: Sequence[Finding],
    flags_by_board: Mapping[int, set[str]],
    flag_id: str,
) -> str:
    return _table_html(
        ("Board", "Table", "Auction", "Contract", "What is wrong", "Also"),
        [
            (
                f.board, "+".join(map(str, f.tables)), f.auction, f.contract, f.detail,
                " ".join(sorted(flags_by_board[f.board] - {flag_id})),
            )
            for f in findings
        ],
    )


def _warn(message: str) -> None:
    print(f"[weird-deals] {message}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank unexpected results in a standard report.")
    parser.add_argument("report", type=Path, help="standard report PDF")
    parser.add_argument("--pbn", type=Path, help="deals (default: beside the PDF)")
    parser.add_argument(
        "--default-passes", type=Path, help="fallback-pass record (default: beside the PDF)",
    )
    parser.add_argument("--rules", type=Path, default=_DEFAULT_RULES, help="red-flag TOML")
    parser.add_argument(
        "--notes", type=Path,
        help="written diagnoses per group (default: NAME.weird-notes.toml if present)",
    )
    parser.add_argument("--output", type=Path, help="analysis PDF (default: NAME.weird.pdf)")
    args = parser.parse_args(argv)

    rules = load_rules(args.rules)
    output = args.output or args.report.with_suffix(".weird.pdf")
    if output.resolve() == args.report.resolve():
        parser.error("--output must differ from the input report")
    _warn(f"Reading {args.report.name}")
    boards = read_report(args.report, args.pbn)
    passes_path = args.default_passes or args.report.with_suffix(".default-passes.json")
    default_passes = None
    if args.default_passes or passes_path.is_file():
        default_passes = read_default_passes(passes_path, boards)
    else:
        _warn(f"{passes_path.name} not found; pass-reason rules are skipped.")
    _warn(f"Checking {len(boards)} deals")
    analysis = analyse(boards, rules, default_passes)
    notes_path = args.notes or args.report.with_suffix(".weird-notes.toml")
    notes = (
        load_notes(notes_path, analysis) if args.notes or notes_path.is_file() else {}
    )
    write_csv(analysis, output.with_suffix(".csv"))
    _warn("Rendering PDF")
    HTML(string=render_html(analysis, args.report.name, notes)).write_pdf(target=output)
    print(f"Analysis saved to: {output}")
    print(f"All findings saved to: {output.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
