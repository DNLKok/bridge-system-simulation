# Weird-deal analysis

A post-report check that lists the deals with surprising results, groups them by
common cause, and ranks the groups by how often and how badly they occur. It
does not change or re-run any bidding.

## Usage

```
.venv/bin/python -m bridge_sim.weird_deals reports/NAME.pdf
```

It needs `pdftotext` (Debian/Ubuntu package `poppler-utils`).

Inputs, all beside the PDF:

| File | Contents | Required |
| --- | --- | --- |
| `NAME.pdf` | Auctions, contracts, double-dummy tricks, par | yes |
| `NAME.pbn` | Deals (`--pbn` to override) | yes |
| `NAME.default-passes.json` | Passes made because no rule applied (`--default-passes`) | no; flags using it are skipped |
| `NAME.weird-notes.toml` | Written diagnoses (`--notes`) | no |

Outputs are `NAME.weird.pdf` and `NAME.weird.csv`. `--output` changes their
name, and `--rules` selects another rule file.

## Red flags

Flags, tiers, thresholds and wording live in
[`analysis/red-flags.toml`](../analysis/red-flags.toml). Tier 1 is the most
severe. Groups are ranked by tier weight multiplied by the number of deals. A
deal is listed once, under its worst flag, and its other flags appear in the
"Also" column. A flag marked `worklist = true` is listed separately and does not
make a deal weird. The CSV holds every finding.

Each flag uses one of the checks in
[`bridge_sim/weird_deals.py`](../bridge_sim/weird_deals.py). A new variant of an
existing check only needs a TOML entry; a new kind of check needs a function
there.

## Auction patterns

Findings are grouped by flag and auction pattern. `(call)` is an opponent's
call, their passes are left out, `P` is a pass by the side in question, and
`M`/`oM` and `m`/`om` are the first and second major or minor named.

## Diagnoses

Each group has a stable id such as `D-1c59de`. After investigating a group,
record the cause in the notes file and run the analysis again:

```toml
[notes]
"D-1c59de" = "Opener has no rule after the opponents' second suit."
```

## Limitations

- Par and double-dummy checks see all four hands, so a flagged result can come
  from sound bidding.
- The forcing-pass flag only sees forcing calls passed because no continuation
  matched.
- The artificial-bid flag is a heuristic based on the listed auctions and suit
  lengths.
- The slam check tests only for immediately cashable aces and kings.
- The missed-fit check looks at the bidding side only in uncontested auctions.
