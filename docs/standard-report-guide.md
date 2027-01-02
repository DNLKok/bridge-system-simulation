# Generating a standard report

Run the commands below from the repository root in Bash. They use the project's
virtual environment; substitute another Python 3.11+ interpreter if needed.
Install the report dependencies with
`.venv/bin/python -m pip install -r requirements.txt`. The report also uses
the workspace `bin/dealer` and
`Dealer-Version-2--main/DDS_Demo/SolveTables/TablesPBN4` executables.
PDF rendering uses WeasyPrint, not Chromium.

To find surprising results in a finished report, see
[weird-deal analysis](weird-deal-analysis.md).

## Standard run and progress

The following runs the default configuration, displays progress and errors on
stderr, and saves a copy to `/tmp/report-progress.log`:

```bash
.venv/bin/python -m bridge_sim.standard_test \
  2> >(tee /tmp/report-progress.log >&2)
```

In another terminal, watch it live with:

```bash
tail -f /tmp/report-progress.log
```

The log is overwritten at the start of each command; use different log paths
for simultaneous runs. The command prints the completed PDF and PBN paths to
stdout. By default it uses
[`simulation/standard-test.toml`](../simulation/standard-test.toml): 16 deals,
the standard-test system on both sides, a current Unix timestamp seed, 64
samples per simulated decision, 12 bidding workers, and teams scoring. The
timestamped report is written under `reports/`.

For example, to select systems and settings explicitly:

```bash
.venv/bin/python -m bridge_sim.standard_test \
  --config simulation/standard-test.toml \
  --ns-system systems/standard-2-1-gf.toml \
  --ew-system systems/standard-stayman-jacoby.toml \
  --scoring teams \
  --seed 20261128 \
  --deal-count 64 \
  --decision-simulation-n 64 \
  --bidding-workers 12 \
  --dealer-timeout 300 \
  --output reports/example.pdf \
  2> >(tee /tmp/report-progress.log >&2)
```

Use a new output path for a fresh run; an existing checkpoint for that path
prevents accidentally starting over. See [Resuming](#resuming) below.

## Command-line options

Run `.venv/bin/python -m bridge_sim.standard_test --help` for the current
command-line reference. Command-line overrides take precedence over the loaded
configuration. Relative command-line paths are relative to the working
directory, not the configuration file.

| Option | Meaning |
| --- | --- |
| `--config PATH` | Report settings TOML. Defaults to `simulation/standard-test.toml`. |
| `--north-south-system PATH`, `--ns-system PATH` | System 1 manifest, initially North-South. Overrides its path and derives its filename abbreviation from the manifest filename. |
| `--east-west-system PATH`, `--ew-system PATH` | System 2 manifest, initially East-West. Overrides its path and derives its filename abbreviation. |
| `--auction-prefix SEAT:CALL ...`, `--auction SEAT:CALL ...` | Require one auction prefix; overrides any condition in the config. See [Auction restrictions](#auction-restrictions). |
| `--ew-uncontested-only` | Keep System 2's openings and quiet continuations, but make it pass after an opposing non-pass call. Without the flag it bids normally. |
| `--scoring teams` or `--scoring par` | Two-table teams comparison or single-table North-South IMPs versus double-dummy par. Defaults to the config, or `teams` if omitted there. |
| `--seed INTEGER` | Nonnegative run seed for reproducible deal generation and simulated bidding; overrides the config or replay seed. |
| `--dealer-timeout SECONDS` | Maximum time for each Dealer process, default `300`; `0` disables the timeout. This is a CLI option, not a report TOML setting. |
| `--deal-count INTEGER` | Number of boards, at least 1. Defaults to the config, or the number of replayed boards when replaying without this option. |
| `--decision-simulation-n INTEGER` | Samples per simulation-based bidding decision, at least 1; defaults to the config. |
| `--bidding-workers INTEGER` | Parallel board-bidding processes, at least 1; defaults to the config or `12`. Use `1` for sequential bidding. Workers each hold their own systems and use more memory. |
| `--replay-deals PATH` | Reuse exact deals from a report's `.pbn` sidecar. See [Replaying deals](#replaying-deals). |
| `--output PATH` | Override the generated PDF path. Related files use the same filename stem. |
| `--resume` | Resume the saved auction checkpoint; requires `--output` with the original PDF path and matching settings. |
| `-h`, `--help` | Show help and exit. |

In teams mode System 1 plays North-South at table 1 and East-West at table 2;
System 2 takes the opposite seats. In par mode only table 1 is played.
The `--ew-uncontested-only` restriction follows System 2 at both tables.

## Auction restrictions

For one prefix, add the following to the standard command, before the stderr
redirection:

```bash
--auction-prefix N:1NT E:PASS S:2S
```

For example, the complete command is:

```bash
.venv/bin/python -m bridge_sim.standard_test \
  --ns-system systems/standard-stayman-jacoby.toml \
  --ew-system systems/always-pass.toml \
  --auction-prefix N:1NT E:PASS S:2S \
  --seed 1795878529 --deal-count 32 \
  2> >(tee /tmp/report-progress.log >&2)
```

Each entry is `SEAT:CALL`, with seats in consecutive clockwise order. Seats
may be `N`, `E`, `S`, `W` or their full names; calls include bids such as
`1NT`, `P`/`PASS`, `X`/`DOUBLE`, and `XX`/`REDOUBLE`. If the board dealer is
before the first specified seat, intervening seats must pass. The prefix is
matched against the systems' actual auction; in teams mode it is required at
table 1 only. Omitting both the CLI option and the config `[condition]`
produces an unrestricted report.

To match **any** of several prefixes, create a report TOML as described below
and use exactly one of `auction` and `auction_any` in its `[condition]`.
For example, this accepts North or South opening 1D:

```toml
[condition]
label = "NS-1D"
auction_any = [["N:1D"], ["S:1D"]]
```

Alternatives must be distinct, nonempty arrays. The runner searches for
matching deals and skips alternatives it finds impossible; a rare or
impossible condition can take longer or fail. For a ready-to-run example:

```bash
.venv/bin/python -m bridge_sim.standard_test \
  --config simulation/2-1-gf-1d-report.toml \
  2> >(tee /tmp/report-progress.log >&2)
```

One report contains deals matching any of the alternatives, not a separate
report for each. To generate separate reports, run separate configurations or
commands with distinct output paths.

## Configuration file reference

Copy [`simulation/conditional-test.toml`](../simulation/conditional-test.toml)
to a new TOML file under `simulation/`, edit it, and pass it with `--config`.
Alternatively, start with
[`simulation/standard-test.toml`](../simulation/standard-test.toml) for no
condition. The configuration must have `schema_version = 1`, `[simulation]`
and `[systems]`; `[condition]` is optional. Unknown keys are rejected.
Paths in the TOML are resolved relative to the TOML file's directory. The
following complete example shows every supported configuration key:

```toml
schema_version = 1

[simulation]
deal_count = 32
seed = 20261128
decision_simulation_n = 64
advanced_out_of_book = false
output_directory = "../reports"
scoring_mode = "teams"
bidding_workers = 12
pass_unresolved_forcing = false

[systems]
north_south = "../systems/standard-2-1-gf.toml"
north_south_abbreviation = "21GF"
east_west = "../systems/always-pass.toml"
east_west_abbreviation = "PASS"

[condition]
label = "NS-1D"
auction_any = [["N:1D"], ["S:1D"]]
```

Required `[simulation]` keys:

- `deal_count`: positive integer board count.
- `seed`: nonnegative integer, or `"unix"` to use the current Unix timestamp.
- `decision_simulation_n`: positive integer sample count per simulated decision.
- `advanced_out_of_book`: must be `false`; advanced out-of-book logic is not
  supported by this runner.
- `output_directory`: directory for automatically named PDFs and sidecars.

Optional `[simulation]` keys:

- `scoring_mode`: `"teams"` (default) or `"par"`.
- `bidding_workers`: positive integer, default `12`.
- `pass_unresolved_forcing`: boolean, default `false`. When `true`, an
  unresolved one-round forcing continuation passes rather than stopping with
  an error; use for exploratory reports.

All four `[systems]` keys are required: `north_south` and `east_west` are
system TOML paths, and their corresponding `_abbreviation` keys control
automatically generated filenames. Abbreviations and `[condition].label`
must start with a letter or digit and contain at most 16 letters, digits,
underscores or hyphens; they are converted to uppercase. A CLI system override
derives a new abbreviation from the filename rather than keeping the config's.

When `[condition]` is present, `label` and exactly one of `auction` (one
nonempty call array) or `auction_any` (a nonempty array of distinct, nonempty
call arrays) are required. The label is used in the generated filename.
`--auction-prefix` replaces the configured condition and its label.

## Replaying deals

Each completed report saves its exact deals in a `.pbn` file beside the PDF.
For example, to bid those deals again with current system rules:

```bash
.venv/bin/python -m bridge_sim.standard_test \
  --ns-system systems/standard-2-1-gf.toml \
  --ew-system systems/standard-stayman-jacoby.toml \
  --replay-deals reports/example.pbn \
  --output reports/replayed.pdf \
  2> >(tee /tmp/report-progress.log >&2)
```

The board count defaults to the number of replayed deals; the run seed is
read from the archive when available, unless explicitly overridden. Any
configured or CLI auction condition still has to match the replayed auctions.
A fixed seed and unchanged Dealer, solver, systems and simulation settings
make runs reproducible; use the PBN for exact deal identity across workspaces.
Changing the seed requests a different deal set.

## Resuming

Completed auctions are saved in a `.checkpoint` directory beside the PDF,
including before scoring and rendering. Repeat the original command and
settings with `--resume --output` pointing to the original PDF. For example,
to resume the explicit settings example above:

```bash
.venv/bin/python -m bridge_sim.standard_test \
  --config simulation/standard-test.toml \
  --ns-system systems/standard-2-1-gf.toml \
  --ew-system systems/standard-stayman-jacoby.toml \
  --scoring teams --seed 20261128 --deal-count 64 \
  --decision-simulation-n 64 --bidding-workers 12 --dealer-timeout 300 \
  --output reports/example.pdf --resume \
  2> >(tee /tmp/report-progress.log >&2)
```

For a run using `seed = "unix"`, supply its original seed with `--seed`; it is
in `manifest.json` inside the checkpoint directory. Worker count may change
when resuming. Do not run two processes against the same checkpoint. Resume
keeps previously saved auctions even after bidding rules change; use a new
output path for a clean rerun. Older single-table checkpoints require
`--scoring par`.

## Output files

- `.pdf`: report, with settings, results, deals and auctions.
- `.pbn`: exact generated deals for replay.
- `.checkpoint/`: saved auctions and run manifest for resuming.
- `.default-passes.json`: diagnostics for passes caused by missing rules or
  unresolved forcing continuations.
- `.forcing-passes.txt`: unresolved one-round forcing passes, written when
  `pass_unresolved_forcing = true`.

The report uses the standard repeating 16-board dealer and vulnerability
cycle. Conditional reports preserve this rotation; the condition is applied
to the actual table-1 auction. For further detail on report statistics, see
the [README](../README.md#running-reproducible-standard-reports).
