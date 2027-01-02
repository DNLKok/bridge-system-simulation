# bridge-system-simulation

A bridge bidding system simulation environment for bidding agreement optimization

## Current implementation

The auction-only implementation includes a TOML 1NT system that bids 1NT
with 15-17 HCP and a balanced shape when legal, otherwise passing. It also
includes a passout system that passes except when passing would end the
auction, where it chooses the cheapest legal non-pass call (double, redouble,
or contract bid). See
[systems/one-no-trump-15-17.toml](systems/one-no-trump-15-17.toml) and
[systems/passout-cheapest-call.toml](systems/passout-cheapest-call.toml).

Run an auction by loading one system for each partnership and calling
`bridge_sim.run_auction(deal, north_south_system, east_west_system)`. A
profile-only `Deal` can be used for auction tests; `PBNBoard` retains full cards
and board metadata from dealer output while exposing the same hand-profile
interface. The project reuses `dealer` rather than implementing a deal
generator.

Install the test dependencies and run the full suite with:

```sh
python -m pip install -r requirements-dev.txt
python -m pytest
```

The project defaults to eight pytest-xdist workers, including **Run All Tests**
in VS Code when the selected interpreter has the test dependencies. To run a
small selection serially, pass `-n 0` and the test file or node ID.

Install the PDF-rendering dependency with:

```sh
python -m pip install -r requirements.txt
```

Standard report PDFs are rendered in-process with WeasyPrint; Chromium is not
required.

## Running reproducible standard reports

For a complete command and configuration reference, including progress
monitoring, auction restrictions, replay and resume, see the
[standard report guide](docs/standard-report-guide.md).

Pass system TOML paths, an optional auction prefix, a fixed seed, and optional
simulation sizes directly to the report command:

```sh
python -m bridge_sim.standard_test \
  --ns-system systems/standard-stayman-jacoby.toml \
  --ew-system systems/standard-stayman-jacoby.toml \
  --auction-prefix N:1NT E:PASS S:2S \
  --seed 1795878529 \
  --deal-count 64 \
  --decision-simulation-n 64
```

The auction prefix uses clockwise `SEAT:CALL` entries. Omit it for an
unconditional standard run. Deal count and decision simulation size default
from `simulation/standard-test.toml`.

Board auctions use up to 12 worker processes by default. Override this with
`--bidding-workers N` or `bidding_workers = N` in the TOML `[simulation]`
section; use `1` for sequential bidding. Each worker holds its own systems,
so parallel runs use more memory and may be slower for small reports.
Conditional reports generate and bid candidates in parallel, accepting boards
in order and retrying duplicates to preserve deterministic deal selection.
Checkpoints are saved in board order, and the worker count can be changed when
resuming.

For a full-vs-uncontested comparison, `--ew-uncontested-only` keeps the
configured East–West system (System 2 in teams mode) for openings and quiet
continuations, but makes it pass once its opponents have bid, doubled, or
redoubled. For example, run
`python -m bridge_sim.standard_test --config simulation/dutch-doubleton-512.toml --ew-uncontested-only`.
Omit the flag for full Dutch Doubleton on both sides. Pass a different
`--seed` to generate a different set of deals.

By default, teams scoring plays each deal twice: System 1 (the configured
North-South system) plays North-South at table 1 and East-West at table 2.
System 2 takes the opposite seats. The board result is table 1's North-South
score minus table 2's North-South score, converted to IMPs for System 1.
The first page reports the average and a 95% normal-approximation confidence
interval. Each board shows both auctions and scores. Passed-out deals score
zero at that table. The usual outcome statistics describe table 1.

The second summary page selects the ten strength-and-shape combinations with
the largest absolute total IMP swing, then lists them from the largest gain
to the largest loss for System 1 over System 2. It shows frequency and
average IMPs per matching partnership-deal; gains are green and losses red.
Each system's score
for North-South hands is its board IMP result; its score for East-West hands
is the opposite. Each matching partnership counts once per deal, even if both
players match. Frequency is measured against twice the deal count. These
rankings are exploratory, not statistical-significance tests.

Strength buckets are below opening, minimum opening through 14 HCP, 15–17,
18–21 and 22+. Opening strength means 12+ HCP or HCP plus the two longest
suits totalling at least 20. Shapes are mutually exclusive: balanced
(4333, 4432, 5332), three-suited (4441, 5440), long two-suiter (5-5 or
longer), single-suiter (6+ with all other suits at most three), short
two-suiter (a 5+ card suit and a four-card suit), and Other. Balanced
and three-suited shapes take priority over overlapping short two-suiters.

Use `--scoring par`, or `scoring_mode = "par"` in `[simulation]`, to retain
the single-table report and North-South IMPs versus double-dummy par. Set
`scoring_mode = "teams"` explicitly to select the default. In a conditional
teams report, deals are selected by the configured auction at table 1; the
same deals are then played at table 2 without requiring that auction again.

For each system, the summary also estimates the first-seat opening percentage,
mean opening-call index (pass = 0, 1C = 1, 1D = 2, ..., 2C = 6), and
the HCP at which 50% of hands open. These estimates use the same separate,
fixed-seed sample of 16,384 random hands. Each seat is treated as dealer, and
half of the hands are vulnerable.
The sample excludes rules that cannot apply to an empty first-seat auction
wherever safe; the full bidding systems are still used for the report auctions.
The sample seed changes if it
matches a known report-deal seed. The sample is separate from the report deals,
including for conditional and replayed reports. The HCP estimate uses
the highest crossing between adjacent HCP values from 9 through 15 and linear
interpolation; two adjacent 50% rates give their midpoint. If every rate is
above or below 50%, the report shows <9 or >15 respectively. If the threshold
otherwise cannot be determined, it shows unavailable. These are sample
estimates, not exact system constants.

The report command writes per-deal auction progress and double-dummy phase
markers to stderr. Each Dealer process has a five-minute timeout by default;
override it with `--dealer-timeout SECONDS`, or use `--dealer-timeout 0` to
disable the deadline.

The report saves each completed deal, its auction or both teams auctions, and
default-pass diagnostics before moving to the next board. If it stops, repeat the original command
with `--resume --output <original-report.pdf>` and the original settings.
Use `--seed` with the original seed if the config uses `"unix"`; the seed
is in `manifest.json` inside the `.checkpoint` directory beside the PDF.
Resume reuses completed auctions without bidding them again, even if the
failure happened during scoring or PDF rendering. Do not run two processes
against the same checkpoint. For a clean rerun after changing bidding rules,
use a new output path; resume deliberately keeps the previously saved auctions.
Older single-table checkpoints require `--scoring par` when resumed.

Every report writes a `.default-passes.json` file beside the PDF. It records
each pass caused by no rule selecting a call or an unresolved forcing continuation in
the played auctions, including the board, table, system, hand and preceding
auction. Rule-selected passes, configured uncontested-only passes, simulations
and the separate opening sample are excluded. When resuming an older checkpoint without these records,
`complete` is false and `unavailable_auctions` identifies the missing data.

Every report also saves the exact generated PBN deals beside the PDF using the
same filename stem. To replay those deals with current bidding rules, pass
that PBN file with `--replay-deals`; the board count and run seed are read from
the archive unless overridden:

```sh
python -m bridge_sim.standard_test \
  --ns-system systems/standard-stayman-jacoby.toml \
  --ew-system systems/standard-stayman-jacoby.toml \
  --auction-prefix N:1NT E:PASS S:2S \
  --replay-deals "reports/<previous-report-stem>.pbn"
```

When `pass_unresolved_forcing = true`, the runner also writes a
`.forcing-passes.txt` file beside the PDF. It lists each board and auction
prefix where a one-round forcing continuation was missing and the system
passed as a result.

A fixed seed makes runs repeatable with the same Dealer, solver, systems, and
simulation settings. Within the same workspace, the runner also caches deal
sets by seed, board count, and auction prefix, so repeating those inputs reuses
the exact boards even if the bidding systems have changed. Change the seed to
request a new deal set. For exact deal identity in another workspace, replay
the saved PBN archive; replace the PBN path above with the sidecar from the
earlier matching run. The PDF includes its generation time, so the file bytes
themselves will differ between runs.

TOML parsing uses Python's standard-library `tomllib` (Python 3.11 or newer).
Schema version 2 system files explicitly set `out_of_book` to either `"never"`
or `"when_no_rule_matches"`. An in-book 1NT system uses
`out_of_book = "never"` with `default_call = "PASS"`; a system that delegates
unmatched situations to the model assistant uses
`out_of_book = "when_no_rule_matches"` and omits `default_call`. Version 1
legacy single-rule 1NT files remain supported and are treated as always in
book. The former `strategy = "passout"` shortcut is not supported; the passout
example now stores its ordered call preferences in a module file.
Modular system manifests use `kind = "system"` and list ordered, version-pinned
modules by ID and relative TOML path. The first module rule that matches and
selects a legal call wins; `on_no_match` explicitly supplies the fallback.
Modules can similarly import version-pinned modules using `[[imports]]` with
paths relative to the importing file. Imported rules and public signals share
the importing module's opening activation, which must match the imported
modules' activation. Rules default to local order followed by import order.
An explicit `rules = []` defines an inactive module while its rules are being
developed; it neither bids nor adds public signals.
If `rule_order` is present, it must list every local and imported rule ID
exactly once, in priority order. Duplicate rule IDs and cyclic imports are
rejected.
An import may override named `strength_ranges` throughout the imported module
and its imports, and override individual rules' HCP bounds with
`rule_hcp_ranges`. A named range can be disabled with `{ disabled = true }`:
rules referencing only disabled ranges cannot match, while rules referencing
multiple ranges retain their enabled alternatives. A public signal can use
`strength = "range_name"` instead of explicit HCP bounds to advertise an
enabled named range. To reuse a module after a different auction, an import can
specify both `partner_opening_calls` and `after_opening_prefix`; the prefix
includes the intervening calls through the bid replacing the imported opening.
Its rules and public signals are then scoped to that full auction.
To import the same module more than once, use distinct `rule_id_prefix`
strings to namespace the imported rule IDs. HCP overrides refer to the
original IDs; a `rule_order` in the importing module uses the prefixed IDs.
An `auction_remap` import selects rules and signals for one exact opening and
auction suffix, then substitutes a suffix with the same seat alignment and the
listed partner opening activation. This lets a module reuse continuations after interference.
Set `include_descendants = true` to remap longer auctions beginning with that
suffix as well. With a two-call suffix, `fourth_seat_jumps_only = true`
limits this to fourth-seat jumps in a previously unbid suit; it requires
`include_descendants = true`. To reuse an opponent-opening continuation
after our opening, `target_opening_call` changes the opening; the target suffix
must include the original opposing opening and the source suffix at the same
seats. Unbid-suit simulation in the imported rules starts at that original
opposing opening.
An import can add a stopper requirement to individual rules by original ID
with `rule_stopper_requirements = { rule-id = "hearts" }`; the requirement
also applies to Dealer constraints. Modules may list four-call prefixes in
`simulation_preserve_opponents` to retain the opponents' observed calls when
sampling continuations of those auctions. The built-in
[simulation policy](systems/simulation-policy.toml) records the default
exceptions to opponent sampling and the auction-specific pass/blast/invite
patterns shared by systems.
The policy's `notrump_stoppers` table maps public tags to stopper requirements
for generic game and limited-hand notrump choices. An entry with
`first_only = true` applies only until either partner's first notrump bid.
Tags such as `game_force_exclude_hearts`
exclude that suit from generic game-force game choices.
The fourth-seat advancing module uses `fourth_seat_advances = true` on imports
of the four direct advancing modules. The adaptation keeps their rules and
public signals tied to the full auction, including the initial pass and
opponents' response.
Public signals may use `establishes_one_round_force = true`: partner must act
once unless an opponent intervenes first. If no continuation is configured,
the system reports an error instead of passing.
An opening-double-response signal may set `uncontested_continuation = true`
to reuse the composing system's uncontested continuations after that response.
`continuation_responder_passed = true` additionally uses the passed-responder
continuations without changing the actual auction.
For example, a module activated by 2C can reuse 2NT responses after
2C-2D-2NT with:

```toml
[[imports]]
id = "2nt-responses"
version = "1.0.0"
path = "2nt-responses.toml" # Relative to the importing module
partner_opening_calls = ["2C"]
after_opening_prefix = ["PASS", "2D", "PASS", "2NT"]
strength_ranges = { weak = { min_hcp = 0, max_hcp = 2 }, game_forcing = { min_hcp = 3, max_hcp = 8 }, slam_interest = { min_hcp = 9 }, opener = { min_hcp = 22, max_hcp = 23 } }
```

For a 24+ balanced opener with no weak range, use
`weak = { disabled = true }`, `game_forcing = { min_hcp = 0, max_hcp = 6 }`,
`slam_interest = { min_hcp = 7 }`, and `opener = { min_hcp = 24 }`, with
the corresponding auction prefix. The `opener` range also adjusts the
public HCP signals in the both-minors continuation.
System module references may set `enabled_auctions` to restrict the module to
specific auction histories. Each array starts with the opening bid and includes
all subsequent calls, including opponents' passes; passes before the opening
are ignored. The reserved `ANY_BID` entry matches any contract bid at that
position. An empty array disables the module. Omitting the option leaves it
enabled at all auctions where its normal conditions match. The same pattern
token is supported in `after_opening_calls_any` rule conditions and public
signals.
Modules with `partner_opening_calls` may also set `allow_opening = true` to
apply their rules when the auction contains only passes; imported rules must
then require an opening auction.
The 1NT and passout examples remain separate systems, each referencing its own
module. Their rules are data in [systems/modules/](systems/modules/); the
loader interprets the shared rule vocabulary. Existing single-system TOML
1NT files remain loadable.
The [2NT system](systems/2nt-system.toml) composes the
[2NT module](systems/modules/2nt-system.toml), which opens balanced 20-21 HCP
hands and imports the reusable [2NT responses](systems/modules/2nt-responses.toml).
The response module imports [Puppet Stayman](systems/modules/puppet-stayman.toml),
[Jacoby three-level transfers](systems/modules/gf-jacoby-3-transfers.toml),
[both-minors 3S](systems/modules/both-minors-3S.toml), and
[Lisbon transfers](systems/modules/lisbon-transfers.toml). It handles weak
0-3 HCP, game-forcing 4-9 HCP, and slam-interest 10+ HCP continuations after
an uncontested 2NT opening. Every response bid establishes a game force, and
the system includes the generic game-force continuation. The four-level
transfers establish a fit in the announced suit: 4C hearts, 4D spades,
4H clubs, and 4S diamonds. With no four-card major, 4H/4S show a 7+ card
minor with 0-9 HCP or a 6+ card minor with 10+ HCP; the slam-interest minor
responses take priority over 4NT. Over 4H or 4S, opener simulates 4NT against
5C or 5D respectively and bids the winner, favoring 4NT on a tie.
Dutch Doubleton also uses these conventions after a natural 2NT overcall
of an opposing weak 2D, 2H, or 2S, in direct or balancing seat, when the
next opponent passes. The overcaller shows 16-19 HCP, balanced with a
stopper; advancer uses 0-7 weak, 8-13 game forcing, and 14+ slam interest,
with no invitational range. This does not apply to the Lebensohl 2NT relay
after a takeout double.
NT responses reject 5-card majors; a 4-card major
is allowed only with a balanced 4-3-3-3 or 4-4-3-2 shape, and a doubleton in
the latter shape must contain at least 1 HCP. Card-derived hand profiles supply
the per-suit HCP needed to test this doubleton condition. When both qualify,
3S takes priority over 3NT except with 5-4-2-2 shape, which prefers 3NT
(or 4NT with slam interest). With 0-3 HCP and a 5+ card major, responder
simulates passing 2NT against game in each qualifying major, with opener as
declarer. If a major game wins, responder bids its three-level transfer (3D
for hearts, 3H for spades); otherwise responder passes. Passing wins ties
against game, and spades wins ties between major games. Over 3H (spades),
opener bids 3S with exactly three spades, 3NT with two or fewer, and with four
or more bids the lowest four-level suit containing an ace or king, or 4S if
none. Over 3D (hearts), the corresponding rebids are 3H with three hearts,
3S with two hearts and five spades, and 3NT otherwise with at most two hearts.
With four or more hearts, opener bids the lowest four-level suit containing an
ace or king, except that with exactly four hearts a lowest spade control is
shown by 4H; without an ace or king opener also bids 4H. Completion or
superacceptance confirms the transferred-major fit. Evaluating a superaccept
requires per-suit honors in the hand profile. Over 3S, opener simulates 3NT,
5C, and 5D, declaring each. A winning 3NT is bid directly; a winning minor
game is shown by 4C or 4D, confirming that minor fit. Ties favor 3NT, then
clubs.
Over 3C, opener bids a five-card major, 3D with a four-card major and no
five-card major, or 3NT with neither. After 3D, responder bids 3H with only
four spades, 3S with only four hearts, 4D with both, or 3NT with neither.
Over 4D, opener confirms a four-card major fit; with both majors opener bids
the one with more suit HCP, favoring hearts on a tie. Over opener's 3H or 3S,
responder raises with three-card support; without support, responder bids 4C
or 4D with slam interest and a five-card minor, otherwise 3NT.
The [Dutch Doubleton module](systems/modules/dutch-doubleton.toml) defines
responses to an uncontested 1C opening. With 0-7 HCP, five or more diamonds
and four or more clubs, responder bids 1D if diamonds are at least as long
as clubs. Otherwise, in priority order, 4-8 HCP with six
spades, hearts, or diamonds bids 2S, 2H, or 2D; with 7-8 HCP the 2D response
denies a four-card major. A five-card club suit with 12+ HCP bids 2C without
establishing a fit; it is game-forcing by an unpassed hand. With 0-5 HCP, six clubs or five
clubs and four diamonds bids 2NT, establishing a club fit even if it is only
a seven-card fit. With 6-8 HCP, five clubs and no four-card major bids 3C.
With 8-11 HCP and exactly 4=4 majors, responder bids 1D. With 12+ HCP,
five or more diamonds and a major, responder bids 1D if diamonds are strictly
longer than both majors. Otherwise, hands with 8+ HCP and a four-card major
bid the longer major, preferring hearts with
4=4 and spades with a 5-5 or longer tie. With 0-4 HCP and four clubs,
responder passes; 9-11 HCP and five clubs bids 1NT if no earlier rule applies,
or 2C by a passed hand. A passed hand never responds 1NT.
Remaining 0-7 HCP hands, hands with four diamonds, and balanced hands with
8+ HCP bid 1D. After an unpassed 1C-1NT response, opener with at most 13 HCP
simulates passing 1NT against rebidding 2C; neither choice establishes a game
force. After the 2C choice, an unpassed responder always passes. With 14+ HCP,
opener establishes a game force: bid 2NT when balanced,
otherwise the cheapest unbid four-card suit, or 3C if none is available.
After the weak 1C-2NT raise, opener simulates 3C, 5C and 3NT and bids the
winner. Responder passes over 3C. After 1C-3C, opener
simulates passing, 3NT and 5C.

After `1X-(PASS)-1NT-(natural suit overcall)`, cue-bids and artificial
overcalls are outside this treatment; other suit overcalls are assumed natural.
Over a two- or three-level overcall, opener with 18+ bids 3NT with a stopper
or makes a game-forcing cue-bid without one. Otherwise, an unbalanced takeout
double requires at most two cards in their suit, at least three in each other
suit, and 13+ HCP over a two-level overcall or 15+ over a three-level
overcall. Responder simulates defending against available suit partscores and
games, and includes 3NT with a stopper.

Other unbalanced openers bid the cheapest qualifying suit: a new four-card
suit or a six-card opening suit. At the two level, a bid at or below two of
the opening suit shows 12-17 HCP; bids above it and all three-level bids show
15-17. These bids are non-forcing. Other hands pass. Over a natural 4C or
higher, the takeout double takes priority; balanced 18-19 may also double
with the same takeout shape. Other unbalanced hands with 14+ and a five-card
suit simulate pass versus the cheapest legal bid in each such suit. Pass
uses the standard assumption that an undoubled contract is doubled if down.

After `1X-(PASS)-1NT-(DOUBLE)`, opener compares passing 1NT doubled against
two-level contracts in four-card suits; with 18+, game contracts are also
considered. If a suit wins, opener redoubles as SOS with three-card support
for at least three suits including spades, otherwise bids the winning suit.
After the SOS redouble and a pass, responder bids their longest suit at the
two level, cheapest on ties. Opener passes with three-card support, or moves
to the next suit; responder then uses the existing expected-fit runout.
Natural fourth-seat notrump overcalls remain undefined here.

After 1C-1H or 1C-1S, opener's 3M, 4C, splinter or 4M establishes a major
fit and a game force; the generic game-force module handles the continuation.
The 4C rebid shows a good club suit rather than a splinter.
After 1C-1H; 1S, responder with 4+ spades raises to 2S with 8-9 HCP or 3S
with 10-11, both invitational. With 12+ and a club or diamond splinter
(at most one card and at most 2 HCP in that suit), responder bids 4D or 4C,
preferring 4D if both qualify; each establishes a spade fit and game force.
Without four spades, responder bids 2H with 9-11 and 6+ hearts, 3C with
10-11 and 3+ clubs, or 2C with 8-9 and 3+ clubs, in that order. Otherwise,
10-11 bids 2NT and 8-9 bids 1NT; all these bids are invitational. With 12+
and no splinter, responder bids artificial game-forcing 2D.
Over 2D, opener bids 2S with 5+ spades, 2H with 3+ hearts, 3D with 4+
diamonds, 3C with 6+ clubs, or 2NT otherwise, in that order; the generic
game-force continuation then applies.
After 1C-1D, opener bids 1H with 12-14 balanced or unbalanced four-card hearts,
otherwise 1S with unbalanced four-card spades; 18-19 balanced bids 1NT. Without
a four-card major, opener bids 2C with at most 15 and exactly 4D-5C, 2D with
16+ and at least 4D-5C, or with six clubs bids 2C with at most 14, 3C with
15-17, and 2NT with 18+. These rules apply in that order.

After `1C-(P)-1D-(X)`, ignore the double and use the constructive system.
After `1C-(P)-1D-(1NT)`, opener doubles with 18+ HCP, bids 2C with 13-15
and 6+ clubs, bids 3C with 16-17 and 6+ clubs, and passes otherwise. The double
takes priority with 18 HCP and six clubs. Responder passes the double, uses
pass/blast/invite after 2C, and uses the limited-hand continuation after 3C.

After `1C-P-1D-(1H)`, 12-14 balanced passes; 18-19 balanced bids 1NT with a
heart stopper and doubles without one, even with four or only two spades.
Unbalanced hands with four spades bid 1S, except that exactly five clubs and
four hearts pass. With 2=4=2=5, 17-19 bids 1NT and 20+ bids 3NT with a heart
stopper; otherwise it passes. With no four-card major, 5C-4D bids 2D with 16+,
or doubles with 12-15 and three spades; a doubleton spade passes. Six clubs
rebid 2C through 14, 3C with 15-17, and with 18+ bid 2NT with a heart stopper
or game-forcing 2H without one. The 3C rebid is limited and uses the generic
limited-hand continuation. Other strong hands with three spades and no natural
action double.

After `1C-(P)-1D-(1H); P-(P)`, responder bids 1S with 5+ HCP and four
spades. Otherwise, with at least five diamonds and four clubs, responder bids
2C with 5-9 or 3C with 10-11; with six diamonds, 9-11 bids 2D. In that
order, 2C takes priority over 2D at 9 and 3C over 2D at 10-11. Without an
earlier suit bid, 12+ bids game-forcing 3NT with a heart stopper or 2H without
one. With 8-11 and at most two hearts, responder doubles; with 10-11 and no
stopper, responder also doubles with longer hearts. Otherwise, responder bids
2NT with 10-11 and a stopper, 1NT with 6-9 and a stopper, or passes. The
minor-suit and natural notrump responses are limited.

After the double, responder uses takeout-double-style advances, requiring five
spades for a spade bid, cues with 11+, or passes with five hearts. After the
2H cue, opener's 3C is limited and uses the generic limited-hand continuation.
After 1S or 2C, responder's 2H is game-forcing; after 1NT, the 1NT system
remains on, including transfers to either major, without requiring responder to
have a heart stopper. After `2C-(P)-2H-(P)`, opener bids 2NT with a heart
stopper, 3D without one and with four diamonds, or 3C otherwise; responder
then uses the generic game-force continuation. After the 2D reverse, 2H is
unavailable. Elsewhere in this sequence, responder's natural notrump rebids
after 1S, 2C or 2D require a heart stopper; artificial notrump relays are
unaffected.

After `1C-(P)-1D-(1S)`, use the corresponding 1H-interference treatment with
spades as the opposing suit and stopper requirement, except that an unbalanced
hand with four hearts doubles below 17 HCP or reverses to 2H with 17+; the
reverse forces one round. The 4S-5C pass takes priority over double, but not
over the reverse. After opener passes, responder's 2H is game-forcing with
5+ diamonds and 4+ hearts, ahead of the minor-suit and other game-force
responses; weaker heart suits are not shown. After opener doubles, a 2H
advance requires four hearts. After opener's 2C, 2H is third-suit game-forcing
and 2NT is natural and invitational. After `2C-(P)-2H-(P)`, opener bids 2NT
with a spade stopper, 3D without one and with four diamonds, or 3C otherwise;
responder then uses the generic game-force continuation. After a 2D or 2H
reverse, 2S is unavailable; use the normal reverse structure, with 3S for a
game-forcing hand lacking a spade stopper and the other available bids. The
1NT system remains on after opener's 1NT.

After `1C-(P)-1D-(2C)`, opener bids limited 2NT with 18-19 HCP, three or
more clubs and a club stopper. Opener doubles with exactly two clubs, or with
18-19 balanced, exactly three clubs, at least three cards in each major and
no club stopper; other hands pass. After the double, responder compares pass,
3NT and the two-level and game bids in diamonds, hearts and spades with at
least four cards in the suit. After 2NT, responder uses limited-hand logic.

After `1C-(P)-1D-(2D)`, opener doubles with at least 4-3 in the majors and
at most two diamonds. Otherwise an unbalanced hand with 13+ and a four-card
major bids that major at the two level, forcing one round. Otherwise, with
six or more clubs, 15-17 bids limited 3C and 18+ bids game-forcing 3NT with
a diamond stopper or 3D without one. Other hands pass. These actions have the
priority stated; hearts precede spades when both major bids qualify.
After the double, responder compares pass and 3NT with the cheapest and game
bids in a major of four or more cards or clubs of three or more cards.

After the 2H/2S rebid, responder uses the reverse structure, requiring 10 HCP
to force game. Below 10, a fit simulation chooses a direct game if game wins
and otherwise the weak 2NT relay. The 3D cue is game-forcing; responder's
direct 3NT requires a diamond stopper. After the weak relay, use the normal
reverse continuations.

The Dutch Doubleton opponent system does not yet define the opposing 2C or 2D
overcall in these auctions. Sampling therefore needs an opponent system that
defines the bid, or an explicitly unconstrained overcall entry.

After `1C-(P)-1D-(2H or higher suit bid)` through the four-level, opener's
takeout double uses the corresponding preempt-opening double shapes, with at
least 15 HCP and the existing higher minimum where applicable. Continuations
are the same as after the preempt-opening double. With a stopper, 2NT when
available shows 18-19 HCP and is limited.

With 6+ clubs and 16-18 HCP, opener bids 3C when available. With 6+ clubs and
19+, opener bids 3NT with a stopper or cues without one; both are game-forcing.
Over 3C itself, a 16-18 HCP six-club hand passes unless another action applies.
Above 3C, a 16+ HCP six-club hand compares pass, 3NT, 4C and 5C when legal.
The simulated 3NT and 5C are game-forcing; 4C is limited and nonforcing.
Six-club actions take priority over 2NT, which takes priority over double.
Opposing notrump bids and bids at the five-level or higher are not covered by
this treatment.

After 1C-1D-1S, the 0-7 HCP diamond-club hand described above bids 2C,
even with four spades. Otherwise, responder raises spades to 2S with 6-9 or 3S with 10-11 and
four-card support, or passes with 0-5 and support. Without an earlier spade
raise or pass, responder bids 2D with 9-11 and six diamonds, 2C with at most
9 and three clubs, passes other hands with at most 5, bids 1NT with other
6-9 hands, 2NT with other 10-11 hands, or game-forcing 2H with 12+.
Both spade raises establish a fit.

After 1C-1D-1H, responder bids 1NT with 6-11 and 4=4 majors, 2H with 5-7 and
five hearts, 2D with 9-11 and six diamonds, 2C with at most 9 and at least
5D-4C, passes with at most 7 and four hearts, or bids 1S otherwise, in that
order. Over 2H, opener uses the limited-hand continuation. Over 1S, opener
bids 1NT with 12-14 balanced; otherwise, with at most
three spades, four hearts and five clubs, bids 2C with at most 15 or 2H with
16+. With 4=4=1=4 or 4=4=0=5, opener bids 2D with at most 15 or 2S with 16+.
After 1C-1D-2NT, responder simulates pass, 3C, 3NT and 5C.

After 1C-1D-1NT, the 1NT-opening structure is reused with responder ranges
0-5 weak, 6 invitational, 7-11 game-forcing and 12+ slam interest. Opener is
minimum with 18 HCP and maximum with 19 for its invitation and super-accept
rules. As an exception, the 0-7 HCP diamond-club hand passes with exactly
five diamonds; with six or more, it uses the existing 3C diamond transfer
with 0-5 or 7 HCP, or the invitational 3D with 6 HCP.
After 1C-1D-1H-1S-1NT, the same structure uses 0-10 weak, 11
invitational, 12-17 game-forcing and 18+ slam interest; opener is minimum
with 12 HCP and maximum with 13-14. Both adaptations use the same generic
invitation handling as a 1NT opening, subject to the same higher-priority
limited-hand simulations. Later game-forcing continuations use generic logic.
The [Dutch Doubleton system](systems/dutch-doubleton.toml)
combines these responses with the standard 2/1 GF system's other modules,
traditional preempts, overcalls and takeout doubles, strong 2C, and the
1NT and 2NT response systems.
After a passed responder's 1D-2C, opener with at most 13 HCP passes with at
most five diamonds; with six or more, opener simulates pass versus 2D. Over
2D, responder simulates pass versus 3C using opener's maximum 13 HCP and six
or more diamonds; opener passes 3C. With 14+ HCP, opener bids 2H with four
hearts, 2S with four spades, 2NT when balanced, 3C with three clubs, or 3D
with six diamonds, in that order. These rebids establish a game force, and
3C confirms the club fit; the generic game-force continuation then applies.
The [game-forcing inverted minor module](systems/modules/gf-inverted-minor.toml)
handles opener's rebid after uncontested 1C-2C or 1D-2D. Opposite a passed
responder, opener passes with at most 12 HCP; any other rebid establishes a
game force and requires 13+ HCP. Opposite an unpassed responder, 2C or 2D
already establishes a game force and opener cannot pass. Opener bids 2NT when
balanced; otherwise opener bids the cheapest unbid four-card suit, or raises
the minor if no such suit is available. Later game-forcing continuations use
the generic game-force module. The standard 2/1 GF system includes the
inverted-minor module before that generic continuation.
The [1m-1M module](systems/modules/1m-1M.toml) handles opener's rebids after
an uncontested minor opening and major response. Four-card support is raised
to 2M with up to 14 HCP or 3M with 15-17; with 18+ and an unbalanced hand,
opener shows a six-card minor containing at least 8 suit HCP at the four level,
otherwise makes the cheapest qualifying splinter, or bids 4M. A splinter is in
an unbid suit between 3M and 4M, with at most one card and at most 2 suit HCP.
The 3M, 4C, 4D, splinter and 4M support rebids establish a major fit and a
game force, including 1D-1M-4D and 1C-1M-4C.
Other balanced hands bid 1NT with 12-14 or game-forcing 2NT with 18-19.
Unbalanced hands with three-card support and up to 14 HCP raise to 2M; otherwise,
opener shows four spades over 1H, or reverses into 2H after 1D-1S with 16+ HCP,
four hearts and five diamonds. With 15 HCP, 3=4=5=1 and 3=4=6=0 also reverse
into 2H. This reverse is not game-forcing. Otherwise four clubs after 1D are
shown by 2C, or game-forcing 3C with 18+. After 1C, a reverse with 16+, four
cards in the new suit and at least five clubs is game-forcing. On 1C-1S, 15 HCP with
3=4=1=5 or 3=4=0=6 also reverses into 2H and establishes a game force.
Remaining five-card opening minors are rebid
at the two level; six-card minors are rebid at the two level with up to 14 HCP,
the three level with 15-17, or with 18+ as 2D after 1C and 3NT after 1D.
Earlier rebids retain priority; the 1C-1M-2D rebid is game-forcing and need not
show diamonds. The standard 2/1 GF system
includes this module before the generic game-force continuation.

The Dutch Doubleton [competitive opener rebids](systems/modules/competitive-opener-rebids.toml)
apply after the listed one-level overcalls and negative doubles, or after an
opposing double and a natural one-level major response, when opener's RHO
passes. Opener shows a known major fit first, using 2M through 14 HCP and a
forcing cue with extras where available. Without a cue, 3M shows 15-17 and
4M shows 18+; after `1C-(1D)-X`, 2D is not used as a cue. Responder uses
2M as the signoff if available over a fit cue, or simulates 3M versus 4M
if the cue has passed 2M.

After `1D-(1H/1S)-3D` and weak three-level major raises over a direct
double or one-level or two-level suit overcall, opener uses the generic
limited-hand continuation. Opener passes a direct raise to major-suit game
after interference; slam bidding is not yet implemented. After a minor
opening and a 1M overcall, or `1H-(3C)`, a 3NT response uses the generic
game-force continuation.
After `1X-(1NT)-X-(P)`, opener simulates passing 1NT doubled against
partscores and games in each suit of at least four cards, including X.

After `1X-(Pass)-1M` and a natural three- through five-level overcall in a
new suit, opener with a known eight-card major fit compares 3M with 4M if
3M is legal; otherwise opener compares passing with the cheapest major bid.
Without that fit, a takeout double takes priority with 15+ HCP, at most two
cards in the overcall suit, at most six in every suit, 3+ in each unbid suit
and a known seven-card fit with responder. A new suit at the three-level, or
the cheapest level over higher interference, is game-forcing with 17+ HCP
and four cards or 16+ and five. With six cards in the opening
suit, opener compares its rebid and game; if the three-level rebid is blocked,
passing is considered. Stopped 3NT is also considered when legal. A non-game
opening-suit rebid is invitational, publicly 14-17 HCP; responder uses the
limited-hand continuation, with new suit bids game-forcing. Otherwise opener
compares passing with stopped 3NT when legal, publicly showing 17+ for 3NT.
These public HCP ranges do not restrict simulation choices.

After the takeout double and a pass, responder compares defending doubled
with eligible suit contracts and stopped 3NT when legal. Responder needs 5+
cards in their previously bid major and 4+ in another suit. All simulations
in this family retain both opponents' actual calls.

The same structure also handles `1C/1D-(Pass)-1H-(2S)` and
`1C/1D-(X)-1H-(2S)`. Following a direct double and a natural one-level
major response to `1C`, `1D` or `1H`, it also handles three- through
five-level jumps in a new suit, without changing the meanings of the earlier
calls. After
`1C-(1D)-1H-(2S/3S/4S/5S)`, the direct diamond overcall determines the stopper
requirement, and diamonds are not treated as a natural suit for our side.
Over 2S, opener cues 3D with 17+ HCP and no diamond stopper, subject to the
fit and takeout-double priorities; the cue is game-forcing. No stopper-asking
cue is made above 3NT. After `1X-(X)-1NT`, a fourth-seat jump in a new
suit reuses the corresponding `1X-(Pass)-1NT` interference treatment,
including its continuations and the actual earlier call meanings. Other
two-sided jump auctions are not yet covered by this treatment. Dealer-based
simulations still require the opponents' calls to have defined meanings; for
example, the current opponent system does not define the jumps to 3S or higher
in this auction.

The [support-double module](systems/modules/support-doubles.toml) applies after
a one-level opening and a one-level major response, or a negative double of a
one-level major overcall showing the other major, when fourth seat doubles or
bids below two of the shown major. It does not cover `1C-(1D)-X` or
`1D-(2C)-X`, where responder's double does not identify a single major.
With exactly three-card support, opener
must double a bid or redouble a double, regardless of strength. With four or
more, opener bids 2M through 14 HCP, invitational 3M with 15–17, or 4M with
18+. With at most two cards, opener uses natural rebids or passes.
With 5422 or 5431 shape, a five-card rebid of opener's suit requires 15+ HCP;
rebids with six or more cards are unchanged. A balanced
notrump rebid shows 18–19 and uses the cheapest legal notrump. When opponents
have shown two suits, only the direct overcall requires a stopper and serves
as the cue; otherwise their one shown suit does. In particular, after
`1m-(X)-1H-(X)`, the second double shows spades for this purpose, so 1S is
the cue. A balanced minimum can pass instead.
With 18+ HCP and six cards in the opening suit, opener bids 3NT with the
relevant suit stopped. Without the stopper, strong natural rebids, including
reverses, take priority over a game-forcing cue. This 3NT is not restricted
to balanced 18–19.

After a support double or redouble and a pass, responder uses pass/blast/invite
simulations, with 2M as the default partscore even with four cards. Passing,
including for penalty, is also considered. The simulations compare eligible
new suits and returns to opener's minor; new suits show 9–11 HCP and four cards
at the one level or five at the two or three level, nonforcing. A return to 1C
requires five clubs, and a return to 1D requires three diamonds. Two of opener's
minor publicly shows 6–9, three shows 10–11, and diamonds take priority over an
invitational 2NT. No natural return to opener's hearts is used. Natural bids in
opponents' suits are excluded, except for the shown major.

Responder's 2NT and 3M are invitations, publicly 10–11; 3M requires five
cards. Games publicly show 12+, and 4M requires five cards. Notrump invitations
are balanced and require the relevant stopper. A 3NT game normally
has the same requirements; when fourth seat bid 1NT, or after a heart opening
and support redouble, it is also the fallback game force. Otherwise, when no
other suitable game-forcing bid is available, the cheapest relevant-suit cue
is game-forcing. If there is no opponent suit after a minor opening and support
redouble, 2S over 1H or 3H over 1S is the artificial game force. These
responder HCP ranges are indicative public meanings; simulated choices are not
selected by fixed HCP thresholds.

The module's `support_double_responses` tables use the shared
`strength_simulation` engine to configure candidates, stopper suits,
restricted-game fallback and ordered invitations. Candidate options are tried
in order; `legal_only` selects the
first legal option before checking its `when` condition. The restricted game
requires the listed stoppers and `restricted_game_when`, unless
`restricted_game_unconditional` is true; otherwise, available alternatives
are compared before the fallback is used. Invitation entries are checked in
order, and multiple calls are compared by simulation. `dealer_select_calls`
specifies the calls selected for Dealer constraints; public signals describe
the other calls. When changing plans,
also update their corresponding public signals. A remapped response uses the
target auction's plan when available. Otherwise, live bidding resolves the
target auction against the `remapped` template compiled at module load.
Dealer replay keeps using the source auction's plan for those uncommon remaps.

Opener uses pass/blast/invite after responder's 2M or two of opener's minor,
and the generic limited-hand and game-force continuations where applicable.
Two of responder's major does not itself establish an eight-card fit; when it
is still possible, the pass/blast/invite simulation considers both 4M and
3NT. Simulations in this family retain both opponents' actual auction calls.

After `1C-(1D)-X/1M` and a pass, opener's 1NT, 2M, 2C and 3C give
responder the generic limited-hand continuation. After the double,
opener's 3M is also limited (15-17); responder compares passing with
raising to 4M. Opener's 2NT (18-19 balanced) after either response uses
the generic game-force continuation.

Without a known major fit, opener shows a cheap unbid four-card major,
then balanced 1NT (12-14) or 2NT (18-19), then a natural second suit or a
rebid with genuine opening-suit length. Natural reverses force one round,
not game. If no earlier rebid applies, opener passes with 15+ and an
exactly five-card opening minor. The specified cheap 1S and 2C rebids reuse
their uncontested continuations, including fourth-suit game forcing.

The module also covers natural, one-round-forcing two-level new suits after
an overcall, when fourth seat passes. With three-card support for responder's
major, opener raises to 3M through 14 HCP; with 15+, opener cues below 3M
if possible, and responder simulates 3M versus 4M. If no such cue is
available, opener makes that simulation instead.
Without a major fit, opener bids 2NT with 12-14 balanced and 3NT with 18-19
balanced. On unbalanced hands, opener shows a four-card unbid major cheaply
if it doesn't bypass notrump or either partnership suit. A costlier major
requires 15+ below three of both partnership suits, or a combined minimum of
24 HCP at or beyond the lower of those bids. It establishes a game force when
the auction promises at least 24 combined HCP. A cheap four-card second suit
comes next. Otherwise, opener rebids the opening suit through 14, cues a
game-forcing raise with 15+ and three-card support for responder's minor, or
bids 3NT with extras even without a stopper.

After the forcing club raise `1C-(1D)-2D` and a pass, opener's 2NT and
3C use the generic limited-hand continuation. Opener's 2H/2S shows
14+ HCP and four or more cards in that major on an unbalanced hand;
2H/2S, 3D and 3NT use the generic game-force continuation.
On this club-raise branch, the first partnership notrump bid requires
a full diamond stopper. Later notrump bids can rely on the first one.

The natural-response rebids also apply after `1C-(2D)-2H/2S`,
`1C-(2H)-2S` and `1D-(2H)-2S`, where responder promises 9+ HCP and five
cards. After a two-level cue raise of opener's minor, balanced 12-14
rebids 2NT with a stopper in the overcalled suit or 3m without one;
balanced 18-19 bids 3NT with a stopper or makes a game-forcing return
cue without one. On unbalanced hands, the same natural-suit priorities
apply before 3m with a minimum or a game-forcing return cue with extras.

After [`1H-(1S)-X`](systems/modules/opener-after-1h-spade-double.toml),
responder shows both minors. Opener shows a four-card minor at the two level
through 14, the three level with 15-17, or via the game-forcing 2S cue with
18+. Over the cue, responder prefers the longer minor (clubs on a tie);
opener confirms or corrects the fit, or chooses 3NT with a spade stopper.
Without a four-card minor, balanced hands rebid notrump and six-card heart
hands rebid hearts or simulate 3NT versus 4H with 18+. With exactly four
spades, five hearts, and neither minor four cards long, opener bids 1NT
through 15 and passes for penalties with 16+.

After 1X-1M; 2M, the raise is limited, not invitational. Responder uses the
generic pass/blast/invite simulation and may initiate an invitation; opener
uses limited-hand continuation over a conventionally invitational 3M. An
invitation generated by pass/blast/invite keeps its dedicated reply. The raise shows at least three-card
support; a major fit is confirmed only when known suit lengths total at least
eight.

The [reverses module](systems/modules/reverses.toml) handles 1D-1S; 2H,
1D-1NT; 2H/2S, 1C-1D; 2D, and 1C-1D; 1H-1S; 2H/2S.
On the 1D auctions, with a known major fit responder simulates 3M versus 4M:
game selects a game-forcing 3M, announcing 10 HCP after 1D-1S or 9 HCP
after 1D-1NT; otherwise 2NT relays to 3M. With two fits, both majors are
compared; after a 2NT relay they are compared again. Over 2NT, opener bids
3NT with at least three HCP above the promised minimum, otherwise 3D;
responder with an invitational major fit corrects 3NT to 4M.
After 1D-1S; 2H-2NT; 3D, responder without a known major fit uses the
limited-hand simulation, with opener's 15-17 HCP range. The same applies
after 1D-1NT; 2H/2S-2NT; 3D, with opener's 16-18 HCP range.

On those 1D auctions without a major fit, responder bids an available five-card major at the
two level, choosing the longer major and hearts with equal length. Otherwise,
with at least 25 HCP including opener's minimum, responder bids three of
opener's first suit with three-card support, then three of opener's second
suit with four-card support, or 3NT; with less, responder bids 2NT.

On the three club reverses, responder with a known major fit simulates
3M versus 4M, including both majors if both fit. A partscore winner uses
2NT and then 3M, publicly showing 0-6 HCP. A game winner shows 7+ HCP
through a game-forcing 3M after 2H/2S, or a direct 4M with a self-supporting
eight-card major after 2D. These are public meanings, not HCP restrictions
on the simulation. Without a known fit, 2M over 2D or 2S over 2H shows a
five-card major and is forcing for one round (longer major first, hearts
on a tie where both bids are available).

On all three club auctions, if none of those major bids applies, responder
with 7+ HCP bids natural, game-forcing 3C with 3+ clubs, otherwise 3D with
4+ diamonds, or 3NT without a stopper requirement. With 0-6 HCP responder
uses the 2NT Lebensohl relay. Opener rebids 3D after the 2D reverse with
6+ clubs and 5+ diamonds; otherwise opener breaks to 3NT with 20+ HCP or
bids 3C. Over 3C, responder signs off in a known major fit if applicable,
corrects to 3D with 4+ diamonds and at most two clubs, or passes. Over
opener's 3D or 3NT, responder passes without a known major fit or corrects
to 3M or 4M respectively with a fit.

After responder bids a major at the two level, opener raises with three-card
support: to 3M in a game force or with 15-17 HCP, otherwise to 4M. Without
support, a 6-5 or longer two-suiter bids three of the second suit. With
5440 or 4441, a maximum or any game-forcing hand bids the fourth suit.
Other game-forcing hands rebid the opening suit at the three level with six
or more cards, or bid 2NT. Outside a game force, a minimum rebids a six-card
opening suit at the three level or otherwise bids 2NT; a maximum bids 3NT.

After 1D-1H; 1S, responder with four spades raises to 2S with 6-9 HCP or
3S with 10-11, both invitational and establishing a spade fit. With 12+ and
four spades, 4C is a game-forcing spade-fit splinter with at most one club
and at most 2 club HCP. Without four spades, responder bids invitational 2H
with 9-11 and six hearts, 3D with 10-11 and three diamonds, 2NT with 10-11,
2D with 6-9 and three diamonds, or 1NT with 6-9, in that order. Other hands
with 12+ bid artificial game-forcing 2C. Over 2C, opener bids 2S with five
spades, 2H with three hearts, 2D with six diamonds, 3C with four clubs, or
2NT otherwise, in that order. The 2S rebid also implies at least six diamonds,
and 3C shows 4=0=5=4. The generic game-force continuation follows
these rebids and the 4C splinter; invitations use the limited-hand continuation.
After 1m-1M; 3m, responder with 8+ HCP and six cards in the major bids 3M.
Otherwise, after a 1S response, 8+ HCP with at least five spades and four
hearts bids 3H. Both bids are game-forcing and show the specified lengths;
the generic game-force continuation then applies. Other hands use the
limited-hand simulation in the standard and Dutch Doubleton systems.
If responder selects 4C after 1D-1M; 3D, it establishes a club fit and a
game force, and the generic game-force continuation applies.

The [third-suit-game-forcing module](systems/modules/third-suit-game-forcing.toml),
enabled in the standard 2/1 GF and Dutch Doubleton systems,
handles responder's rebid after uncontested 1m-1X; 2m, where X is a suit.
After 1C-1S; 2C, 2H shows 8-11 HCP, five spades and four hearts and is
invitational. Opener's limited-hand simulation includes 2S and 3C as explicit
partscore options.
After 1C-1H; 2C, 2S shows 12+ HCP, five hearts and four spades
and is game forcing. Otherwise, with 9-11 HCP, responder rebids a six-card X,
raises the minor with at least two cards, or bids 2NT, in that order; each is
invitational. With 12+ HCP, responder instead bids the cheapest available
unbid suit, an artificial game force (for example 2S after 1D-1H; 2D).
With at most 8 HCP and no higher-priority bid, responder passes.

The [minor-rebid response module](systems/modules/minor-rebid-responses.toml)
has priority after 1D-1M/1NT; 2C and comparable competitive auctions when 2C
is nonforcing. Responder simulates passing or bidding 2D as weak actions
against 3NT and eligible five-of-a-minor games. It bids game if game wins
opposite a minimum opener, signs off in the best weak action if that group
wins opposite a maximum, and otherwise invites. Minor-suit bids require a
privately known eight-card fit. An invitation uses 3C or 3D with such a fit,
or 2NT without one; with both fits, the invitations are compared by simulation.
The public meanings remain 6-9 HCP for 2D and 10-11 for these invitations,
although simulation rather than HCP determines the private choice. Opener
uses the existing limited-hand invitation reply.
The module declares these groups with `strength_simulation`: `partscores`,
`games`, `invitations`, a `fallback_invitation`, and per-call
`fit_requirements`. The reusable evaluator selects between the configured
groups; the module's `nonforcing_only` flag prevents activation in forcing
auctions.

The third-suit module still defines the public meanings and continuations of
its other calls. Over 1D-1H; 2C-2S, opener bids 3C with five
clubs, 3H with three hearts, 3D with six diamonds, or 2NT, in that order.
Over 1D-1S; 2C-2H, opener bids 3C with five clubs, 3S with three spades,
2S with two spades, 3D with six diamonds, or 2NT, in that order. The generic
game-force continuation follows these rebids.

To use it in another system, add the module ahead of competing rules, and
include the generic invitation and game-force continuation modules. If their
references use `enabled_auctions`, enable them on the corresponding
continuations; the third-suit module must also be enabled when its signaling
bid is made.

The [responder rebid module](systems/modules/responder-rebids-on-2-lower-ranking-suit.toml)
applies after uncontested 1X-1Y; 2Z, where Z is a suit no higher-ranking
than X and different from X. With a suit response Y, 9-11 HCP and six or
more cards in Y, responder rebids 2Y. Otherwise, with 10-11 HCP, responder
bids 3X with three or more cards in X, 3Z with four or more cards in Z,
or 2NT, in that order. These calls are invitational. With 12+ HCP and three
distinct suits bid, responder instead bids the fourth suit to establish a game force, without
showing or denying a holding in that suit. The fourth-suit rule does not
apply after a 1NT response. The minor-rebid module above takes priority after
1D-1Y; 2C. Auctions where opener rebids X remain covered by their existing modules.

With at most 9 HCP after 1S-1NT; 2C/2D/2H, responder first bids 2H with
five hearts over a minor, or simulates pass and 4H over 2H. After 1S-1NT
and 1H-1NT/1S, with six or more cards in opener's rebid minor, responder
simulates pass, 3NT and five of that minor instead of raising it. Otherwise,
responder bids a seven-card minor, or a six-card minor with at most one card
in the opening major, at the cheapest level. With both minors, the longer
takes priority, or the cheaper with equal lengths. After 1H-1S, responder
does not bid a minor if that would be fourth-suit game-forcing. With no
earlier bid, responder prefers the opening major with at least two cards,
then passes. The exception is 1S-1NT; 2C, where 1=4=5=3 bids 2D.
The earlier 9-11 six-card response rebid remains invitational.
After any of these non-game-forcing rebids, opener uses the generic
limited-hand simulation, including after an invitational rebid.

The [1D-1NT module](systems/modules/1D-1NT.toml), included in the standard
2/1 GF system, handles the uncontested 1D-1NT auction in priority order.
Opener bids 3C with 15-17 HCP and four clubs; 2C with at most 15 and three
clubs; 2D with at most 14, at most two clubs and six diamonds; or 3D with
15-17 and six diamonds. With 16+ and a four-card major, opener bids the longer
major at the two level, preferring hearts with equal lengths. Other hands
with at most 15 pass, 18-19 balanced bid game-forcing 2NT, and other 18+
hands bid 3NT. After 3C or a major, responder bids 3NT with 9+; with at most
8, responder bids 3D with three diamonds, otherwise passes 3C or bids 2NT over
a major. After 2C, responder with 6-9 passes when clubs are at least two
cards longer than diamonds; otherwise responder bids a weak 2D. Opener uses
the limited-hand simulation after 2D. With 10-11, the responder rebid module
above applies.
After 2D, responder with at most 9 HCP bids 3C with seven clubs, or six
clubs and at most one diamond; otherwise responder passes with 6-9. With
10-11, responder bids 3D with two diamonds or 2NT with fewer diamonds.
After 3D, responder bids 3NT with 9+ or
passes with at most 8. In Dutch Doubleton, the reverse module replaces the
responses after 2H/2S and their continuations. After 2D-3D or 2H/2S-3D,
opener simulates pass,
3NT and 5D. After 2D/2H/2S-2NT, opener simulates pass and 3NT. After
3C-3D, opener passes.
The [1M-1X module](systems/modules/1M-1X.toml) handles opener's rebids after
uncontested 1H-1S and 1M-1NT. It defines configurable weak (12-14 HCP) and
very strong (18-19 HCP) notrump ranges; balanced shapes are 4333, 4432, and
5332. After 1H-1S, opener raises with four or more spades: 2S with up to
14 HCP, 3S with 15-17, or, with 18+, 4C with at most one club containing
at most 2 HCP, 4D with the corresponding diamond shortage, or 4S otherwise.
The 3S, 4C, 4D and 4S rebids establish a spade fit and a game force.
Clubs take priority if both shortages qualify. With exactly three spades,
an unbalanced opener raises to 2S with up to 14 HCP; that raise does not
guarantee an eight-card fit. Other weak notrump hands rebid 1NT; very strong
balanced hands bid game-forcing 2NT. Remaining hands bid the cheapest four-card
minor at the two level with up to 17 HCP, or jump to the three level with 18+
HCP, establishing a game force. Without one, six or more hearts are rebid at 2H with up
to 14 HCP, 3H with 15-17, or game-forcing 3NT with 18+.
After a non-forcing jump to 3H or 3S, responder uses the limited-hand
continuation. This also applies after 1H-(X)-1S; 3H.
Singleton-shortage decisions require per-suit HCP. A weak notrump passes 1M-1NT.
After 1H-1NT,
4=5=x=y passes with at most 15 HCP. Otherwise, opener bids the cheapest
unbid four-card suit, jumping in a lower-ranking suit with 18+ HCP; these jumps
are game-forcing. With 16-17 HCP and four or more spades over 1H-1NT,
opener bids 2S after any cheaper qualifying suit. The same applies with
18+ HCP, four or more spades and at least five hearts. With six hearts and
four spades but no cheaper qualifying suit, up to 15 HCP rebids hearts instead.
With no cheaper unbid suit, a six-card opening major is rebid at the two level
with up to 14, at the three level with 15-17, or as game-forcing 3NT with 18+
HCP. A very strong balanced hand bids game-forcing 2NT when no earlier suit
rule applies. After 1M-1NT; 2M, responder with at most 9 HCP bids a lower
suit at the three level with seven or more cards, or six cards and at most
one card in opener's major. If several suits qualify, hearts take priority
over a minor; otherwise the longer minor takes priority, with diamonds preferred
when equal. The standard 2/1 GF system includes this module.
The [XYNT module](systems/modules/XYNT.toml) handles uncontested
1X-1H/1S; 1NT auctions. The public strength descriptions remain weak with
0-9 HCP unbalanced or 0-10 balanced, invitational with 10-11 unbalanced or
11 balanced, game-forcing with 12-17, and slam-interested with 18+. Balanced
means 4333, 4432, or 5332. Below slam interest, responder privately chooses
long-major routes by simulation rather than these HCP ranges. With a six-card
major, compare 2M with 4M; with exactly five, compare 2M with the better of
4M and 3NT. Bid game (using the game-forcing 2D relay with five cards) if it
wins opposite a minimum, sign off in 2M if partscore wins opposite a maximum,
and otherwise invite with 2C-2D-2M. With both majors at least five cards after
a 1S response, compare the better of 2H/2S with the better of 4H/4S: use
2NT-3C-3H for game, 2H for partscore, or 2C-2D-2H to invite. After a minor
opening, opener simulates passing 2H or correcting to 2S; after 1H-1S opener
always passes 2H, so the partscore comparison uses only 2H. After a 1H
response, a 6H-5S hand uses the heart route. Grouped alternatives use the
best score per deal. For partner HCP ranges containing at most four values,
the endpoints are sampled separately; wider or unknown ranges, and endpoints
with too few compatible deals, use the corresponding weakest or strongest
sampled half. Public bid descriptions and inference remain unchanged even
when the private simulation selects a route outside its nominal HCP range.
The newly available 2H signoff after 1H-1S publicly shows at least five hearts
and weak values.

Otherwise weak responder uses 2C to sign off in diamonds with five diamonds
or three-card support for a 1D opening, uses 2NT to sign off in six-card clubs,
or passes. Opener completes the minor relays and passes a direct major signoff.
Invitational responder uses 2C followed by 2D, then shows the majors, bids a
six-card minor or three-card diamond support after 1D, or invites with 2NT.
Those second calls publicly establish an invitation; the limited-hand module
handles opener's continuations in the standard and Dutch Doubleton systems.
Slam-interested responder with three-card heart support after 1H-1S bids 3H.
Other slam routes retain their priority, including 3M with a suitable six-card
major. For other hands, a game-forcing 5-5 two-suiter uses 2NT-3C followed by
the second suit, or the original major when clubs are the second suit; this
final bid establishes a game force. Other slam-interest hands and 4=4 majors
with a qualifying minor use game-forcing 2D.
Opener shows support for responder's major, then an applicable four-card
other major, or bids 2NT. Responder announces a known major fit immediately.
After 1m-1H; 1NT-2D; 2H, 2S shows exactly 4=4 majors; opener raises with
four spades or bids 2NT, after which responder shows a qualifying minor.
With a four-card major and a five-card minor, responder otherwise bids the
minor at the three level, rejecting major fits. After a 1D opening, 3D also
shows a fit with four or more diamonds. With game values and no more specific
bid, responder bids 3NT. Other game-forcing continuations use generic logic;
generic slam exploration is not yet implemented. The standard 2/1 GF system
includes XYNT before the generic game-force continuation; the module also
recognizes 1H-1S; 1NT if that auction occurs.
After a passed hand's uncontested 2/1 response to 1H or 1S, opener uses
the limited-hand continuation. Unpassed-hand 2/1 responses remain
game-forcing.
The [Maas module](systems/modules/maas.toml), included ahead of the 2/1 GF
module, gives 1M-2NT priority for 10-14 HCP and 3+ card support by either a
passed or unpassed hand in uncontested auctions, except that splinters take
priority with four-card support and a side-suit shortage. Its continuations simulate
3M/3NT/4M opposite 10 HCP, then compare 6M against 4M opposite 13 HCP on the
game/slam branches, or rerun the game comparison opposite 11 HCP after 3M.
Opposite-hand HCP constraints are inclusive ranges; these Maas simulations use
single-point ranges.
The opener's 3C and shortage jumps show Slam Interest. After 3C, responder
jumps with a biddable shortage or describes support and strength; after 3oM,
responder simulates 4M versus 4oM, and a 4oM response establishes that other
major fit publicly. After 3M, responder compares staying in 3M against 3NT and
4M with opener constrained to 12 HCP, and after the non-game-forcing 3D
compares 3M versus 4M.
After 1S-2NT, 3H is publicly described as a game force with
14+ HCP and four or more hearts, 3D as exactly 13 HCP, and 3S as exactly
12 HCP. After 1H-2NT, the matching meanings are 3S with 14+ HCP and four or
more spades, 3D with exactly 13 HCP, and 3H with exactly 12 HCP. These public
ranges constrain responder simulations; opener's private choice remains based
on its configured simulation.
The [six-card preempts module](systems/modules/six-card-preempts.toml) is used by
the standard-test and Dutch Doubleton systems, and is also available as the
[standalone six-card preempts system](systems/six-card-preempts.toml). With up
to 11 HCP and no lower limit, it requires a six-card suit and at least half the
hand's HCP in that suit, 5+ suit HCP, or one of A/K/Q plus two of J/T/9. Six-card
diamonds and majors open at the two level; clubs open 3C with six or seven
cards. Seven-card diamonds and majors open at the three level, eight-card
minors and eight-plus-card majors at the four level, and nine-plus-card minors
at the five level. Two-level preempts deny four or more cards in any unbid
major; three-level and higher preempts deny five or more. These limits also
apply to traditional preempts and their public hand descriptions and sampling
constraints. It chooses the longest qualifying suit and breaks ties in
S-H-D-C order. Standard one-level openings retain priority when both modules
match. The previous [traditional preempts module](systems/modules/traditional-preempts.toml)
remains available as a standalone legacy system.

Both preempt modules import
[responses to our preempts](systems/modules/responding-to-preempts.toml).
These first responses apply after a pass, double, or suit/notrump overcall:
after 4H, 4S, 5C or 5D, responder always passes. After 4m, responder simulates
pass, 5m, and 4H/4S with five or more cards in that major, choosing the best.
After a three-level suit opening, responder simulates pass, 3NT, game in
opener's suit, and game in every other suit containing five or more cards.
Only legal contracts are evaluated. A winning pass or game in opener's suit
is bid directly. Any other winning suit game is instead shown by the cheapest
legal bid in that strain; 3NT is bid directly when it wins. These alternative
strain responses are game-forcing and publicly promise 14+ HCP, even when the
actual responder is weaker; new suits also promise five or more cards.
Opener continues using the generic game-forcing module, also included in the
standalone preempt systems.

The shared [natural weak-two continuations](systems/modules/responding-to-two-level-preempts.toml)
cover 2D/2H/2S, also in competition. The shared
[simulation policy](systems/simulation-policy.toml) configures the available
contracts, shortage thresholds, and the calls selected for each simulation
outcome. Responder compares pass and the cheapest
contracts in other five-plus-card suits against 3NT, game in opener's suit,
and game in those other suits. The minimum/maximum sampling rule is the same
as for pass-blast-invite: use exact HCP endpoints for ranges narrower than
four HCP; otherwise split compatible deals into lower/upper strength halves,
ranked by the best partscore. Game and partscore groups use the best result
**per deal**, before averaging IMPs. If games win opposite a minimum, bid
game in a privately known major fit (the best-scoring fitted major if several),
otherwise 3NT without a five-card major, or 2NT with one. If partscores win
opposite a maximum, bid the best individual partscore; opener passes a new
suit. Other hands bid 2NT. If interference prevents 2NT, compare pass with
the legal games directly; a winning new-suit game is shown at the cheapest
legal level, game-forcing with five-plus cards.

Both strong and invitational 2NT hands use the same shortness inquiry.
Opener shows the cheapest singleton/void, but a minimum cannot bid above
3-of-opener's-suit and rebids it when no shortage can be shown below it.
A maximum may go higher, or bid 3NT without shortage. Opener's classification
compares publicly sampled hands with the actual hand using 3NT scores:
the public sample freezes no hand and retains opener's auction constraints;
the actual hand is separately sampled, its mean score is included in the
ranking, and a score above the combined median is a maximum (ties are minimum).
Later simulations match the inquiry reply's shape and strength implications.
They estimate a 3NT score cutoff once from the median of a public-only sample
before opener's reply, with neither hand fixed. In independently seeded
candidate batches, a deal above that cutoff counts as a maximum; ties count
as minima. This uses each deal's double-dummy score as a proxy for opener's
strength, rather than resimulating each hypothetical opener hand. A shortage
reply available to both minima and maxima does not restrict strength. Accepted
deals reuse their trick tables. Rejected deals are replaced; exhausting the
bounded refill attempts raises an explicit insufficient-deals error.
Responder then compares 3-of-opener's-suit, its game, 3NT and games in
responder's five-plus-card suits, keeping an already-held 3-of-opener's-suit
or 3NT by passing. Illegal bids are omitted. A winning responder suit is
bid at the cheapest legal level, showing five-plus cards and a game force.
Opener's replies above 3-of-opener's-suit are also game-forcing; subsequent
undefined continuations use the generic GF module. Unlike the three-level
opening responses, these weak-two bids do not promise 14 HCP.

Simulation rules can use `evaluate_suit_lengths` (suit-to-min/max bounds) to
filter individual contract candidates. Public Dealer replay translates
those bounds into constraints for the observed call, rather than assuming
a particular hand shape.
Suit conditions may use `min_top_three_honors` to require a number of the
ace, king and queen in the specified suit.
`require_configured_simulation = true` rejects a result outside those
candidates, including a fallback pass when passing was not offered.
Mapped simulation rules with `dealer_constraint_from_when = true` also
advertise their `when` suit-length bounds for each possible mapped bid.
`map_to_cheapest_legal = true` makes same-strain `simulated_call_map` entries
select the cheapest legal bid after interference. Rules and public signals
can use `after_opening_call_count` instead of exact intervening calls to
describe responses that apply regardless of the opponent's action.

The [responding after a major opening and 1NT overcall module](systems/modules/responding-after-1M-NT-overcall.toml)
handles responder after partner opens 1H or 1S and RHO overcalls 1NT.
Jump changes of suit are splinters; 2M/3M/4M are weak raises, 2NT shows
9+ HCP and 3+ support, doubles show 9+ without support, and two-level new
suits show 6+ cards with 0-8 HCP. Opener simulates 3M versus 4M after the
2NT fit bid. It is included in the
[Dutch Doubleton system](systems/dutch-doubleton.toml).
The [responding after a minor opening and 1M overcall module](systems/modules/responding-after-1m-1M-overcall.toml)
handles responder after 1C or 1D and a 1H/1S overcall. In priority order: over
1H, a weak jump to 2S (6+ spades, 4-8 HCP) and 1S (5+ spades, 6+ HCP); over 1S,
2H (5+ hearts, 10+ HCP); a double (exactly 4 cards in the other major, 6+ HCP);
the other minor at the two level (5+ cards, 10+ HCP); a cuebid of the
overcalled major as a raise (10+ HCP, 3+ diamonds or 5+ clubs); 1NT (6-10 HCP,
at least a half stopper in the major, at most 4 hearts over 1S; with 5-6 hearts and a spade stopper over 1S, double instead) and 3NT (11+ HCP, same stopper); 2m
(6-9 HCP, exactly 3 diamonds or 5 clubs); 2NT (0-5 HCP, 4+ diamonds or 6+
clubs); 3m (6-9 HCP, 4+ diamonds or 6+ clubs); otherwise pass. The one-level
major, 2H, the double, the other minor, the cuebid and 2NT are forcing for one
round. Opener simulates 3m, 5m and 3NT over the weak 2NT raise followed by
a pass; see the competitive opener rebids
above for continuations after the natural new-suit responses, cue raises and doubles.
The [bidding over preempts module](systems/modules/bidding-over-preempts.toml)
covers our call after an opposing 2D-5D opening, in the direct or balancing
seat. Priority: 2NT/3NT (balanced 16-19 with a stopper); a double with 19+ HCP;
major suits (5+ cards, 11-18 HCP; (2S)-3H needs 12+ with 5 cards; 5-card suits
at the four level need at most 2 cards in the opened suit); balanced 16+ doubles
without a stopper (at the four level, with at most 3 cards in the opened suit;
with 4+ pass); shortage doubles (4441/4432 with at most 2 cards in the opened
suit, 11+ HCP; over 3M/4M, also 5431 with a singleton in their major, exactly
three cards in the other major and 13+ HCP); takeout doubles with both majors
and the other minor, or with
the other major; minors (5 cards and 13+ HCP or 6+ cards and 11+ HCP at the two
and three level, 6+ cards and 13+ HCP higher); five-level doubles and bids.
Partner's continuations are not yet defined.
The [responding after a 1C opening and jump overcall module](systems/modules/responding-after-1C-jump-overcall.toml)
applies after 1C-(2D/2H/2S/3D/3H/3S/4D/4H), using the preempt-defence
shapes, suit lengths and suit preferences with responder strengths.
Natural suit bids show 9+ HCP and force one round at the two level, or
12+ HCP and force to game at the three level or higher, including clubs.
Over two-level overcalls, balanced stopped hands bid 2NT with 10-11 HCP
(nonforcing and limited) or 3NT with 12+ HCP; over three-level overcalls,
3NT shows 11+. These 3NT bids are game forcing, with game already reached.
Priority is stopped balanced notrump, natural suits, strong doubles, then
the other takeout doubles. Strong doubles show 12+ HCP, retaining the
four-level exclusion of 4333/4432/5332. The former 16+ balanced doubles
and 13+ 5431 doubles require 11+; the former 11+ and 12+ takeout doubles
require 10+. Other hands pass. There are no upper HCP limits on natural
suit bids or strong doubles. This module is included in Dutch Doubleton;
the direct defence to preempts is unchanged. Opener's rebids after a
one-round-forcing suit response use the shared competitive rebids above;
rebids after a takeout double remain open. Game forces use the shared
GF continuation. Responses after overcalls of 4S or
higher remain outside this module's scope.
The [responding after a 1D opening and jump overcall module](systems/modules/responding-after-1D-jump-overcall.toml)
handles 1D-(2H/2S/3C/3H/3S/4C/4H), prioritizing major bids and shape-based
takeout doubles before diamond raises, notrump and clubs. It retains the
1C module's major and club requirements and takeout shapes; the 12+ strong
double remains a fallback after the other responses. Over 2M, 3D shows
6-9 HCP and 3+ diamonds; over 3C, it shows 7-10 and 3+ diamonds. Both are
nonforcing diamond raises. Over 2M, balanced 2NT shows 10-11, nonforcing
and limited, and balanced 3NT shows 12+; over 3C, balanced 3NT shows 11+.
These notrump responses require a stopper; otherwise the hand doubles.
With 3+ diamonds, a qualifying 3NT hand over 2M or 3C instead compares
3NT with 5D, bidding 4D if 5D wins and 3NT otherwise. With fewer diamonds,
it bids 3NT directly. Over 3M, an 11+ hand with 3+ diamonds and no
higher-priority major bid or shape-based double makes the same comparison,
without requiring a balanced hand or a stopper. Ties favor 3NT. Both
outcomes establish a game force, but only 4D establishes the diamond fit.
Over 4C, 4D shows 11+ and 3+ diamonds, game forcing; over 4H the equivalent
raise is 5D. Club bids retain their 12+ game-forcing meanings. The module
is included in Dutch Doubleton; 1D-(2C) and 4S+ overcalls are unchanged.
Opener uses the shared competitive rebids after the forcing 2S response;
rebids after a takeout double remain open. Game forces use the shared GF continuation.
The [responding after a 1D opening and 2C overcall module](systems/modules/responding-after-1D-2C-overcall.toml)
handles responder after 1D-(2C). Priority: 2M (5+ cards, 10+ HCP; longest
major, hearts if equal); double (8+ HCP, 4-3 or longer in the majors and at most
2 clubs, or 10+ HCP, 4-2 or longer in the majors and at most 4 clubs); 3C (10+
HCP, 3+ diamonds); 3D (6-9 HCP, 4+ diamonds); 2D (6-9 HCP, exactly 3
diamonds); 2NT (0-5 HCP, 4+ diamonds); otherwise pass. 2M, the double, 3C and
2NT are forcing for one round; 2D, 3D, 3C and 2NT establish the diamond fit.
The direct 2D and 3D raises are tagged `limited_hand`. After a pass, 2D
can use pass/blast/invite; over 3D, the shared limited-hand simulation
compares pass, 3NT and 5D.
Over the weak 2NT raise followed by a pass, opener simulates 3D, 5D and
3NT. Over a natural 2M followed by a pass, opener
uses the competitive new-suit rebids described above. Over 3C followed
by a pass, opener bids 3D through 14 HCP. With 15+, opener shows a four-card
major (longer first, hearts on a tie), bids 3NT with a club stopper, or
bids 4D otherwise. All four extra-strength bids are game forcing.

After the negative double and a pass, opener with 4+ clubs compares
defending 2C doubled with bidding 3NT. Otherwise opener shows a four-card
major (longer first, hearts on a tie), or 6+ diamonds without a four-card
major. Through 13 HCP, opener bids at the two level; with 14+, the
three-level rebid is game forcing without promising a fit. On the remaining
balanced hands, with a club stopper opener bids 2NT through 14 HCP or 3NT
with 18–19; without a stopper the corresponding bids are 2D and 3C. The
18–19 rebids are game forcing.

If advancer bids or redoubles, choose opener's intended action using the
same priorities. A legal bid is unchanged; double replaces the exact bid
advancer made, and pass replaces a bid below advancer's. Responder treats
the stolen-bid double as the bid it replaced if the original overcaller
passes; a blocked pass does not identify the intended bid. With 4+ clubs,
the simulation compares 3NT with passing the actual opposing contract,
including its redouble when applicable.

Over 2M, responder with four-card support invites at 11 HCP or raises to
game with 12+. Without a raise, responder can correct 2H to 2S with four
spades. Otherwise, with 11 HCP responder prefers 3D with 3+ diamonds, then
2NT with a club stopper; with 12+, responder prefers 3NT with a stopper,
then 3D with 3+ diamonds. Over 3M, responder raises to game with four-card
support or corrects 3H to 3S with four spades. Otherwise responder
compares 3NT with 5D: 3NT is chosen only if it wins and responder has a
club stopper; the alternative is game-forcing 4D. The generic GF module
compares 3NT and 5D over opener's 3D.

Over 2D, responder passes through 10 HCP. With 11, responder bids 3D with
3+ diamonds, 2NT with a club stopper and fewer diamonds, or passes.
With 12+, responder compares 3NT and 5D: if 5D wins, bid it; otherwise bid
3NT with a club stopper or the game-forcing 3C without one.
The [responding after a 1C opening and 1D overcall module](systems/modules/responding-after-1C-1D-overcall.toml)
handles responder after partner opens 1C and RHO overcalls 1D. Priority: double
(4=4 in the majors, 6+ HCP); weak 2M (6+ cards, 4-8 HCP); 1M (4+ cards, 6+
HCP); 1NT (6-9 HCP, no 4-card major, at most 5 clubs, at least a half diamond
stopper); 2D (5+ clubs, 10+ HCP); 2C (5+ clubs, 6-9 HCP); 2NT (5+ clubs, 0-5
HCP); otherwise pass. The double, 1M, 2D and 2NT are forcing for one round;
1NT, 2C and 2M are limited. Opener simulates 3C, 5C and 3NT over the weak
2NT raise followed by a pass, and reuses the
uncontested 1C-1M first-round rebids over 1M; responder's second round is not
yet defined. Over the double, opener bids the longest 4+ card major (hearts if
equal) at the 2-level with up to 14 HCP, the 3-level with 15-17 and the 4-level
with 18+. Without a major opener bids 1NT with a balanced 14 or fewer, 2NT
with a balanced 18-19, 2C/3C/3NT with 6+ clubs (14 or fewer / 15-17 / 18+),
and 1NT with 5+ clubs and 4+ diamonds and 14 or fewer (15+ passes). Everything
else passes.
The [advancing after a 1C opening and partner's 1D overcall module](systems/modules/advancing-1C-1D-overcall.toml)
handles the auction (1C)-1D-(call)-?, including the pass auction.
Priority after a pass: weak 2M (6+ cards,
4-8 HCP); 1M (4+ cards, 6+ HCP, forcing for one round); 3D (4+ diamonds,
0-5 HCP); 3C (4+ diamonds, 6-9 HCP); 2D (exactly 3 diamonds, 6-9 HCP); 2C
(3+ diamonds, 10+ HCP, forcing); 1NT (9-11 HCP); 3NT (12+ HCP, game forcing);
otherwise pass. Diamond raises establish a fit; 1NT and the raises are limited.
Over 3C, the overcaller compares 3D, 3NT and 5D. Over 2D, pass/blast/invite compares
Pass, 3NT and 5D with 3D as the invitation; over 1NT, the overcaller also uses
pass/blast/invite. After advancer's forcing 2C diamond raise, the overcaller bids 2D with 11 or
fewer HCP and advancer uses pass/blast/invite. The overcaller makes a forcing
2M rebid with 12+ HCP and 4+ cards in an unbid major, preferring hearts when
both are available; advancer bids 4M with a fit, 3D with 10-11 and no fit, or
compares 3NT and 5D otherwise. The overcaller rebids 2NT with 12-13 HCP,
requiring a stopper if RHO bid 1M; advancer uses the limited-hand logic. With
12-13 and no stopper over RHO's 1M, the overcaller bids 3D and advancer uses
the limited-hand logic. Other overcaller hands compare 3NT and 5D. If the
original 1C opener bids over the 2C raise, the overcaller keeps these meanings
and skips unavailable bids: a qualifying 2M remains first choice (including
spades if hearts are unavailable and both majors are held), followed by an
eligible 2NT or 3D, then a simulation of only legal 3NT/5D contracts. If no
defined bid is available, the overcaller passes. After 2M, advancer's existing
fit, signoff, and simulation responses also apply when the original responder
passes; after 2NT or 3D, the limited-hand logic applies. A forcing natural 1M
advance uses the shared overcaller rebids below. After RHO doubles,
the pass system applies unchanged. After RHO bids 1NT, 2M shows 5+ cards and
4+ HCP, non-forcing. Over RHO's 1M, double shows exactly 4 cards in the other
major and 8+ HCP, forcing; bidding that major at its cheapest level shows 5+
cards and 8+ HCP, non-forcing. With no higher-priority call, 1NT/3NT show
9-11/12+ HCP. After RHO's 2C-2S, 3C/3D/2NT show 10+ with 3+ diamonds, 6-9
with 4+ diamonds, and 0-5 with 4+ diamonds, respectively; after 2NT, 3C/3D
show 10+ with 3+ diamonds and 6-9 with 3+ diamonds (no weak raise). After
RHO's 2H/2S, bidding the other major shows 5+ cards and 6+ HCP. After RHO's
3C, 3D shows 6-11 with 3+ diamonds, while 12+ uses 3NT with a club stopper or
double without one. Over RHO's 3D or higher, the module simulates pass, 5D,
and 4M in an unbid major with 5+ cards.
The [responding after a minor opening and 1NT overcall module](systems/modules/responding-after-1m-NT-overcall.toml)
handles responder after partner opens 1C or 1D and RHO overcalls 1NT. In
priority order: a double shows 9+ HCP and is for penalties; 2H/2S show 6+
cards with 0-8 HCP; 2m raises show 6-8 HCP (3+ diamonds or 5+ clubs); the
weak jump raise to 3m shows 0-5 HCP (4+ diamonds or 6+ clubs); the other
minor at the two level shows 6+ cards with 0-8 HCP; everything else passes.
The [responding after a major opening and suit overcall module](systems/modules/responding-after-1M-overcall.toml)
handles responder after partner opens 1H or 1S and RHO makes an immediate
non-jump overcall in a different suit (1H-(1S/2C/2D) or 1S-(2C/2D/2H)).
It defines weak and strong major raises, cue-bids, notrump support, takeout
doubles, and forcing new-suit responses; remaining 11+ HCP hands without
another defined response bid 3NT. It is included in the
[Dutch Doubleton system](systems/dutch-doubleton.toml). Over natural,
one-round-forcing new suits followed by a pass, opener uses the competitive
new-suit rebids described above.
The [responding after a major opening and jump overcall module](systems/modules/responding-after-1M-jump-overcall.toml)
covers single jumps (1H-(2S/3C/3D), 1S-(3C/3D/3H)) and double jumps
(1H-(3S/4C/4D), 1S-(4C/4D/4H)). Over 1H-(2S): 3S is a splinter, 2NT is a
10+ HCP raise, 3H is 6-9 and 4H is 0-5 with four trumps. Over other single
jumps: 3M is 6-9, 4M is 10-13 with three trumps or 0-5 with four, and the cue
bid is 14+ with three trumps. Over double jumps 4M is 9+ with three trumps or
0-8 with four. A double shows at most two cards in the major and is
tiered by length in the opponent's suit: 11+ HCP with three, 10+ with two,
9+ with one or none. Over a suit bid of 3C or higher, ordinary shape-based
takeout doubles allow at most five cards in each unbid suit. Dedicated
strong-double branches are exempt.
New suits show 5+ cards and 11+ HCP and are game forcing at the 3-level. The
lowest 4-level minor new suit shows 6+ cards and 11+ HCP and is game forcing.
3NT shows 11+ with a half stopper (K, Qx, Jxx, Txxx;
`stopper_strength = "half"`). Priority: 3-level new suit, then 3NT, then a
4-level new suit, then the double. There is no cuebid after 1H-(3S).

After any one-level suit opening and a natural three-level jump overcall
in a different suit, the [opener rebid module](systems/modules/opener-after-three-level-jump-double.toml)
handles responder's double without changing its meaning. Opener compares
the cheapest rebid and game in every qualifying suit: a four-card unbid
major, a six-card opening suit, or a five-card unbid minor. With none,
opener compares Pass (four cards in their suit, or three with a balanced
hand) and 3NT (with a stopper), when eligible. If neither qualifies,
opener retries with a four-card unbid minor, then falls back to the cheapest
rebid of a five-card opening suit.
If advancer bids or redoubles, opener still evaluates the same intended
calls: make a legal bid, double if advancer bid that exact contract, or pass
if the intended bid is too low. A defensive Pass is scored against the
actual standing contract. A stolen-bid double shows the intended call;
a blocked pass does not identify it.

After `1X-(suit)-Pass-(new suit)`, the
[competitive reopening module](systems/modules/family-one-rebids.toml)
provides natural rebids, shape-based takeout doubles and passes. At higher
levels it compares eligible calls by simulation. Existing specific treatments
take priority. Its ordered rules and public signals are defined in the module.

Competition after a natural one-notrump response, including the doubled
notrump runout, is defined in
[one-notrump-competition.toml](systems/modules/one-notrump-competition.toml).
Its ordered rules, public signals and preserved simulation auctions can be
edited there. Both families load directly from TOML; the older
`family_one_rebids = true` and `one_notrump_competition = true` module flags
still resolve those files through the common loader.

After covered negative doubles and a pass or natural new-suit bid by
advancer, the [negative-double rebid module](systems/modules/family-two-rebids.toml)
compares passing, rebidding opener's suit, and eligible new suits. Three-level
jumps use opener's HCP plus responder's publicly promised minimum: 21-23
for an invitational jump in a promised suit, or 24+ for a game-forcing jump
in an unpromised suit. Responder may hold more than that minimum. Dedicated
negative-double and support-double treatments retain priority. The module
defines the routes, double meanings, candidate order, fallback and jump
meanings in TOML. Live simulation and Dealer replay use the same compiled
candidate conditions; public signals describe the configured meanings.

The [opener reopening module](systems/modules/opener-reopening.toml) covers
`1X-(natural suit overcall)-Pass-(Pass)` through the three-level. Below
three of opener's suit, an unbalanced opener can show a new 4+ card suit
or repeat a 6+ card opening suit. Prefer the cheapest qualifying major,
otherwise the longest qualifying suit (cheapest on ties). Without a
qualifying suit, double with at most two cards in theirs.

Above three of opener's suit, unbalanced hands short in their suit pass
with at most 11 HCP. With 12+, bid a new 5+ card suit (or four with two
of A/K/Q), or repeat a 7+ card opening suit (or six with two of A/K/Q).
Absent a qualifying rebid, double only with 3+ cards in both unbid suits.
Unbalanced hands with 3+ in their suit and no qualifying rebid (or above
three of opener's suit) bid the cheapest NT with 17-19 and a stopper;
otherwise they pass.

Balanced 18-19 bids the cheapest NT with a stopper, or doubles without
one. Other balanced hands pass, except that `1C` can double a one- or
two-level overcall with 12-14: over a major, exactly two in their suit
and four in the other major; over diamonds, at least 4-3 in the majors.
At the two-level both exceptions require exactly two cards with at most
1 HCP in their suit.

The same reopening rules and continuations apply after
`1X-(Pass)-Pass-(intervention)`. Reopening simulations use the actual auction,
including the opponents' calls, when sampling compatible deals.

After a reopening 1NT or 2NT and an opposing pass, system is on
regardless of opener's shape. Over 1NT, responder uses the same ranges
as after the quiet `1C-1D; 1NT` rebid. Over 2NT, 0-6 is weak, 7-11 is
game-forcing, and 12+ shows slam interest. No system is on over 3NT.

After `1X-(1NT)-Pass-(Pass)`, opener passes unless holding a 5-5 or longer
two-suiter or at least six cards in the opening suit. With a qualifying hand,
opener compares defending 1NT with the two-level contract and game in every
5+ card suit, without 3NT. A game winner becomes a three-level bid in that
suit, except that a seven-card or longer major is bid directly at game.
After a three-level bid and a pass, responder uses the limited-hand
simulation, assuming opener has 17+ HCP even when opener actually has less.

After `1X-(Double)-Pass-(Pass)`, opener compares passing the doubled opening
with the cheapest partscore in each other 4+ card suit; pass is considered only
with 4+ cards in X. With no other 4+ card suit, opener passes. If another suit
wins, opener redoubles with 3+ cards in at least three suits unless the highest
unbid suit is tied for shortest; otherwise opener bids the winning suit.
After a redouble and a pass, responder bids their longest suit at the cheapest
level, choosing the cheapest suit on ties. Opener passes with 3+ cards, or
bids the next suit with fewer; opener always passes 2X. After a new suit and
a pass, responder selects the longest average partnership fit in sampled
auction-compatible deals, without bidding above 2X.

After `1X-(4Y)-Pass-(Pass)` with a natural overcall in a different suit,
opener doubles for takeout with at most two cards in Y, at least three in
each other suit, and at least four in two of those suits. Otherwise, with
a 6+ card suit or two 5+ card suits, opener compares passing with the
cheapest contract in each qualifying suit. Takeout doubles take priority
over these suit bids. Other hands pass. Suit quality affects the simulation,
not eligibility; there is no hard HCP minimum for any of these actions.
The double publicly suggests 12+ HCP; a natural suit bid suggests 12+ at
the four level or 13+ at the five or six level, even when opener has fewer.
Suit bids publicly show 5+ cards.

The same treatment applies after a natural `1X-(5C/5D)-Pass-(Pass)`,
including an overcall in opener's minor. The cheapest qualifying suit
contract can be at the six level.

After a takeout double and a pass, responder compares defending doubled
with qualifying suit contracts. Responder needs 3+ cards to bid opener's
major at the four level, 4+ to bid it at the five or six level, 4+ to bid
another major at the four level, and 5+ for other suits. With no qualifying suit,
responder passes without a simulation. Responder's suit bid promises no
additional HCP; opener passes after an opposing pass. 4NT is not assigned
by this treatment.

The Dutch Doubleton [major-overcall advancing module](systems/modules/advancing-1M-overcall.toml)
covers `(1X)-1M`. Below the three level, a raise takes priority over other
advances. When the original responder passes or doubles, with exactly
three-card support, 2M shows
6-9 HCP and 2X shows 10+ HCP and forces one round. With four or more cards,
3M shows 0-5 HCP, 3X shows 6-9 HCP, and 2NT shows 10+ HCP and forces one round.
Here X is the original opener's suit. A natural two-level new suit shows five
or more cards and 8+ HCP and forces one round.

The overcaller uses pass/blast/invite over 2M or 1NT. Over 3X, partner compares
3M, 3NT and 4M; over 2NT, partner compares only 3M and 4M. Over 2X, partner
rebids 2M with up to 11 HCP, shows four cards in the unbid major with 12+,
rebids 2NT with 12-13 HCP otherwise, or compares 3NT and 4M with a stronger
hand. The agreed 2X and 2NT continuations skip bids blocked by the original
opener. After `(1m)-1H-(1S)`, the usual raises and the natural unbid minor
still apply. After responder's 1NT, the usual raises retain priority; a
two-level bid in the unbid major shows 5+ cards and 4+ HCP and is nonforcing,
while natural minors keep their forcing 5+ card, 8+ HCP meaning.
Over responder's 2C, 2D, 2H, 2S or 2NT, 3M shows 6-9 HCP with three or more
trumps, 3X shows 10+ with exactly three trumps, and 2NT shows 10+ with four
or more trumps. If responder bid 2NT, 3X also includes the four-plus-card
raise. Weak support passes; an available unbid minor at the three level
shows six or more cards and 6+ HCP, nonforcing. Over the strong 3X cue,
partner rebids 3M with up to 11 HCP when legal, otherwise comparing legal
3NT and 4M. Over responder's 3C or higher, advancer compares pass, 4M in
partner's major, and game in any other unbid suit with five or more cards,
excluding unavailable contracts. When the next opponent passes over a
forcing natural new-suit advance, use the shared overcaller rebids below.

The Dutch Doubleton [minor-overcall advancing module](systems/modules/advancing-2m-overcall.toml)
covers `(1D)-2C` and `(1M)-2C/2D` when the overcall is non-jump. An unbid
two-level major with 5+ cards and 8+ HCP is forcing and has priority. With
three or more cards in partner's minor, 2X cues opener's suit with 10+ HCP
and forces one round; 3m shows 6-9 HCP. There is no weak raise below 6 HCP.
Without support, 2NT shows 10-12 HCP and a stopper in opener's suit;
13+ bids 3NT without a stopper requirement. Other hands pass.

If responder blocks 2X but not 3m, 3m widens to 6-11 HCP and 12+ hands with
support compare 3NT and 5m. If responder blocks 3m, compare pass, 5m, and
game in each unbid major where advancer has 5+ cards, using only legal calls.
After the strong cue, the overcaller prefers 2NT with 11-13 HCP and a stopper
in opener's suit, otherwise rebids 3m with up to 11 HCP or compares 3NT and
5m with more. Skip rebids blocked by opener; pass if none applies. Limited
2NT and 3m calls use the limited-hand simulations.

After a natural, one-round-forcing new-suit advance and a pass by the next
opponent, the overcaller uses the same priorities as opener, with these
differences. A known major fit takes priority and is raised one level through
12 HCP; with 13+, cue below the simple raise if available, otherwise jump
or simulate 3M versus 4M if the simple raise is already at the three level.
Confirm eight combined cards from the advance's minimum length: four-card
support for a four-card promise, or three for a five-card promise. Without a
major fit, cheapest NT shows 12-14 balanced and needs no stopper. On an
unbalanced hand, show an unbid four-card suit cheaply if it doesn't bypass
either partnership suit; an unavailable NT rebid does not count as a cutoff.
Costlier new majors use the opener's tests with advancer's promised HCP
minimum. With 13+ and support for advancer's minor, a cue below 3m forces
only to 3m. Otherwise rebid the overcalled suit at the cheapest level, even
with extras. These rules also apply to the corresponding fourth-seat
advances; the existing cue-raise and forcing 2NT advances are unchanged.

The Dutch Doubleton [2H-over-1S advancing module](systems/modules/advancing-1S-2H-overcall.toml)
gives raises priority after `(1S)-2H`. After responder passes or doubles,
2S shows 10+ HCP and exactly three hearts, and 2NT shows 10+ and four or
more hearts. Over responder's 2S, 2NT shows 10+ and three or more hearts.
In all three cases, 3H shows 6-9 with three or more hearts; weak support
passes. The overcaller compares 3H and 4H after a strong 2S or 2NT raise
without a separate strength or stopper test.

Over responder's 2NT or higher, advancer with three or more hearts compares
3H and 4H. A partscore winner bids 3H if legal and otherwise passes. A
game winner bids artificial 3S, establishing a heart fit and game force,
or bids 4H if 3S is blocked and 4H is legal. If neither heart contract can
be reached, pass. Natural 3C and 3D show 5+ cards and 12+ HCP and are game
forcing. Otherwise 3NT shows 12+ when available.

The [preempt-overcall advancing module](systems/modules/advancing-over-preempts.toml)
covers natural non-jump suit overcalls through 4D, direct or in fourth seat.
It treats the preempt suit as the cuebid suit and excludes opponents' suits
from natural advances and alternative game contracts. After `(2X)-2M`, `3X`
is a forcing raise with 10+ HCP and three or more trumps, `3M` shows 6-9
with three or more, and `2NT` is natural and nonforcing with 10-11, no fit,
and a stopper in the preempt suit.

After a three-level major overcall with support, compare `3M` with `4M`.
Pass when `3M` wins; when `4M` wins, use the preempt-suit cue below game if
available, otherwise bid `4M`. The cue publicly shows a fit, 10+ HCP, and
a game force even though the choice is simulated. With a minor fit, the
available cue below minor-suit game shows 10+ and forces one round.
Overcaller compares legal `3NT`, `4m`, and `5m` after that cue. At higher
levels, the fallback compares pass and the available games; an alternative
major game requires five or more cards in that unbid major. A natural
three-level new suit shows five or more cards and 12+ HCP and is game forcing.

The [simple overcalls module](systems/modules/simple-overcalls.toml) handles
1C-2S suit openings, including calls that may be artificial in a particular
opponent system. Its standalone system is in
[systems/simple-overcalls.toml](systems/simple-overcalls.toml); in a composed
system, place specialized opening-response modules before it so they can take
priority. The module chooses the longest qualifying non-jump suit overcall,
then prefers S-H-D-C. Suit overcalls show 5+ cards; they require 8+ HCP at the
1-level, 12+ with five cards or 10+ with six at the 2-level, and 13+ with five
cards or 11+ with six at the 3-level, with a 17-HCP maximum. It also defines
balanced notrump overcalls/doubles and takeout doubles. Card-derived profiles
include the suit-honor details needed to evaluate stopper rules.
After a one-level suit opening, partner's pass and a one-level suit response,
a fourth-seat 1NT shows 15-18 HCP and a balanced hand without requiring
stoppers in either opposing suit.
After an opposing suit opening and two passes, use the same overcall and
double rules as in direct seat. Over a one-level suit opening, pass with 9 HCP
or fewer in this seat, including hands that would otherwise make a jump
overcall. Higher HCP requirements still apply. An opposing 1NT opening
continues to use the separate Multi-Landy defense.
In a composed system, after an opponent's 1- or 2-level suit opening, the
module also makes a preempt from any included preempt module when its marked
`preemptive_opening` rule selects a legal jump in a new suit. This applies in
direct second seat and fourth seat after two passes or after partner passes
and the opponents make a contract response; it takes priority over non-jump
suit overcalls. The response may be a suit or notrump bid. The standalone
simple-overcalls system has no preempt source, so this behavior only activates
when composed with a marked preempt module. Public suit-length and HCP
inference distinguishes jumps from non-jumps and uses the marked opening
rules to interpret systemic preemptive jump overcalls.
Dutch Doubleton reuses its preempt response scheme after those jumps,
including in balancing seat. The overcall plays the role of the preempt
opening; any calls after the overcall still affect the legal continuations
and simulation. A strong opposing `2C` opening has no natural `2NT` overcall.
The [fourth-seat advancing module](systems/modules/advancing-fourth-seat-overcalls.toml)
applies after `(1X)-Pass-(response)-overcall`, including a passed response
(balancing). For a covered overcall, `(1X)-Pass-(Pass)-overcall-(call)` uses
the same continuations as `(1X)-overcall-(call)`: opener's pass, rebid, or
double takes the place of the original responder's action. It covers 1D
over 1C, one-level majors, and non-jump two-level
suit overcalls, judged against the last contract bid. Cuebids use opener's
suit; responder's suit is unavailable as a natural advance or a competing
game candidate. The existing raises and notrump advances apply when the hand
qualifies; otherwise it passes. In particular, natural 2NT after a minor
overcall still requires only opener's stopper. After a fourth-seat 2D
over a 1C opening, 3C is the strong raise; overcaller can rebid 3D or
compare 3NT with 5D. Other two-level major overcalls use the 2H-over-1S
scheme: a strong three-card raise cues opener's suit, at the three level
if necessary, while a strong four-card raise uses 2NT. Jump overcalls and
new three-level overcall advances are outside this module.
After a documented limited, fit-showing raise to `3M` and an opposing pass,
the shared limited-hand simulation compares passing `3M` with bidding `4M`
unless an earlier, auction-specific rule applies. This applies to natural
overcall advances, not to responses to our preempts or preemptive jump
overcalls.

The [takeout-double advancing module](systems/modules/advancing-takeout-doubles.toml)
covers direct and passout-seat doubles of one-level suit openings.
After `(1X)-Pass-(Pass)-X`, use the same advances and continuations as
after a direct double: opener's pass, rebid, or redouble is treated like
responder's action over the direct double. This does not cover doubles
after LHO has already responded. Over 1C or 1D, when the opponent after
the double passes, a cheapest natural advance shows
0-9 HCP and four or more cards, choosing the longest suit and then the
highest. A single jump takes priority over a simple advance or cue-bid and
shows 9-11 HCP and five or more cards, preferring the longest suit, then a
major, then the highest. Without a four-card major or five-card minor, bid
1NT with 8-11. With 12+ and no four-card major, bid 3NT even with a long
unbid minor. With five or more cards in opener's minor, pass with 10+ HCP
instead, or with 0-9 if no natural advance applies. The weak fallback is
the cheapest three-card side suit. After a direct 2M jump and a pass,
doubler uses pass/blast/invite with three or more trumps: pass, invite
with 3M, or bid 4M. Without a fit, doubler uses the limited-hand continuation.

The 2m cue-bid forces one round and shows 10+ HCP with a four-card major,
or 12+ with a longer major. Doubler names the cheapest four-card major
at the two level with up to 13 HCP or at the three level with 14+, game
forcing. Without a four-card major, doubler bids 3NT with a stopper or
cue-bids 3m to force to game. With a fit for doubler's major, advancer uses
pass/blast/invite over 2M and the shared game-forcing continuation over 3M.
Without a fit, advancer shows spades over hearts or bids notrump over
spades: 2S and 2NT over minimum rebids are limited, while 13+ goes to
3S (forcing) or 3NT. A 12+ hand with five or more cards in the other
major instead names it at the cheapest game-forcing level. Over a jump
rebid, the normal no-fit continuations are 3S and 3NT. The shared
limited-hand continuation also handles single-jump advances in a minor
and the limited 2S and 2NT pulls.

Over either a minor or a major opening, if the opponent after the double bids, advancer
chooses an unbid suit at the two level with
four or more cards, or, if none qualifies, at the three level with five
or more. At either level, prefer majors to minors, then longer suits,
then higher-ranking suits. After a redouble, bid the longest unbid suit
with four or more cards at its cheapest level. On ties, prefer the one
level, then higher-ranking suits. If no such suit qualifies, bid the
cheapest unbid three-card suit. Neither competitive sequence has an HCP
requirement; pass if no suit qualifies.

The [major-opening submodule](systems/modules/advancing-takeout-double-over-1M.toml)
covers direct and passout-seat doubles of `1M`, including the
interference rules above. After a pass over the double, with four or
more cards in the other major,
the jump (`2S` over `1H`, `3H` over `1S`) shows 9-11 HCP; bid game
with 12+. The cheapest heart advance over `1S` is 0-8. `1NT` shows
8-10 with neither four cards in the other major nor five in a minor;
no stopper is required. The minor jumps, penalty pass, and weak
three-card fallback work as over a minor opening.

The `2M` cue-bid shows 11+, denies four cards in the other major, and
forces one round. With up to 13 HCP, doubler names the longer minor
at the three level (clubs on a tie). With 14+, doubler bids `3NT`
with a stopper or cue-bids `3M` without one, forcing to game. Over
the direct `2S` jump, doubler uses pass/blast/invite with four or more
spades and limited-hand logic otherwise. Over the direct `3H` jump,
doubler uses limited-hand logic regardless of fit.

The [weak-two takeout-double submodule](systems/modules/advancing-takeout-double-over-2X.toml)
imports [Lebensohl](systems/modules/lebensohl-over-weak-two.toml) for direct
and balancing doubles of natural `2D`, `2H`, and `2S`. It applies when the
opponents pass and does not add a defense to Multi.
The module defines three HCP ranges: weak (0-8), invitational
(9-11), and game forcing (12+).

- Direct two-level advances show 0-8 HCP and 4+ cards. To sign off in a
  lower-ranking suit with 4+ cards, relay via `2NT` (pass with clubs after `3C`).
- Pass with 4+ cards in opener's suit when no bid qualifies. With 10+ HCP and
  5+ cards in opener's suit, pass takes priority over any bid.
- A direct three-level bid below opener's suit invites with 5+ cards;
  going through `2NT` to show a suit above opener's invites with 4+.
  Invitational hands without a qualifying suit for either action use the
  lower-suit signoff route if available. Doubler uses the shared limited-hand
  continuation over an invitation. A direct three-level suit bid above
  opener's suit is game forcing with 5+ cards.
- Without a qualifying natural game force, cue opener's suit with a
  four-card unbid major, or bid `3NT` without one. A direct call denies a
  stopper; going through the relay shows one. Doubler answers the cue with
  the cheapest four-card unbid major, or uses the shared game-forcing
  continuation without one.
- Over the `2NT` relay, doubler bids `3C` with up to 18 HCP. With 19+, a
  break shows a long side suit other than clubs, or bids `3NT` with a
  stopper and cues without one. Over the break cue, advancer bids `3NT`
  with a stopper, shows a four-card side suit if unstopped, or falls back
  to `3NT` if there is no such suit.

References: [Lebensohl against weak-two openings](https://msgltd.uk/Convent/Reference/LebensohlAfterWeak2Double.pdf)
and [Lebensohl over weak twos](https://www.acblunit390.org/Simon/laura/lebw2.htm).

After a direct or balancing takeout double of a three-level suit opening
and a pass, the [three-level submodule](systems/modules/advancing-takeout-double-over-3X.toml)
compares defending the doubled preempt, `3NT`, and the cheapest legal
partscore and game in each unbid suit where advancer has 4+ cards. Over
`3C` or `3D`, if advancer is at least 4-4 in the majors and a major game
wins the overall simulation over the major partscores, advancer cues
`4C` or `4D` respectively. The cue is game forcing and shows both majors.
Doubler bids the longer major, choosing hearts with equal lengths.

The [four-level submodule](systems/modules/advancing-takeout-double-over-4X.toml)
uses the same simulation after direct and balancing doubles followed by a
pass. It compares defending the doubled preempt with the cheapest legal
contract and any separately available game in each unbid suit with 4+ cards.
Over `4S`, this includes `5H` with 4+ hearts. There is no notrump candidate
and no both-majors cue over a four-level minor.

The [competitive takeout-double submodule](systems/modules/advancing-competitive-takeout-doubles.toml)
applies after a bid or redouble immediately following a direct or balancing
takeout double of a natural two-, three-, or four-level preempt. It compares
pass, legal `3NT`, and the cheapest legal partscore and game in each unbid suit
with 4+ cards. If game in a suit is blocked, it can compare the cheapest legal
five-level contract instead. A raise of a weak two to `3X` or `4X` uses the
corresponding higher-level scheme. In particular, after `2D-X-3D`, `4D`
shows both majors and forces game when a major game wins the simulation;
doubler picks the longer major, preferring hearts on a tie.

The [fourth-seat interference module](systems/modules/fourth-seat-interference.toml)
handles natural suit bids after 1X-P-1Y, 1X-P-1NT, 1X-P-2Y, and 1X-P-2X. It is
included in Dutch Doubleton after simple overcalls, preserving the priority of
systemic preemptive jump overcalls. It also defines takeout doubles in the configured response auctions;
the 1m-P-1M takeout double takes priority over a natural 2om overcall, and
1H-P-1S doubles showing both minors take priority over natural minor overcalls. For
multiple qualifying suits it prefers the longest, then majors, then the
cheapest legal bid.

The [fourth-seat takeout-double advances](systems/modules/advancing-fourth-seat-takeout-doubles.toml)
apply only after a one-level suit opening, our pass, and a response for
which the system defines a fourth-seat double: the six one-level new-suit
responses, four `1NT` responses, and four simple raises. They apply after
opener passes, bids, or redoubles. No new doubles are defined over two-over-one
responses or preempts.

With 4+ cards in any unbid suit, compare the cheapest legal partscore and
game in all qualifying suits together. Bid game when it wins opposite the
lower-strength sample; when only the upper-strength sample prefers game,
invite in that suit at the three level if this is a jump. If an invitation
is unavailable, choose the simulation winner without an invitation.
Suit advances show 4+ cards but carry no fixed HCP bounds. With no
four-card unbid suit, bid natural, nonforcing `1NT` with 10+ HCP if legal;
otherwise pass.
If the cheapest legal bid in any qualifying suit is at the four-level or
higher, compare passing and all eligible suit bids by simulation instead.

After a direct 1NT overcall and a pass, the 1NT system applies: responder is
weak with 0-7 HCP, invitational with 8, game-forcing with 9-13, and interested
in slam with 14+. Overcaller's 15 HCP is a minimum and 16-18 is a maximum for
the system's strength-dependent continuations.

The [Multi-Landy module](systems/modules/multi-landy.toml) defends against
opponent 1NT openings. It defines 2C as both majors, 2D as a one-major hand,
and 2M as a major-minor two-suiter, with distinct fourth-seat actions after
(1NT)-PASS-PASS. It also includes the specified responder continuations.
After a direct 2D and a pass-or-correct 2H, 2S, 3H or 3S response,
overcaller passes in their own major and otherwise bids it at the cheapest level.
After a direct 2M, responder with three-card support uses the generic
pass/blast/invite simulation. Without support, responder compares passing
against all eligible natural alternatives: 2S with five spades over 2H,
or 3D/3H with six cards. Overcaller always passes these natural bids.
If no natural alternative qualifies, responder bids 3C when each minor is
at least two cards longer than the overcalled major, otherwise passes.
Over 3C, overcaller passes with four clubs or bids 3D; responder passes.
These responses do not apply to a fourth-seat 2M.
It is included in the Dutch Doubleton system, ahead of the simple overcalls;
other system manifests do not include it by default.
The [responding-after-double module](systems/modules/responding-after-double.toml)
imports separate 1M, 1D, and 1C submodules. After 1M is doubled, responder
raises to 3M with 0-5 HCP and exactly four-card support, or 4M with five or
more; 5-9 HCP with at least three-card support raises to 2M, and 10+ bids 2NT
with at least three-card support. These bids establish the major fit. Otherwise,
6+ HCP and five spades bids 1S over 1H, and 10+ HCP with a five-card minor
bids 2m, choosing the longer minor or diamonds on a tie. With no earlier bid,
8-10 HCP bids 1NT, 11+ redoubles, and 0-7 passes. After 1S, 10+ HCP with five
hearts and fewer than three spades bids 2H ahead of a minor. The 1S response
to 1H, 2m, 2H over 1S, and 2NT are one-round forces, not game forces; an
opponent's intervention cancels the force. After 1H-(X)-1S, opener uses the
standard 1H-1S rebids. After a forcing 2m or 2H, opener uses the generic
one-round-force simulation: compare the cheapest rebid of the opening major
with the applicable games. Pass is not a candidate. After 2NT, the Maas
continuations apply, although this raise
shows 10+ HCP rather than the uncontested Maas range of 10-14 HCP and may
include a shortage with four-card support. Maas's existing opener public
meanings and simulation thresholds are unchanged. In particular, its public
12-HCP 3M and 13-HCP 3D descriptions can differ from opener's actual HCP,
because opener chooses them by simulation.
After 1D is doubled, 11+ HCP with 4424 minus one card redoubles first. Otherwise
1M takes priority, followed by diamond raises: 2NT with 0-5 and four diamonds,
2D with 5-9 and three diamonds, and 3D with 10-11 and three diamonds. Next,
2C shows 10+ and five clubs; otherwise 6-11 bids 1NT, 12+ redoubles, and 0-5
passes. The 1M and 1NT continuations reuse the composing system's uncontested
logic. The 2C response is a one-round force and uses passed-hand 1D-2C
continuations: a minimum opener rebids 2D instead of passing. In the original
minimum six-diamond comparison, replacing pass by 2D leaves just one distinct
candidate. An opponent's intervention cancels the force.
After 1C is doubled, 11+ HCP with 4442 minus one card redoubles first.
Otherwise a four-card or longer major with 6+ HCP takes priority, followed by
club raises: 2NT with 0-5 HCP and five clubs, 2C with 6-9, or 3C with 10-11.
Next, 1D shows 6+ HCP and four diamonds; otherwise 12+ redoubles, 8-11 bids
1NT, and 0-7 passes. The Dutch weak-jump and four-four-major exceptions do not
apply. Over 1D, opener bids 1NT with a weak notrump, an unbalanced four-card
major (hearts first), 2C/3C with six clubs and 11-14/15-17 HCP, 2D/3D with
unbalanced four-card diamonds and 11-14/15-17, 2NT with a stronger balanced
hand, or 3NT with other 18+ hands, in that order. The 1D response is a
one-round force. Over opener's limited 3C or 3D jump, responder simulates
pass against game.
After 1M, uncontested continuations apply except that 2D and, over 1S, 2H
are natural 16+ reverses, forcing for one round but not to game, using the
reverse module. Opener bids 3NT with 18+ and six clubs when no earlier rebid
applies. An opponent's intervention cancels a one-round force. The parent
module is included in Dutch Doubleton, before generic continuation modules,
but not in the standard system.
The [standard openings module](systems/modules/standard-openings.toml) opens
with at least 12 HCP or when HCP plus the lengths of the two longest suits
total at least 20. The `min_rule_of_20` condition applies this same 12-HCP
alternative in both bidding and Dealer constraints. The module handles
balanced notrump and strong openings before choosing a longest-suit
1-level opening. Balanced 12-14 or 18-19 HCP hands with a five-card suit
open that suit at the one level; without a five-card suit they open 1C.
Balanced 15-17 HCP hands open 1NT, including with a five-card suit.
Its standalone system is
[systems/standard-openings.toml](systems/standard-openings.toml).
The standard 2/1 GF system also includes
[strong-2c](systems/modules/strong-2c.toml). Over 2C, positive responses
require 8+ HCP and 5+ HCP in the suit: five cards for a major, six for a
minor. Majors take priority, then the longer qualifying suit, with spades
ahead of hearts and diamonds ahead of clubs on ties; otherwise responder
bids 2D. Positive responses establish a game force.

After 2C-2D, balanced hands (including 4441) rebid 2NT with 22-23 HCP or
2H with 24+. Unbalanced hands show a major of five or more cards first,
then the longer minor, preferring spades or diamonds on ties. A diamond
hand with a four-card major shows that major at the three level. Suit
rebids establish a game force. Over 2H, responder bids 2S; opener then
bids 2NT with 24+ balanced, or shows hearts with 3C (four clubs), 3D
(four diamonds), 3H (six hearts), or 3S (four spades), in that order.
The 22-23 2NT continuation uses responder ranges 0-2 weak, 3-8 GF, and
9+ slam interest; the 24+ continuation uses 0-6 GF and 7+ slam interest,
with no weak range.

After a positive response or one of opener's suit rebids, the next hand
raises a known major fit, otherwise chooses among five-card suits that
can be bid below 3NT. Between majors choose the longer suit, preferring
spades on ties; between minors choose the longer suit, preferring
diamonds on ties. A minor takes priority over a major only when the minor
is both longer and cheaper to bid. If there is no eligible five-card
suit but there is one above 3NT, bid 3NT instead; the cap does not
apply to a major-fit raise. The generic game-forcing module then takes over.
The [1NT module](systems/modules/1nt-system.toml) applies after partner opens
1NT while the opponents pass. It imports [Stayman](systems/modules/stayman.toml),
[Jacoby](systems/modules/jacoby.toml), [club transfer](systems/modules/club-transfer.toml),
[diamond transfer](systems/modules/diamond-transfer.toml),
[(31)(54)](<systems/modules/(31)(54).toml>), and
[Texas transfer](systems/modules/texas-transfer.toml), preserving the original
response priorities. These modules use HCP ranges Weak 0-7, Invitational 8,
GF 9-14, and Slam interest 15+. The 1NT module's
specified transfers and relays are handled directly; after 2♠, responder shows
the cheapest legal diamond/heart/spade shortage, or bids 3NT with GF and 4♣
with slam interest when without shortage. The opener's choices after 3♦, 3♥,
and 3♠ are evaluated with sampled deals and double-dummy scores against par.
Over a 2♦ or 2♥ transfer, opener's 2NT rebid with 16-17 HCP and 3M rebid with
15 HCP require at least four cards in the transferred major and exclude 4333
hands.

In Dutch Doubleton, when fourth seat bids a suit over Stayman or a Jacoby
major transfer, opener makes the normal reply if it is still legal and
passes otherwise. After an opener bid, normal continuations apply. After
two passes, responder with 9+ HCP can bid 3NT without a stopper if no
appropriate suit bid or takeout double applies.

- After Stayman, show a 4+ card major at the three-level, longest first
  with hearts on ties. With no such bid, double to show a blocked unbid
  major. Opener raises a three-level major with four-card support, shows
  four spades over 3H without heart support, or bids 3NT. Over the double,
  opener bids a legal game in a shown major with four-card support;
  otherwise compare Pass and 3NT when available, or pass.
- After Jacoby with six or more in the transfer major, 7-8 HCP compares
  3M and 4M, while 9+ bids 4M. If 3M is blocked, both ranges compare Pass
  and 4M when 4M is legal. With fewer than six in the transfer major and
  9+ HCP, bid the longest available 4+ card side suit at the three-level,
  game-forcing, preferring the other major on ties and then the cheapest bid.

After a fourth-seat bid over 2NT or a response of 3D or higher, opener
keeps the usual contract choices but simulates only legal ones; if no bid
is available, opener passes. After the minor transfers (2S for clubs, 3C
for diamonds), opener makes the intended reply if legal and otherwise
passes. After opener and the next opponent both pass, responder compares
Pass, 3NT and five of the transferred minor, excluding blocked bids.

Weak hands without another response pass. With six or more diamonds and a
four-card major, a weak responder transfers with 3C and passes 3D; an
applicable five-card-major transfer retains priority. Weak responders also
pass accepted Jacoby transfers. Responder passes after a 2NT invitation is
accepted with 3NT, and after 2D-2H-2S and any opener bid. Opener passes
after 2C-2D-2H or 2C-2D-2S.
After 2♥ and 2♦, the opener's major-suit fit responses and the responder's
continuations are specified, with game choices evaluated by simulation.
On the GF minor rebids after these transfers, opener shows a three-card major
fit by bidding 3♥ or 3♠; the GF module then continues to game in that fit.
After a Jacoby transfer and an NT signoff, opener also considers correcting to
the major with three-card support. The 2NT sequences simulate pass, 3M, 3NT, and
4M (or force 4M in a GF auction); the 3NT sequences simulate pass versus 4M.
When opener chooses 3M after an invitational Jacoby 2NT, it confirms an
eight-card fit and at least three cards in M; responder simulates passing
versus 4M. The same applies after Stayman 2C-2H-2S-3S, with opener promising
at least four spades. Opener passes if responder chooses game.
Responder uses 2♣ with invitational/GF/Slam-interest hands having exactly four
cards in one or both majors (the other major no longer), or with GF/Slam-interest
5-4 major hands either way; the weak 5+/4+ major treatment is unchanged. Other
five-card-major hands use the corresponding Jacoby transfer. Over 2♣, opener
bids 2♦ without a four-card major, 2♥ with four or more hearts, or 2♠ with four
or more spades and at most three hearts. Responder's continuations over 2♥, 2♠,
and 2♦ are configured, including the weak major-quality tie-break, invitational
signals, and GF/Slam-interest calls. For the 2♥ rebid, 2♠ is used for the
exactly invitational 4♠ hand with at most three hearts; 3♥ is used for exactly
invitational hands with four or more hearts, including 4-4 majors. This leaves
no distinct hand for a separate mirrored 2NT invitation with exactly four
spades. GF and Slam-interest continuations use the generic game-forcing module:
it bids game in a known major fit, and simulates 3NT against the minor-suit game
in a known minor fit. Generic slam exploration is not yet implemented.

Modules can also declare public auction signals with `public_signals`. These
signals update the shared auction state, independent of either hand's private
HCP range. `run_auction` advances this state as each call is made; an existing
auction is replayed once when constructing a decision context. Auction strength
defaults to game-might-still-be-possible and can be
marked game-forcing or game-no-longer-possible. Each suit's public fit state
starts unknown and can become established or rejected by explicit signals or
inferred suit-length promises. For the hand currently choosing a call, the
engine combines its actual suit length with partner's advertised range to
derive a private fit, not-yet-known, or no-fit assessment. Invitational signals
remain active only for the partner's next call. No current convention sets the
game-no-longer-possible state. The 1NT module marks its specified
responder bids and continuations this way. Signals with suit-length
constraints also advertise those lengths. A signal
can set `dealer_constraint_only = true` when its hand constraints supplement
another module's call selection rather than selecting the call itself.
`length_on_non_bid` enables suit-length inference for doubles and passes;
`stopper_suits` records stopper requirements, and `dealer_excludes` lists
higher-priority hand conditions excluded from Dealer sampling.
Signals can use `balanced`, `denies_balanced_stopped`, or `denies_all_stoppers`
to constrain Dealer sampling. `selects_call = true` permits an otherwise
unconstrained signal. Rule conditions can require multiple stoppers with
`stopper_suit`, `has_stopper = true`, and `additional_stopper_suits`.
Modules with exclusively exact auction prefixes can set
`index_exact_auctions = true` to skip unrelated auctions efficiently.
Alternative auction patterns are indexable when their first three calls are
exact; a one-call pattern is also indexable for an early public signal.
`evaluate_expected_fit` compares its configured legal calls with the
expected-fit evaluator. `stolen_bid_after` accepts either one `[opening, overcall]` pair or a
list of such pairs, expanding each matching rule and public signal.
Public signals may use `add_tags` and `remove_tags` arrays to update the
caller's public tags. Tags remain until explicitly removed. Rules can require
tags with `when = { tags = { partner = ["limited_hand"] } }`; supported seat
roles are `self`, `partner`, `left_opponent`, and `right_opponent`. Code can
check any seat using `DecisionContext.has_tag(seat, tag)`.
Signals for an opening use `on_opening = true` and `after_opening_calls = []`.
The standard openings module tags its 1NT and 2NT openings, and 1m-1M and
1M-1X tag their limited major raises, with `limited_hand`. Stayman, Jacoby,
XYNT, and the lower-ranking two-level suit continuations also tag their
explicitly limited invitations. The tag is not inferred from an HCP bound or
an invitation alone, except that a non-opening bid with an unambiguous
two-value HCP range also adds `limited_hand`. This automatic rule excludes
game-forcing auctions and opener's 2NT rebid after a 2C opening; existing
explicit opening tags remain in effect. Replay considers all possible
call-producing modules, including private simulations, and does not add the
automatic tag when a fallback or competing meaning permits a wider range.
Explicit tags likewise require unambiguous public meanings.
The
reusable [jump-to-game-in-GF module](systems/modules/jump-to-game-in-GF.toml), included
in the [Stayman-Jacoby system](systems/standard-stayman-jacoby.toml), first
looks for the cheapest natural descriptive bid below 3NT when no
auction-specific continuation applies. It can show one more card than a
previous minimum, exactly the cap of a max-only range, or at least four
cards in an unbid suit. It avoids opponents' suits and can describe
length even with a known major fit. If no descriptive bid applies, it
bids game in a confirmed major fit. For a
confirmed minor fit, it simulates 3NT against the minor-suit game and chooses
the better-scoring option. Without a confirmed suit fit it normally bids 3NT.
If the bidder's cards plus partner's public minimum guarantee at least seven cards
in a major and their maximum still permits eight or more, that major's game
also joins the simulation; this does not establish a fit. Once game is reached,
these additional major games are simulated against passing to keep the current
contract. If the partnership has already reached game in a known major fit, it
simulates passing to retain the current contract against any other legal major
game. If no other
major game is legal, it passes; when the current contract is not in a known
major fit, it corrects to a legal major game when available. When the
partnership is defending a doubled or redoubled contract, pass joins the
candidates and is simulated against the usual game choice, together with game
in every unconfirmed, non-rejected suit that the opponents have not bid, where
we hold 4+ cards and partner's advertised range could still supply an 8-card
fit (partner needs at most 4 cards). Before game is reached, pass is otherwise
never considered.
Composite systems can set `game_force_activation_strengths` on a module
reference to apply this behavior to selected auction strengths only within
that module; other modules still see the original strength. The standard 2/1 GF
system uses this setting to activate the continuation for Slam Interest. It
also uses `game_force_activation_after_game_openings` to apply the generic
continuation once its partnership reaches game after an uncontested 1D, 1H,
or 1S opening, without changing the public auction strength. Earlier matching
rules retain priority.

After a 1D, 1H, or 1S opening, a responder with at most 5 HCP passes when
no higher-priority response applies.

The [invitation signals module](systems/modules/respond-to-invitational-only.toml)
calls the generic limited-hand continuation directly for public invitations,
including in competition. Specific continuations retain priority.
Pass/blast/invite keeps its own replies, and 1NT–2♦; 2♥–2♠ retains its
convention-specific simulation. Unhandled 1NT–2NT and 1NT–3D invitations,
including after a 1NT overcall, use the limited-hand continuation.
The former generic invitation-response simulation is now used only on
configured unlimited one-round forces that do not force to game. It compares
the cheapest rebid of opener's major with the applicable games.
In the standard 2/1 GF system, it also handles opener's rebid after
1D-3C/3D, 1H-2H/3C/3D/3H and
1S-2S/3C/3D/3H/3S. This simulation does not change the responses'
meanings; some are weak rather than invitational in strength.
The weak jump shifts 1D-2H/2S and 1H-2S instead use pass/blast/invite.
In Dutch Doubleton, 1C-2D/2H/2S does likewise. All six responses carry
`limited_hand`.
After the 0-5 HCP 1D-2NT response with four or more diamonds, opener
simulates 3D, 5D and 3NT and bids the winner. Responder passes over 3D.

The reusable [after-partner-limited-the-hand module](systems/modules/after-partner-limited-the-hand.toml)
is enabled by partner's `limited_hand` tag and on the legacy auctions listed in the [standard 2/1 GF](systems/standard-2-1-gf.toml),
[Stayman-Jacoby](systems/standard-stayman-jacoby.toml), and
[Dutch Doubleton](systems/dutch-doubleton.toml) system manifests. The
1NT continuations are also enabled after the two Dutch Doubleton 1NT rebids.
Specific convention rules take priority; a listed limited-hand simulation
remains available as an explicitly configured fallback when no specific rule
matches. Listed auctions and public invitations use the same limited-hand
simulation. After 1NT-2C; 2S-3S, 3S is an invitation, not a game force.
The remaining scoped histories comprise:

- 52 continuations after opener's lower-ranking two-level suit rebid,
  four after a jump to 3m, and 25 XYNT invitation continuations, shared by
  the standard 2/1 and Dutch systems.
- In the Dutch system, 15 additional Dutch Doubleton continuations, six
  reverse-relay continuations, and 16 Stayman/Jacoby continuations after
  Dutch 1NT rebids.
- Eight Stayman/Jacoby continuations after a standard 1NT opening.

Some already carry `limited_hand`; their scopes still choose the configured
simulation or fallback. Others lack an explicit, unambiguous limited-hand
meaning and cannot be replaced by a tag solely from a wider HCP range.
Responder's two-level preference for opener's first suit after a one-level
response and opener's one- or two-level new-suit rebid is tagged
`limited_hand`, including the Dutch 1C-1D; 1H/1S-2C continuations. XYNT
responses after a 1NT rebid retain their convention-specific meanings instead.
After a 1NT response to 1D, 1H, or 1S, weak new-minor rebids showing at
least six cards are tagged, including 1S-1NT; 2C-2D, which can also show
five diamonds.
The weak 2H rebid after 1S-1NT; 2C/2D also carries `limited_hand`.
The 1D-1H; 1S-2D preference is limited, not invitational.
Opener's 1m-1M; 3m jump rebid is limited; the existing limited-hand
simulation applies after specific continuations, without pass/blast/invite
at this level. The same tag applies to the Dutch 1C-1D; 3C jump rebid.
In Dutch 1C-1D; 1H/1S-2D, responder's diamond rebid is also limited.
The Dutch 1C-1D; 1S-2S raise is limited with 6-9 HCP, including
four-four-major hands with 8-9.
Responder's 10-11 HCP 2NT and 3S rebids in the same auction are limited.
Responder's 1NT after 1X-1Y; 1Z is limited in the configured sequences,
except for the Dutch 1C-1D; 1H-1NT four-four-major response.
In configured non-game-forcing continuations, responder's two-level rebid
of their own suit after a one-level response and a suit rebid by opener is
limited, except for the reverse response 1D-1S; 2H-2S. This suit-rebid rule
does not apply to a 1NT response followed by 2NT, though another rule may tag it.
In Dutch Doubleton, opener's three-of-the-opening-minor response to a 2NT
reverse relay is also tagged `limited_hand`; specific continuations retain
priority and the limited-hand simulation is available as a fallback.
The untagged histories, with intervening passes omitted, are:

- In Dutch: `1C-1D; 1H-1NT` and `1C-1D; 1H-1S; 2C/2D`.
  These continuations were reviewed and remain untagged.

Before game and outside a game force or slam-interest auction, it simulates pass,
3NT, every known major and minor game,
and the cheapest available contract in each known fit. A standing contract in
that fit is represented by pass; duplicate and illegal calls are removed.
The existing simulation uses the auction's Dealer constraints and partner's
inferred HCP bounds, regardless of their width, and selects the highest
expected IMP result. If no HCP bounds are known, the full 0-37 range is used.
A winning pass or partscore is bid as before. When game wins, this module
instead makes the cheapest eligible natural length-showing bid below 3NT, if
one is available. That bid establishes a game force and publishes the same
suit-length information as a generic game-force description. Calls that
could already be a partscore or have an earlier agreed meaning are reserved;
if no unambiguous description remains, the module bids the winning game.
A 3NT selected by this simulation is game-forcing, allowing partner to correct
to a known major fit.

For example, to enable it only immediately after an uncontested 1NT opening
or 1C-1H-1NT, add the following module reference to a system manifest:

```toml
[[modules]]
id = "after-partner-limited-the-hand"
version = "1.0.0"
path = "modules/after-partner-limited-the-hand.toml"
after_partner_limited_the_hand_auctions = [
  ["1NT", "PASS"],
  ["1C", "PASS", "1H", "PASS", "1NT", "PASS"],
]
```

This module-specific setting has the same exact-history semantics as
`enabled_auctions`, and cannot be used alongside it in the same module
reference. A system reference can also set
`enabled_by_tags = { partner = ["limited_hand"] }`: the module is enabled
when either the listed auction or all required tags match. Tag-based
continuations can apply in competition, but are suppressed when a specific
convention defines the auction. Explicitly listed auctions retain their
configured fallback and preserve the specified priority between the two
generic simulations.

HCP bounds are tracked per seat from matching rules and explicit public
signals, intersected across calls. Alternative rules are conservatively
combined, including possible fallback or out-of-book calls; the engine does
not attempt to prove that earlier rule priorities or hand shapes eliminate an
alternative. A rule-of-20 opening guarantees at least seven HCP. Opening
shape alternatives and suit-selection priorities are retained when later
calls constrain suit lengths. These bounds constrain simulated hands but do not determine
whether the module applies.

The [pass-blast-invite module](systems/modules/pass-blast-invite.toml) is a
fallback after convention-specific auction logic, regardless of module order,
but takes priority over generic limited-hand simulation when both apply.
It does not apply when specific logic defines the auction, even if
that logic has no matching rule for the current hand. It applies
when partner holds an undoubled contract of 2S or lower and the partnership is
not game-forcing. With a privately known major fit it requires an available
2M contract; partner's standing 2M is represented by pass. With two known major fits, it
chooses the longest guaranteed fit, preferring hearts on a tie.

With a known major fit, the module compares 2M against 4M opposite each endpoint of partner's public
HCP range. It bids 4M if game wins opposite the minimum, otherwise 2M (or
passes a standing 2M) if partscore wins opposite the maximum, and otherwise
invites with 3M. These suit bids confirm the fit; 3M is invitational, and no
numeric HCP range is promised. A pass does not itself confirm a fit, since
the system fallback can also pass without one.

After `1M-(PASS)-2M-(interference)`, when 3M is still available, opener
compares passing the current contract with 4M and otherwise invites with
3M. Pass defends an opposing contract, or leaves 2M doubled after a double;
it is scored at the contract's actual multiplier. The opponent's 2NT has no
defined meaning in these auctions, so its bidder is unconstrained in the
simulation. At opener's decision, other opponent calls retain their system
constraints. The same comparison applies after a direct suit overcall or
double and a limited 2M raise, and after the defined weak 2M jump responses
to minor openings, when fourth seat doubles or bids a natural new suit below
3M. The responder's actual strength range is retained.

When a natural suit overcall has passed 3M but 4M is still available,
opener instead simulates pass, double and 4M. If opener and the next opponent
pass, responder makes the same comparison. If 4M is blocked but 5M remains
available, both compare pass, double and 5M instead. Pass is scored at the
actual contract multiplier; both opponents' calls remain constrained. This
also covers the defined competitive major raises and weak major jumps when
fourth seat bids a new suit, provided opener has a known fit.

After both opponents act, limited minor raises use the generic limited-hand
simulation with the response's actual HCP range. The same simulation handles
natural fourth-seat interference after a competitive two-over-one response,
including an unlimited range such as 9+ HCP; it does not make that response
game-forcing. The limited Maas 2NT major raise and the weak 1C-2NT club raise
also use that simulation after a double or a natural new-suit bid. These
rules do not define fourth-seat raises, artificial cues, or notrump bids.

Without a known major fit, a suit remains possible if the bidder's length plus
partner's publicly advertised maximum reaches eight and the fit has not been
rejected. Shared fit inference combines suit-length bounds from every player's
auction calls, respecting thirteen cards per hand and per suit. Opponents'
combined bounds can therefore establish or rule out a fit, including in suits
not named by their bids. Private cards are not added to public bounds.
If neither major is possible, the module compares PASS, 2NT and 3NT.
Otherwise, on each sampled deal it compares the best of 3NT and the possible
4M games against the best of PASS, 2NT and the possible 3M partscores. If game
wins opposite the minimum, it bids a game-forcing 3NT. With a possible major,
it passes if the grouped partscore wins opposite the maximum; without one,
it passes if PASS itself wins. Otherwise it invites with 2NT. Partner can
reconsider 3NT through the game-force module, including eligible seven-card
major combinations.

Over this 2NT, partner passes with a minimum and no known fit, bids 3M with a
minimum and a known fit, bids 3NT with a maximum and no known fit, or bids 4M
with a maximum and a known fit. A known public HCP range is split at its
midpoint, with an odd middle value in the minimum half. If the range is
unknown, partner simulates the appropriate partscore against game using its
own hand and the other hands' public auction information.

If partner's HCP range is unknown or contains more than four possible HCP
values, compatible sampled deals are divided into weakest and strongest halves
without sampling exact endpoints. For a range of at most four values, an
endpoint producing fewer than the requested number of compatible deals uses
the corresponding half instead and emits a warning.
With a known major fit they are ranked by double-dummy tricks in that major;
without one, by the better double-dummy score of hypothetical 1NT or 2M in
each possible major. Ties retain sampling order; for an odd number of deals
the middle deal belongs to both halves.

## Standard bidding-system test

[systems/standard-test.toml](systems/standard-test.toml) composes standard
openings, traditional preempts, and simple overcalls (including its takeout
doubles), in that priority order. The same composite system is assigned to
North-South and East-West in [simulation/standard-test.toml](simulation/standard-test.toml).
Edit that settings file to change the deal count, seed, decision simulation
sample size, systems, abbreviations, or output directory. Dealer and
vulnerability follow the standard 16-board cycle, then repeat: dealer rotates
North-East-South-West, and vulnerability
cycles None, NS, EW, All, NS, EW, All, None, EW, All, None, NS, All, None, NS,
EW. Advanced out-of-book logic is disabled and the runner rejects settings
that enable it. Run the test with:

```sh
python -m bridge_sim.standard_test
```

The default run uses the current Unix timestamp in seconds as its seed for both
deal generation and simulated bidding, so separate runs started in different
seconds use different seeds. The default sample size for each simulated
decision is 64. To reproduce a run, replace `seed = "unix"` in the settings
file with its reported integer seed. It generates 16 deals and writes a
timestamped PDF under `reports/`, named
`YYYYMMDD_HHMMSS_NS-<abbr>_EW-<abbr>.pdf`. The PDF starts with the system names,
settings and an outcome-statistics table on its own page (or pages); deals
start afterward. Longer conditional runs show each Dealer seed on its board
instead of listing all seeds on the front page. The table includes auction
outcomes and double-dummy contract and game availability rates. Auctions are
contested when both sides bid,
ambiguous when only one side bid and the other doubled, and uncontested when
one side passed throughout. These rates use all deals, including passed-out
boards. The stronger-side-declared rate excludes passed-out deals and 20-20
HCP splits. Passed-out boards are also listed separately. Statistics that require
double-dummy results are calculated in one batch with the workspace `TablesPBN4`
solver. Each deal
shows a compass hand diagram, a double-dummy tricks table, the PAR score from
North-South's perspective with all tied PAR contracts, and its complete
auction. Double-dummy tables list North and South first, followed by East and
West, and are included for passed-out deals as well. PDF rendering uses
WeasyPrint.

### Conditional auction tests

To generate a report only for deals where the systems reach a specified
auction prefix, copy [simulation/conditional-test.toml](simulation/conditional-test.toml)
to a new TOML file in the `simulation/` folder. Edit `[systems]` to select the
two system manifests and their filename abbreviations, and edit `[condition]`:

```toml
[condition]
label = "SJ-2S"
auction = ["N:1NT", "E:PASS", "S:2S"]
```

Each entry is `SEAT:CALL`; seats can be `N`, `E`, `S`, `W` (or their full
names), and calls can be bids, `PASS`, `X`, or `XX`. Entries must be consecutive
clockwise turns. If the standard board dealer is before the first listed seat,
the runner requires those intervening seats to pass. It then generates deals
whose system-produced auction matches the configured prefix, runs the
remaining auction, and uses the same standard dealer/vulnerability rotation and
PDF layout as the unrestricted test. The report records the requested prefix,
systems, settings, and the per-board deal-generation seeds.
Simulation-mapped responses are included as possible prefix matches during
deal generation and checked against the actual simulated auction afterward;
this does not change their public descriptions.

Report configurations may set `pass_unresolved_forcing = true` under
`[simulation]`. A one-round-forcing bid with no defined continuation then makes
the next bidder pass instead of stopping with an error. It is meant for exploratory
reports while continuations are still being defined.

To accept any one of several prefixes, use `auction_any` with an array of call
arrays, for example `auction_any = [["N:1D"], ["S:1D"]]`. The report metadata
summarizes the alternatives automatically: prefixes that differ only by seat or
final call are merged, e.g. `1H-(1NT|1S|2C|2D) (any seat)`.
When the quick Dealer search finds no deal, the runner checks whether the calls
can hold together (each seat's possible HCP and suit lengths must be able to add
up to 40 HCP and 13 cards per suit). Impossible alternatives, such as a dealer who
passes and then overcalls 1NT, are skipped; the run stops with an explanation if
none remain for a board. The same check lets simulation-based bids fall back to
sampling instead of waiting for a Dealer timeout.

Run the copied configuration with:

```sh
python -m bridge_sim.standard_test --config simulation/my-conditional-test.toml
```

The included example uses the composite systems in
[systems/standard-stayman-jacoby.toml](systems/standard-stayman-jacoby.toml)
and [systems/always-pass.toml](systems/always-pass.toml). Replace them with
other system files as needed.

The [standard 2/1 GF system](systems/standard-2-1-gf.toml) composes standard
openings, Maas, the 2/1 GF response module, Schuler Shift, inverted minor,
1m-1M and 1M-1X rebids, 1D-1NT, XYNT, and the generic game-force continuation.
The three 32-board reports conditioned on North or South opening 1D, 1H, or 1S
are configured in [simulation/2-1-gf-1d-report.toml](simulation/2-1-gf-1d-report.toml),
[simulation/2-1-gf-1h-report.toml](simulation/2-1-gf-1h-report.toml), and
[simulation/2-1-gf-1s-report.toml](simulation/2-1-gf-1s-report.toml).

Simulation-based bidding requires complete PBN deals; `run_auction` reports an
error if such a rule is used with profile-only deals. Other out-of-book
decisions still raise a clear error instead of silently inventing a call;
provide that auction context to the model-assistant command to get a rated
recommendation.

## Generating deals with `dealer`

`DealerProvider` runs the workspace-local executable at `bin/dealer` by
default and parses its PBN output. This bundled binary is for Linux x86-64.
The dealer script must use an action that emits complete PBN records, such as
`action printpbn`. Its output is streamed directly from the process; no
temporary output file is needed. The full cards, board number, dealer,
vulnerability, and seed are retained, and the card hands provide the HCP and
shape profiles used by the auction.

```python
from bridge_sim import DealerProvider, load_system, run_auction

system = load_system("systems/one-no-trump-15-17.toml")
provider = DealerProvider("bin/dealer")

for board in provider.generate("dealer/input.txt", seed=42069):
    result = run_auction(board, system, system, dealer=board.dealer)
    print(board.board_number, result.transcript, result.contract)
```

The seed is passed using the local executable's `-s` option. `DealerProvider`
also accepts an explicit executable path when using a compatible build. The
end-to-end integration test uses
[dealer/unrestricted-single-deal.txt](dealer/unrestricted-single-deal.txt) and
the workspace-local binary.
With seed `42069`, the passout-system integration test checks for 7NTXX after
exactly 319 auction calls.
The [dealer/south-16hcp-4432.txt](dealer/south-16hcp-4432.txt) script and
integration test also verify that the 1NT system reaches 1NT by South on a
fixed-seed 16-HCP 4-4-3-2 hand.

## Assisting during an auction

The TOML module files are the canonical, typed definition of each bidding
rule, while system manifests compose ordered module versions and define a
fallback. Rules specify conditions and either a call or an ordered `try_calls`
list; the Python code interprets these generic fields rather than encoding the
sample bidding agreements. The assistant translates the same TOML conditions
into Dealer expressions when generating a script. For example, the 1NT
module's HCP range and shape list become `hcp(...)` and `shape(...)`
conditions. A pass constrains the hand to the complement of that rule only
when 1NT was legal. Auction-only conditions add no hand constraint.
Suit-aware conditions use the same Dealer forms, for example
`hcp(north, spades)` and `spades(north)`.

Generate a script from the perspective of the seat currently due to call:

```sh
python -m bridge_sim.auction_assistant \
  --seat W \
  --dealer N \
  --vulnerability NS \
  --hand 'AKQ.JT9.876.5432' \
  --auction '1NT PASS PASS' \
  --partner-system systems/passout-cheapest-call.toml \
  --opponent-system systems/one-no-trump-15-17.toml \
  --produce 1 \
  --output /tmp/auction-assistance.txt
dealer /tmp/auction-assistance.txt
```

The hand is written in PBN suit order (spades.hearts.diamonds.clubs). The
generated Dealer script uses `predeal` for that exact hand, validates that the
auction is legal and consistent with the supplied systems, and includes the
translated hand constraints for partner and opponents. `--auction` lists calls
from the dealer onward; use `P` or `PASS`, `X`, `XX`, and bids such as `1NT`.
The generated script is also printed to standard output when `--output` is
omitted.

Run the model assistant over a Monte Carlo sample and solve every generated
board with the local DDS executable. It reports an average IMP rating for every
legal call, but uses the system's explicit call when in book and the highest-
rated call only when the system is out of book:

```sh
python -m bridge_sim.model_assistant \
  --seat W \
  --dealer N \
  --vulnerability NS \
  --hand 'AKQ.JT9.876.5432' \
  --auction '1NT PASS PASS' \
  --partner-system systems/one-no-trump-15-17.toml \
  --opponent-system systems/one-no-trump-15-17.toml \
  --n 8 \
  --advanced \
  --seed 42069
```

`--n` defaults to 64. The assistant generates exactly that many auction-
consistent deals (or reports an error if Dealer reaches its `--generate`
limit first), runs the complete batch through DDS once, and prints JSON with
each deal's full trick table for all seats and denominations, current system
status, call ratings, and recommendation. A non-negative `--seed` is required
and determines the sample reproducibly; advanced mode derives separate seeds
for its nested samples. Advanced mode applies only when the current hand is
out of book. It keeps the existing pass rating, but for these calls:

- legal double or redouble;
- the cheapest legal bid in each strain; and
- the game bids 3NT, 4H, 4S, 5C, and 5D.

Overlapping calls are evaluated once. All other calls retain their existing
direct rating. For each selected call, it appends that call and a pass by the
left-hand opponent, then runs the basic assistant once from partner's
perspective using the partner's hand from one separate, auction-matched outer
deal and `N` compatible random deals. The mean rating for partner's recommended
call becomes the value for that candidate, with no sign change. A separate
basic `N`-deal sample continues to provide pass and other direct ratings.
This is one recursion level only. Since advanced mode evaluates each selected
call for every outer deal, start with a smaller `--n` if runtime is a concern.
Without `--advanced`, the assistant retains the existing rating behavior. The
standard `--generate` limit is 10 billion attempts; override it for a particular
run if needed. Bid ratings use the current seat as declarer and assume a double
when the DDS result is below the contract target; otherwise the bid is undoubled.
Double and redouble rate the standing contract at the corresponding multiplier.
Pass rates the standing contract (assuming it is doubled if down) or zero when
there is no contract. Pass ratings include a TODO note because this is a
provisional model. Ratings are average IMPs versus par from the current seat's
partnership perspective; ties prefer pass, then double, redouble, and ascending
contract bids. `--dealer-executable` and `--dds-executable` can override the
default binaries.

The real-binary `N=16` advanced performance test is opt-in because it runs many
nested samples. Run it with
`RUN_ADVANCED_PERFORMANCE_TESTS=1 python -m unittest tests.test_model_assistant_performance`;
it uses an empty auction and fixed hand and prints the elapsed time.

## Evaluating contracts with DDS

`run_auction_batch` completes every auction before invoking the local
`TablesPBN4` executable once with all contracted deals. The signed
`AuctionResult.trick_delta` is declarer tricks minus the contract target:
negative values are undertricks, positive values are overtricks, and zero
means exactly made. Passed-out boards have `trick_delta=None`.
The solver selects the trick-table entry for the contract's declarer and
denomination, so the correct opening-lead perspective is handled by DDS.

```python
from bridge_sim import DealerProvider, load_system, run_auction_batch

system = load_system("systems/one-no-trump-15-17.toml")
boards = list(
    DealerProvider("bin/dealer").generate("dealer/input.txt", seed=42069)
)
results = run_auction_batch(boards, system, system)

for board, result in zip(boards, results, strict=True):
    print(board.board_number, result.contract, result.trick_delta)
```

By default, the solver uses
`Dealer-Version-2--main/DDS_Demo/SolveTables/TablesPBN4` in this workspace.
An alternate executable path can be supplied to `TablesPBN4Solver`.
From the complete trick table, the simulator calculates a `ParResult` using the
board's dealer and vulnerability. `result.par_result` contains the par contract
(including declarer and double/redouble status), signed trick delta, and
North-South score. A passed-out par has no contract or trick delta and scores
zero. The convenience properties `result.par_contract` and
`result.par_score_ns` expose the contract and score directly. `score_ns` is the
attained score, and `score_vs_par` is `score_ns - par_score_ns` (positive means
North-South outscored par). `imps_vs_par` converts that NS-oriented difference
to IMPs using the standard IMP scale; positive values favor North-South.

## Calculating duplicate scores

`calculate_score_ns(contract, vulnerability, trick_delta)` returns the standard
duplicate score from North-South's perspective. It accounts for the declarer's
vulnerability, denomination, contract level, doubles/redoubles, overtricks,
undertrick penalties, game, slam, and insult bonuses.

```python
from bridge_sim import calculate_score_ns

if result.contract is not None and result.trick_delta is not None:
    score_ns = calculate_score_ns(
        result.contract,
        board.vulnerability,
        result.trick_delta,
    )
```
