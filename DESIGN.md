# Bridge System Simulation: Design

## Goal

Build a Python environment that can run many bridge deals through configurable
bidding systems, evaluate the resulting contracts with a double-dummy solver,
and compare systems on the same reproducible set of boards.

The design separates the bidding rules from the auction, deal source, solver,
scoring, and experiment runner. This makes systems easy to edit and swap, and
lets the native C++ solver and existing `dealer` generator remain in use while
the Python parts are developed.

## Main components

```text
bridge_sim/
  model.py       Cards, hands, boards, calls, contracts
  auction.py     Legal calls, turn order, auction completion
  systems.py     System-file loading, validation, rule selection
  deals.py       Deal-provider interface and `dealer` adapter
  dds.py         Double-dummy solver adapter
  scoring.py     Duplicate scoring and score perspective
  runner.py      Experiments, repetitions, result writing
systems/
  modules/       Reusable bidding-rule modules
  *.toml         Complete system manifests
tests/
  fixtures/      Small, fixed deals and bidding situations
```

These are logical boundaries, not a requirement to create every file at once.
Start with a small end-to-end implementation and split modules as the code
grows.

### Auction and information boundaries

For each turn, a system receives the bidder's hand, the public auction, dealer,
vulnerability, and legal calls. It must not receive the other three hands.
Keep this interface explicit: it prevents accidental use of hidden information
and makes a decision reproducible from its inputs.

The auction engine owns bridge call legality, turn order, and termination.
Bidding systems choose among legal calls; they do not implement auction
mechanics themselves. Live auctions, both assistants, and report replay
share the same auction state transitions. The initial implementation supports pass, contract
bids, doubles, and redoubles. Invalid calls and ambiguous rules should produce
clear validation errors, not be silently ignored.

### Human-readable systems

Use versioned TOML as the initial canonical format. TOML is editable and
reviewable in source control, and Python's standard library can parse it
without an extra dependency. The initial implementation uses `tomllib` and
therefore requires Python 3.11 or newer. Avoid embedding arbitrary Python
expressions in a system file. Instead, implement a growing set of typed
conditions (for example HCP range, hand shape, suit length, auction pattern,
vulnerability, and whether either partnership has bid).

A simplified rule might look like this:

```toml
schema_version = 1
id = "basic"
version = "1.0.0"
name = "Basic example"
default_call = "PASS"

[[rules]]
id = "open-1nt"
priority = 100
call = "1NT"
explanation = "15-17 HCP, balanced"

[rules.when.auction]
contract_exists = false
own_side_has_bid = false

[rules.when.hand]
min_hcp = 15
max_hcp = 17
balanced = true
```

This is an illustrative schema, not a claim that the first implementation
should support every condition shown. Make the supported condition vocabulary
explicit and validate it. Give rules stable IDs so that an override or a
semantic diff can identify a rule even if its explanatory text changes.

If several rules match, use explicit priority and report unresolved ties.
Make fallback behavior explicit; count and report how often it is used so
missing system coverage is visible. Store explanations alongside actions so
auction records can show why a call was selected.

## Reusing and composing many systems

Treat a complete bidding system as a named, versioned policy, and shared
agreements as separately versioned rule modules. The implemented format uses a
system manifest with an ordered list of module references; each reference pins
an ID and version and points to a TOML module file relative to the manifest.
Modules are tried in order, and the first one to return a legal decision wins.
The manifest must declare its `on_no_match` fallback. A system can reuse any
number of versioned modules without embedding their rules in Python.

The current 1NT and passout examples are separate systems, each referencing
its own module. They are intentionally not combined.

The loader checks module IDs and pinned versions, rejects duplicate module
references and invalid schemas, and preserves support for the older
single-system TOML format by translating legacy definitions into the same
generic rule representation. Module TOMLs contain ordered rules, conditions,
and actions, and may also define public auction signals that update shared
auction state. A signal-only module is valid when it describes an agreement
without selecting a call. The interpreter supports HCP bounds, shape sets,
passout-seat conditions, a fixed call, or an ordered `try_calls` preference
list, suit-length comparisons, and opening-call-specific conditions. New
agreements can be added by authoring module data using those primitives; adding
a new condition primitive requires extending the generic interpreter.

The competitive opener rebids follow this split: the auction-specific rules and
signals are in [TOML](systems/modules/competitive-opener-rebid-rules.toml),
and the [module imports](systems/modules/competitive-opener-rebids.toml) give
reused continuations priority over the local defaults. A fixed Pass rule can
opt into overriding a one-round force with `allow_forcing_pass = true`;
an unmatched forcing pass remains subject to the normal fallback policy.
For forcing two-level new suits, `competitive_new_suit_rebids` lists the
opening, overcall, response, and responder's announced HCP minimum. The loader
expands each auction (with fourth seat passing) into ordered rules and public
signals, using bid rank to find the cheapest rebids and available cues.
`competitive_minor_cue_raises` uses the same rule builder for known minor
fits, adding the stopper requirement for balanced notrump rebids.
Dutch Doubleton enables `overcaller_new_suit_rebids` on its advancing module
references. The loader derives those auctions from the modules' natural
one-round forcing advances (after any fourth-seat adaptation), reusing the
opener rule builder with overcaller-specific strength and support requirements.

Policy compilation resolves and validates module metadata, rules, imports,
and adaptations before live selection. Each compiled rule has one action;
the existing TOML options and programmatic rule constructors still describe
that action. Named staged simulations are stored as immutable plans on their
compiled rules rather than loaded during call selection. Ordinary simulation
actions keep candidate bounds, evaluator selection, call mapping, and Dealer
options together; the legacy rule fields remain inputs to that action.

At runtime the rule-ordering step owns module precedence and the point at
which a generic rule yields to a specific auction. Live selection and Dealer
translation share that ordering; public inference uses the same order while
retaining its own rules for interpreting signals and ambiguous calls. Each
observed call reuses its order across inference consumers; description-aware
and narrower module searches keep their own order.

Live decisions include the bidder's hand and permitted simulation callbacks.
An observed call uses `PublicAuctionObservation`, which contains only the
auction, legal calls, seat, dealer, and vulnerability. Dealer replay can reuse
an already interpreted prefix for the same system and legal-call set; the
historical convention of using the observation's legal calls during replay
is preserved.

The shared [simulation policy](systems/simulation-policy.toml) records auction
patterns that apply even without a matching module: default opponent sampling,
competitive major-raise scoring exceptions, and eligibility for diamond
pass/blast/invite. It also maps public auction tags to notrump stopper requirements.
Modules can additionally preserve opponent calls for their
own prefixes. The support-double module's response plans supply its default
prefixes without a second auction table in Python.

`staged_simulation` rules name a plan from the same policy file, with a route
per opening. A plan can compare candidates at fixed partner HCP ranges, then
use the first winner to gate later comparisons or select a descriptive call.
Its stages use ordinary hand and auction conditions. MAAS uses this for its
game and slam comparisons; separate public signals still describe the bids.

Suit-length comparisons may specify `other_offset` to add a signed integer to
the other suit's length before comparing. The optional `other_min_length`
threshold still applies to that suit's actual, unadjusted length.

Simulation rules can map hypothetical evaluated calls to actual bids with
`simulated_call_map` and use `simulate_partner_declarer = true` to evaluate
contract bids from partner's seat. Setting `simulate_hypothetical_contracts = true` lets a mapped rule compare
contract bids that are no longer legal. Every candidate must map to a
configured call, and the selected call must still be legal.
Mapped simulation rules do not change public
call declarations; separately declared rules remain responsible for them.
Simulation rules translated to Dealer apply `evaluate_suit_lengths` to the
observed candidate, or to any eligible source candidate that maps to it.
`dealer_constraint_from_when = true` also uses the rule's `when` conditions
and excludes eligible hands from lower-priority rules. Mapped simulations
without that option leave Dealer inference to their public signals.

The standalone 2NT opening imports a response-only module, allowing its
continuations to be rebased on a later 2NT bid. Import overrides propagate
named responder and opener HCP ranges through its convention modules and
public signals. Disabled ranges remove only the corresponding rule
alternatives, including from Dealer constraints and public inference.
The strong-2C module uses two such imports for the 22-23 and 24+ balanced
rebids. Its suit continuations use explicit auction-scoped fit and
longest-suit rules before handing off to the generic game-force module.

Rules may use `after_opening_calls_any` to match any of several post-opening
call sequences instead of a single `after_opening_calls` sequence; the two
conditions cannot be combined. The reserved `ANY_BID` token in a pattern
matches any contract bid at that position. The same pattern syntax is supported
by public signals and module auction allowlists. A module may set
`stop_after_major_fit = true` to stop applying once its partnership has a
publicly established heart or spade fit.
The `show_extra_suit_length` action rebids the cheapest eligible previously
bid suit below 3NT when the bidder has at least one card more than their public
minimum. It applies after the bidder's second contract bid, and does not
supersede a known major fit.
The generic game-force module uses `game_force_extra_length = true` on this
action. When earlier modules have no auction-specific continuation, it may
describe length below 3NT even with a known major fit. It raises a previously
announced minimum by one, makes a max-only promise exact at its cap, or shows
four or more cards in a genuinely unbid suit. It distinguishes announced
lengths from bounds tightened by card counts, so an inferred upper bound
alone does not turn an unshown suit into a max-only promise. The same
qualification and cheapest-call priority apply in Dealer constraints and
public inference. Defending a doubled or redoubled contract still goes
straight to the penalty-versus-game simulation.
The generic limited-hand rule uses `describe_limited_game = true` on
`after_partner_limited`. It runs the same simulation first, then substitutes
an eligible description only for a game winner. A description establishes
a public game force; a call that may already be the winning partscore or
have an earlier agreed meaning cannot be reused.
Public limited invitations use this same action directly. Auction-specific
rules can keep explicit partscore choices with `additional_limited_calls`;
these are not available as forcing descriptions. Pass/blast/invite retains
its own replies. The former invitation-response simulation survives as
`respond_to_one_round_force` only for configured unlimited one-round forces
below game force. It compares a legal rebid of opener's major with the
applicable games, never with pass.

The `2/1-gf` module covers uncontested auctions after partner opens 1D, 1H, or
1S, whether or not responder has passed previously. Passed-hand 2/1 responses
show 10-11 HCP and at least five cards in the suit; over a major they deny
three-card support. One-level suit responses take priority, and otherwise the
longest qualifying 2/1 suit is bid, with the higher suit winning ties. These
responses do not establish game force. Three-level jumps require an unpassed
responder, except for the weak major jump raises, the 1D-3D raise and the
1H-3S splinter. The major jump raises show 0-5 HCP and at least four-card
support for passed and unpassed responders.
The weak 1D-2NT diamond raise follows the weak 1D-2H and 1D-2S jump-shift
priorities. The 1D-2D raise is game forcing with an unpassed responder; by a
passed hand it shows 10-11 HCP and at least three diamonds, takes priority over
2C but not a one-level major response, and does not establish game force.
With an unpassed responder eligible for both 2C and 2D, 2D takes priority with
at least five diamonds regardless of club length. One-level major responses
retain their existing priority.
The 1D-3D raise shows 6-9 HCP and at least four diamonds for either hand.

After 1D-2C, opener chooses the cheapest qualifying rebid: 2D with six
diamonds, 2H or 2S with four cards in that major, 2NT with a 5D-3-3-2
shape, or 3C with four clubs. These continuations apply to both passed and
unpassed responders; the original 2C is game forcing only when unpassed.
Responder first confirms a known major fit. Otherwise, they choose the cheapest
new four-card suit, six-card club rebid, or three-card diamond support, except
that 3D with four diamonds takes priority over a six-card 3C rebid. With exactly
four hearts and five clubs after 2S, 2NT takes priority over those choices. If
none applies, responder bids the cheapest NT.
A major bid after opener's 2NT can also be a natural four-card bid and does not
by itself publicly confirm a fit, even when responder knows of one.
On opener's third bid, a known eight-card fit in responder's second-bid major
takes priority and opener raises that major one level. Otherwise, when
available, 3C shows at least three clubs and confirms a fit; 3D shows at least
seven diamonds. With neither, opener bids 2NT if it is still available. The
minor-suit and NT rules do not prescribe higher bids.

For an unpassed responder, 2C over a major shows 15+ HCP and three-card support,
or 12+ HCP and five clubs, a 4-4-4-1 shape with a singleton in opener's major,
or a balanced 4-3-3-3, 4-4-3-2, or 5-3-3-2 shape. After splinters, the 2NT
raise takes priority, followed by the longest eligible five-card 2/1 suit,
with higher-ranking suits winning ties, then the remaining 2C alternatives.
Over 1H, compare an eligible 1S response by the same length and tie rules.
The 2C alternatives establish game force but do not by themselves promise a
major-suit fit. A splinter establishes game force and confirms the opener's
major fit; 1M-2NT confirms the fit without establishing game force.

The `schuler-shift` module handles opener's immediate uncontested rebid after
an unpassed responder's 2/1 over 1H or 1S, before the generic game-force
continuation. It stops applying once a major-suit fit is publicly established;
a minor-suit fit does not stop it. Cheaper qualifying calls take priority. A new
suit shows at least four cards; rebidding the opening major shows exactly five
cards, at most three in the other major, and either at most 14 HCP or a balanced
hand. A 2NT rebid shows at least six cards in the opening major. Three of a
minor shows at least four cards in that minor and 15+ HCP, including when it
raises responder's suit.
On responder's next turn, a known major fit is bid at the cheapest level,
choosing the cheapest major when both fit; that bid establishes the fit.
Otherwise responder bids the cheapest natural unbid suit with four cards or
rebids their initial suit with six, and bids the cheapest NT only if neither
applies. After 1M-2C; 2NT, 3D requires at least five clubs as well as four
diamonds; with a singleton in opener's major and 4-4-4 in the other suits,
responder bids 3NT instead. When opener has shown a second suit and responder
has at least five cards in their first suit and four in the fourth suit, NT
instead competes by price with the fourth suit. If NT is cheaper, a six-card
rebid still takes priority over it.

From opener's third turn onward, an unconfirmed known major fit takes priority.
Otherwise either partner rebids a previously bid suit below 3NT when holding
more cards than publicly promised, choosing the cheapest eligible bid. The
earlier Schuler rebid priorities remain unchanged. On opener's third turn,
next come a four-card unbid suit below 3NT, support for responder's first suit
with at least three cards, and the cheapest NT, in that order. A bid that can
also show extra length without a fit does not by itself confirm the fit. Once
a major fit is established or game has been reached, the existing continuation
applies instead.

A module rule stores the agreement itself:

```toml
[[rules]]
id = "open-1nt"
call = "1NT"

[rules.when]
min_hcp = 15
max_hcp = 17
shapes = ["4333", "4432", "5332"]
```

`try_calls` lists call tokens in preference order and the interpreter selects
the first legal one. Auction-only rules can use `passout_seat`; for example, a
passout module stores both that condition and its ordered call list in TOML.
No specific 1NT or passout policy is implemented as a Python module class.

Explicit named overrides, rule priorities, and situation-based delegation to
other systems are possible future extensions; the current format does not
silently implement them.

Also support a system that delegates a decision to another system in a defined
situation. For example, a future composite policy could use one pinned system
for uncontested auctions and another for competitive auctions:

```toml
schema_version = 1
id = "hybrid"
version = "1.0.0"

[[strategy]]
use = "standard@1.4.0"
[strategy.when]
competitive = false

[[strategy]]
use = "aggressive@2.1.0"
[strategy.when]
competitive = true

[[strategy]]
use = "conservative@1.2.0"
otherwise = true
```

The exact syntax can evolve, but the semantics should be deliberate:

- Resolve a strategy for each decision using only that bidder's hand and
  public information available at that point in the auction.
- Pin each referenced system or module to an immutable version, not a moving
  name such as `latest`.
- Define route ordering, overlap validation, and an explicit `otherwise`
  behavior. Do not silently fall through to a different policy.
- Detect circular references and report the full reference chain.
- Record every resolved component and override when the composite is loaded.

For a small variation, prefer a module plus a few explicit overrides. For a
substantially different policy, create a new system that reuses only the
agreements that genuinely remain shared. This keeps both reuse and differences
visible during review.

### Comparing systems

Keep system files and modules in version control. Provide tooling to:

1. Show a text diff of the source files.
2. Show a semantic diff of the resolved rules: added, removed, and changed
   conditions, calls, priorities, and routes.
3. Explain which rule selected a call for a supplied hand and auction.
4. Run shared fixed situations as regression tests against multiple systems.

The semantic diff should compare normalized, resolved rules rather than YAML
formatting alone. This makes it easier to answer both “what changed?” and
“which situations behave differently?” Reusable modules reduce duplicated
agreements; regression situations check that a refactor did not change behavior
unexpectedly.

## Deals, double-dummy evaluation, and scoring

Keep a deal-provider interface in Python and wrap the existing `dealer`
program. Its `printpbn` action can emit multiple boards in one process, so
stream PBN records from stdout rather than starting an external process per
board or writing a temporary output file. Parse and retain the cards, board
number, dealer, vulnerability, and seed; derive HCP and shape from each parsed
hand for bidding. Reimplement deal generation only if measurements or needed
features justify it. Record the generator version, input script, parameters,
and seed.

Keep the C++ double-dummy solver behind a small Python adapter. Prefer a native
library binding (for example `pybind11`, or a stable C interface called from
Python) over rewriting a working solver. If only a command-line executable is
available, batch requests to limit process-start and input/output overhead.

After the auction, use the solver's trick result for the final declarer and
strain, then apply duplicate scoring with the board's vulnerability, contract
level, and double/redouble status. A passed-out board scores zero. Store scores
from a consistent perspective, such as North-South, and explicitly reverse the
sign when reporting from the other partnership's perspective.

Double-dummy play assumes every hand is visible. It is a consistent measure of
contract outcome for this experiment, but it is not an estimate of ordinary
single-dummy human play.

Cache solver results by deal. The same deal can be used to compare many
systems, while its double-dummy trick table does not change with the bidding
system. Benchmark before optimizing further; then consider native batching,
parallel execution, or a more efficient deal provider.

## Experiments and audit trail

Make every simulation an immutable, named run. Save a run manifest containing:

- Run ID and UTC start time.
- Code revision and simulator version.
- System IDs and versions, plus hashes of the fully resolved system and all
  referenced modules.
- Deal-generator identity, version, parameters, and random seed.
- Double-dummy solver identity/build and relevant options.
- Board count, dealer/vulnerability setup, system seat assignments, and
  scoring method.

The resolved-content hashes matter: a label alone cannot identify what was
actually used if files later change. Preserve the resolved system snapshot (or
enough version-controlled references to reconstruct it) with the run.

Write both aggregate results and board-level data. A practical first version
can use:

```text
runs/<run-id>/
  manifest.json
  summary.csv
  boards.csv
  auctions.jsonl
```

Standard reports checkpoint completed auctions separately from report
rendering. Each board record is published atomically and contains the deal
(including dealer, vulnerability, and seed), calls, and forcing-pass indices.
The final contract can be reconstructed from the calls. Resume validates
run settings and reuses the saved boards in order; double-dummy scoring and
PDF rendering remain a separate phase.

Each board record should include its deal ID, dealer, vulnerability, systems
seated North-South and East-West, auction transcript, final contract, declarer,
double-dummy tricks, and score. Auction records should identify the selected
rule and resolved system component for each call. CSV is easy to inspect;
Parquet or SQLite can be added if result volume makes CSV unwieldy.

Compare systems on the same boards, and rotate which system occupies each
partnership where appropriate. Report raw score per board and IMPs per board,
along with win/loss counts; for smaller samples, include an uncertainty
estimate. Record the seat rotation and score perspective in the manifest so
that a result can be interpreted later.

## Build sequence

1. Define and test cards, hands, boards, calls, contracts, and duplicate
   scoring.
2. Implement auction legality and termination for passes, bids, doubles, and
   redoubles, with fixed-deal tests.
3. Load one simple YAML system and complete an auction while enforcing the
   information boundary.
4. Wrap the existing deal generator and C++ solver behind Python interfaces.
5. Run a small seeded matchup, save the manifest and board-level results, and
   verify that repeating it reproduces the same outcomes.
6. Add system modules, explicit overrides, composition, semantic diffs, and
   regression situations.
7. Profile representative large runs before optimizing or adding parallelism.

This order delivers a working experiment early while making system reuse,
comparison, and run provenance core design concerns rather than later
add-ons.
