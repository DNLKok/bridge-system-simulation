# Dutch Doubleton: system gaps and review boards

Updated 2026-12-24. Board numbers below refer to the
[512-deal full DD vs. full DD report](../reports/20261224_NS-DD_EW-DD_512.pdf)
(seed `1798131601`). See also the
[35 unresolved forcing passes](../reports/20261224_NS-DD_EW-DD_512.forcing-passes.txt).
The report predates the new weak-two inquiry sampling cutoff.

## Addressed on December 24

- **Advancing partner's natural suit overcall.** Defined direct advances after
  `(1C)-1D`, `(1X)-1M`, `(1X)-2m` and `(1S)-2H`, plus
  [fourth-seat advances](../systems/modules/advancing-fourth-seat-overcalls.toml)
  and [advances of natural suit overcalls of preempts](../systems/modules/advancing-over-preempts.toml).
  Review remaining later turns separately; this did not define advances of
  natural notrump overcalls of weak twos or continuations for undefined cue-bid
  overcalls.
- **Advancing partner's takeout double.** The
  [takeout-double family](../systems/modules/advancing-takeout-doubles.toml)
  covers direct and balancing doubles of one-level openings and natural
  two-, three- and four-level preempts, including interference and
  [Lebensohl over weak twos](../systems/modules/lebensohl-over-weak-two.toml).
  Fourth-seat advances after opener and responder both bid are defined for the
  14 pairs whose doubles already have meanings. That does not define new
  doubles after two-over-one responses or after a preempt and a response.
- **General continuations.** Game-forcing auctions can describe shape before
  choosing game. Unlimited one-round forces and limited-hand auctions now
  have distinct continuations. Passed-hand `P-1M; 2C` uses the shared
  limited-hand logic; revisit only if a dedicated treatment is wanted.
  Generic slam exploration remains open.
- **Preempts and diagnostics.** Four- and five-level openings were added.
  Responses to our preempts were already defined. The weak-two inquiry now
  uses a one-time cutoff rather than nested simulations for hypothetical
  opener hands; board 507 replayed to the same `4S` in 11.6 seconds instead
  of over seven minutes. Standard reports now checkpoint each auction and
  save unresolved forcing passes when that diagnostic mode is enabled.
  Automatic per-turn attribution of explicit, simulated, and ordinary
  fallback passes remains open.

The natural `2NT` overcall gap is fixed. After a weak `2D`, `2H`, or `2S`,
advancer uses the standard 2NT conventions in direct and balancing auctions
when the next opponent passes: 0-7 HCP weak, 8-13 game forcing, 14+ slam
interest. Lebensohl after a takeout double is unchanged. On exact replays
of boards **319** and **458**, advancer transferred with `3H` and `4D`,
respectively; both pairs reached `4S` instead of playing `2NT`.

Competitive opener rebids are now defined for the covered one-level
responses and negative doubles when opener's RHO passes. On exact replays,
boards **24**, **135**, **187**, **266**, **318**, and **342** all found a
rebid without an unresolved forcing pass. Their final contracts were `4S`,
`3NT`, `3NT`, `3S`, `4H`, and `2S`, respectively. The agreed last-resort
Pass with 15+ and exactly five cards in opener's minor is an explicit
action, not an unresolved forcing pass.

## Priority gaps from the report

| Work item | Boards and evidence |
| --- | --- |
| **Other forcing replies in competition** | Opener rebids after natural forcing two-level new suits are now defined when fourth seat passes. Replay **4, 142, 248, 370, 506** to check the remaining gaps. |
| **Later turns after partner overcalls** | **472:** 17-HCP `1H` overcaller passed advancer's forcing `1S`; 27 combined HCP, all 13 tricks double dummy, and 15 IMPs short of par. **122, 442, 487:** also end in unresolved forces after advancer's new suit. **214:** balancing `2S` with 18 HCP, then an ordinary fallback pass over partner's `3S` raise. |
| **Later competitive opener turns** | **10:** opener and responder fell back to Pass after `1C-1S` and a fourth-seat `2H` overcall raised to `3H`; their side had 27 HCP and a double-dummy diamond slam. **432:** 18-HCP opener fell back to Pass after `1C-1D-(1S)`. **210:** the weak diamond-raise relay worked as written, but left the 21-HCP opener no route shown to explore game. |
| **Reopening an opposing one-level opening** | **29, 202, 414:** hands with 19 HCP and five clubs, 16 HCP and five spades, or 15 HCP and seven diamonds never acted. Confirm which direct overcall treatments should carry over to `(1X)-P-(P)-?`. This is about making the overcall, not advancing a balancing double. |
| **Opener after a double of a jump overcall** | Keep the previously deferred `1S-(3D)-X` on the list. On **474**, responder originally doubled `1H-(4D)` with six spades and 10 HCP. The new five-card cap rules out that double, while the direct `4S` bid still requires 11 HCP. On exact replay, responder passed and West played `4D` undoubled. |
| **Slam exploration** | **101, 115, 132, 332, 373, 413** reached game but were 17 IMPs from double-dummy par. **101** is a clear quiet-auction example: a Schuler-shift auction established spades, then generic GF jumped to `4S`. These are evidence for a slam investigation, not a claim that the grand slams were all biddable. |

## Remaining items to review

- **`1D-(2C)` and `1C-(1D)` continuations.** After `1D-(2C)`, opener's
  `2NT-3D` relay and opener rebids over `2M` are defined, but continuations
  over double and `3C` remain. After
  `1C-(1D)`, first-round rebids over `1M` and continuations over double are
  defined, along with the fourth-suit and reverse continuations. Review
  responder's other second-round calls. Do
  not confuse either with advancing our own overcall.
- **Other preempt interference.** Responder modules are now enabled after
  jump overcalls of both minors and majors. Review the remaining high-level
  auctions and opener's follow-ups rather than treating responder's entire
  first round as missing.
- **Multi-Landy and 1NT competition.** Direct-seat responses and the
  pass-or-correct continuations after `2D` are defined in
  [Multi-Landy](../systems/modules/multi-landy.toml). Review remaining
  fourth-seat continuations, and escapes/interference after our own 1NT
  opening, Stayman, or transfers.
- **Uncontested suit sequences.** Review later
  [reverse continuations](../systems/modules/reverses.toml), the strength
  split on `1D-1S; 2C` (**258**, 17 opposite 9), and discovery of second suits
  with weak responders (**500**, a weak 5-5 major hand settled in a six-card
  diamond fit with a nine-card heart fit available).
- **Simulated penalty conversions.** On **147, 295, 355, 397, 411**, the
  defender's Pass over a doubled preempt was explicitly compared with legal
  contracts and won the simulation. Review what strong doubles communicate
  and how the samples rate defending; these are not missing continuations.
  **80** was an intentional weak penalty pass and beat the contract by
  three tricks, despite the opponents being flagged for a six-card fit.

## Reading the flags

The report has 9 declaring partnerships with 26+ HCP below game (8 had a
double-dummy game), 20 trump fits of six cards or fewer (five were five-card
fits), 43 contracts outside an available eight-card major fit, and 59
partscores with a double-dummy game available. The 18 **ambiguous** auctions
are defined by the report as only one side making a bid and the other side
doubling. The label says nothing about whether an agreement was ambiguous.

Use score versus par to prioritize investigation, not to choose a correction:
114 boards had an absolute gap of 10+ IMPs and 12 had 15+. Par assumes both
sides see all four hands and may prescribe a sacrifice. For example, on
**459**, North's weak competitive `4S` raise was down three, but par itself
called for a doubled spade sacrifice. Conversely, **3** missed an eight-card
heart fit but made 3NT, costing only one IMP against par.
