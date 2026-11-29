# Standard: undefined continuations after 1D, 1H and 1S

Analysis as of 2026-11-29, for
[standard openings + 2/1 GF](../systems/standard-2-1-gf.toml).
The original audit found **113 distinct first-gap auction sequences** within
the scope below. Later gaps exposed by newly defined continuations have not
been audited.

## How to read this report

- Opponents pass throughout. Both initially passed and unpassed responders
  are considered. A fallback pass is treated as an undefined action, even
  when partner has already bid game.
- Each line identifies a **first** undefined decision: the player named has
  no matching rule for at least one hand reaching that point. Branches stop
  at that gap, so continuations that could arise after fixing one are not
  included. A pass selected by an explicit rule is not a gap.
- Slash-separated calls are alternatives; `M` means the same major throughout
  a row. Asterisks mark branches found only with an initially passed responder;
  daggers mark branches found only with an initially unpassed responder.
- Simulated bids are listed as possible choices, not as guaranteed winners.
- The search enumerated hand shapes and HCP, including relevant suit-HCP
  distinctions, and approximated compatibility between the two hands. Thus
  the initial list was a set of candidate gaps. Each listed auction was then
  reproduced with a real Dealer-generated deal, replaying the loaded rules for
  at least one responder status. Simulation alternatives were checked for
  eligibility, not for whether they actually win a double-dummy simulation.
  This does not prove that the profile search found every possible gap.
- The profile search did not expand beyond a public game force or slam-interest
  state; the system enables its generic game-force continuation for both.
  This report does not independently enumerate those later auctions or
  continuations after opponents bid.

Unless a row says **partial**, the profile search found no matching action
for any of the active profiles at that node. That is not a claim that every
combination of separately observed profiles is a possible physical deal.

## 1D: direct responses and opener rebids

| Auction | Missing action |
|---|---|
| 1D-1S; 2H | Responder |

## Solved from the original audit

| Auction | Defined action |
|---|---|
| Passed responder: 1H-2C/2D; 1S-2C/2D/2H | Opener temporarily uses the generic invitation simulation; later continuations have not been exhaustively audited. |
| 1D-1M; 2C | Responder's preferences, invitations and game force are defined, including opener's rebids after the game force; later continuations have not been exhaustively audited. |
| 1D-1H; 1S | Responder's invitations, splinter and game force are defined; later continuations have not been exhaustively audited. |
| 1D-2H/2S/3C/3D; 1H-2H/2S/3C/3D/3H; 1S-2S/3C/3D/3H/3S | Opener uses the generic invitation simulation, even when the response is weak. |
| 1D-2NT | Opener bids 3D; responder passes. |
| Passed responder: 1D-2C | Opener passes or simulates 2C versus 2D with at most 13 HCP; after 2D, responder simulates pass versus 3C and opener passes 3C. With 14+ HCP opener's rebid establishes a game force. The former passed-hand continuation gaps are superseded. |
| 1D-1M; 3D-4C | 4C establishes a club fit and game force; opener uses the generic game-force continuation. |
| 1H-1S/1NT; 1S-1NT | Opener's rebids use the 1M-1X module; later continuations have not been audited. |
| 1D/1H/1S | Responder with at most 5 HCP passes if no other response applies. The formerly missing 12-HCP passed hand after 1D now opens instead of passing. |
| All original game-level gaps after 1D/1H/1S | The generic game-force continuation decides after the partnership reaches game. Existing higher-priority rules still apply. |
