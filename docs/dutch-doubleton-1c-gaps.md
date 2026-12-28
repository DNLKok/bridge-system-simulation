# Dutch Doubleton: undefined continuations after 1C

Analysis as of 2026-11-29.

The original audit found **70 distinct first-gap auctions**. The rows
below retain that audit's scope; later gaps exposed by newly defined
continuations have not been audited. Opponents pass throughout; a
fallback pass counts as undefined, even after game. Each branch stops at its
first gap.

Unless noted, the gap applies to **every hand consistent with the preceding
calls**. Slash-separated calls are alternatives.

## Solved from the original audit

| Auction | Defined action |
|---|---|
| 1C-1D; 2D | Responder simulates with an eight-card major, shows other five-card majors with a forcing 2M, uses Lebensohl with 0-6 HCP, or bids a natural 3m or 3NT with 7+ HCP. |
| 1C-1D; 1H-1S; 2H/2S | Responder simulates partscore versus game with a known major fit; otherwise uses the same reverse structure when legal. |
| 1C-1H; 1S | Responder raises or splinters with spade support, otherwise invites or bids game-forcing 2D; opener has defined rebids over 2D. |
| 1C-1D/1H/1S; 2C | Responder uses third-suit game forcing, including an explicit pass with at most 8 HCP when no higher-priority bid applies. |
| 1C-1D; 2NT | Responder simulates pass, 3C, 3NT and 5C. |
| 1C-1D; 1H-2H | Opener uses the generic invitation simulation. |
| 1C-1H; 2H and 1C-1S; 2S | Responder uses the generic invitation simulation without assuming a major fit. |
| 1C-1D; 1NT-2C; 2H-2S | Opener uses the generic invitation simulation. |
| 1C-1H/1S; 3C | Responder shows a six-card major or 5+ spades and 4+ hearts with 8+ HCP, or uses the limited-hand simulation. |
| 1C-2D/2H/2S | Opener uses the limited-hand simulation. |
| 1C-1H; 1NT-2C; 2D-2H/2NT/3C/3D | Opener uses the limited-hand simulation. |
| 1C-1S; 1NT-2C; 2D-2H/2S/2NT/3C/3D | Opener uses the limited-hand simulation. |
| 1C-1D; 3C | Responder uses the limited-hand simulation. |
| 1C-1D; 1H-1NT/2C/2D | Opener uses the limited-hand simulation. |
| 1C-1D; 1S-1NT/2C/2D/2S/2NT/3S | Opener uses the limited-hand simulation. |
| 1C-1D; 1H-1S; 2C/2D | Responder uses the limited-hand simulation. |
| 1C-1D; 1NT-2C; 2D-2NT | Opener uses the limited-hand simulation. |
| 1C-1D; 1NT-2C; 2H-3H | Opener uses the limited-hand simulation. |
| 1C-1D; 1NT-2C; 2S-2NT | Opener uses the limited-hand simulation. |
| 1C-1D; 1NT-2D; 2H-2NT | Opener uses the limited-hand simulation. |
| 1C-1D; 1NT-2H; 2S-2NT | Opener uses the limited-hand simulation. |
| 1C-2NT | Opener simulates 3C, 5C and 3NT; responder passes over 3C. |
| 1C-3C | Opener simulates pass, 3NT and 5C. |
| 1C-1NT; 2C | Unpassed responder passes. |
| 1C-1H; 3H/3S/4C/4D/4H | Heart fit and game force; generic game-force continuation applies. |
| 1C-1S; 3S/4C/4D/4H/4S | Spade fit and game force; generic game-force continuation applies. |
| 1C-1H/1S; 3NT | Superseded: opener now rebids 2D instead of 3NT. |
| 1C-1D; 1H-1S; 1NT | Responder uses the adapted 1NT structure; later continuations have not been audited. |
| 1C-1D; 1NT | Weak responder hands without another action pass; weak hands with a four-card major and six diamonds transfer to diamonds and pass the relay. |
| 1C-1D; 1NT-2D; 2H | Weak responder passes. |
| 1C-1D; 1NT-2H; 2S | Weak responder passes. |
| 1C-1D; 1NT-2NT; 3NT | Responder passes. |
| 1C-1D; 1NT-2C; 2D-2H/2S | Opener passes. |
| 1C-1D; 1NT-2D; 2H-2S; any opener bid | Responder passes. |

**Scope:** standard openings, [Dutch Doubleton](../systems/modules/dutch-doubleton.toml),
inverted minor, 1m-1M, XYNT and the generic GF continuation. Both passed and
unpassed responders were considered; not every listed branch is reachable by
a passed hand. Each listed auction was checked with a physically possible
deal. Simulation alternatives are included as possible choices, not guaranteed
outcomes. The newly enabled simulations are scoped in the
[Dutch Doubleton system](../systems/dutch-doubleton.toml); their later
continuations have not been audited.
