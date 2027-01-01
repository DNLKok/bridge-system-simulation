# Competitive opener rebids: progress and open work

This note tracks the discussion about opener's next call after a **one-level
suit opening** and interference. It is a family-level inventory, not an
exhaustive audit of every auction. Examples are illustrative, and families
can overlap. `X` means double, `XX` redouble, and `P` pass; opposing calls
appear in parentheses.

## How the families arose

The original investigation started with two kinds of fourth-seat action:
a weak jump in a new suit, and a raise of the direct overcall. For a covered
new-suit jump, the intended approach was to reuse the structure after a
second-seat pass, while retaining the real opposing calls in simulations.
The direct overcall, rather than the fourth-seat suit, determines the
relevant stopper and cue where applicable. Existing independent rules retain
priority; an undefined opponent jump can remain open.

The discussion then divided competitive auctions into:

1. **Our redouble.**
2. **An opposing notrump bid immediately after our opening.**
3. **The special negative doubles** `1C-(1D)-X` and `1D-(2C)-X`.
4. **An overcall followed by a jump raise.**
5. **Other.**

These are separate areas of work, not a claim that every auction in the
first four is fully covered. The question was then broadened: **other** meant
all interference after a one-level suit opening where opener's rebid still
needed treatment, not just fourth-seat jump shifts. That produced the
following overlapping families.

## Family status

| # | Family and example | Status |
|---|---|---|
| 1 | Partner passes and both opponents act: `1C-(1H)-P-(1S)` | **Implemented in covered natural-suit cases; further coverage needs audit.** |
| 2 | Partner makes a negative double outside existing dedicated treatments: `1H-(2C)-X-(P)` | **Implemented for configured doubles and fourth-seat passes or natural new suits; other actions remain open.** |
| 3 | Partner makes a weak suit response or raise after interference: `1C-(1D)-2H-(P)` | **Implemented for covered weak responses and raises; not exhaustively audited.** |
| 4 | Partner bids 1NT after a suit overcall: `1C-(1H)-1NT-(2S)` | **Deferred as a family.** Some auctions have independent rules. |
| 5 | Fourth seat interferes after a two-level or conventional response: `1D-(P)-2C-(X)` | **Implemented for covered 2/1 and conventional responses; not exhaustively audited.** |
| 6 | Interference exceeds existing support or raise boundaries: `1H-(P)-2H-(3S)` | **Implemented for configured high-interference major raises; other cases need audit.** |
| 7 | Fourth seat makes a non-jump raise of the overcaller without another treatment: `1C-(1H)-1NT-(2H)` | **Deferred as a family.** |
| 8 | Fourth seat makes an artificial or notrump bid without a specific treatment: `1C-(P)-1D-(2NT)` | **Deferred as a family.** |

Families 4, 7 and 8 were explicitly excluded from this implementation. That
does not remove an existing independent treatment for a particular auction.
Similarly, a missing dedicated rule does not necessarily mean the system
cannot make a call: a generic rule or fallback may apply.

## Progress in the selected families

- **1 — Both opponents act after partner passes:** natural rebids, takeout
  doubles and weak balanced passes are provided for covered auctions. For
  example, after `1C-(1H)-P-(1S)`, a takeout double supports clubs and
  diamonds without promising heart support. Higher-level eligible actions
  can be compared by simulation. See
  [family-one-rebids](../systems/modules/family-one-rebids.toml).
- **2 — Negative doubles:** opener compares passing, natural new suits and
  the opening suit, with eligible jumps for extra values. A three-level jump
  in a suit promised by the double is invitational when opener's HCP plus
  responder's public minimum is 21–23; an unpromised-suit jump is
  game-forcing at 24+. This is a **projection**, not an upper bound on the
  actual combined HCP. Dedicated negative-double and support-double rules
  keep priority. See [family-two-rebids](../systems/modules/family-two-rebids.toml).
- **3 — Weak responses and raises:** covered auctions use the corresponding
  uncontested-style continuation where appropriate, while preserving the
  response's actual competitive meaning and both opponents' calls in
  simulations. This includes limited minor raises, competitive major raises
  and selected weak major jumps.
- **5 — Two-level and conventional responses:** covered game-forcing and
  limited responses use the appropriate generic continuation. Competitive
  2/1 responses that are unlimited use their actual public range rather than
  being assigned a game force or invented upper limit. Covered conventional
  raises include limited Maas 2NT and the weak `1C-2NT` club raise.
- **6 — High interference after a major raise:** when 3M is unavailable,
  covered auctions compare pass, double and 4M; when 4M is also blocked,
  they compare pass, double and 5M. If opener and the next opponent pass,
  responder compares the same options. See
  [major-raise-high-interference](../systems/modules/major-raise-high-interference.toml).

## Still open

- Audit the selected families beyond their configured auction prefixes,
  particularly high-level interference. For example, no dedicated opener
  rebid was found for `1C-(1H)-2C-(4S)`.
- Define or separately handle fourth-seat actions not covered by the
  negative-double module, such as a redouble after `1C-(1H)-X`.
- Revisit deferred families 4, 7 and 8, and the separately classified areas
  above, without overriding existing specific treatments.
- Some opponent jumps lack defined meanings, which prevents realistic
  simulations until those meanings are supplied. Further work should retain
  the actual opponent calls and response meanings rather than silently
  substituting an uncontested auction.
- Complete an exhaustive independent-rule and coverage audit; this note
  identifies known progress and gaps, not every possible missing auction.

Focused tests passed for the implemented changes. Larger test selections
reached the 58-second limit; the full suite was not run.
