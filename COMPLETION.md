# Verification receipt — fixed 2026.10 TCG experiment

**Scope:** one locally generated Model 0 YDK on CPU using the pinned [inputs](README.md#fixed-inputs-obtain-separately-if-you-have-the-right-to-use-them), plus an offline EDOPro Deck Editor round trip. This is not acceptance of the original training or generation commands.

## Baseline and local acceptance — 2026-12-04 UTC

- Historical source: `70d2de36ceff4bf729e77ed46c57ff52f4ab86bd`. With only compatibility changes for modern inputs and CPU, the historical search emitted a 55-card unsectioned list containing **19 Main / 36 Extra**. It was not legal under the selected snapshot. Formatting the same list as YDK made it readable by EDOPro but did not make it legal.
- The constraint-aware prototype loaded fixed Model 0 and directly generated **40 Main / 15 Extra / 0 Side**. The independent checker passed. In an offline EDOPro 41.0.2 Deck Editor, **Save As** preserved each section's cards, counts, and order. The saved file passed the independent checker too. The local first-use command was also run independently by the operator with a fresh filename.
- The tested CPU setup was Ubuntu 26.04 under WSL, Python 3.12.16, PyTorch 2.14.1+cpu, and NumPy 2.5.5; the editor used X11 and software rendering. The generated YDK's SHA-256 was `894251589cff4af1933ade75044e05e5db5ddf10d977038735b911eaa3a087ef`; the editor-saved SHA-256 was `3cb2ae71324c9aaa0b58624b74f0d5ca6558b46bd575cd2b15c2fac7b057a46a`. Those are local comparison points, not downloadable decks or guarantees across environments.

## Adoption changes

The documented entry points take explicit input/output paths. CPU inference disables loss scaling at initialization rather than hiding CUDA warnings; checkpoint loading remains strict and the independent rule check is still mandatory. The six diagnostic corruptions now run only via `validate.py --self-test`. The separate test run caught short Main, oversized Extra, swapped sections, a cross-section copy overflow, a forbidden card and an OCG-only card without modifying the input file. The normal generation command with `--extra 16` returned 1 and left no output. The two asset-free pool/alias tests also passed.

## Public retrieval and first use — 2026-12-04 UTC

An anonymous new clone of the public `main` retrieved [the tested code and Quick Start](https://github.com/ZisIsNotZis/ydkgen/tree/d4a400fd8ff139e952afc2d01e2e96ccdf9fe827). On the existing WSL CPU/editor setup, with the pinned inputs outside the checkout, the documented generate command with `--editor --details` completed successfully. The standalone validation command reported `2026.10 TCG (40, 15, 0): PASS`. Both YDK hashes matched the local comparison points above and the editor preserved the ordered sections. The generator emitted no warnings on stderr; its success output had no diagnostic corruption tests. The checkout remained clean. No input or example deck was included in Git.

This checks source acquisition and one real first use on the tested host. It does not establish availability of all externally supplied data to a new user, or compatibility on a second host.

## Re-run boundary

Follow the [Quick start](README.md#quick-start) with legally obtained matching local files. Add `--editor` for the optional offline round trip, and `--details` to compare hashes on the same stack. A hash mismatch across hosts is not itself a legality verdict: run the independent checker. Matching the pinned CDB does not establish a training-era script snapshot. No test covered an arbitrary EDOPro build, native `CheckDeck`, a duel, deck strength, a quality baseline, or original training reproduction. No decks, checkpoint files, card databases, rule tables or EDOPro assets are distributed here.
