# YdkGen — fixed-snapshot Yu-Gi-Oh! deck generation experiment

**Completed: fixed-snapshot 2026.10 TCG first-use experiment (one CPU-generated deck).** [Verification receipt](COMPLETION.md)

Generate one `.ydk` on CPU with fixed Model 0 weights and independently check it against the **2026.10 TCG** snapshot. The default is **40 Main / 15 Extra / 0 Side**. This is a research example, not a general-purpose deck builder, a claim about deck strength, or a reproducible training release.

**Start with [Quick start](#quick-start).** You provide the exact local files below. They are **not** in the repository; the commands never fetch them. If you cannot obtain a matching EDOPro base database and scripts, this exact experiment is not available on your machine. See the [verification receipt](COMPLETION.md) for what was tested.

## Quick start

Use a Linux shell (tested under Ubuntu on WSL), Git, and an existing Python 3.12 environment with a CPU build of PyTorch and NumPy. The checkout must include the [historical source commit](https://github.com/ZisIsNotZis/ydkgen/tree/70d2de36ceff4bf729e77ed46c57ff52f4ab86bd); use a regular clone, not a shallow clone or source ZIP.

```sh
git clone https://github.com/ZisIsNotZis/ydkgen.git
cd ydkgen
```

Set these paths to your own directories before running the experiment. Keep all inputs and output **outside the Git checkout**. `EDOPRO` is a local Linux portable EDOPro 41.0.2 directory with `expansions/cards.cdb` and `script/official/`. The script directory is used for model features even if the editor is not opened. `OUT` must be a new `.ydk` in an existing writable directory that supports hard links. The CLI will not overwrite it.

```sh
PYTHON=python3                   # or the path to your CPU Python
ASSETS=/path/to/pinned-assets
EDOPRO=/path/to/portable-edopro
OUT=/path/to/output/my-first.ydk

timeout --kill-after=5s 110s "$PYTHON" -E -s -B first_use/generate.py \
  --assets "$ASSETS" --edopro-dir "$EDOPRO" --output "$OUT"

timeout --kill-after=5s 20s "$PYTHON" -E -s -B first_use/validate.py \
  --assets "$ASSETS" --base-cdb "$EDOPRO/expansions/cards.cdb" --deck "$OUT"
```

Look for `2026.10 TCG independent PASS (Main/Extra/Side: 40/15/0)`, `local output: …`, and then the standalone check `2026.10 TCG (40, 15, 0): PASS`. The generator checks the staged YDK before writing the final file. A missing or wrong-hash input stops the command; it never substitutes a different model, card database, or rules list.

**Optional editor round trip:** use a fresh `OUT` and add `--editor` to the generate command. This additionally requires the compatible EDOPro **Linux** portable binary and its runtime assets, a working X11 display (WSLg was used), libX11, `xwininfo`, software rendering, and `bwrap` with working network/PID namespaces. The automation uses the tested EDOPro 41.0.2 window layout; other layouts or builds may fail. It opens a temporary editor with no external network and a fresh configuration, saves and reads back the deck, and requires the same cards **and order** in each section before writing `OUT`. It does not touch your ordinary EDOPro profile or run native `CheckDeck`. `--details` adds the generated hash and, with `--editor`, the editor readback hash.

**Optional diagnostics:** append `--self-test` to the validator command to check six deliberate in-memory corruptions of a passing YDK with an Extra Deck. For the two asset-free constraint tests, run `python3 -E -s -B first_use/test_tcg_4763.py`. A nonzero status from the generator or validator means failure.

## Fixed inputs (obtain separately if you have the right to use them)

The links identify upstream snapshots; they are not a license grant, an asset mirror or a guarantee that an older version is still obtainable. Keep the four named files in `ASSETS` unchanged. The base database comes from the [Project Ignis EDOPro](https://projectignis.github.io/) portable installation, not an arbitrary current `cards.cdb`. The same SHA identifies the validated base regardless of install location. The accompanying official script directory is read as supplied; the generator does not certify it as a training-era snapshot.

| File | Source | SHA-256 |
| --- | --- | --- |
| `model.i` (39,648 bytes) | [Hugging Face, fixed revision](https://huggingface.co/zisisnotzis/ydkgen/blob/814d6385b55ee0cf29c1d71be60b33609e12f738/model.i) | `95f51855b0b503fa808d20d21452502aae2f65198ab86e2b9496753a3b0dc019` |
| `model0.pth` (78,983,142 bytes) | [Hugging Face, same fixed revision](https://huggingface.co/zisisnotzis/ydkgen/blob/814d6385b55ee0cf29c1d71be60b33609e12f738/model0.pth) | `d3882a056eae9c0b10fdf6a2c62c4c240cb86d1bdb7b9caf618016949711048d` |
| `cards.delta.cdb` (1,527,808 bytes) | [ProjectIgnis/DeltaBagooska, fixed commit](https://github.com/ProjectIgnis/DeltaBagooska/blob/f606b7a4330434aacc80bbee88afc4919fff1c79/cards.delta.cdb) | `1b54770006717a3094cf5ab05af731d9e31ec2fbec512a9ed283e7cb6e155ad0` |
| `0TCG.lflist.conf` (8,995 bytes) | [ProjectIgnis/LFLists, fixed commit](https://github.com/ProjectIgnis/LFLists/blob/038204fb665fd4b34b8c5cd4f0e9c1bd53831b16/0TCG.lflist.conf) | `24a78cae14a067b41b1aa669011ae725e4a7c0bacfbcdf6aba5bf9dfcced128c` |
| `expansions/cards.cdb` | existing EDOPro 41.0.2 Linux portable installation used in the test | `c49a077285e1d999f32056cb65303b75e311e859b4486c48f41772a193069225` |

## What this verifies—and what it does not

The original code is a PyTorch causal transformer that scores cards from deck context. The new entry uses the historical model in scratch on CPU: Mode 0 ranks eligible cards, while hard constraints enforce Main/Extra allocation, TCG scope, same-name copy limits and the selected banlist. A separate reader checks the actual YDK against the base database plus Delta overlay and rules. This is one supported first-use path, not all formats, models, cards, hosts or decks.

The root `train.py` and `eval.py` are **historical**, not Quick Start commands. The fixed source tree does not carry a training corpus, a pinned training environment or a matching training-era metadata snapshot. The old search produced an out-of-bounds 19 Main / 36 Extra result after compatibility fixes; a deck being readable by EDOPro did not make it legal. No training reproducibility, model-over-baseline, strategy, or duel claim is made here.

Source code: [AGPL-3.0](LICENSE). Third-party data and EDOPro are not distributed here and are not covered by this project's source license. For experiments or fixes, see the [local test](first_use/test_tcg_4763.py) and [open an issue](https://github.com/ZisIsNotZis/ydkgen/issues). Do not attach weights, other third-party files, deck files, or private environment logs.
