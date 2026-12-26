# ternary-flip-walk

A small, dependency-light flip-graph search for matrix multiplication schemes whose coefficients are all -1, 0 or 1.
One Rust file, about 4 million tries a second on one laptop core.

The walk that produced a **716-multiplication** scheme for 9×11×11 over `{-1, 0, 1}`, 5 below the 721 listed in
[the public catalogue](https://github.com/dronperminov/FastMatrixMultiplication) at the time
([submitted in issue 41](https://github.com/dronperminov/FastMatrixMultiplication/issues/41), not yet reviewed;
[the scheme](https://nullcline.taiwancapex.com/entry/22)). This repository is a clean rewrite of that walk, written after
the fact from the method in the issue; it reproduces the run up to 717 (see below).

## Moves

- **Flip** (Kauers and Moosbauer, arXiv:2212.01175): two products that share a factor up to sign are rewritten as two
  others with the same sum.
- **Reduction**: two products that share two factors up to sign merge into one, or cancel.
- **Plus step** (Arai, Ichikawa and Hukushima, arXiv:2312.16960): after `--plus-after` tries without a lower rank, two
  products become three, so the walk can leave a dead end; never more than `--max-above` above the best rank.

Every new best is multiplied out against the exact tensor before it is written; a wrong scheme stops the program.

## Use

```sh
cargo build --release
B=target/release/ternary-flip-walk
$B schoolbook 4x4x4 --out start.json            # or start from a catalogue file
$B project --in 9x11x12_m756_ZT.json --col 6 --out start.json   # delete one column of B and C
$B walk --in start.json --out best.json --plus-after 5000 --seconds 600 --seed 1
$B check best.json
```

Files use the catalogue's JSON format: `n`, `m`, `u[r][i*b+k]`, `v[r][k*c+j]`, `w[r][j*a+i]` (`w` encodes C transposed).
Factors of up to 256 coefficients.

## Reproducing the 9×11×11 run

Start: the catalogue's `schemes/known/ganador1/9x11x12_m756_ZT.json` (MIT, Copyright (c) 2025 Andrew Perminov),
column 6 deleted, which leaves 744 products. Two processes, 600 s each, `--plus-after 5000`, seeds 1 and 2,
measured on 2026-12-26:

| Seed | Best | Time to best |
|---:|---:|---:|
| 1 | 717 | 504 s |
| 2 | 718 | 202 s |

Both schemes were also accepted by an independent checker
([Nullcline's `verify.mjs`](https://github.com/taiwancapex/nullcline/blob/main/causes/fmm/verify.mjs)). The original run
reached 716 by continuing from 717; the number of tries before a plus step mattered most (3–4 million: stuck at 721–733;
5,000–20,000: 717, then 716).

## Limits

- From the schoolbook scheme it finds Strassen's 7 for 2×2×2 but stopped at 24 for 3×3×3 in tests of 20 s, against the
  known 23: it is tuned for large formats that start near a good scheme, not for small ones from scratch.
- No addition-count reduction; rank only.

## Tests

`cargo test --release`: 2×2×2 reaches 7 from the schoolbook scheme, a changed coefficient fails the check, projection keeps
a correct scheme.

MIT License. Open problems where answers like these are checked: [Nullcline](https://nullcline.taiwancapex.com/fmm).
