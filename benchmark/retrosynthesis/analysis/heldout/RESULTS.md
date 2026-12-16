# Held-out results: PaRoutes n=5 v2, 1000 targets, seed 0

Budget: 100 MCTS iterations, 600 s per-target cap, max 6 reaction steps.
This is the *training* budget (edison.txt:272), not the 600 s wall-clock
sweep Edison used for its published generalization numbers.

| arm | solved | % | mean F_score | mean search (s) | total search (s) |
|---|---|---|---|---|---|
| edison-p3 | 851 | 85.1 | 1.0025 | 10.41 | 10,412 |
| ours      | 840 | 84.0 | 0.9684 | 22.76 | 22,758 |
| default   | 621 | 62.1 | 0.9096 |  6.14 |  6,139 |

Paired over identical targets (McNemar, exact two-sided):

| comparison | wins | losses | net | p |
|---|---|---|---|---|
| ours vs default      | 221 | 2  | +219 | 3.7e-63 |
| edison-p3 vs default | 230 | 0  | +230 | 1.2e-69 |
| edison-p3 vs ours    | 25  | 14 | +11  | 0.108 |

On the 619 targets all three solve: ours 16.74 s, edison-p3 6.85 s,
default 5.41 s.

Both optimized rescorers beat default decisively (~22-23 coverage points).
The gap between edison-p3 and ours is not significant in coverage
(p = 0.11); it is real in route quality (F_score rewards shorter routes)
and in speed (edison-p3 is 2.4x faster than ours on commonly solved
targets).

Edison's published 91% is at a 600 s unlimited-iteration budget against
their 82% default, a different and much larger operating point than this.

arms:
- ours      reference/ours_best.py, sha256 fed2fa30...
- edison-p3 reference/edison_phase3.py, sha256 b53071e7...
- default   identity rescorer (no reranking)
