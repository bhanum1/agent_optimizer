# Held-out results

## PaRoutes n=5 v2, 1000 targets, seed 0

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


## PubChem, 93,509 targets, seed 0

A harder and much larger panel: 96,494 single-component targets built from a
105,000-compound PubChem export (`prepare_pubchem.py`; export sha256
d90ed3bb..., panel sha256 46012931...), unfiltered by synthetic accessibility,
1-485 heavy atoms, median 24. Same budget as above: 100 MCTS iterations,
600 s per-target cap, max 6 reaction steps. Panel split into 97 shards, one
node each.

| arm | solved | % | mean F_score | mean search (s) |
|---|---|---|---|---|
| edison  | 52,602 | 56.25 | 0.9380 | 20.42 |
| ours    | 51,988 | 55.60 | 0.8975 | 37.02 |
| default | 36,451 | 38.98 | 0.8290 |  9.56 |

Scored on the 93,509 targets (94 shards) that all three arms completed.
Three shards are excluded: case-082 failed in every arm, and edison also lost
case-017 (OUT_OF_MEMORY) and case-086 (CANCELLED). The exclusion is applied to
all arms alike, so the comparison is like-for-like; per-arm completed counts
agree exactly at 93,509.

**No paired statistics.** The per-target McNemar pass over ~280,000 JSON
records was never completed; repeated attempts died with the SSH connection.
The margins above are unpaired aggregates only.

Both rescorers again beat default decisively (+16.6 and +17.3 coverage points).
Edison leads ours by 0.65 points of coverage and 0.041 of mean F_score, the
same direction as the PaRoutes result, where the gap was +1.1 points and did
not reach significance at n=1000 (p = 0.108). The direction holding at 93x the
sample size is consistent with that p-value having been an underpowered test of
a real difference rather than noise around a tie, but without the paired test
that remains an inference, not a measurement.

Both arms implement the identical interface -- `rescore(actions, priors,
molecules)`, same harness, same information -- so this compares two points in
one policy class, not two classes. Ours came from a 100-candidate campaign and
edison's from a much larger search, which is the simplest explanation of the
gap.

Absolute coverage is far below PaRoutes (56% vs 85%), as expected for an
unfiltered panel.

arms: same programs as above (ours sha256 fed2fa30..., edison sha256
b53071e7...). The default arm here runs an explicit identity rescorer rather
than omitting `--rescorer`, because the evaluator requires a `program.py`; the
priors are unchanged but the code path is not literally the one used above.
