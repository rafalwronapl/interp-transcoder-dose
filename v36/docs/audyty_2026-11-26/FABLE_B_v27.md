# FABLE_B_v27 — independent review of papers/B_v22_20261125/main_v27.tex (2026-11-26)

STATUS: COMPLETE.

Reviewer: Claude Fable 5.2, fresh context. No models run, paper not edited, no agents spawned.
Recomputation: own script (no lab imports; own rel-RMS, Wilson, block bootstrap B=3000 with own seed, model-cluster bootstrap 9999)
reading analysis/B_wide2_20261125/{units,units_close,result.json,PLAN.json,PREREG.md,PROGNOZY.json} and
analysis/B_native_cmp_20261125/{units,result.json,PREREG.md,PROGNOZY.json,cmp.py}. Web: 9 searches (limit 10).

Verdict in one line: numbers are correct (0 discrepancies), 0 BLOCKER, 7 HIGH (all wording/framing, fixable without new runs), 6 MEDIUM, 6 LOW.

## 1. Task A — recomputation (all headline numbers reproduce)

B-WIDE2, 17 testable of 26 planned (8 pairs without a responding layer + Qwen3 L24 sva, median |dy| 0.451 on TEST):
- Taylor<TC at c=.05: 17/17 (Wilson 81.6-100).
- TC<Taylor at c=1: 14/17 (59.0-93.8); outside Llama 10/10; Llama 4/7. Model-cluster 65.4-100.
- R 12/17 (46.9-86.7), cluster 50-100; outside Llama 9/10 (59.6-98.2); Llama 3/7.
- UT 12/17 (46.9-86.7), cluster 57.1-92.3. U 16/17 (73.0-99.0). P 7/17 (21.6-64.0).
- ridge<TC at c=1: 9/17 point-wise (31.0-73.8); interval of TC-ridge entirely above zero in 6/17 (17.3-58.7).
- All 17 rows of Table tab:bwide2 match to 3 decimals; R/UT flags match; 0 mismatches with result.json.
- Llama closure: R 4/4, TC<Taylor 4/4; TC error at c=.05 old->new .681->.789, .442->.512, .343->.386, .565->.563 (rose in 3/4).
- Forecasts: all seven percentages inside their 80% intervals, N=26 outside [20,24]; verdict forecasts as stated in the paper.
- In the data but not in the paper: TC<zero at c=1 in 15/17 (TC worse than zero change at Llama L11 sva 1.194 and L15 pronoun 1.783);
  TC<Taylor by dose .05/.1/.25/.5/1/2 = 0/0/1/7/14/16 of 17; primary-only cells: full 11/12, R 9/12, UT 9/12.

B-NATCMP (6 cells, c=1): every entry of Table tab:natcmp matches. IG4<TC 6/6 and IG8<TC 6/6 (all intervals below zero);
HVP2<TC 1/6, significantly worse in 5/6; IG4<ridge at c=1 6/6; IG4<TC at c=2 6/6.
TC/IG4 error ratio per cell: 25, 28, 47, 57, 73, 449. HVP2 at c=2: 3.12 and 2.49 in two cells, .48-.66 in the other four.
Wall-clock medians over 36 unit timings: native .079, Taylor .236, HVP2 .720, IG4 1.023, TC 1.817, IG8 2.011 s.
Per-cell IG4/TC time ratio: 1.25 (270M), 4.1 (Gemma-3-1B), 5.9 (Gemma-2-2B), 0.22 (Qwen capital), 0.21 (Qwen ioi), 0.70 (Llama).

Checked and fine: B-WIDE2 is called a replication on neighbouring layers of the same records, not pooled, effective n near 5
(abstract, Sec. sec:bwide2rep, evidence map, Discussion). Missed forecasts are reported (R, ridge, H-R, H-UT, N, TC error at c=.05,
weak link, HVP2 p=.55). Formal verdicts are in footnotes and match result.json. Results are committed (e616aab) after the freeze tags
(freeze/B_wide2/20261125, freeze/B_natcmp/20261125).

## 2. Issues

### HIGH

A1 HIGH — stale sentence contradicts the new section.
Location: main_v27.tex, Related work (l.56): "HVP is a natural extra comparator we did not run."
Evidence: HVP2 was run (Sec. sec:natcmp; result.json H3, 1/6).
Fix: "A second-order (HVP) term is compared in Sec. sec:natcmp; on six selected cells it beats the transcoder at c=1 in one."

A2 HIGH — "layer-dependent within Llama" is the wrong description.
Location: abstract ("only 4/7 fresh Llama layers"); bwide2_natcmp_v27.tex Result bullet 2 ("the large-dose side is thus layer-dependent within Llama"); Discussion ("3 of 7 fresh layers favour ridge or Taylor").
Evidence: the 7 units are layer x readout cells on 3 layers (L11, L12, L15). At L11 the outcome differs by readout: capital TC .160 vs Taylor .781 (TC wins), pronoun .335 vs .315 and sva 1.194 vs .869 (TC loses). Capital wins at every Llama layer (L11, L12, old L10); pronoun loses at L11 and L15 but won at old L14.
Fix: "fresh Llama layer-cells (layers L11, L12, L15)" instead of "fresh Llama layers"; "cell-dependent within Llama: it varies with readout at the same layer (at L11 TC wins for capital and loses for pronoun and SVA)" instead of "layer-dependent within Llama".

A3 HIGH — B-WIDE2 design omits that all Llama cells use a different intervention operator.
Location: bwide2_natcmp_v27.tex, Design paragraph ("same five models, four readouts, predictors, doses, gates and FIT/TEST records as B-WIDE").
Evidence: PREREG sec. 3 and bwide2.py (class Site3R): all 7 fresh Llama cells interpolate the residual before RMSNorm, r_c = r + c(r_d - r), not the MLP input as in B-WIDE and the other families; Taylor, ridge and the TC input differ even at c=1. All three large-dose failures are Llama cells. The paper mentions the operator only for the 4 closure cells.
Fix: add to Design: "For Llama-3.2-1B all B-WIDE2 cells use the pre-norm operator of Sec. sec:bwide (interpolation of the residual before RMSNorm). It differs from the B-WIDE operator at every c outside {0,1} and changes Taylor, ridge and the transcoder input also at c=1. The closure on the four old Llama cells with the same operator (R in 4/4) argues against the operator as the cause of the three Llama failures, but layer and operator are not separated at the fresh layers."

A4 HIGH — "comparable measured cost (median 1.0 s against 1.8 s)".
Location: abstract; Cost paragraph; intro last sentence ("at comparable cost"); Discussion l.202 ("more accurate at comparable cost").
Evidence: the pooled medians are medians of a bimodal set. TC takes .20-.79 s in the three Gemma cells and 2.9-4.7 s in Qwen/Llama, so 1.82 s is the midpoint between the two groups and describes no cell. Per cell IG4/TC time = 1.25, 4.1, 5.9 (Gemma: IG4 slower, up to 6x) and 0.22, 0.21, 0.70 (Qwen, Llama: IG4 faster). cmp.py: 3 repetitions for native/Taylor/TC, 1 for IG/HVP, 4 threads, one CPU.
Fix: drop the pooled medians from the abstract. Write "at a measured cost between about one fifth and six times that of the transcoder (cheaper in 3/6 cells, costlier in the three Gemma cells)". Replace "at comparable cost" elsewhere by "with no consistent cost disadvantage".

A5 HIGH — title and abstract present IG as a finding of the same kind as the dose ranking.
Location: title ("Transcoders Beat First-Order Taylor Only at Large Doses, Integrated Jacobians Beat Both"); abstract.
Evidence: IG_k is a k-point quadrature of the exact native change, which costs one MLP pass (0.08 s) and has zero error by definition; PREREG B-NATCMP sec. 1 says so, the paper says so only inside Sec. sec:natcmp. Separately, "only at large doses" overstates the large-dose side: TC loses at c=1 in 1/12 and 3/17 cells, and at c=.5 wins in only 7/12 and 7/17.
Fix: title e.g. "The Ranking of a Transcoder and First-Order Linearization as Predictors of an Intervention's Effect Reverses with Dose". In the abstract, after the IG sentence add: "This is expected: the integrated Jacobian is a quadrature of the exact native change, which itself costs one MLP pass."

A6 HIGH — "pays off when the model function is unavailable" is not tested and is close to an empty regime in this design.
Location: abstract ("it pays off when the model function is unavailable or when a decomposition into features ... is the goal"); What this changes ("where TC is the only option we tested"); Discussion ("applies only when f or its Jacobian is unavailable").
Evidence: no experiment runs without f. Every prediction in the paper is propagated through the exact native suffix, which requires the whole model, so "no f, but the suffix" is not instantiated. Ridge and zero change also need no f at prediction time (cost table in cmp.py: ridge = 1 matmul + 128 native FIT changes).
Fix: "We find no accuracy reason and no consistent cost reason to use the transcoder as a predictor of the readout change when the MLP can be evaluated. Its remaining rationale is the decomposition of the effect into features, which we do not test." Delete "pays off" and "the only option we tested".

B1 HIGH (novelty/attribution, see Task B) — integrated gradients and the prior IG-versus-HVP comparison are not credited.
Location: Related work, Zhang and Wang paragraph; Sec. sec:natcmp; references.bib (no IG entry at all).
Evidence: Zhang and Wang (arXiv 2606.09899, already cited as zhangwang2026) compare their HVP correction with Integrated Gradients as predictors of patching effects and report that a multi-step HVP variant matches or exceeds IG at lower compute. Hanna et al. 2024 (arXiv 2403.17806, EAP-IG) and Marks et al. 2024 (cited only for error nodes; they use a 10-step IG approximation of intervention effects because it is more accurate than the first-order one) establish that few-step IG approximates activation-patching effects better than first-order attribution. v27 reports the opposite ordering (IG4 far ahead of HVP2) without saying why the settings differ.
Fix: add Sundararajan et al. 2017 and Hanna et al. 2024 to references.bib and this text to Related work: "That a few-step integrated gradient approximates a finite patch better than the first-order term is known (Sundararajan et al.; Hanna et al.; Marks et al. use ten steps), and Zhang and Wang compare their HVP correction with integrated gradients, reporting equal or better accuracy at lower compute. Our comparison differs in object: we integrate the Jacobian of one MLP along the edit and keep the exact suffix, so the quadrature converges to the exact branch change, and our HVP2 is a single second-order step in the MLP input, not their multi-step downstream correction. We do not claim that integrated gradients beat second-order methods in general."

### MEDIUM

A7 MEDIUM — cell selection biases the HVP2 result; only the TC side is disclosed.
Location: Sec. sec:natcmp Design; abstract ("second-order Taylor beats TC in only 1/6").
Evidence: PREREG sec. 2: cells chosen for the strongest R, i.e. where first-order Taylor is worst at c=1 (Taylor .45-1.28). A second-order Taylor term is disadvantaged by the same selection. The IG result is unaffected (error .002-.012 in all six).
Fix: in Design add "the same selection disfavours HVP2, so 1/6 is not an estimate for other cells"; in the abstract write "on six cells selected for a strong ranking change".

A8 MEDIUM — internal contradiction on the Llama adapter.
Location: bwide_section_v27.tex, Llama paragraph ("tests whether the pattern survives, not how large the adapter bias was" ... "so the adapter had not inflated it"); bwide2 Forecast paragraph ("so the old adapter did not inflate small-dose TC error").
Evidence: the new operator changes the intervention itself at c=.05, as the same paragraph states.
Fix (both places): "so the closure gives no sign that the adapter inflated it; since the operator also changes the intervention at c=.05, this is not a measurement of the adapter bias."

A9 MEDIUM — preregistered sensitivity analyses are not reported.
Location: Sec. sec:bwide2rep Result.
Evidence: PREREG sec. 2 and 4 promise results without "extra" cells and separately for the pairs untestable in B-WIDE. result.json kryteria.tylko_primary: full 11/12, R 9/12 (46.8-91.1), UT 9/12. Two of the three Llama large-dose failures are "extra" cells with native signal barely above the gate (L11 sva median |dy| .57, L15 pronoun .51; gate .5).
Fix: add "Primary cells only: TC<Taylor at c=1 in 11/12, R 9/12, UT 9/12; two of the three Llama failures are extra cells with median |dy| .51 and .57, just above the gate." State whether the analysis on B-WIDE-untestable pairs was possible (all 8 such pairs appear to be untestable again) or give it.

A10 MEDIUM — TC versus zero change is dropped in the replication.
Location: Sec. sec:bwide2rep, full-patch bullet (B-WIDE reports TC<zero 12/12).
Evidence: recomputed 15/17 (Wilson 65.7-96.7). TC is worse than zero change at Llama L11 sva and L15 pronoun, and not separable from zero at L15 ioi (interval of TC-zero [-.58,+.02]).
Fix: add "TC < zero in 15/17 (88%, CI 66-97%); at Llama L11 SVA and L15 pronoun TC is worse than predicting no change."

A11 MEDIUM — Discussion l.202 repeats the cost claim as a recommendation ("with that access, integrated Jacobians are more accurate at comparable cost").
Evidence: as A4; and the exact native change is cheaper than IG, so with access no predictor is needed for the readout change.
Fix: "with that access the exact native change costs one MLP pass, and a four-point integrated Jacobian is already 25 to 450 times more accurate than the transcoder (Sec. sec:natcmp)."

B2 MEDIUM (novelty wording) — the intro novelty sentence was written for v26 and does not cover the new claim.
Location: intro, "In the literature we reviewed we found no measurement ..." and the added last sentence.
Fix: see suggested wording in Task B.

### LOW

A12 LOW — "five extra cells": PLAN.json has n_extra 6; five are testable. Fix: "six extra cells (five testable)".
A13 LOW — "one to two and a half orders of magnitude": ratios are 25x-449x. Fix: "25 to 450 times smaller".
A14 LOW — "At c=2 HVP2 diverges": error exceeds 2 in 2/6 cells (3.12, 2.49), .48-.66 in the other four. Fix: "At c=2 HVP2 error exceeds 2 in two cells (3.12 and 2.49)".
A15 LOW — forecast weak link "(Gemma-3 and Qwen IOI/SVA) proved untestable": PROGNOZY.json names IOI and SVA in Gemma-3 and IOI in Qwen; Qwen3 L20 SVA is testable and loses UT. Fix: "(IOI and SVA in Gemma-3, IOI in Qwen)".
A16 LOW — footnote calls RECENZJA_WYNIKOW_BWIDE2_BNATCMP.md an "independent recomputation"; it comes from the same model family as the run's author. This review reproduces it with separate code. Fix: cite both, or write "two recomputations from raw units, 0 discrepancies".
A17 LOW — the per-dose TC win counts that v26 had in the abstract (0/0/2/7/11/11) have a replication counterpart, 0/0/1/7/14/16 of 17. Adding it supports the dose claim directly and shows that at c=.5 the frozen rule's choice (TC) is the worse of the two in 10/17.

## 3. Task B — novelty of the narrowed thesis

Searches used: 9. Der et al. and Li were found only at abstract/snippet level; Huang 2609.14127 was not found by the search engine, so what the paper says about it is unverified here.

What prior work already covers:
- First-order attribution misestimates full patches, and few-step IG is a better approximation: Syed et al. 2023 (cited); Hanna et al. 2024, EAP-IG, arXiv 2403.17806 (not cited); Marks et al. 2024 (cited, but not for this). Integrated gradients itself: Sundararajan et al. 2017 (not cited).
- HVP versus IG as native predictors of patch effects, with compute cost: Zhang and Wang, arXiv 2606.09899 (cited). They report multi-step HVP matching or exceeding IG at lower compute. So "second-order and integrated-gradient native correctors, with cost" is not new as a comparison; only their comparison with a transcoder is.
- Scale sensitivity of replacement-model perturbation results: Ameisen et al. 2025, quoted in the paper already. Their validation is qualitative perturbation experiments; the search found no dose-resolved accuracy against a native linearization.
- Anthropic MOLT update (2025 bulk update): compares how MOLT/transcoder respond to input perturbations relative to the MLP (Jacobian-level, vector space). The search did not return the metric details; the paper's description is consistent with what was found.
- Der et al. 2606.28548 (turn-averaged SAEs, attribution graphs): no dose axis or IG-versus-transcoder comparison visible in the abstract.
- Li 2611.00606 ("decided at the margin"): finite ablations move downstream features across thresholds; fixed-support graph error .739 versus margin graph .121. This is prior art for "first-order graphs fail at finite interventions because of threshold switches", not for a Taylor-versus-transcoder dose ranking.

What the search did not find: any paper that (a) ranks a public transcoder against the native first-order linearization along a dose axis with an exact downstream pass, or (b) compares integrated Jacobians of the MLP with a transcoder as predictors of an intervention's readout effect. Absence in 9 searches is weak evidence; keep "in the literature we reviewed".

What the paper may still claim:
1. The dose-resolved reversal between native first-order Taylor and a public transcoder in a downstream readout, in two dependent matrices (12 and 17 testable cells, 5 models). This is the contribution.
2. That the transcoder's large-dose advantage is specific to the first-order comparator: a 4-point integrated Jacobian of the same MLP removes it in 6/6 selected cells. Present this as a control that bounds claim 1, not as a discovery about IG.
3. The negative for single-step second-order Taylor on those six cells, with the selection caveat.

What it should not claim: that IG beating a learned surrogate is new or surprising; that IG beats second-order methods in general (Zhang and Wang report the opposite for their multi-step variant in their setting); a cost ranking; usefulness of the transcoder in a no-access regime.

Suggested intro wording (replaces the last sentence of the first intro paragraph):
"A preregistered replication on neighbouring layers (Sec. sec:bwide2rep) repeats the reversal, and a control with native-access predictors (Sec. sec:natcmp) bounds it: the transcoder's large-dose advantage holds against the first-order term only. That few-step integrated gradients approximate finite patches better than first-order attribution is known [Sundararajan 2017; Hanna 2024; Marks 2024], and second-order and integrated-gradient correctors have been compared with each other [Zhang and Wang 2026]; in the literature we reviewed we found no comparison of either with a transcoder as a predictor of a dosed intervention's readout effect. As expected for a quadrature of the exact branch change, a four-point integrated Jacobian is 25 to 450 times more accurate than the transcoder at the full patch in all six cells we selected."

## 4. Verdict

VERDICT: ACCEPT AFTER REVISION (arXiv bar) — 0 BLOCKER, 7 HIGH (A1-A6, B1), 6 MEDIUM, 6 LOW. All numbers reproduce from raw units; every HIGH is a text change (title, abstract, design disclosure, cost wording, citations) and needs no new run. Not ready to post until A1-A6 and B1 are fixed and re-checked.

Sources (Task B):
- https://arxiv.org/abs/2606.28548
- https://arxiv.org/pdf/2611.00606
- https://arxiv.org/pdf/2606.09899
- https://arxiv.org/pdf/2403.17806
- https://transformer-circuits.pub/2025/bulk-update/index.html
- https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- https://arxiv.org/html/2406.11944v2

## Runda 2 (re-check of commit 9477a64982, 2026-11-26)

Checked the word-level diff a831910773..9477a64982 and the current tex/bib/log; no web searches, no new runs.

- A1, A2, A3, A4, A5, A6, B1: RESOLVED. Title changed; abstract, Design, Cost, What-this-changes, Related work, Discussion carry the proposed wording; sundararajan2017 and hanna2024 are in references.bib and cited; build log has 0 undefined/overfull; verify_v27_numbers.json all_found=true.
- A7, A9 (primary-only), A10, A11, A12-A17, B2: handled.
- New numbers in the text agree with my recomputation: TC<zero 15/17 (88%, CI 66-97%); primary-only 11/12, 9/12, 9/12; median |dy| .51 and .57; per-dose 0/0/1/7/14/16; IG4/TC time ratio 0.21-5.9 ("one fifth to six"); error ratio 25-449 ("25 to 450 times"); HVP2 at c=2 3.12 and 2.49.

Remaining (no BLOCKER, no HIGH):
- R2-1 MEDIUM — A8 fixed in only one of two places. bwide_section_v27.tex l.20 (Llama limitation) still reads "so the adapter had not inflated it"; that file was not touched by the commit. Fix: "so the closure gives no sign that the adapter inflated it; since the operator also changes the intervention at c=.05, this is not a measurement of the adapter's bias."
- R2-2 LOW — typo in the Cost paragraph: "for IG8; Per cell the IG4/TC ..." -> ". Per cell ...".
- R2-3 LOW — the abstract's first sentence still says the best method "depends on the dose and on access to the model", a leftover of the old title; suggest "depends on the dose".
- R2-4 LOW — A9 second half not addressed: PREREG sec. 2 promised a separate result for the pairs untestable in B-WIDE; add one clause saying whether any such pair became testable.

No new errors introduced by the fixes.

VERDICT (Runda 2): ACCEPT for arXiv after the one-line fix R2-1 — 0 BLOCKER, 0 HIGH, 1 MEDIUM, 3 LOW.
