# SI to-do

SI order (2026-12-02): S1 literature DDAs, S2 global descriptors (ADV), S3 DDAs step by step, S4 convergence of N
(MH vs Euclidean), S5 tuning the tolerances (NTPP, PDR, binary search, temperature), S6 2GI, S7 LJ38,
S8 large-scale timings.
Algorithms: S1 ADV, S2 DM, S3 MH, S4 NTPP, S5 PDR, S6 binary search, S7 2GI, S8 2GI LJ.

## Done 2026-12-02
- [x] Broken main.tex refs: `sec:gd_settings` -> Alg. S1 (ADV), `sec:2gi_metric` -> `sec:2gi_plots`,
  `sec:converging_mh` -> `sec:mh_convergence`, `sec:q2gi` label added to the main-text 2GI subsection.
- [x] "Hamming" -> Euclidean in main.tex. The first mention now points to `sec:mh_convergence`.
- [x] PDR is "perturbed dataset recovery" everywhere.
- [x] "Not rotationally equivariant" removed from the ADV paragraph.
- [x] NTPP example-plot self-reference -> main-text `fig:cvii-probe`.
- [x] LJ38: main figure caption is ADV only; placeholder figures `fig:lj38_globalsoap` / `fig:lj38_mbtr` in SI S7
  (referenced from main.tex). Confusion / bar captions no longer say "tolerance of 1.0".
- [x] Old 100K timings run (paragraph + `fig:timings_100k`) commented out.
- [x] Orphan EH equation `eq:log_member_conversion` commented out with the rest of its old EH section.

## Still to write
- [ ] **Add the GlobalSOAP and MBTR LJ38 plots** in place of the placeholder boxes in SI S7. The main-text image
  `structure_reclustering_q_lj38_tolerance_1.png` still has all three panels; it needs to be ADV only.
- [ ] **Algorithm S4 (NTPP) and S5 (PDR)** are placeholders ("Initialize / Perform ... / Return"). Write out the steps.
- [ ] **PDR text** describes only the inspiration and has undefined citations `cedrics_paper` / `TODO`. Our own
  method (rattle instead of MD, no local optimization) is only in a commented-out paragraph (SI.tex ~l.617,
  just before the LJ38 section).
- [ ] **MH-hybrid:** the only explanation is the main.tex paragraph (sec:timings). It isn't commented out anywhere
  in SI.tex, main.tex, old_main.tex or their git history. main.tex says "we ... discuss further how this was
  achieved", but the SI only has results. `fig:big_hash` caption is "to be filled" and the paragraph under it
  stops at "at the 20 million mark".
- [ ] **`sec:lit_ddas`:** main.tex promises a breakdown of how each paper was categorized; the SI has only
  "For each paper we observe". Five papers are commented out of the table.
- [ ] **Global descriptor settings:** refs now point to Alg. S1, which covers the ADV length only. The MBTR /
  GlobalSOAP settings and how they were cut to 128 dimensions (C-VII) are still not described anywhere.
- [ ] **Convergence of N:** "However, we find that for a large vector of" is unfinished, and "The model curve in the
  plots includes both ends exactly." needs context. main.tex footnote says Q_2-GI was used to choose N = 200,
  but the SI section uses the rank RMSE.
- [ ] **Algorithm S1 (ADV):** final step "Return" has no object. `fig:adv_schematic` is never referenced.
- [ ] **Algorithm S3 (MH):** the indices mix g_i and x_j. Acceptance "one standard deviation of h look-ups" should
  match the implementation (sigma acceptance threshold 1-4). State the distribution of the noise values n.
- [ ] **2GI equations:** the first integral in q_in runs from s_A + sigma_A down to s_A (reversed limits), and sigma_A(x)
  is written as a function of x. The notation alternates Q_2GI / Q_2-GI.
- [ ] **2GI results for MBTR and GlobalSOAP:** main.tex says all three GDs were run but shows only ADV.
- [ ] **main.tex l.316:** "As mentioned in section~\ref{sec:ddas} one can eventually run out of RAM": sec:ddas
  never mentions RAM.
- [ ] **Undefined citations in main.tex:** `bauer_systematic_2022c`, `ape_paper_if_done`.

## Worth adding
- [ ] Methane: the DM estimate (2.5 years, 444 TB) and the tolerance sweep behind tol = 0.19
  (`results/applications/methane/output/ADV/tolerance_probe_results_MultiHashing_perturbations_200.png`).
- [ ] Methane graph / Boltzmann walk settings (N = 200, tol = 1, min shared = 10, cap = 200, k = 5, kT = 0.025,
  alpha = 0.1), if that section stays.
- [ ] C-VII tuned tolerances per GD/DDA (`results/applications/c_vii/output/tolerances.csv`).
- [ ] SI title ("Soft Hashing Clustering For Chemical Physics") vs main title ("Soft Hashing").
