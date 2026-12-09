# Paper to-do (updated 2026-12-07, after the SI fill-in)

## Done 2026-12-07
- SI 2GI section renamed "Unique-Duplicate Transition Point" (label `sec:2gi_si` kept). It now has: construction,
  discrete q_in / q_out (the reversed integral limits are gone), `eq:q2gi`, `eq:mu_q2gi`, corrected
  Algorithms S7/S8 (cell 20 + w, 2250 copies, 10^4 steps, tight PDR target 2, LJ units), and results: the ADV
  size-2 q_in/q_out chart plus the per-size charts for all three GDs, with discussion from the commented main text.
- SI LJ38 section ("LJ38 Cluster Recovery"): motivation, method steps, `eq:q_lj38`, tolerance-ceiling table,
  discussion (checked against confusion.csv: only 2 FP in 48000 queries).
- SI "Large-Scale Timings and MH-hybrid": how MH-hybrid works (from deduplicate_lib's CLAUDE.md), benchmark set-up,
  caption, results. SI figure label is now `fig:big_hash_si` (no clash with main's `fig:big_hash`).
- SI NTPP and PDR algorithms written out (from the main text, SI text and code); the PDR rattle method was moved out
  of its comment.
- SI MH algorithm (S3) rewritten: scale factors |N(0,1)|, consistent indices, erf acceptance threshold.
- SI global descriptor settings section (`sec:gd_settings`) with a lengths table; ADV "Return" step completed;
  literature-table intro sentence written.
- main.tex: references fixed (sec:timings, gd_settings) and added (eq:q2gi, eq:q_lj38, sec:pdr, sec:ntpp,
  sec:big_hash); about 25 spelling fixes. No other text changed.

## Done 2026-12-07 (second round)
- MBTR / GlobalSOAP code moved into the repo (`common/dscribe_descriptors.py`, bit-identical output); ReadySetGO
  dependency removed; tests pass. SI `sec:gd_settings` now gives the actual MBTR / GlobalSOAP parameters.
- main.tex: lombardi -> `lombardi_ezga_2026, lombardi_ezga_2027`; `ape_paper_if_done` removed; "using PDR" removed
  from the LJ38 paragraph; timings caption 250 -> 200 structure steps.
- SI: LJ38 placeholder figures deleted; "(2250 in this work)" removed from the 2GI algorithm.

## Needs input from Julian
- [ ] **Citations:** the PDR inspiration
  (`cedrics_paper` / `TODO`), the source of the 100 LJ38 minima (TODO comment in SI).
- [ ] **Convergence section:** unfinished sentence "However, we find that for a large vector of" (you will fix).
- [ ] Main LJ38 caption still says "using the ADV GD" but the figure shows all three GDs.

## Still open (main text, yours to edit)
- [ ] Section title "Benchmarks but Short"; "in terms of these goals" (goals list commented out); O(0) (l.123).
- [ ] Methane: "just over 100 minutes" vs the Conclusions' "under an hour"; Conclusions say *memory* becomes logarithmic
  (the text says *time*).
- [ ] Methane graph "Author note" paragraph: keep or cut (its figure uses an absolute path).
- [ ] JCTC extras: Acknowledgments, Supporting Information paragraph, data/code availability, TOC graphic.

## Still open (SI)
- [ ] The literature table is too tall for page 1 (overfull, was there before).
- [ ] Methane / C-VII extras (DM estimate derivation, tol = 0.19 sweep, C-VII tolerances), optional.
