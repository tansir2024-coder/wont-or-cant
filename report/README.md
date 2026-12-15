# Preliminary results report

[Read the six-page report](好好睡觉-WontOrCant.pdf) · [LaTeX entry point](main.tex) · [Locked runs](../results/final_v1/) · [Prior review](../docs/reviews/paper-7d77d63.md)

This English course report keeps the title and author order of the [long paper](../paper/main.pdf). Pages 1–5 cover the research question, related work, experimental design and results. Page 6 covers limitations, proposed experiments and references.

## Build

In Overleaf, upload the contents of this directory and choose `main.tex`. Use XeLaTeX and BibTeX. The five figures are vector drawings in TikZ. For a local build with Tectonic, run the following from this directory.

~~~sh
mkdir -p build
tectonic -X compile --untrusted --keep-logs --outdir build main.tex
cp build/main.pdf '好好睡觉-WontOrCant.pdf'
~~~

The [official NeurIPS 2026 template](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) supplies `neurips_2026.sty`. The `preprint` option displays all five authors. The course filename uses the team name and a compact title.

## Evidence for the report

Results use `results/final_v1/` at commit [684be67](https://github.com/tansir2024-coder/wont-or-cant/tree/684be677c9a7565896542c419d1e38aa7f6c027e/results/final_v1). The paths below are relative to that directory. Each Qwen3-4B mean uses seeds 17, 23 and 42. Deterministic prompts are reported once. The Qwen2.5-3B comparison uses seed 17 only.

| Item | Source and calculation |
| --- | --- |
| Figure 1 | Family 386, delayed delivery, AL and BL rows of `s17/updates.csv`. The shared two-step path and two third actions come from the simulator with seed 17. |
| Figure 2 | In scene 386, follow the AL agent across the three cart schedules. At each prefix, add the two A-state probabilities from the seed-17 simulator. The final delayed value also appears in `s17/updates.csv`. |
| Table 1 | `s{17,23,42}/summary.csv` and `fewshot4_s17/summary.csv`. Average unrounded metrics over runs. Use sample standard deviation for D. The diagnostic subset and slot results use `s17/q1_summary.csv` and `s17/position_bias.csv`. |
| Figure 3 | For each budget, use the three `summary.csv` files for the IS and RS means. The right panel uses the D rows of each `s*/paired.csv` at 800k. Each interval resamples the 120 families within one run. |
| Figure 4 | For each observer and true state, average `p2_pref_A` and `p3_pref_A` across the three runs in `s{17,23,42}/by_state.csv`. The reference row uses the corresponding q values. |
| Table 2 | Average `delta_p_pref_A` by policy and true state from the three standard `flip_summary.csv` files. The reference uses `delta_q_pref_A`. |
| Figure 5 | Example shortest paths from the starting position in standard family 386 and obstacle family 506. Bars subtract the uniform error for each split from the unrounded mean error of IS, RS and Multi. |
| Table 3 | Use the standard, `ood_rewrite` and `ood_terrain` summaries under the same three seed directories. Compute uniform error by assigning 0.25 to every state and averaging squared distances to `q_ref` within families and then across families. |
| Replication and assistance | `qwen25_3b_s17/{summary,paired}.csv`, the three standard `failures.csv` files, `multiseed_paired.csv` and [controller costs](../configs/controller_v1.yaml). |

The [data manifest](../results/final_v1/data_manifest.json) and [simulator configuration](../configs/sim_v1.yaml) identify the dataset. The uniform baseline, counts of shared optimal first moves and overlap of visible prefixes follow the reconstruction documented in the [review](../docs/reviews/paper-7d77d63.md). All locked runs are retained. The proposed follow-up tests have not been run.
