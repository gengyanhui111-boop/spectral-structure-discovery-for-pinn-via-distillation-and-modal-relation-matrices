# Figure workspace (SpeRM manuscript)

Three data figures are derived from the authoritative result JSON files; tables remain the primary numerical record.

| ID | Question | Source data | Export basename |
|---|---|---|---|
| FIG-0001 | Does the structural constraint improve symmetry and held-out error? | `Data/FIG-0001_结构约束主结果/data/fig1_data.csv` (4 cases × 5 seeds) | `fig1_structure_effect` |
| FIG-0002 | Is distillation necessary under an equal-width/equal-budget control? | `Data/FIG-0002_蒸馏消融/data/fig2_data.csv` (4 cases × 5 seeds) | `fig2_distillation_ablation` |
| FIG-0003 | Is the Darcy result robust across SEM polynomial degree? | `Data/FIG-0003_SEM分辨率收敛/data/fig3_data.csv` (4 levels × 3 seeds) | `fig3_sem_resolution` |

Reproduce source tables with `Data/prepare_source_data.py`, then each `Data/FIG-*/code/plot.py`. Exports include PDF, SVG, PNG and a grayscale PNG preview in each `exports/` directory. `project-style.json` fixes group colors across all three figures. `finalize_qa.py` binds file hashes and records executor visual inspection.

The light-chart export helper completed PDF/SVG/PNG generation but its final binding step requires PyMuPDF, which is unavailable in this environment. QA was completed with an equivalent recorded check (one-page PDF via pypdf, PDF raster via macOS `sips`, SHA-256 of exports and sources, and direct inspection of every PNG and PDF render); QA notes state this explicitly.

No figure displays a statistic not present in the source data. Points are individual seeds; short marks are seed means. Structured students' zero symmetry residuals remain zero in the data and are plotted at zero.
