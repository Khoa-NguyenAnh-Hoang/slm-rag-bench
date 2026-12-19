# slm-rag-bench — course paper (Springer LNCS)

LaTeX source of the course paper: the benchmark run as a pilot, six cells
(three generator models × two pipelines) at n=30 on free Colab T4 GPUs.

The thesis paper in `paper/` reports the same grid at n=300 and has the same
section structure.

## Structure

```text
course_paper/
├── main.tex                  % Entry point (Overleaf: upload this directory)
├── llncs.cls                 % Springer LNCS class
├── splncs04.bst              % BibTeX style
├── sections/                 % 00_abstract.tex to 08_conclusion.tex, references.bib
├── tables/                   % tab_scorecard, tab_paired, tab_human, tab_crag_validity, ...
└── figures/                  % pareto_latency.png, pareto_cost.png
```

## Where the numbers come from

Every table and figure traces to a committed file.

| In the paper | Committed source | Recompute with |
|---|---|---|
| Scorecard, paired tests | `results/pilot_n30/<cell_id>/scorecard.json` | `uv run python -m analysis.scorecard --results results/pilot_n30 --out results/pilot_n30/scorecard_summary.md` |
| Two Pareto figures | `results/pilot_n30/<cell_id>/scorecard.json` | `uv run --with matplotlib python -m tools.plot_pareto --results results/pilot_n30 --out-dir course_paper/figures` |
| Human-label agreement | `results/pilot_n30/labels_export.csv` | `uv run python -m src.monitor.labels score results/pilot_n30/labels_export.csv` |

`matplotlib` is not in `uv.lock`. `--with` supplies it for that one command.

## Compile (Overleaf)

1. Upload the whole `course_paper/` directory to Overleaf.
2. Compiler: pdfLaTeX, then BibTeX, then pdfLaTeX twice.

The owner's machine has no LaTeX. Check an edit by construction: every `\cite` key must
exist in `sections/references.bib`, every `\ref` must have a `\label`, and braces must
balance.

Every number in the paper must match a committed file.
