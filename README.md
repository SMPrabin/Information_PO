# Riemannian Security Analysis of Proof-of-Stake Consensus

Manuscript, simulations, real-network datasets and revision tooling.

## The manuscript

| File | What it is |
| --- | --- |
| `POSResearch.docx` | the revised manuscript, 9 sections, 14 figures, 5 tables |
| `POSResearch_BACKUP_original.docx` | the manuscript exactly as it was before this revision, untouched |
| `output/POSResearch.pdf` | PDF render of the revised manuscript |
| `Research.pdf` | the earlier version of the paper the simulations were built from |
| `output/IEEE_manuscript.tex` | LaTeX version of the manuscript |
| `refrence.tex` | bibliography source |

## Scripts, in the order they run

```sh
python3 build_real_datasets.py       # raw chain downloads -> data/real/*.csv
python3 real_data_validation.py      # real-network metrics, ablation, figures 14-17
python3 render_equations.py          # redraws equations that used decorative capitals
python3 apply_paper_edits.py         # backup docx -> revised POSResearch.docx
python3 verify_revisions.py          # asserts every reviewer item, 40 checks
python3 build_reference_workbooks.py # the formula and symbol spreadsheets
```

`render_equations.py` must run before `apply_paper_edits.py`, which swaps its
output into the document.

`simulation_pt1.py` and `simulation_pt2.py` are the original synthetic
simulations that produced figures 1 to 13 and `output/csv/01_*.csv` through
`13_*.csv`. They are unchanged by this revision and do not need re-running:
`real_data_validation.py` and `apply_paper_edits.py` read the recorded CSVs, so
every number quoted in the paper is tied to a stored run rather than to a fresh
one.

`apply_paper_edits.py` always reads `POSResearch_BACKUP_original.docx` and
writes `POSResearch.docx`, so it is safe to run repeatedly and edits never
compound.

## Environment

Needs **Python 3.13 or 3.11**, with `numpy`, `scipy`, `matplotlib` and
`python-docx`.

Do not use Python 3.14 on this machine. Homebrew's 3.14 build has a
`pyexpat` / `libexpat` symbol mismatch that makes `import matplotlib.pyplot`
fail, which breaks every plotting script. The `.venv` that used to sit in this
folder was built against 3.14 on a different machine and could not run; it has
been removed.

```sh
python3.13 -m venv .venv
./.venv/bin/pip install numpy scipy matplotlib python-docx
./.venv/bin/python real_data_validation.py
```

`simulation_pt1.py` additionally needs `python-ternary` for the simplex
heatmaps.

## Notation

The equations in this document are flat images, not Word math objects, so a
symbol inside one can only be changed by rendering the equation again. Script
and double-struck capitals have been replaced by plain ones throughout, in the
running text and in fourteen redrawn images:

| was | now | meaning |
| --- | --- | --- |
| script M | M | geodesic risk |
| script L | L | governance loss |
| script S | S | probability simplex, written with a subscript |
| double-struck S | S | unit sphere, written with a superscript |
| double-struck R | R | Euclidean space |
| double-struck E | E | expectation |
| script C | C | BFT danger region |

Greek is untouched: theta, tau, phi and the rest are ordinary notation rather
than ornament. The one distinction worth noticing is that the simplex and the
sphere are now both a plain S, told apart by whether the dimension sits as a
subscript or a superscript.

`output/Formulas_Reference.xlsx` and `output/Symbols_Reference.xlsx` list every
formula and every symbol with what it does and why it is written that way.

## Real datasets

`data/real/` holds the live Ethereum and Solana stake distributions, with fetch
commands, capture metadata and the two caveats that bound every real-network
figure documented in `data/real/PROVENANCE.md`.

**These snapshots cannot be re-downloaded.** A public beacon node serves only
recent states, and Solana's `getVoteAccounts` answers for the current epoch
only, so the Ethereum registry at head slot 14,878,364 and the Solana set at
epoch 1,009 exist nowhere else. The raw downloads themselves, about 1 GB of
JSON, are not kept, but everything derived from them is, and
`build_real_datasets.py` detects their absence and rebuilds from
`data/real/eth_validator_registry.csv.gz` instead.

If the folder needs to be smaller, `eth_entity_head.csv` and
`eth_entity_panel.csv.gz` are derived files, about 58 MB together, and
`build_real_datasets.py` regenerates both from the registry in roughly 25
seconds. Do not delete the registry itself or the two Solana tables.

## Outputs

`output/` holds every figure as PNG, `output/csv/` the numeric results behind
them, `output/real_data_report.txt` the full real-network and ablation report,
and `output/comparison_report.txt` and `simulation_results.txt` the reports from
the original synthetic runs.

Figures 1 to 13 come from the synthetic simulations. Figures 14 to 17 are new:
the architecture diagram, the cross-sectional live-network comparison, the
Ethereum longitudinal reconstruction and the component ablation. They appear in
the manuscript as Fig. 3, Fig. 12, Fig. 13 and Fig. 14.
