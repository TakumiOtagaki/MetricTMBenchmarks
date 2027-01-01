# MetricTMBenchmarks

[![Zenodo DOI for v0.1.0](https://zenodo.org/badge/DOI/10.5281/zenodo.25857186.svg)](https://doi.org/10.5281/zenodo.25857186)

Computational experiments for *MetricTM: Metric geometry and certified optimization of TM-score* by Takumi Otagaki, Sho Tsukiyama and Kengo Sato. For the user-facing API, see [MetricTM](https://github.com/TakumiOtagaki/MetricTM).

See [CITATION.cff](CITATION.cff) to cite this benchmark release. The benchmark scripts and the MetricTM package have independent version numbers.

## Check the manuscript counts

On Linux with [uv](https://docs.astral.sh/uv/), Bash, a C++17 compiler and Boost headers, run the following in a fresh checkout. The first sync installs the pinned Python dependencies. The checks need no structural database or network connection after installation.

```bash
git clone https://github.com/TakumiOtagaki/MetricTMBenchmarks.git
cd MetricTMBenchmarks
uv sync --locked --python 3.11
uv run --frozen bash scripts/check.sh
```

For just the numerical summary, run `uv run --frozen python scripts/audit.py`. It joins the stored decisions by target and model identifiers. The full check also runs the tests and generates nine PDFs in `figures/`. See [REPRODUCE.md](REPRODUCE.md) to recompute scores, run the verifier and measure timings from source coordinates. **Checking an archived decision and proving that decision again are separate operations.**

## Guide to the experiments

| Manuscript result | Evidence | What to check |
|---|---|---|
| Table 1, Figure 2, Tables S8–S9, Figure S6 | [Search](results/full42-bench/) and [independent verification](results/full42/) | 42 RNA targets, 481,992 pairs. Both reweighted Kabsch searches found all 27,052 qualifying pairs. Screening followed by reweighted Kabsch left 118,710 open. |
| Table 2, Table S2 | [Balanced subset](results/test42/), [comparators](results/comparators/), [remaining pairs](results/resolve42/) | 18,270 pairs, 982 qualifying. A shared cluster or a returned neighbour is a candidate for fixed-position comparison. |
| Table 3 | [Protein decisions and witnesses](results/extended_study/protein_replication/) | Four proteins, 45,904 prediction pairs and 1,475 pairs of NMR conformers. |
| Figure 3, Table S10, Figure S4 | [Bounds over time](reports/gap-trace/), [gains](reports/si-gains/) | 420 pairs for gap trajectories and a separate 18,270 for score distributions. |
| Table S3 | [Selected CASP16 comparisons](results/extended_study/casp16_display_inversions_bracket.csv) | Three reversals and one control. The comparisons were selected to look for reversals and cannot estimate their frequency. |
| Figure 4, Tables S4–S5 | [Complete linkage](results/tree-controls/), [pivot certificates](results/long-rna-trees/) | Screening preserved the five-start clustering on five long RNAs. Certifying the cut under optimal scores is a separate analysis. |
| Figure 5, Table S1, Figure S2 | [R2454](reports/followup/md/R2454/full_graph/) | 40,901,490 decisions, 7,067 edges and three maximum cliques of size seven. |
| Tables S6–S7, Figure S3 | [Alignment constraints](results/align-three/) and [RNA3DB](results/align-rna/) | Compare fixed, order-preserving and unrestricted matching. Counts with variable correspondence are attained scores. |
| Figure S1 | [Length scaling](reports/kabsch-scaling/reproduce.md) | US-align and reweighted Kabsch on the same RNA segments. |

Each fixed-position decision asks whether **some** rigid superposition can attain a score of at least 0.8. A verified superposition suffices for acceptance. Rejection requires a valid upper bound strictly below 0.8. A failed search alone leaves the pair open. The experiments do not require the exact maximum score.

CPU times and elapsed times are distinguished in the paper. The stored values describe the original hardware and software. The lockfile defines a tested replay environment. The drawing scripts regenerate plots and the overview diagram. The typeset verification flow and analytical illustration are not generated.

The original coordinate archives and third-party tools are distributed by their respective providers. This repository contains analysis code, derived measurements, model identifiers and verification records. Numbering follows the manuscript revision of 1 January 2027.
