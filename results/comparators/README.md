# RNA structure search and clustering at a fixed-correspondence cutoff of 0.8

Each row compares an unordered candidate set with independently stored or recomputed fixed-correspondence labels. The columns `positive`, `rejected` and `unknown` partition the candidates. Their totals over all pairs are in `total_*`. Accepted pairs have a feasible pose in float64. The upper bound can exclude other pairs; unresolved pairs have unknown true labels. No recall denominator includes unresolved true positives that have yet to be discovered.

- [RNA3D-Decoy](test42.csv) includes all 42 targets and compares the candidates separately with the independent all-pairs US-align output (displayed score ≥0.8). Use manifest order within a target. Pooling pairs weights dense targets more strongly. RiboSeek@10 recovers all known positives on 31/39 targets with at least one, qTMclust on 13/39.
- [CASP17 R2454](R2454.csv) uses nested samples of 100, 300 and 1,000 models in the MassiveFold experiment. Positive counts at these sizes are 2, 11 and 96. The independent US-align columns are empty for R2454.
- [Search budget sensitivity](R2454-budget.csv) ranks up to 100 neighbors with and without the spaced-seed prefilter. A query uses its encoded database key, excluding itself. A pair is retained if either model retrieves the other. All rows from a given RiboSeek search share one time; do not sum over budgets.

qTMclust uses the original CIFs and default sequence-independent alignment. Candidates are all co-clustered pairs. RiboSeek uses the structural RS-80 release by Wang et al., database construction once per target and the native C alignment kernel. For test42 the CIF metadata pass uses Gemmi, supplying missing occupancy, temperature factors, author IDs or insertion codes only when absent. For R2454 the CIFs are directly readable. Seconds are single-run wall times from staged files, excluding pair labeling and staging; RiboSeek includes encoding, index construction, all queries and collecting the candidate pairs. qTMclust includes clustering and writing its partition; enumeration of co-clustered pairs is outside the timer. These standalone times are not interchangeable with the separately timed NumPy classification workload. The primary 42-target candidate counts were reproduced on a second run.

Run from the repository root in a Python environment with NumPy, Gemmi and the specified structural RiboSeek package installed. The qTMclust source revision is the one used for US-align.

```sh
git clone https://github.com/pylelab/USalign /tmp/qTM-src
git -C /tmp/qTM-src checkout 23f14ffcf8647f2dc1c0e01043db3a7f3a661c28
g++ -O3 /tmp/qTM-src/qTMclust.cpp -o /tmp/qTMclust
python -m pip install 'git+https://github.com/void-echo/RiboSeek@46cb032ba04463c56afa9f9e5ed36506af8469a4'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.search_comparison test42 "$test42_cache" /tmp/qTMclust /tmp/test42.csv
python -m benchmarks.search_comparison R2454 "$r2454_cache" /tmp/qTMclust /tmp/R2454.csv
python -m benchmarks.search_comparison R2454-budget "$r2454_cache" /tmp/qTMclust /tmp/R2454-budget.csv
```

The test42 cache contains the original CIFs indexed by SHA-256. The R2454 cache contains R2454.tar.gz and R2454.npz as prepared by the linked experiment. For the figure, run `python -m benchmarks.plot_preprint` with Matplotlib installed.

### Residue correspondence control for Table 1

US-align used `-mol RNA -TMscore 1` (equivalent residue indices). qTMclust used `-mol RNA -TMcut 0.8` with its default alignment. These options control different things. The RiboSeek rows report retrieval by the RS-80 structural alphabet. The only paired timing comparison isolating the screening workflow is in [the Kabsch experiment](../test42/README.md).

We also tried supplying an ungapped alignment with qTMclust's `-I` option at the pinned revision above. The [diagnostic runs](qtm_alignment.csv) alternate the default and supplied modes three times per target. The default reproduced the 872 co-clustered pairs (824 qualifying). The supplied mode failed an identity control on this build and is excluded from Table 1. Its counts should not be interpreted as retrieval performance. The following commands reproduce the diagnostic using the original 1HS1 Boltz file twice. On this build the default grouped both copies at 1.0000, whereas the supplied mode printed status 7 and 0.1295 and separated them. The source handles `-byresi` as unimplemented. We did not modify the comparator.

```sh
python -m benchmarks.qtm_correspondence /tmp/qTMclust "$test42_cache" "$fasta"
folder=$(mktemp -d)
cp "$test42_cache/d208fd349f0f3e1768aa31903d716ae0936c24da70121ed8d15bd8217dc776a3.cif" "$folder/a.cif"
cp "$folder/a.cif" "$folder/b.cif"
printf 'a.cif\nb.cif\n' > "$folder/list"
printf '>a\nGCGUUAACUCGCA\n>b\nGCGUUAACUCGCA\n' > "$folder/seq"
/tmp/qTMclust -dir "$folder/" "$folder/list" -mol RNA -TMcut 0.8 -o "$folder/default"
/tmp/qTMclust -dir "$folder/" "$folder/list" -mol RNA -TMcut 0.8 -o "$folder/supplied" -I "$folder/seq"
```
