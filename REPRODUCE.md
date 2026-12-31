# Recomputing the experiments

Use a fresh checkout on Linux. Some original drivers write results under their original names. Run those drivers only in a disposable copy. Use the repository root as the working directory unless instructed otherwise. The following commands assume the same shell.

```bash
uv sync --locked --python 3.11
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
mkdir -p work
```

Use GCC with C++17 support and Boost.Multiprecision headers. Keep assertions enabled. The verifier compiles local shared libraries. The RNA3DB and alignment jobs use Linux multiprocessing. Do not start the full runs on a shared login node.

## RNA3D-Decoy

Download level1.tar.gz and level3.tar.gz from [RNA3D-Decoy 1.0](https://doi.org/10.5281/zenodo.23086377). Set ARCHIVES to their directory. Keep the archives there since the staging script creates symlinks. The compressed indexes under inputs/ map public label rows to archive members and omit upstream machine paths. The readers verify the selected files against the archived manifests. Level 2 is unnecessary.

```bash
ARCHIVES=/path/to/downloads
python scripts/inputs.py "$ARCHIVES/level1.tar.gz" work/data --long
python scripts/inputs.py "$ARCHIVES/level3.tar.gz" work/data
bash scripts/rna.sh prepare work/rna work/data
bash scripts/rna.sh rk work/rna
```

The first stage checks the identifiers and SHA-256 values of 6,384 unique traces. The second compares the direct and screened searches, including their decision codes, against every row of the saved search file. Decoy indices are local to a target. The 30-model and 152-model indices differ. The audit maps them by source digest.

### Independent verification, Table 1

```bash
bash scripts/rna.sh build work/rna
python scripts/smoke.py work/rna
# Optional full verification, including the four final checks
bash scripts/rna.sh verify work/rna
python -m benchmarks.full42_score_nodes work/rna --workers 1 > work/nodes.csv
```

The smoke test verifies all 11,476 pairs of 8VCI. The full command recomputes all 100 shards, including this one. For a cluster, run the build once, then submit one `python -m benchmarks.full42_cert work/rna INDEX` process per index 0 through 99. Use the same checkout and shared work directory for every process. After all jobs succeed, run `bash scripts/rna.sh merge work/rna`. The final ledger goes to work/rna/verified. The [stage definitions](results/full42/verification.md) describe the final four checks. The historical verification took about 5,653 CPU seconds, excluding setup. The final comparison uses saved labels only after the decisions have been made.

### US-align, qTMclust and RiboSeek

For the matched all-pairs run use the exact upstream revision and the cache prepared above. This step includes the US-align restarts for Table S9. It requires the previous rk step.

```bash
git clone https://github.com/pylelab/USalign.git work/us
git -C work/us checkout 23f14ffcf8647f2dc1c0e01043db3a7f3a661c28
bash scripts/rna.sh us work/rna work/us
bash scripts/subset.sh work/data work/subset
```

The subset command redraws six models per method with the original seed, checks the manifest and prepares literal decimals. To verify the 4,432 pairs left open in Table 2 use the saved search output and the kernels built above.

```bash
cp work/rna/{rigid,stationary,curvature}.so work/subset/
cp -R work/rna/kern work/subset/kernels
python -m benchmarks.resolve_test42 work/subset work/subset/continuation
```

For the two external candidate generators, use a separate environment with the [pinned RiboSeek release and qTMclust build](results/comparators/README.md). With those tools installed, run the following. RiboSeek is optional and is not installed by the core lockfile.

```bash
test42_cache="$PWD/work/subset/cache"
g++ -O3 work/us/qTMclust.cpp -o work/qTMclust
python -m benchmarks.search_comparison test42 "$test42_cache" "$PWD/work/qTMclust" work/comparison.csv
python -m benchmarks.comparator_pair_ids "$test42_cache" "$PWD/work/qTMclust" work/comparison.csv.gz
```

For file-inclusive timing use the following in a disposable checkout. Compile USalign in the pinned tree first. Table 2 counts 949 qualifying **unrounded** scores from [the per-pair run](reports/kabsch-scaling/scores.csv.gz). The separate CLI timing run displays 950 because of rounding on 4A4U. Use the sum of per-target medians over the three runs.

```bash
fasta="$PWD/work/data/RNA3D_decoys/level1/fasta"
python -m benchmarks.numpy_cif_timing "$test42_cache" "$fasta" work/numpy-times.csv
for rep in 0 1 2; do
    python -m benchmarks.usalign_pairs "$PWD/work/us/USalign" "$test42_cache" "$rep" "$fasta"
done
```

### Gap trajectories, distributions and timing by length

For Figure 3, repeat the timed searches on 420 pairs. The three timings per pair are aggregated before averaging. To redraw with new measurements, place the three compressed outputs in reports/gap-trace in a scratch checkout before running analyse.py. For the 18,270-pair comparison, follow [these commands](reports/kabsch-scaling/reproduce.md) first to recalculate the US-align and Kabsch baselines, or retain the supplied baseline scores. The interval driver uses four workers in this example.

```bash
cp work/rna/curvature.so work/rna/kernel.so
for i in 1 2 3; do
    python -m benchmarks.gap_trace work/rna "work/run$i.csv"
    gzip -n "work/run$i.csv"
done
export PYTHONPATH="$PWD"
mkdir -p work/gain/{cache,rows,logs}
python reports/kabsch-scaling/prepare.py work/data work/gain/cache
cp work/rna/curvature.so work/gain/kernel.so
for i in 0 1 2 3; do python reports/si-gains/run.py work/gain "$i" 4 4; done
python reports/si-gains/analyse.py work/gain
```

The [grouping rule ablation](results/molframe-bounds/README.md) uses the same 42 pools with the RNA distance scale and MolFrame v0.7.0. Its simplified bound excludes 205,485 pairs. The grouping and two-residue bounds exclude 233,217 and 336,230, respectively.

## Proteins and long RNA

```bash
bash scripts/protein.sh work/data work/proteins
bash scripts/long.sh work/data work/long
python -m benchmarks.long_rna_exclusion_curve work/long/cache > work/exclusions.csv
diff -u results/review-1221/exclusions.csv work/exclusions.csv
```

The protein script extracts eight coordinate pools and compares the regenerated roster byte for byte. It replays the stored superpositions on a fine grid, combines archived exclusions, and recomputes the graphs. It does **not** rerun every negative proof. In Table 3 count one representative per exact geometry. The raw 153 predictions give 152 geometries per protein. The graph80 files implement this restriction. For a fresh search on the deposited conformers, use the following additional commands.

```bash
mkdir work/protein-new
g++ -O3 -std=c++17 -shared -fPIC -DMETRICTM_ROTATION_DEPTH=21 \
  -DPROTEIN_DIRECTIONAL=1 -DPROTEIN_SEPARABLE=1 -DPROTEIN_MASS=1 \
  -DPROTEIN_CONTRACT=1 benchmarks/protein_stationary.cpp -o work/protein-new/search.so
python -m benchmarks.protein_single_cutoff work/proteins/cache work/protein-new work/protein-new/search.so
```

The single-cutoff driver reports unresolved pairs if its budget runs out. For individual follow-up searches see the command-line help in external_protein_graph and protein_score_transfer. To repeat the PAZ comparison against NMR conformers, run the following in a copy of the results directory with fresh output filenames. The saved 90-member clique, the broader set of models that match a deposition and the 30-member clique within that set answer different questions.

```bash
CACHE=work/proteins/cache
OUT=work/paz
LIB=work/protein-new/search.so
mkdir "$OUT"
cp work/proteins/checks/{nearest_deposition.csv,prediction_cliques.csv,*_predictions.graph80.csv.gz} "$OUT/"
python -m benchmarks.protein_native_threshold initial "$CACHE" "$OUT"
for tag in 1EKZ 1RGO 2L5D; do
    python -m benchmarks.protein_native_threshold certify "$CACHE" "$OUT" --target "$tag" --library "$LIB" --nodes 6500
done
python -m benchmarks.protein_native_threshold group-gap "$CACHE" "$OUT" --target 2L5D --thousandths 785 --library "$LIB" --nodes 7500
python -m benchmarks.protein_native_threshold summary "$CACHE" "$OUT"
python -m benchmarks.protein_native_threshold group-summary "$CACHE" "$OUT"
python -m benchmarks.protein_native_cliques "$OUT"
diff -u work/proteins/checks/native_qualification.csv "$OUT/native_qualification.csv"
diff -u work/proteins/checks/reference_member_cliques.csv "$OUT/reference_member_cliques.csv"
```

The long-RNA driver repeats complete linkage at 0.8 twice per target and asserts identical merge order through the cut against the archived five-start scores. See [verification of the remaining 376 pairs](results/long-rna-closure/README.md) with both data and extracted set to the absolute path of work/data. To enumerate compatible partitions from saved distance intervals, use `python -m benchmarks.long_rna_tree_certainty --competitors` in a disposable checkout. See [tree controls](results/tree-controls/) for the distinction between agreement with a heuristic tree and certification using bounds.

## CASP16 selected comparisons

Obtain the RNA targets and prediction archives from [CASP16](https://predictioncenter.org/download_area/CASP16/). Place R1261.pdb through R1264.pdb under work/casp16/Targets_RNA/ and the four corresponding R1261.tar.gz through R1264.tar.gz under work/casp16/submissions/. The reader checks source hashes against casp16_pose.inputs.csv. The published scores and pair selection are frozen inputs. Check all fields except running time against results/extended_study/casp16_display_inversions_bracket.csv.

```bash
bash scripts/casp.sh work/casp16 work/casp-output
```

## All 9,045 R2454 predictions

The quick route uses intermediate records. The audit route replays the distance, rotation, score and rigid-motion checks from the downloaded source and the saved witnesses. Both routes use saved search decisions and are distinct from rerunning the entire exploration. Use a separate output directory. The original archive SHA-256 is aaa9296918ccf7f04dc289367f0020d7f1c72cb2c9fc472b610bc2ef94f59685.

```bash
curl -fL ftp://files.plbs.fr:21211/CASP17-CAPRI/R2454_all_cifs_MassiveFold.tar.gz -o work/R2454.tar.gz
bash benchmarks/md_r2454_replay.sh quick work/R2454.tar.gz work/quick
bash benchmarks/md_r2454_replay.sh audit work/R2454.tar.gz work/audit
```

The [graph directory](reports/followup/md/R2454/full_graph/) records the proof stages. Rebuilding the clique calculation alone requires no download. The audit script checks all 40,901,490 stored labels by digest, reconstructs the edges from the packed upper triangle and enumerates all maximal cliques of size at least seven.

## RNA3DB and alignment rules

Use the [RNA3DB](https://rna3db.org/) 2026-01-05 release, including rna3db-jsons and rna3db-mmcifs. Use a scratch checkout because the tree scripts write to results. The [pivot experiment](results/long-rna-trees/) uses identical observed positions within a pool. The [1EHZ search](results/align-rna/) allows the correspondence to change.

```bash
rna3db=/path/to/rna3db/2026-01-05
python -m benchmarks.long_rna_tree_pools prepare "$rna3db" work/trees
for t in RNA3DB-1542 RNA3DB-2915 RNA3DB-3396; do
    python -m benchmarks.long_rna_tree_pools cluster "$t" work/trees
    python -m benchmarks.long_rna_tree_certificate work/trees "$t"
done
python -m benchmarks.align_extract "$rna3db" work/traces.jsonl
g++ -O3 -shared -fPIC benchmarks/ordered_pairs.cpp -o work/ordered.so
python -m benchmarks.align_search work/traces.jsonl work/ordered.so work/query
python -m benchmarks.align_summary work/query
diff -u results/align-rna/counts.csv work/query/counts.csv
```

For the three correspondence rules on the RNA3D-Decoy cache, allocate 16 workers. The pilot is used only for timing estimates.

```bash
mkdir -p work/three work/rules
python -m benchmarks.align_three work/rna/cache work/three work/ordered.so
cp results/align-three/pilot.csv work/rules/
python -m benchmarks.align_three_results work/three work/rules
python -m benchmarks.align_three_check work/rna/cache work/rules work/ordered.so
diff -u results/align-three/summary.csv work/rules/summary.csv
```
