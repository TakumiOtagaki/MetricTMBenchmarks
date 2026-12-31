# Balanced subset for Table 2

The 42 target IDs and 1,260 model identifiers are frozen in manifest.csv.
The independent sample contains six predictions per method per target.
The seed was 20261206. Run [the subset workflow](../../REPRODUCE.md) before the external comparisons.

The command-line US-align output in usalign_pairs.csv.gz is rounded. Use
reports/kabsch-scaling/scores.csv.gz (US column) for the score cutoff.
One 4A4U pair (26, 28) rounds up to 0.8000. It is below the cutoff before rounding.
The 49.59 seconds come from the separate CIF run in usalign_summary.csv.
