# Evaluating a training run

`scripts/evaluate_run.py` judges a run against the numbered criteria below. The rules are pure functions in `microgan/evaluation.py`, which uses the same numbers (B2, C7, …); the thresholds are constants at its top and were fixed before any run was evaluated.

**Noise floor.** The same measures are taken on the 8 non-overlapping crops of the real data, each the size of a generated volume. A generated volume "matches" a measure when its difference from the whole data lies within the range spanned by the real crops' differences. Make it once per dataset:

```bash
python scripts/evaluate_run.py --noise-floor data/NMC/NMC.tif --shape 96 95 95
```

## A. The run itself
- **A1.** All iterations completed, no NaN or inf in `log.csv`, every checkpoint and numbered generator copy present, committed code (`git_dirty` false).

## B. Critic health
These use `log.csv`, taking medians per 250-iteration window.

**Why these work:** suppose the critic has slope g along the lines between real and generated samples, and D is the distance between the two distributions. The critic then minimises −gD + λ(g − 1)², which gives g = 1 + D/(2λ). The logged Wasserstein estimate Ŵ = gD should therefore equal 2λg(g − 1). This assumes the slope is about the same along every line.

- **B2. Ratio** Ŵ / 2λg(g − 1) is at most 1.10, scored where g > 1.3. Above 1.10 fails; below 0.90 means investigate.
- **B3. Spread of the per-sample slopes**, √(GP/λ − (g − 1)²) / g: above 20% fails, above 15% means investigate.
- **B4. No rise:** the distance estimate Ŵ/g never goes more than 10% above its lowest window so far.
- **B5. No spikes:** no window's largest gradient penalty is above 5× its median.

## C. Output, across the numbered generator copies
Each item is compared with the noise floor.
- **C6.** Phase fractions.
- **C7.** Feature size: the distance at which the normalised two-point correlation (S₂ − f²)/(f − f²) first drops below 1/e. Scored for phases with at least 20% of the volume.
- **C8.** Interface area and triple-phase-boundary density. Scored only if every C6 fraction is within the floor.
- **C9.** Difference between the z, y and x directions.
- **C10.** Visual check of slices, recorded but not scored.

**Outcome:**
- Within the floor at the end → baseline candidate.
- Errors shrinking, with all phases present → run longer.
- Otherwise → change one thing and rerun.

## D. Variety
- **D11.** Voxel agreement between volumes from seeds 1–3, compared with real crop pairs and with chance. A mean of 0.9 or more counts as mode collapse.

Passing B means the critic behaves as the theory predicts. It doesn't mean the generator is good: C and D judge the output.
