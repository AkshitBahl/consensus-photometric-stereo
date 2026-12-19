# Consensus Photometric Stereo: a reproduction

Reproduction of

> T. Higo, Y. Matsushita, K. Ikeuchi. **Consensus Photometric Stereo.** IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2010, pp. 1157–1164. (`paper.pdf`)

Project members: Akshit Bahl, Sheharyar Asif Abbasi, Fahad Ali (Computer Vision course project).

The method estimates a surface normal per pixel from ~50 photos taken under different known light directions. It does not assume a Lambertian (perfectly matte) surface. It only uses three properties of the reflectance: **monotonicity** (brighter means facing the light more), **visibility** (a lit point faces its light) and **isotropy** (equal brightness means equal angle to those lights). These become a per-pixel energy that is minimised with Levenberg–Marquardt. The pseudocode is in `algorithm.txt`.

## How to run

```bash
bash run.sh            # full reproduction, ~11 min on 4 CPU cores
bash run.sh --quick    # smoke test, ~1 min
```

`run.sh` installs `requirements.txt`, unpacks DiLiGenT if `data/DiLiGenT.zip` is present (see `data/README-data.txt`), then runs `code/main.py`. All paths are relative to the project root, so it works from any folder. Without DiLiGenT, the synthetic experiments still run and the real-data part is skipped with a message.

Useful options of `code/main.py`:

| option | default | meaning |
|---|---|---|
| `--exp` | `all` | `synthetic`, `diligent`, `ablation` or `all` |
| `--seed` | `0` | seed for the light directions and the 50-light subset |
| `--nlights` | `50` | lights in the simulation |
| `--diligent-lights` | `96,50` | DiLiGenT runs: all 96 lights, then a random subset of 50 |
| `--downsample` | `1` | keep every k-th DiLiGenT pixel |
| `--objects` | all 10 | e.g. `ballPNG,catPNG` |
| `--workers` | all cores | parallel processes |

## Layout

```
code/main.py          experiments, tables and figures
code/consensus_ps.py  the paper's method
code/standard_ps.py   Lambertian baseline (Woodham 1980)
code/synthetic.py     sphere renderer for the simulation (paper Sec. 4.1)
code/utils.py         paths, data loader, metric, plotting helpers
data/                 README-data.txt + prepare_data.sh (DiLiGenT is not shipped)
results/metrics.csv   all numbers
results/figures/      normal maps and error maps
algorithm.txt         pseudocode
report.pdf            report
```

## Expected numbers (seed 0)

Angular error in degrees (mean / median). A fresh run should reproduce these to the last digit, because the method is deterministic given the seed.

**Simulation (paper Fig. 6 table).** {linear response, Lambertian, ambient light}

| setting | consensus | standard PS |
|---|---|---|
| {Y,Y,N} | 0.57 / 0.45 | 0.00 / 0.00 |
| {Y,N,N} | 0.53 / 0.42 | 7.52 / 7.74 |
| {N,Y,N} | 0.54 / 0.43 | 4.71 / 4.96 |
| {N,N,N} | 0.51 / 0.41 | 11.67 / 12.16 |
| {Y,Y,Y} | 0.56 / 0.44 | 4.60 / 5.00 |
| {Y,N,Y} | 0.51 / 0.41 | 11.04 / 11.73 |
| {N,Y,Y} | 0.53 / 0.43 | 9.66 / 10.48 |
| {N,N,Y} | 0.49 / 0.39 | 15.33 / 16.55 |

**DiLiGenT, mean error, 96 lights:** average over 10 objects is **11.37** for consensus and 15.04 for standard PS. The per-object numbers are in `results/metrics.csv`. Examples: cat 7.32 vs 7.93, cow 12.35 vs 26.30, harvest 19.77 vs 30.53.

## Hardware and runtime

Cloud VM with an Intel Xeon @ 2.10 GHz (4 vCPU), 15 GB RAM and no GPU; Python 3.13. The full `run.sh` takes about 11 minutes. One DiLiGenT object at full resolution with 96 lights takes 11–42 s. For comparison, the paper reports 592 s for a 480×490 image on one core.
