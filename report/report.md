---
title: "Reproducing *Consensus Photometric Stereo*"
subtitle: "Computer Vision — research paper reproduction project"
author: "Akshit Bahl, Sheharyar Asif Abbasi, Fahad Ali"
---

# 1. Title, authors, article

**Reproduced paper:** T. Higo, Y. Matsushita, K. Ikeuchi, "Consensus Photometric Stereo", *IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2010, pp. 1157–1164.

**Reproduction by:** Akshit Bahl, Sheharyar Asif Abbasi and Fahad Ali. The code, data instructions and results are in the accompanying archive. Run it with `bash run.sh`.

# 2. Summary

Photometric stereo recovers the orientation of a surface (its *normal*) at every pixel. It uses many photos taken from a fixed camera while the light moves. The classical method assumes a perfectly matte (Lambertian) surface, a linear camera and no ambient light. Higo et al. replace this exact model with three weak properties of reflectance: monotonicity, visibility and isotropy. Each property restricts the possible normals, and the estimate is taken where all restrictions agree, the "consensus".

We implemented the method and a Lambertian baseline in Python. We reproduced the paper's simulation study (8 combinations of camera response, reflectance and ambient light) and its ablation of the three constraints. Because the paper's real scenes are not public, we replaced them with the DiLiGenT benchmark, which has ground truth.

The simulation reproduces the paper's main claim: our implementation reaches 0.49–0.57° mean error in every setting, against 0.71–0.74° in the paper. Standard photometric stereo degrades to 4.6–15.3° once any assumption is broken. On DiLiGenT the method lowers the average error from 15.0° to 11.4° and wins on 8 of 10 objects. It loses on the strongly glossy *bear* and *pot1* objects, where diffuse and specular reflection mix, which is a limitation the paper states itself.

We also implemented the paper's specular-lobe variant, which uses the half vector instead of the light direction. On simulated metal-like spheres it reaches about 1° where highlights are observed, while the diffuse version and standard PS fail (18° and 25–33°). On DiLiGenT, which mixes diffuse and specular reflection, it helps only on the metallic-paint *cow* (12.4° to 11.1°).

# 3. Implementation

## 3.1 Data acquisition

* **Synthetic spheres (paper Sec. 4.1).** These are rendered by `code/synthetic.py`: a 128×128 sphere (12,604 normals) lit by 50 random directions within 60° of the viewing direction, seed 0. The image model is the paper's eq. (1), $o_i = f(E\,r(\mathbf n\cdot\mathbf l_i)+a)$, with these choices:
  * linear response $f(x)=x$, or non-linear $f(x)=x^{1/1.3}$;
  * Lambertian $r(c)=\rho c$, or non-Lambertian $r(c)=\rho\,(1-e^{-1.5c})/(1-e^{-1.5})$;
  * ambient term $a=0$ or $a=0.1$.

  The paper shows its curves only as plots, so these are our monotonic stand-ins of similar shape.
* **Specular-only spheres (paper Sec. 2.1).** The paper shows only a picture for its specular "clip" scene, so we measure the variant on simulated metal-like spheres (`synthetic.render_specular`). The surface has no diffuse part. Its specular lobe is Cook–Torrance: Beckmann distribution with roughness $m=0.3$, Schlick Fresnel with $F_0=0.9$, Torrance–Sparrow masking, $r = DFG/(4\,\mathbf n\cdot\mathbf v)$ for $\mathbf n\cdot\mathbf l>0$. We use 4 settings, {linear response, ambient light}, with the same response curve and ambient term as above. The 50 lights are spread over the whole camera-facing hemisphere (seed 0), because the half vector only reaches half of the light's angle from the view direction.
* **DiLiGenT** (Shi et al., CVPR 2016), <https://sites.google.com/site/photometricstereodata/single>. It contains 10 real objects, each with 96 16-bit images, calibrated light directions and intensities, an object mask and ground-truth normals. It replaces the paper's five real scenes (yellow sphere, terracotta, statue, relief, clip), which were never released. In the paper only the yellow sphere is compared with a ground truth, and only as error maps (Fig. 7). We selected DiLiGenT because its publicly accessible images, calibrated lighting directions and ground-truth surface normals enable quantitative evaluation across ten different objects. Download and unpacking are described in `data/README-data.txt`.

## 3.2 Preprocessing

* Each DiLiGenT image is divided by its per-channel light intensity, and RGB is averaged to grey. Only pixels inside the mask are used, at full resolution.
* We use all 96 lights, and also a random subset of 50 lights (seed 0) to match the ~50 images of the paper.
* **Shadows:** the paper "excludes low intensity observations". We drop observations with $o \le o_{min} + 0.02\,(o_{max}-o_{min})$ per pixel. This rule also works when ambient light lifts the shadow level.
* **Saturation:** raw values $\ge 99.5\%$ of 65535 are dropped.
* Both methods receive exactly the same valid observations, as in the paper.

## 3.3 Algorithm

The method runs independently on every pixel (pseudocode in `algorithm.txt`):

1. **Sort** the valid intensities of the pixel.
2. **Monotonicity.** For each observation $o_i$, take the 8 closest observations that are clearly darker, $o_j < o_i - \tau$. Each pair gives the soft constraint $\mathbf n\cdot(\mathbf l_i-\mathbf l_j)>0$, i.e. the pixel faces light $i$ more than light $j$.
3. **Visibility.** Every lit observation gives $\mathbf n\cdot\mathbf l_i>0$.
4. **Isotropy.** Groups of 3 consecutive sorted intensities that differ by less than $\tau$ are "similar". For them, the spread of $\mathbf n\cdot\mathbf l$ should be small, eq. (12).
5. **Energy.** $E=\lambda_1E_1+\lambda_2E_2+\lambda_3E_3+(1-|\mathbf n|^2)^2$. $E_1$ and $E_2$ use the paper's soft step $s(x)=(1-kx)/(1+e^{tx})$.
6. **Minimise** with Levenberg–Marquardt (`scipy.optimize.least_squares`, method `lm`, analytic Jacobian). Start from the light direction of the brightest valid observation. Normalise the result.

**Specular-lobe variant (paper Sec. 2.1).** For surfaces with only specular reflection, the brightness grows with $\mathbf n\cdot\mathbf h$, where $\mathbf h=(\mathbf l+\mathbf v)/|\mathbf l+\mathbf v|$ is the half vector between the light and the view direction $\mathbf v=(0,0,1)$. Monotonicity and isotropy then use $\mathbf h_i$ in place of $\mathbf l_i$; visibility still uses $\mathbf n\cdot\mathbf l_i>0$. Everything else is unchanged except $\lambda_3=30$, as in the paper (`SPECULAR_PARAMS` in `code/consensus_ps.py`). We start from the half vector of the brightest observation.

Parameters are those of the paper: $k=5$, $t=50$, $N_M=8$, $\lambda_1=8$, $\lambda_2=1$, $\lambda_3=300$. The baseline is standard Lambertian photometric stereo (per-pixel least squares). Error is the angle between the estimated and the true normal, reported as mean and median over all pixels.

## 3.4 Differences from the original paper

* **Real data:** DiLiGenT instead of the authors' unreleased scenes. This gives numbers where the paper only showed pictures.
* **Unspecified details, chosen by us:**
  * the similarity threshold $\tau = 0.01\,o_{max}$;
  * the isotropy set size (3);
  * the shadow threshold;
  * the exact non-linear response and non-Lambertian curves of the simulation;
  * the sphere size and the light distribution;
  * for the specular variant: the lobe model of the simulation, the light spread, and starting from the half vector of the brightest observation (the paper says only "the brightest light").
* **Specular variant evaluated differently:** the paper shows one real specular scene as a picture. We report numbers on simulated spheres and on DiLiGenT instead.
* **Not done:** the 3D reconstruction and relighting of Fig. 13, because of time.
* **Speed:** pixels are processed in parallel on 4 cores.

## 3.5 Reproducibility settings

Seed 0, set through `numpy.random.default_rng(0)` for the lights and the 50-light subset. `utils.set_seed` also seeds `random` and `numpy`. The optimisation is deterministic. Hardware: Intel Xeon @ 2.30 GHz (4 vCPU), 15 GB RAM, no GPU, Python 3.13. A full run of `run.sh` takes about 12 to 15 minutes. One DiLiGenT object takes 8–30 s with 96 lights (standard PS: 0.3 to 1.3 s, one least-squares solve per pixel; all runtimes are measured and stored in `metrics.csv`), against 592 s reported in the paper for one image set on a single 2010 CPU core.

# 4. Results

## 4.1 Quantitative results

**Table 1. Simulation (paper Fig. 6).** Angular error [deg], mean / median. The setting is {linear response, Lambertian, ambient light}.

| Setting | Ours: consensus | Ours: standard PS | Paper: consensus | Paper: standard PS |
|---|---|---|---|---|
| {Y,Y,N} | 0.57 / 0.45 | 0.00 / 0.00 | 0.71 / 0.62 | 0.00 / 0.00 |
| {Y,N,N} | 0.53 / 0.42 | 7.52 / 7.74 | 0.74 / 0.65 | 8.48 / 8.00 |
| {N,Y,N} | 0.54 / 0.43 | 4.71 / 4.96 | 0.72 / 0.63 | 3.87 / 3.64 |
| {N,N,N} | 0.51 / 0.41 | 11.67 / 12.16 | 0.74 / 0.65 | 8.54 / 7.86 |
| {Y,Y,Y} | 0.56 / 0.44 | 4.60 / 5.00 | 0.70 / 0.62 | 5.32 / 4.92 |
| {Y,N,Y} | 0.51 / 0.41 | 11.04 / 11.73 | 0.74 / 0.66 | 8.41 / 7.79 |
| {N,Y,Y} | 0.53 / 0.43 | 9.66 / 10.48 | 0.72 / 0.63 | 7.11 / 6.58 |
| {N,N,Y} | 0.49 / 0.39 | 15.33 / 16.55 | 0.72 / 0.63 | 8.71 / 8.02 |

**Table 2. DiLiGenT.** Mean angular error [deg]; the lower value of each pair is in bold.

| Object | Consensus (96) | Standard PS (96) | Consensus (50) | Standard PS (50) |
|---|---|---|---|---|
| ball | **2.93** | 3.20 | 3.34 | **3.13** |
| bear | 10.23 | **7.81** | 11.97 | **7.80** |
| buddha | **11.93** | 13.77 | **12.16** | 13.69 |
| cat | **7.32** | 7.93 | **7.68** | 7.93 |
| cow | **12.35** | 26.30 | **12.42** | 26.31 |
| goblet | **12.25** | 17.87 | **12.59** | 18.00 |
| harvest | **19.77** | 30.53 | **19.87** | 30.64 |
| pot1 | 8.69 | **8.51** | 8.97 | **8.54** |
| pot2 | **12.36** | 14.93 | **12.45** | 14.91 |
| reading | **15.91** | 19.61 | **15.98** | 18.95 |
| **average** | **11.37** | 15.04 | **11.74** | 14.99 |

As a sanity check, our standard PS numbers closely approximate the baseline published with DiLiGenT (ball 4.10, cat 8.41, pot1 8.89, bear 8.39, cow 25.60). Using all observations, without shadow removal, we obtain 4.29, 8.45, 9.12, 8.94 and 25.61. The small gap comes from the grey conversion: we average R, G and B equally, while the benchmark's sample code (`L2_PMS.m`) uses MATLAB's weighted `rgb2gray` (0.299 R + 0.587 G + 0.114 B). With that weighting our least-squares solver gives 4.17, 8.41, 8.89, 8.39 and 25.60, i.e. the published values. We keep the equal average in all experiments; both methods receive the same input.

**Table 2b. Specular-lobe variant on DiLiGenT (96 lights).** Mean angular error [deg]; the best of the three is in bold.

| Object | Consensus, diffuse ($\mathbf l$) | Consensus, specular ($\mathbf h$) | Standard PS |
|---|---|---|---|
| ball | **2.93** | 4.39 | 3.20 |
| bear | 10.23 | 12.19 | **7.81** |
| buddha | **11.93** | 12.60 | 13.77 |
| cat | **7.32** | 8.19 | 7.93 |
| cow | 12.35 | **11.12** | 26.30 |
| goblet | **12.25** | 13.20 | 17.87 |
| harvest | **19.77** | 19.84 | 30.53 |
| pot1 | 8.69 | 9.41 | **8.51** |
| pot2 | 12.36 | **12.35** | 14.93 |
| reading | **15.91** | 17.13 | 19.61 |
| **average** | **11.37** | 12.04 | 15.04 |

**Table 3. Effect of each constraint (paper Fig. 11).** Mean / median [deg].

| Constraints used | Synthetic {N,N,Y} | DiLiGenT cat (96) |
|---|---|---|
| all three | **0.49** / 0.39 | 7.32 / 5.36 |
| only monotonicity | 0.86 / 0.67 | **6.90** / 5.54 |
| only visibility | 11.35 / 10.70 | 16.00 / 12.70 |
| only isotropy | 1.55 / **0.38** | 12.37 / **4.93** |

**Table 4. Specular-only spheres (paper Sec. 2.1).** Angular error [deg], mean / median. The setting is {linear response, ambient light}. "Centre" means normals within 30° of the view direction, where highlights are seen under many lights; "whole" is the full sphere.

| Setting | Specular variant, centre | Specular variant, whole | Diffuse version, centre | Standard PS, centre |
|---|---|---|---|---|
| {Y,N} | **1.22** / 0.83 | 16.45 / 5.53 | 18.49 / 19.57 | 32.80 / 34.97 |
| {N,N} | **1.03** / 0.69 | 13.47 / 4.58 | 18.01 / 19.08 | 30.92 / 32.56 |
| {Y,Y} | **1.22** / 0.82 | 16.40 / 5.55 | 18.47 / 19.56 | 27.45 / 28.67 |
| {N,Y} | **1.17** / 0.79 | 15.73 / 5.36 | 18.35 / 19.41 | 24.54 / 25.48 |

## 4.2 Qualitative results

![Synthetic sphere {N,N,Y}: non-linear camera, non-Lambertian surface, ambient light. Top: normal maps; bottom: error maps (0–30°).](../results/figures/synthetic_NNY.png){width=75%}

![Ablation on the synthetic sphere: as in the paper's Fig. 11, isotropy alone fails near the rim and visibility alone is weak; all three together are best.](../results/figures/ablation_synthetic.png){width=100%}

![Specular-only sphere {N,Y}: non-linear camera and ambient light. The specular variant is accurate wherever highlights are observed; near the rim the normal can lean further than any half vector and the estimate fails. The diffuse version and standard PS fail almost everywhere.](../results/figures/specular_NY.png){width=85%}

![DiLiGenT cow (metallic paint): consensus 12.4°, specular variant 11.1°, standard PS 26.3°.](../results/figures/diligent_cow_96lights.png){width=85%}

![DiLiGenT harvest: consensus 19.8° vs standard PS 30.5°. All methods fail in the deep folds, where cast shadows and inter-reflections dominate.](../results/figures/diligent_harvest_96lights.png){width=85%}

![Failure case, DiLiGenT bear: consensus is worse than standard PS (10.2° vs 7.8°).](../results/figures/diligent_bear_96lights.png){width=85%}

![Ablation on DiLiGenT cat, 96 lights.](../results/figures/ablation_diligent_cat_96lights.png){width=100%}

# 5. Discussion

**Simulation.** The central claim of the paper is reproduced. The consensus method is almost unaffected by a non-linear camera, non-Lambertian diffuse reflectance and ambient light, with about 0.5° in all 8 settings. Standard PS is exact only in the ideal {Y,Y,N} case. This holds because the three constraints only *compare* intensities, and a monotonic camera curve or a constant ambient offset does not change their order.

Our consensus errors are slightly lower than the paper's (0.5° vs 0.7°). Our standard PS errors are higher in the combined settings. Both differences come from the simulation choices the paper does not specify: our curves are stronger and add up when combined, and the paper uses a different sphere size and different lights.

**Ablation.** On the sphere we see the paper's pattern. Monotonicity alone is good but has scattered larger errors. Isotropy alone has a very low median but fails near the rim, where normals point outward. Visibility alone is far too weak. Together they give the best mean. On the real cat object, monotonicity alone is already slightly better on the mean than all three. With 16-bit real data and noise, our fixed similarity threshold lets the isotropy term pull some pixels the wrong way. Tuning $\tau$ and $\lambda_3$ per dataset would probably help, but the paper gives no guidance.

**Real data.** The method clearly helps on the non-Lambertian, non-glossy or metallic-paint objects: cow (−14°), harvest (−11°), goblet (−6°), reading and pot2. It is roughly equal on near-Lambertian ones (ball, cat, pot1). It is worse on bear.

The paper itself says the method handles surfaces that are *either* diffuse *or* specular, not both. Glossy highlights on top of a diffuse layer break monotonicity with respect to $\mathbf n\cdot\mathbf l$, because the highlight peaks near the half vector. The method then trusts the highlight ordering, while least squares averages it out. Bear is also known to have problems in its first 20 DiLiGenT images, which later papers often discard; we kept all images.

**Specular lobes.** On the simulated metal spheres the variant does what the paper claims. Near the centre it reaches about 1° in all four settings, and like the diffuse method it does not care about the camera curve or ambient light. The diffuse version fails there (18°), because a highlight is brightest when $\mathbf n$ is near $\mathbf h$, not near $\mathbf l$, so its monotonicity pairs point the wrong way. Standard PS fails completely (25–33°). The error grows towards the rim (whole sphere 13–16°). This is a geometric limit, not a bug: $\mathbf h$ lies halfway between $\mathbf l$ and $\mathbf v$, so even lights at 90° give half vectors only up to 45° from the view direction. A normal that leans further than every half vector is outside all the cones, the constraints only tell its direction, not how far it leans, and the few observations there are weak highlight tails. The paper does not discuss this; it would need lights behind the object or a diffuse cue.

On DiLiGenT the variant is worse on average (12.0° vs 11.4°) and better only on *cow* (−1.2°) and equal on *pot2*. These objects have a diffuse body plus highlights, and the variant assumes specular reflection only, so the diffuse part now breaks *its* monotonicity. This confirms the paper's own limitation: each version needs the reflection type it assumes, and handling both at once needs a separation step first (the paper suggests colour subspaces).

Using 50 instead of 96 lights costs about 0.4° on average, consistent with the paper's analysis that accuracy improves with more lights.

**Remaining gap to state of the art.** An 11.4° average is far from modern learning-based methods (below 7°). This is expected for a 2010 per-pixel method, which also has no cast-shadow or inter-reflection handling.

# 6. Reproducibility checklist

- [x] **Code:** provided and documented (`README.md`, docstrings, `algorithm.txt`).
- [x] **Data:** synthetic data generated by the code. DiLiGenT is not shipped because of its size; download and preparation steps are in `data/README-data.txt` and `data/prepare_data.sh`.
- [x] **Environment:** `requirements.txt` (numpy, scipy, matplotlib, opencv-python-headless).
- [x] **Run instructions:** a single command, `bash run.sh` on macOS/Linux or `run.bat` on Windows (both call `run.py`, which sets up a private `.venv`), with no file editing needed and relative paths only. A run writes to `results/full/` (or `results/quick/` with `--quick`), so the submitted reference results in `results/metrics.csv` and `results/figures/` are never overwritten. Without DiLiGenT only the synthetic experiments run, with a warning. The only option is `--quick`, a 1-minute check.
- [x] **Random seeds:** seed 0 (`SEED` in `code/main.py`), used for the light directions and the 50-light subset via `numpy.random.default_rng`.
- [x] **Expected outputs:** Tables 1–4 above, also listed in `README.md` and in the reference file `results/metrics.csv`; a fresh run writes the same numbers to `results/full/metrics.csv`. Runtimes are measured for every method, including standard PS.
