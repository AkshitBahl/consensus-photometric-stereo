# Consensus Photometric Stereo: a reproduction

Reproduction of

> T. Higo, Y. Matsushita, K. Ikeuchi. **Consensus Photometric Stereo.** IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2010, pp. 1157–1164. (`paper.pdf`)

Project members: Akshit Bahl, Sheharyar Asif Abbasi, Fahad Ali (Computer Vision course project).

The method estimates a surface normal per pixel from ~50 photos taken under different known light directions. It does not assume a Lambertian (perfectly matte) surface. It only uses three properties of the reflectance: **monotonicity** (brighter means facing the light more), **visibility** (a lit point faces its light) and **isotropy** (equal brightness means equal angle to those lights). These become a per-pixel energy that is minimised with Levenberg–Marquardt. The pseudocode is in `algorithm.txt`.

We also implement the paper's **specular-lobe variant** (Sec. 2.1) for shiny, metal-like surfaces: monotonicity and isotropy use the half vector `h = (l + v)/|l + v|` instead of the light direction `l`, and `λ3 = 30`. Use it with `consensus_ps(I, L, valid, params=SPECULAR_PARAMS)`.

## How to run (step by step)

The same 4 steps work on **Windows, macOS and Linux**. Only the command in step 4 is different.

### Step 1. Install Python
You need **Python 3.10 or newer** and internet for the first run (it downloads 4 packages).
- **Windows:** install it from <https://www.python.org/downloads/>. In the installer, tick **"Add python.exe to PATH"**.
- **macOS:** `python3` is usually there already. If not, install it from python.org or with `brew install python`.
- **Linux:** use your package manager, e.g. `sudo apt install python3 python3-venv`.

Check it in a terminal (Windows: Command Prompt or PowerShell): `python --version` (Windows) or `python3 --version` (macOS/Linux).

### Step 2. Unzip the project
Unzip the archive anywhere. Open a terminal **inside** the `consensus-photometric-stereo` folder (the one that contains `run.sh`, `run.bat` and `run.py`).

### Step 3. Add the DiLiGenT dataset (real photos, about 1 GB)
1. Download `DiLiGenT.zip` from <https://sites.google.com/site/photometricstereodata/single>. It has to be downloaded by hand; there is no direct link.
2. Put the zip, without unzipping it, into the `data/` folder, so you have `data/DiLiGenT.zip`. The run unpacks it by itself the first time.
   - Already unpacked it? Then make sure the folders look like `data/DiLiGenT/pmsData/ballPNG/`, `.../catPNG/`, and so on (10 object folders).
3. You can skip this step. The computer-made sphere experiments still run; the real-photo part is skipped with a warning.

### Step 4. Run it with one command

| System | Full run (~12 min) | Quick check (~1 min) |
|---|---|---|
| **macOS / Linux** (Terminal) | `bash run.sh` | `bash run.sh --quick` |
| **Windows, Command Prompt** | `run.bat` | `run.bat --quick` |
| **Windows, PowerShell** | `.\run.bat` | `.\run.bat --quick` |
| **Any system** (alternative) | `python run.py` (or `py run.py`, `python3 run.py`) | add `--quick` |

**What the command does, in order:**
1. **Makes a private Python environment** in the `.venv/` folder (only the first time) and installs `requirements.txt` into it. This keeps the project's packages separate from the rest of your computer.
2. **Unpacks** `data/DiLiGenT.zip` if it is there and not unpacked yet.
3. **Runs all experiments** (`code/main.py`) and saves the numbers and pictures. See "Where results go" below.

### If something goes wrong
- **Windows says "Windows Subsystem for Linux has no installed distributions"**: you typed `bash run.sh`. Windows has no `bash`, so it tries to start WSL (a built-in Linux). Use `run.bat` instead.
- **"Python 3 was not found" or `python` is not recognised (Windows)**: reinstall Python and tick "Add python.exe to PATH", then open a new terminal.
- **"externally-managed-environment" (macOS with Homebrew, or Linux)**: this happens when packages are installed straight into the system Python. `run.py` avoids it by using `.venv/`. If you still see it, you probably ran `pip` yourself; just use the commands above.
- **"could not create .venv" (Ubuntu/Debian)**: install the venv package with `sudo apt install python3-venv`, then run again.
- **You prefer to make the environment yourself**, or you already use conda:

  | System | Commands |
  |---|---|
  | macOS / Linux | `python3 -m venv .venv` then `source .venv/bin/activate` then `bash run.sh` |
  | Windows, Command Prompt | `py -m venv .venv` then `.venv\Scripts\activate.bat` then `run.bat` |
  | Windows, PowerShell | `py -m venv .venv` then `.venv\Scripts\Activate.ps1` then `.\run.bat` |

  Inside an active environment, `run.py` uses it and does not make a new one. `--no-venv` installs into the current Python instead.
- **The real-photo experiments were skipped**: check step 3. If you asked for a real-data experiment directly (`--exp diligent` or `--exp ablation`) without the dataset, the run stops with an error and writes nothing, on purpose.

All paths are relative to the project folder, so nothing has to be edited in the code.

### Where results go
`results/metrics.csv` and `results/figures/` hold our **submitted reference results**. A run never overwrites them: the full run writes to `results/full/` and the quick run to `results/quick/` (each with its own `metrics.csv` and `figures/`), so you can compare a fresh run with the reference (all columns except the last one, `runtime_s`, which depends on the machine). Use `--out-dir results` only if you really want to replace the reference.

Useful options of `code/main.py`:

| option | default | meaning |
|---|---|---|
| `--exp` | `all` | `synthetic`, `specular`, `diligent`, `ablation` or `all` |
| `--out-dir` | `results/full` | where `metrics.csv` and `figures/` go (`results/quick` with `--quick`) |
| `--seed` | `0` | seed for the light directions and the 50-light subset |
| `--nlights` | `50` | lights in the simulation |
| `--diligent-lights` | `96,50` | DiLiGenT runs: all 96 lights, then a random subset of 50 |
| `--downsample` | `1` | keep every k-th DiLiGenT pixel |
| `--objects` | all 10 | e.g. `ballPNG,catPNG` |
| `--workers` | all cores | parallel processes |

## Layout

```
run.sh / run.bat      one-command entry points (macOS/Linux / Windows), both call run.py
run.py                venv + requirements + data unpacking, then code/main.py
code/main.py          experiments, tables and figures
code/consensus_ps.py  the paper's method (diffuse and specular-lobe variants)
code/standard_ps.py   Lambertian baseline (Woodham 1980)
code/synthetic.py     sphere renderer for the simulation (paper Sec. 4.1) and specular-only spheres
code/utils.py         paths, data loader, metric, plotting helpers
data/                 README-data.txt + prepare_data.sh (DiLiGenT is not shipped)
results/metrics.csv   all numbers (submitted reference run, seed 0)
results/figures/      normal maps and error maps (reference run)
results/full/         written by a full run (not in the archive)
results/quick/        written by a --quick run (not in the archive)
algorithm.txt         pseudocode
report.pdf            report
```

## Expected numbers (seed 0)

Angular error in degrees (mean / median). A fresh run should reproduce these to the last digit, because the method is deterministic given the seed (on a different CPU or library version a median can differ by 0.001).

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

**Specular-only spheres (paper Sec. 2.1).** {linear response, ambient light}; mean / median for normals within 30° of the view direction, and the mean over the whole sphere.

| setting | specular variant (h) | diffuse version (l) | standard PS | specular variant, whole sphere |
|---|---|---|---|---|
| {Y,N} | 1.22 / 0.83 | 18.49 / 19.57 | 32.80 / 34.97 | 16.45 |
| {N,N} | 1.03 / 0.69 | 18.01 / 19.08 | 30.92 / 32.56 | 13.47 |
| {Y,Y} | 1.22 / 0.82 | 18.47 / 19.56 | 27.45 / 28.67 | 16.40 |
| {N,Y} | 1.17 / 0.79 | 18.35 / 19.41 | 24.54 / 25.48 | 15.73 |

**DiLiGenT, mean error, 96 lights:** average over 10 objects is **11.37** for consensus and 15.04 for standard PS. The per-object numbers are in `results/metrics.csv`. Examples: cat 7.32 vs 7.93, cow 12.35 vs 26.30, harvest 19.77 vs 30.53. The specular variant averages 12.04; it is best only on cow (11.12).

## Hardware and runtime

Cloud VM with an Intel Xeon @ 2.30 GHz (4 vCPU), 15 GB RAM and no GPU; Python 3.13. The full `run.sh` takes about 12 minutes. One DiLiGenT object at full resolution with 96 lights takes 8–30 s. For comparison, the paper reports 592 s for a 480×490 image on one core.
