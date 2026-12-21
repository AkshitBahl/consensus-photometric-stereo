"""Run all experiments of the reproduction.

  python3 code/main.py                    # everything (synthetic + DiLiGenT + ablation)
  python3 code/main.py --exp synthetic    # only the simulation table (paper Fig. 6)
  python3 code/main.py --exp specular     # only the specular-lobe spheres (paper Sec. 2.1)
  python3 code/main.py --quick            # small/fast version for a smoke test

Outputs go to results/full/ (or results/quick/ with --quick), each with
metrics.csv and figures/. The submitted reference results in results/metrics.csv
and results/figures/ are never overwritten unless you pass --out-dir results.
Real-data experiments (--exp diligent / ablation) stop with an error if the
DiLiGenT dataset is missing.
"""

# adding imports

import argparse # reads command options
import csv # writes result table metrics.csv
import os # handles file paths
import sys # can stop the program if DiLiGenT is missing
import time # measures runtime

import numpy as np #does fast math on big list of numbers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# for drawing figures
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt  

from consensus_ps import consensus_ps, valid_observations, SPECULAR_PARAMS  # paper's method, dropping shadowed observations, specular-lobe settings
from standard_ps import standard_ps  # baseline method
import synthetic as syn  # makes spheres, lights, renders them, and makes specular highlights
import utils  # loads data, measures angular error, saves figures, etc.




# the 10 DiLiGenT objects (our choice of real data: the paper used its own scenes, DiLiGenT came out in 2016)
DILIGENT_OBJECTS = ["ballPNG", "bearPNG", "buddhaPNG", "catPNG", "cowPNG",
                    "gobletPNG", "harvestPNG", "pot1PNG", "pot2PNG", "readingPNG"]




# ablation experiments
ABLATIONS = {  # paper Fig. 11
    "all three": dict(), # normal setting
    "only monotonicity": dict(lam2=0.0, lam3=0.0), # sets visibility and isotropy weights to 0
    "only visibility": dict(lam1=0.0, lam3=0.0), # sets monotonicity and isotropy weights to 0
    "only isotropy": dict(lam1=0.0, lam2=0.0), # sets monotonicity and visibility weights to 0
}




# runs any function and gives back the time it took to run it
def timed(fn, *args, **kwargs):
    """Run fn and also return its wall-clock time in seconds."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0




# takes a list of errors (one per pixel) and returns the mean and median of those errors
def stats(err):
    return float(np.mean(err)), float(np.median(err))





# to draw the results, we need to save the normals and the angular error as images
def save_maps(path, title, mask, n_gt, results):
    """results: list of (name, normals, err)."""

    # num of columns in the figure: 1 for the ground truth + 1 for each method
    cols = 1 + len(results)


    # finds where the object is in the image (mask) and crops the figure to that region
    ys, xs = np.where(mask)
    pad = 3
    crop = (slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1))


    # makes a figure with 2 rows and cols columns, the first row is the normals and the second row is the angular error
    fig, ax = plt.subplots(2, cols, figsize=(3 * cols, 6))


    # top-left shows the true normals, bottom-left is empty (no angular error for the ground truth)
    ax[0, 0].imshow(utils.normals_to_image(n_gt, mask)[crop]); ax[0, 0].set_title("ground truth")
    ax[1, 0].axis("off")

    # for each method, show the normals and the angular error
    for c, (name, n, err) in enumerate(results, start=1):
        ax[0, c].imshow(utils.normals_to_image(n, mask)[crop])
        ax[0, c].set_title(f"{name}\nmean {err.mean():.2f}°")
        img, vmax = utils.error_to_image(err, mask)
        im = ax[1, c].imshow(img[crop], cmap="jet", vmin=0, vmax=vmax)
        ax[1, c].set_title("angular error [deg]")
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])


    # add a colorbar for the angular error row, and save the figure to the specified path
    fig.colorbar(im, ax=ax[1, :].tolist(), shrink=0.8)
    fig.suptitle(title)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)





# the three experiments on computer-made spheres.
def run_synthetic(args, rows):

    #make images of spheres with random lights, and run both the consensus method and the standard photometric stereo method on them, measuring the angular error of the normals they produce
    rng = np.random.default_rng(args.seed)
    N, mask = syn.sphere_normals(args.sphere_size)
    L = syn.random_lights(args.nlights, rng)
    print(f"[synthetic] sphere {args.sphere_size}px ({len(N)} normals), {len(L)} lights")

    # for each setting of linear/non-linear response, Lambertian/non-Lambertian, and ambient/no ambient, render the sphere and run both methods
    for st in syn.SETTINGS:
        tag = "{" + ",".join(st) + "}"

        # I holds every pixel's intensity for every light, given the normals N and lights L, and the settings st
        I = syn.render(N, L, linear=st[0] == "Y", lambertian=st[1] == "Y", ambient=st[2] == "Y")

        # find which observations are valid (not shadowed or saturated)
        valid = valid_observations(I)

        # run the consensus method
        n_ours, t_ours = timed(consensus_ps, I, L, valid, workers=args.workers)

        # run the standard photometric stereo method
        n_std, t_std = timed(standard_ps, I, L, valid)

        # measure the angular error of the normals produced by both methods
        e_ours, e_std = utils.angular_error_deg(n_ours, N), utils.angular_error_deg(n_std, N)

        # save the results to the rows list, which will be written to metrics.csv later
        for meth, e, t in [("consensus", e_ours, t_ours), ("standard PS", e_std, t_std)]:
            m, md = stats(e)
            rows.append(dict(experiment="synthetic", scene=tag, method=meth, n_lights=len(L),
                             mean_deg=round(m, 3), median_deg=round(md, 3), runtime_s=round(t, 3)))


        # print the results to the console and save the normals and angular error maps as images
        print(f"  {tag}  consensus {stats(e_ours)[0]:.3f}/{stats(e_ours)[1]:.3f}  "
              f"standard {stats(e_std)[0]:.3f}/{stats(e_std)[1]:.3f}  ({t_ours:.1f}s)")
        save_maps(os.path.join(utils.FIG_DIR, f"synthetic_{''.join(st)}.png"),
                  f"Synthetic sphere {tag} (linear response, Lambertian, ambient)", mask, N,
                  [("consensus", n_ours, e_ours), ("standard PS", n_std, e_std)])



    # make a figure showing the random light directions used in the synthetic experiments
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False)); ax.scatter(L[:, 0], L[:, 1], s=8)
    ax.set_aspect("equal"); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_title("light directions"); fig.savefig(os.path.join(utils.FIG_DIR, "synthetic_lights.png"), dpi=110)
    plt.close(fig)





# the shiny spheres experiment, which uses a Cook-Torrance specular lobe to simulate metal-like reflections
def run_specular(args, rows):
    """Specular-only (metal-like) spheres, paper Sec. 2.1. The paper shows only a
    qualitative result (Fig. 12, clip scene), we measure it on simulated spheres."""


    rng = np.random.default_rng(args.seed)
    N, mask = syn.sphere_normals(args.sphere_size)


    # Highlights only appear where n is close to h, and h lies halfway between l and v,
    # so we spread the lights over the whole camera-facing hemisphere.

    L = syn.random_lights(args.nlights, rng, max_polar_deg=90.0)

    # how much each true normal leans away from the camera
    tilt = np.degrees(np.arccos(np.clip(N[:, 2], -1, 1)))


    # central marks pixels leaning less than 30 degrees away from the camera. Half vectors reach at most 45 degrees, so only there can a highlight be seen at all
    central = tilt < 30.0

    # for each of the 4 settings {linear camera, room light}, it renders a metal-like sphere and drops shadows.
    print(f"[specular] sphere {args.sphere_size}px, {len(L)} lights, Cook-Torrance lobe (m={syn.M_SPEC})")
    for st in syn.SPEC_SETTINGS:
        tag = "{" + ",".join(st) + "}"
        I = syn.render_specular(N, L, linear=st[0] == "Y", ambient=st[1] == "Y")
        valid = valid_observations(I)

        # runs three methods on the same photos: the shiny version (SPECULAR_PARAMS), the normal version, and standard PS.
        n_spec, t_spec = timed(consensus_ps, I, L, valid, params=SPECULAR_PARAMS, workers=args.workers)
        n_diff, t_diff = timed(consensus_ps, I, L, valid, workers=args.workers)
        n_std, t_std = timed(standard_ps, I, L, valid)


        res = [("consensus, specular (h)", n_spec, t_spec), ("consensus, diffuse (l)", n_diff, t_diff),
               ("standard PS", n_std, t_std)]

        # for each method, writes two rows: the error over the centre only, and over the whole sphere
        msg = []
        for meth, n, t in res:
            e = utils.angular_error_deg(n, N)
            for region, sel in [("tilt<30", central), ("whole sphere", np.ones_like(central))]:
                m, md = stats(e[sel])
                rows.append(dict(experiment="specular", scene=f"{tag} {region}", method=meth, n_lights=len(L),
                                 mean_deg=round(m, 3), median_deg=round(md, 3), runtime_s=round(t, 3)))
            msg.append(f"{meth} {stats(e[central])[0]:.2f}/{stats(e)[0]:.2f}")

        # prints results and save pictures
        print(f"  {tag}  (mean tilt<30 / whole)  " + "  ".join(msg))
        save_maps(os.path.join(utils.FIG_DIR, f"specular_{''.join(st)}.png"),
                  f"Specular-only sphere {tag} (linear response, ambient)", mask, N,
                  [(meth, n, utils.angular_error_deg(n, N)) for meth, n, _ in res])





# the rule test
def run_ablation_synthetic(args, rows):

    # renders one hard sphere: non-linear camera, non-Lambertian surface, with room light ({N,N,Y})

    rng = np.random.default_rng(args.seed)
    N, mask = syn.sphere_normals(args.sphere_size)
    L = syn.random_lights(args.nlights, rng)
    I = syn.render(N, L, linear=False, lambertian=False, ambient=True)


    valid = valid_observations(I)


    print("[ablation] synthetic {N,N,Y}")

    # runs consensus 4 times, once per entry of ABLATIONS (all three rules, then each rule alone).
    res = []
    for name, p in ABLATIONS.items():
        n, t = timed(consensus_ps, I, L, valid, params=p, workers=args.workers)
        e = utils.angular_error_deg(n, N)
        m, md = stats(e)
        rows.append(dict(experiment="ablation", scene="synthetic {N,N,Y}", method=name, n_lights=len(L),
                         mean_deg=round(m, 3), median_deg=round(md, 3), runtime_s=round(t, 3)))
        print(f"  {name:18s} {m:.3f}/{md:.3f}")
        res.append((name, n, e))


    save_maps(os.path.join(utils.FIG_DIR, "ablation_synthetic.png"),
              f"Effect of each constraint (synthetic {{N,N,Y}}, {len(L)} lights)", mask, N, res)





# find the dataset folder for DiLiGenT, which is expected to be in data/DiLiGenT/pmsData
def diligent_dir():
    for cand in [utils.data_file("DiLiGenT", "pmsData"), utils.data_file("pmsData")]:
        if os.path.isdir(cand):
            return cand
    return None



# runs the diligent experiments
def run_diligent(args, rows, ablation_obj="catPNG"):
    root = diligent_dir()
    if root is None:
        print("[diligent] data/DiLiGenT/pmsData not found, skipping (see data/README-data.txt)")
        return
    for nl in [int(x) for x in str(args.diligent_lights).split(",")]:
        run_diligent_once(args, rows, root, nl, ablation_obj if nl == 96 or args.exp == "ablation" else None)





#one round over the diligent objects
def run_diligent_once(args, rows, root, nl, ablation_obj):

    #for the 50-light round, it picks 50 of the 96 photos at random, without repeats, using the seed. So it's always the same 50.

    rng = np.random.default_rng(args.seed)
    light_ids = None
    if nl < 96:
        light_ids = np.sort(rng.choice(96, nl, replace=False))


    # which objects to use: all 10 or just the ones listed with --objects

    objects = args.objects.split(",") if args.objects else DILIGENT_OBJECTS

    # with --exp ablation, only cat
    if args.exp == "ablation":
        objects = [ablation_obj]

    # with --quick, only the first 2 objects plus cat
    if args.quick:
        objects = objects[:2] + ([ablation_obj] if ablation_obj and ablation_obj not in objects[:2] else [])

    # for each object, if its folder is missing, it skips it with a message.
    for obj in objects:
        path = os.path.join(root, obj)
        if not os.path.isdir(path):
            print(f"[diligent] {obj} missing, skipped"); continue


        # loads the object, that gives I (brightness of each object pixel in each photo), L (light directions), N (true normals) and mask (where the object is).
        d = utils.load_diligent(path, downsample=args.downsample, light_ids=light_ids)
        I, L, N, mask = d["I"], d["L"], d["N_gt"], d["mask"]


        # drops shadows and burnt-out (saturated) values
        valid = valid_observations(I, d["sat"])


        # runs consensus and standard PS with the stopwatch and measures their errors, the same as on the spheres
        n_ours, t_ours = timed(consensus_ps, I, L, valid, workers=args.workers)
        n_std, t_std = timed(standard_ps, I, L, valid)
        e_ours, e_std = utils.angular_error_deg(n_ours, N), utils.angular_error_deg(n_std, N)


        name = obj.replace("PNG", "")
        tag = f"{name}_{len(L)}lights"


        #two lists: methods for the table, maps for the picture.
        methods = [("consensus", e_ours, t_ours), ("standard PS", e_std, t_std)]
        maps = [("consensus", n_ours, e_ours), ("standard PS", n_std, e_std)]



        # in the 96-light round of a normal run, it also runs the shiny version and adds it to both lists.
        if args.exp in ("all", "diligent") and len(L) == 96:
            # Specular-lobe variant (Sec. 2.1) on the same input, all 96 lights only.
            n_spec, t_spec = timed(consensus_ps, I, L, valid, params=SPECULAR_PARAMS, workers=args.workers)
            e_spec = utils.angular_error_deg(n_spec, N)
            methods.append(("consensus (specular)", e_spec, t_spec))
            maps.insert(1, ("consensus (specular)", n_spec, e_spec))



        # one table row per method.
        for meth, e, t in methods:
            m, md = stats(e)
            rows.append(dict(experiment="diligent", scene=name, method=meth, n_lights=len(L),
                             mean_deg=round(m, 3), median_deg=round(md, 3), runtime_s=round(t, 3)))


        
        print(f"[diligent {len(L)} lights] {name:8s} {len(N)} px  "
              + "  ".join(f"{m} {stats(e)[0]:.2f}/{stats(e)[1]:.2f}" for m, e, _ in methods) + f"  ({t_ours:.0f}s)")
        save_maps(os.path.join(utils.FIG_DIR, f"diligent_{tag}.png"), f"DiLiGenT {name}, {len(L)} lights", mask, N, maps)

        if args.exp in ("all", "ablation") and obj == ablation_obj:
            res = []
            for an, p in ABLATIONS.items():
                if an == "all three":
                    n, t = n_ours, t_ours
                else:
                    n, t = timed(consensus_ps, I, L, valid, params=p, workers=args.workers)
                e = utils.angular_error_deg(n, N)
                m, md = stats(e)
                rows.append(dict(experiment="ablation", scene=f"diligent {name}", method=an, n_lights=len(L),
                                 mean_deg=round(m, 3), median_deg=round(md, 3), runtime_s=round(t, 3)))
                print(f"  ablation {an:18s} {m:.2f}/{md:.2f}")
                res.append((an, n, e))
            save_maps(os.path.join(utils.FIG_DIR, f"ablation_diligent_{tag}.png"),
                      f"Effect of each constraint (DiLiGenT {name}, {len(L)} lights)", mask, N, res)






def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", choices=["all", "synthetic", "specular", "diligent", "ablation"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="processes (0 = all CPU cores)")
    ap.add_argument("--nlights", type=int, default=50, help="lights in the simulation (paper: ~50)")
    ap.add_argument("--sphere-size", type=int, default=128)
    ap.add_argument("--diligent-lights", default="96,50",
                    help="comma list: run DiLiGenT with all 96 lights and with a random subset of 50 (paper used ~50)")
    ap.add_argument("--downsample", type=int, default=1, help="DiLiGenT image downsampling factor")
    ap.add_argument("--objects", default="", help="comma list of DiLiGenT objects, e.g. ballPNG,catPNG")
    ap.add_argument("--quick", action="store_true", help="small sizes for a fast smoke test")
    ap.add_argument("--out-dir", default=None,
                    help="where metrics.csv and figures/ go (default: results/full, or results/quick with --quick; "
                         "the submitted reference results in results/ are only replaced with --out-dir results)")

    
    args = ap.parse_args()


    if args.quick:
        args.sphere_size, args.downsample, args.diligent_lights = 48, 8, "96"


    args.workers = args.workers or os.cpu_count()
    out_dir = args.out_dir or os.path.join(utils.RESULTS_DIR, "quick" if args.quick else "full")


    # if you asked for a real-photo experiment but the data is missing, it stops with an error and writes nothing.
    if args.exp in ("diligent", "ablation") and diligent_dir() is None:
        sys.exit(f"ERROR: --exp {args.exp} needs DiLiGenT in data/DiLiGenT/pmsData/ "
                 "(see data/README-data.txt). Nothing was run or written.")


    # sets the random seeds.
    utils.set_seed(args.seed)

    # creates output folder and its figures/ subfolder
    utils.set_output_dir(out_dir)



    # an empty table rows and start time. Now it runs the experiments and each one adds its rows to the same table.
    rows = []
    t0 = time.time()

    if args.exp in ("all", "synthetic"):
        run_synthetic(args, rows)

    if args.exp in ("all", "specular"):
        run_specular(args, rows)

    if args.exp in ("all", "ablation"):
        run_ablation_synthetic(args, rows)

    if args.exp in ("all", "diligent", "ablation"):
        run_diligent(args, rows)



    #writes the table to metrics.csv. The header is the 7 column names, then one line per row
    out_csv = os.path.join(out_dir, "metrics.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "scene", "method", "n_lights",
                                          "mean_deg", "median_deg", "runtime_s"])
        w.writeheader(); w.writerows(rows)

    #prints where everything was saved, how many rows, and the total time.
    print(f"wrote {out_csv} ({len(rows)} rows) and {utils.FIG_DIR}  (total {time.time() - t0:.0f}s)")

    # warns if DiLiGenT was missing, so only the synthetic experiments ran.
    if args.exp == "all" and diligent_dir() is None:
        print("WARNING: DiLiGenT was not found, so only the synthetic experiments ran. "
              "See data/README-data.txt to add the real data.")







if __name__ == "__main__":
    main()
