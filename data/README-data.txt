DATA
====

1) Synthetic spheres (paper Sec. 4.1)
   Generated on the fly by code/synthetic.py. Nothing to download.

2) DiLiGenT benchmark (real photos with ground-truth normals)
   Shi et al., "A Benchmark Dataset and Evaluation for Non-Lambertian and
   Uncalibrated Photometric Stereo", CVPR 2016.
   Page: https://sites.google.com/site/photometricstereodata/single

   Steps:
     a. Download DiLiGenT.zip from the page above.
     b. Put it in this folder as data/DiLiGenT.zip.
     c. Nothing else: run.sh / run.bat / run.py unpack it automatically
        (or run  bash data/prepare_data.sh  yourself).
   Result: data/DiLiGenT/pmsData/<object>PNG/ with 96 16-bit PNG images,
   light_directions.txt, light_intensities.txt, mask.png and Normal_gt.mat.

   The dataset is too large to ship in the zip, so only this pointer is included.
   The paper's own real scenes were never released, so DiLiGenT replaces them.

Preprocessing (done in code/utils.py::load_diligent and code/consensus_ps.py):
   - every image divided by its light intensity (per RGB channel), then RGB averaged to grey
   - optional downsampling (every k-th pixel; flag --downsample, default 1 = none), only pixels inside mask.png used
   - run with all 96 lights, and again with 50 lights chosen at random with the seed
     (the paper used ~50 images; flag --diligent-lights)
   - saturated observations (raw value >= 99.5% of 65535) and shadowed observations
     (o <= o_min + 0.02*(o_max - o_min) per pixel) are excluded, for both methods
