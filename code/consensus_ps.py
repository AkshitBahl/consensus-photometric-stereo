"""Consensus Photometric Stereo (Higo, Matsushita, Ikeuchi, CVPR 2010).

For every pixel we build three kinds of constraints from the ORDER of its
intensities under the different lights, turn them into an energy, and minimise
it with Levenberg-Marquardt:

  E(n) = l1*E1 (monotonicity) + l2*E2 (visibility) + l3*E3 (isotropy) + (1-|n|^2)^2

  E1 = 1/N1 sum_{(i,j): o_i > o_j} s(n.(l_i - l_j))     (eq. 10)
  E2 = 1/N2 sum_i                  s(n.l_i)             (eq. 11)
  E3 = 1/sum|S| sum_S sum_{j in S} (n.l_j - mean_S n.l)^2  (eq. 12)
  s(x) = (1 - k x) / (1 + exp(t x))                     (Fig. 5)

Specular lobes (Sec. 2.1): for surfaces with only specular reflection the
brightness grows with n.h, where h = (l + v)/|l + v| is the half vector between
the light l and the view direction v. Monotonicity and isotropy then use h in
place of l; visibility still uses n.l > 0. The paper changes only lam3 to 30.
Use params=SPECULAR_PARAMS for this variant.
"""


# adding all the imports 

import multiprocessing as mp

import numpy as np
from scipy.optimize import least_squares # for the Levenberg-Marquardt solver
from scipy.special import expit # sigmoid function, numerically stable




DEFAULT_PARAMS = dict(
    k=5.0, t=50.0, NM=8,                 # (paper) k: how fast the penalty grows when a rule is broken, t: how sharp the switch at 0 is, NM: how many darker observations to use for monotonicity
    lam1=8.0, lam2=1.0, lam3=300.0,      # (paper) weights for the three terms in the energy function
    tau_sim=0.01,    # (ours, not in the paper) threshold for deciding whether brightness values are similar
    iso_size=3,      # (ours, paper only says "more than two") number of observations in each isotropy group
    specular=False,  # Indicates whether the surface is specular, so if yes, uses half vector h
    view=(0.0, 0.0, 1.0),  # direction from the surface towards the camera (+z); the camera itself looks along -z.
)

SPECULAR_PARAMS = dict(specular=True, lam3=30.0)   # paper, Sec. 4: lam3 = 30 for specular objects





#This function calculates half vectors for all the light directions.
def half_vectors(L, view=(0.0, 0.0, 1.0)):
    """h = (l + v) / |l + v| for every light direction l (rows of L)."""

    H = L + np.asarray(view, dtype=np.float64)[None] #converts the viewing direction into a NumPy array of floating-point numbers.  [0.0, 0.0, 1.0]. [None] adds a new dimension.

    return H / np.linalg.norm(H, axis=1, keepdims=True).clip(1e-12) # This normalizes every half vector. norm calculates the length of each row. result is a collection of unit half vectors.

    




# This function calculates the penalty function used in the monotonicity and visibility constraints.
def s_func(x, k, t):

    sig = expit(-t * x)                      # 1 / (1 + exp(t x)), numerically stable

    #Because directly calculating exponentials can sometimes cause numerical problems when the values become very large.
    #expit() is a more numerically stable implementation.

    s = (1.0 - k * x) * sig                  # s = (1 - k x) / (1 + exp(t x)), the penalty function.
    ds = -k * sig + (1.0 - k * x) * (-t) * sig * (1.0 - sig)  # This calculates the derivative of the penalty function

    #The Levenberg–Marquardt optimizer needs information about how the energy changes when the normal changes.
    # The derivative helps the optimizer understand which direction to move to reduce the energy.

    return s, ds 





# this function's job is to construct the three constraint sets:
#Monotonicity: D
#Visibility: V
#Isotropy: C

def build_constraints(o, L, p, H=None):
    """o: (m,) valid intensities of one pixel, L: (m,3) their lights.
    H: (m,3) vectors used by monotonicity and isotropy (half vectors for the
    specular variant); defaults to L (diffuse case).
    p is the dictionary containing the parameters for the algorithm.

    Returns D (monotonicity difference vectors), V (visibility lights) and
    C (isotropy rows h_j - mean_S h, one per member of each set)."""

    # If no half vectors are provided, the function uses the original light directions.
    # This happens for diffuse surfaces.
    # For specular surfaces, H is provided, so it uses half vectors instead.
    if H is None:
        H = L


    #This sorts the intensity values in ascending order.
    order = np.argsort(o)


    #This sorts all three arrays using the same ordering.
    o_s, L_s, H_s = o[order], L[order], H[order]

    # Calculates the number of valid observations.
    m = len(o_s)

    #Calculates the threshold for deciding whether intensities are similar.
    tau = p["tau_sim"] * o_s[-1]




    # Monotonicity: for each o_i take the NM closest darker observations that
    # are clearly darker (not "similar", those go to the isotropy term).
    D = []
    if p["lam1"] > 0:

        #For every intensity, we want to find the observations that are clearly darker.
        last = np.searchsorted(o_s, o_s - tau, side="left") - 1    # last index with o_j < o_i - tau. The variable last stores the index of the last clearly darker observation.

        # The algorithm selects the closest darker observations first.
        for d in range(p["NM"]):
            j = last - d
            ok = j >= 0
            D.append(H_s[ok] - H_s[j[ok]]) # This calculates the difference between the light directions (half vectors for specular) of the current observation and its selected darker observations. These differences are stored in D.

        #Instead of comparing every observation with every darker observation, the algorithm only selects the NM closest darker observations.
        # This limits the number of constraints and focuses on nearby intensity relationships.

        D = np.concatenate(D) if D else np.zeros((0, 3))
    else:
        D = np.zeros((0, 3))



    # Isotropy: windows of iso_size consecutive sorted values with small spread.
    # It assumes the material is isotropic: brightness depends only on the angle between n and the light,
    # so (almost) equal brightness values mean their lights make the same angle with n.
    C = []
    q = p["iso_size"]

    # The algorithm checks if the isotropy weight is greater than zero and if there are enough observations to form isotropy groups.
    if p["lam3"] > 0 and m >= q:

        # The algorithm iterates through the sorted intensities.
        for a in range(m - q + 1):

            # It checks if the difference between the brightest and darkest observation in the current window is less than the threshold tau.
            if o_s[a + q - 1] - o_s[a] < tau:

                # If the condition is met, the observations in this window count as equal brightness, so n.h should be the same for all of them.
                # The algorithm calculates the difference between each vector in the window and the window's mean vector. These differences are stored in C (later n.(h - mean) should be 0).
                Hs = H_s[a:a + q]
                C.append(Hs - Hs.mean(axis=0))

    # The algorithm concatenates all the isotropy constraints into a single array. If there are no isotropy constraints, it creates an empty array with shape (0, 3).
    C = np.concatenate(C) if C else np.zeros((0, 3))


    # The algorithm returns the three sets of constraints: D for monotonicity, L_s for visibility, and C for isotropy. 
    return D, L_s, C








#estimates the surface normal of one pixel.
#it takes the lighting observations of a pixel and tries to find the 3D direction of the surface that best explains those observations.
def solve_pixel(o, L, n0, p, H=None):

    # If there are fewer than 3 observations, return the initial guess without optimization (_worker already checks this, so this is only a safety net).
    if len(o) < 3:
        return n0

    #The function uses the three types of constraints (monotonicity, visibility, isotropy). It combines them into an optimization problem and searches for the best normal vector.
    D, V, C = build_constraints(o, L, p, H)


    k, t = p["k"], p["t"]

    # Without normalization, the first group could contribute much more to the optimization simply because it contains more constraints.
    # Dividing by the number of constraints helps balance their contributions.
    w1 = p["lam1"] / max(len(D), 1)
    w2 = p["lam2"] / max(len(V), 1)
    w3 = p["lam3"] / max(len(C), 1)

    eps = 1e-12


    # This is a helper function that calculates how much a particular group of constraints is violated by the current normal n
    def soft_rows(M, w, n):
        if w == 0 or len(M) == 0:
            return np.zeros(0), np.zeros((0, 3))


        # M is a matrix containing constraint vectors.
        # n is the current estimated normal.
        # M @ n calculates the dot product between every constraint vector and the normal.
        # The result is a vector of dot products, one for each constraint.
        #s: The penalty associated with each constraint.
        # ds: The derivative of the penalty function.
        s, ds = s_func(M @ n, k, t)

        #This ensures that penalty values cannot be negative
        s = np.maximum(s, 0.0)

        #This converts the weighted penalties into residuals. least-squares optimization minimizes the sum of squared residuals so we use square-root.
        r = np.sqrt(w * s + eps)


        #The Jacobian describes how the residuals change when the normal vector changes.
        #The optimizer uses this information to determine which direction it should move the normal to reduce the error.
        J = (w * ds / (2 * r))[:, None] * M

        #If a constraint has no penalty, its Jacobian is also set to zero.
        J[s <= 0] = 0.0

        #The function returns the residuals and their derivatives.
        return r, J



    #The isotropy constraints are linear, so they do not need the soft_rows() function.
    sw3 = np.sqrt(w3)


    # objective function
    def fun(n):

        #It calculates the total residuals for a proposed surface normal n.
        # The optimizer will try to find the normal that makes these residuals as small as possible.
        r1, _ = soft_rows(D, w1, n)
        r2, _ = soft_rows(V, w2, n)
        r3 = sw3 * (C @ n) if len(C) and w3 > 0 else np.zeros(0)

        # normalization residual : A surface normal should have length 1.
        r4 = np.array([1.0 - n @ n])


        return np.concatenate([r1, r2, r3, r4])



    #This function calculates the derivatives of all residuals with respect to the normal vector n. 
    # The optimizer uses this information to determine how to adjust n to reduce the residuals.
    def jac(n):
        _, J1 = soft_rows(D, w1, n)
        _, J2 = soft_rows(V, w2, n)
        J3 = sw3 * C if len(C) and w3 > 0 else np.zeros((0, 3))
        J4 = (-2.0 * n)[None]
        return np.vstack([J1, J2, J3, J4])


    #Before starting the optimization, the function checks whether there are enough residuals to perform the optimization. 
    # If there are fewer than 3 residuals, it returns the initial guess n0 without optimization.
    if len(fun(n0)) < 3:
        return n0


    # the least_squares function from SciPy is used to perform the optimization. 
    # It tries to find the normal vector n that minimizes the total residuals calculated by fun(n). 
    # The optimization starts from the initial guess n0 and uses the Jacobian provided by jac(n). 
    # The method "lm" specifies that the Levenberg-Marquardt algorithm should be used for optimization. 
    # The maximum number of function evaluations is set to 200.
    res = least_squares(fun, n0, jac=jac, method="lm", max_nfev=200)
    n = res.x
    return n / max(np.linalg.norm(n), 1e-12)






# This function processes a group of pixels.
def _worker(args):

    #I : Intensities of the pixels being processed
    # valid : Indicates which observations are valid
    # init_idx : Index of the brightest valid observation
    # L : Original light directions
    # p : Algorithm parameters

    I, valid, init_idx, L, p = args


    # This line distinguishes between diffuse and specular surfaces.
    # Diffuse surfaces: H=L -> The algorithm uses the original light directions.
    # Specular surfaces: H=half_vectors(L,view) -> The algorithm calculates half vectors using the light directions and camera viewing direction. These half vectors are used for the monotonicity and isotropy constraints.

    H = half_vectors(L, p["view"]) if p["specular"] else L

    #if the worker processes 500 pixels, the output has shape (500, 3), where each row corresponds to the estimated normal vector for a pixel.
    out = np.zeros((len(I), 3))

    #The function loops through every pixel in its assigned group.
    for q in range(len(I)):

        #This retrieves the validity mask for the current pixel.
        v = valid[q]

        # brightest light (diffuse) or its half vector (specular) as the initial guess for the normal vector.
        n0 = H[init_idx[q]].copy()   

        #If there are fewer than 3 valid observations for the current pixel, the function cannot perform optimization. 
        # In this case, it simply assigns the initial guess n0 as the estimated normal vector for that pixel and continues to the next pixel.
        if v.sum() < 3:
            out[q] = n0
            continue

        #If there are enough valid observations, the function calls solve_pixel() to estimate the surface normal for the current pixel.
        out[q] = solve_pixel(I[q, v], L[v], n0, p, H[v])

    return out






# This function is the main entry point for estimating surface normals from photometric stereo data.
def consensus_ps(I, L, valid, params=None, workers=None, chunk=500):
    """I: (P,F), L: (F,3), valid: (P,F) bool -> (P,3) unit normals."""


    #The function starts by creating a dictionary of parameters for the algorithm. 
    # It initializes this dictionary with default values and then updates it with any user-provided parameters. 
    # This allows users to customize the behavior of the algorithm while still providing sensible defaults.
    p = dict(DEFAULT_PARAMS)

    if params:
        p.update(params)

    # Initial guess: light giving the brightest valid (unsaturated) value.
    init_idx = np.argmax(np.where(valid, I, -np.inf), axis=1)

    # The function divides the input data into chunks of pixels to be processed in parallel.
    # Each chunk contains a specified number of pixels (default is 500).
    # The function creates a list of jobs, where each job consists of the intensities, validity masks, initial guesses, light directions, and parameters for a chunk of pixels.
    jobs = [(I[a:a + chunk], valid[a:a + chunk], init_idx[a:a + chunk], L, p)
            for a in range(0, len(I), chunk)]

    #determines the number of worker processes to use for parallel processing.
    # If the user has specified a number of workers, it uses that value.
    # If not, it defaults to the number of CPU cores available on the machine.
    workers = workers or mp.cpu_count()
    if workers > 1 and len(jobs) > 1:

        #The function uses the multiprocessing module to create a pool of worker processes.
        # Each worker process executes the _worker function on a chunk of pixels.
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_worker, jobs)

    #If the number of workers is set to 1 or if there is only one job, the function processes the jobs sequentially in the main process without using multiprocessing.
    else:
        parts = [_worker(j) for j in jobs]

    #Finally, the function concatenates the results from all chunks into a single array of estimated surface normals.
    return np.concatenate(parts) if parts else np.zeros((0, 3))







#Remove unreliable observations
# Some observations might be unreliable because:
# The pixel is in shadow.
# The pixel is saturated (too bright, losing intensity information).
def valid_observations(I, sat=None, shadow_rel=0.02):
    """Drop shadowed observations (close to the pixel's darkest value) and saturated ones.

    Paper: "we exclude low intensity observations as shadow pixels". We use
    o > o_min + shadow_rel * (o_max - o_min), which also works with ambient light.
    """


    #For every pixel, the function calculates:
    # lo: Its minimum observed intensity.
    # hi: Its maximum observed intensity.

    lo = I.min(axis=1, keepdims=True) #keepdims=True keeps these results as column vectors, making the following calculations work correctly through broadcasting.

    hi = I.max(axis=1, keepdims=True)

    #In simple words, observations that are too close to the darkest intensity are removed because they are likely to correspond to shadows.
    valid = I > lo + shadow_rel * (hi - lo)

    # sat is a Boolean array identifying saturated observations.
    if sat is not None:
        valid &= ~sat
    return valid
