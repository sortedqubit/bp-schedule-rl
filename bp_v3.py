"""
Learning the order in which belief propagation (BP) updates its checks,
for bivariate-bicycle (BB) quantum LDPC codes.

Noise model: every qubit gets an X error with probability p (code capacity).
We only decode with H_Z, because X errors are detected by the Z checks.

What is in this file, in order:
    1. settings
    2. building the BB codes and their logical operators
    3. the BP decoders (flooded, serial, and the "learned schedule" decoder)
    4. helpers to make error shots and count failures
    5. training of the scheduler (evolution strategies)
    6. the experiments, Task A to Task E
    7. a figure

Run:   python bp_student.py                 (roughly 20-40 min, depends on your machine)
       N_SHOTS=300 EPOCHS=5 python bp_student.py      (quick test, a few minutes, noisy)
"""

import os
import time
import numpy as np
from numba import njit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from ldpc import BpOsdDecoder
    HAS_LDPC = True
except Exception:
    HAS_LDPC = False


# ---------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------
ALPHA = 0.75          # scaling factor of normalized min-sum (same for all decoders)
MAX_ITER = 50         # maximum BP iterations (same for all decoders)
P_MAIN = 0.05         # physical error rate used for training and the main tables
P_LIST = [0.03, 0.04, 0.05, 0.06, 0.07]
N_SHOTS = int(os.environ.get("N_SHOTS", 20000))   # shots per table entry
EPOCHS = int(os.environ.get("EPOCHS", 40))       # training epochs
N_ENS = 8             # number of decoders in an ensemble
JITTER = 0.14         # random noise added to scores to make ensemble members differ
N_FEATURES = 7        # number of features in the scheduler's score
TRAIN_SEEDS = [11, 22, 33]   # the scheduler is trained once per seed


# ---------------------------------------------------------------
# 2. The codes
# ---------------------------------------------------------------
# A BB code is built from two matrices A and B that are sums of "shifts".
# x shifts the first index (size l), y shifts the second index (size m).
CODES = {
    "72":  dict(l=6,  m=6, A=[("x", 3), ("y", 1), ("y", 2)], B=[("y", 3), ("x", 1), ("x", 2)]),
    "90":  dict(l=15, m=3, A=[("x", 9), ("y", 1), ("y", 2)], B=[("1", 0), ("x", 2), ("x", 7)]),
    "108": dict(l=9,  m=6, A=[("x", 3), ("y", 1), ("y", 2)], B=[("y", 3), ("x", 1), ("x", 2)]),
    "144": dict(l=12, m=6, A=[("x", 3), ("y", 1), ("y", 2)], B=[("y", 3), ("x", 1), ("x", 2)]),
}


def shift(n, k):
    """n x n identity matrix with its columns cyclically shifted by k."""
    return np.roll(np.eye(n, dtype=int), k, axis=1)


def poly_matrix(l, m, terms):
    """Sum of x^a / y^b terms as one (l*m) x (l*m) matrix over GF(2)."""
    total = np.zeros((l * m, l * m), dtype=int)
    for var, power in terms:
        if var == "x":
            total += np.kron(shift(l, power), np.eye(m, dtype=int))
        elif var == "y":
            total += np.kron(np.eye(l, dtype=int), shift(m, power))
        else:
            total += np.eye(l * m, dtype=int)
    return total % 2


def rref_gf2(M):
    """Row reduce a 0/1 matrix over GF(2). Returns reduced rows and pivot columns."""
    M = M.copy() % 2
    rows, cols = M.shape
    r = 0
    pivots = []
    for c in range(cols):
        if r >= rows:
            break
        below = np.where(M[r:, c] == 1)[0]
        if len(below) == 0:
            continue
        p = below[0] + r
        M[[r, p]] = M[[p, r]]              # swap pivot row up
        for i in range(rows):
            if i != r and M[i, c] == 1:
                M[i] ^= M[r]               # clear the column (XOR = addition mod 2)
        pivots.append(c)
        r += 1
    return M[:r], pivots


def logical_z_operators(HX, HZ):
    """
    Z logicals must commute with all X checks (so they lie in ker(HX)) but must not
    be a combination of Z checks. We take a basis of ker(HX) and keep the vectors
    that increase the rank when added to the rows of HZ.
    """
    n = HX.shape[1]
    rref_x, pivots = rref_gf2(HX)
    free_cols = [c for c in range(n) if c not in pivots]
    kernel = []
    for f in free_cols:
        v = np.zeros(n, dtype=int)
        v[f] = 1
        for row, p in enumerate(pivots):
            v[p] = rref_x[row, f]
        kernel.append(v)

    current, piv_z = rref_gf2(HZ)
    rank = len(piv_z)
    logicals = []
    for v in kernel:
        new, new_piv = rref_gf2(np.vstack([current, v]))
        if len(new_piv) > rank:
            logicals.append(v)
            current, rank = new, len(new_piv)
    return np.array(logicals, dtype=np.int8)


def neighbour_lists(H):
    """
    For every row (check) list its columns (qubits) and vice versa.
    Rows are padded with -1 so they fit in a rectangular array.
    """
    M, N = H.shape
    check_deg = H.sum(axis=1).astype(np.int32)
    var_deg = H.sum(axis=0).astype(np.int32)
    check_nbrs = np.full((M, check_deg.max()), -1, dtype=np.int32)
    var_nbrs = np.full((N, var_deg.max()), -1, dtype=np.int32)
    for c in range(M):
        qubits = np.where(H[c] == 1)[0]
        check_nbrs[c, :len(qubits)] = qubits
    for v in range(N):
        checks = np.where(H[:, v] == 1)[0]
        var_nbrs[v, :len(checks)] = checks
    return check_nbrs, check_deg, var_nbrs, var_deg


def make_code(name):
    """Build one BB code and everything the decoders need, as a dictionary."""
    spec = CODES[name]
    A = poly_matrix(spec["l"], spec["m"], spec["A"])
    B = poly_matrix(spec["l"], spec["m"], spec["B"])
    HX = np.hstack([A, B])
    HZ = np.hstack([B.T, A.T])
    assert not ((HX @ HZ.T) % 2).any(), "X and Z checks must commute"
    LZ = logical_z_operators(HX, HZ)
    check_nbrs, check_deg, var_nbrs, var_deg = neighbour_lists(HZ)
    return dict(name=name, HZ=HZ, LZ=LZ, check_nbrs=check_nbrs, check_deg=check_deg,
                var_nbrs=var_nbrs, var_deg=var_deg,
                n_checks=HZ.shape[0], n_qubits=HZ.shape[1], k=LZ.shape[0])


# ---------------------------------------------------------------
# 3. The decoders (numba makes these loops fast)
# ---------------------------------------------------------------
@njit
def update_check(L, msg, check_nbrs, check_deg, syndrome, c, alpha):
    """
    Normalized min-sum update of ONE check c, without changing anything.
    L    : current belief (log-likelihood ratio) of every qubit
    msg  : last message each check sent to each qubit
    Returns the new messages, how much they differ from the old ones (residual),
    the smallest incoming reliability (min1) and the gap to the second smallest.
    """
    d = check_deg[c]
    incoming = np.empty(d)
    min1 = 1e30
    min2 = 1e30
    argmin = -1
    sign = 1.0 if syndrome[c] == 0 else -1.0     # an unsatisfied check flips the sign
    for k in range(d):
        v = check_nbrs[c, k]
        x = L[v] - msg[c, k]                     # message from qubit v to the check
        incoming[k] = x
        if x < 0.0:
            sign = -sign
        a = abs(x)
        if a < min1:
            min2 = min1
            min1 = a
            argmin = k
        elif a < min2:
            min2 = a
    new_msg = np.empty(d)
    residual = 0.0
    for k in range(d):
        s = 1.0 if incoming[k] >= 0.0 else -1.0
        mag = min2 if k == argmin else min1      # exclude the qubit's own message
        new_msg[k] = alpha * sign * s * mag
        residual = max(residual, abs(new_msg[k] - msg[c, k]))
    return new_msg, residual, min1, min2 - min1


@njit
def hard_decision(L, check_nbrs, check_deg, syndrome, e_hat):
    """Guess e_hat from the beliefs and count how many checks disagree with the syndrome."""
    for v in range(len(L)):
        e_hat[v] = 1 if L[v] < 0.0 else 0
    unsatisfied = 0
    for c in range(check_nbrs.shape[0]):
        parity = 0
        for k in range(check_deg[c]):
            parity ^= e_hat[check_nbrs[c, k]]
        if parity != syndrome[c]:
            unsatisfied += 1
    return unsatisfied


@njit
def decode_flooded(check_nbrs, check_deg, syndrome, llr, max_iter, alpha):
    """Flooded BP: in every iteration ALL checks update using the old beliefs."""
    M = check_nbrs.shape[0]
    N = len(llr)
    L = llr.copy()
    msg = np.zeros(check_nbrs.shape)
    new = np.zeros(check_nbrs.shape)
    e_hat = np.zeros(N, dtype=np.int8)
    for it in range(1, max_iter + 1):
        for c in range(M):
            m, _, _, _ = update_check(L, msg, check_nbrs, check_deg, syndrome, c, alpha)
            for k in range(check_deg[c]):
                new[c, k] = m[k]
        L[:] = llr[:]                              # restart beliefs from the prior
        for c in range(M):
            for k in range(check_deg[c]):
                msg[c, k] = new[c, k]
                L[check_nbrs[c, k]] += new[c, k]
        if hard_decision(L, check_nbrs, check_deg, syndrome, e_hat) == 0:
            return e_hat, True, float(it)
    return e_hat, False, float(max_iter)


@njit
def decode_serial(check_nbrs, check_deg, syndrome, llr, order, max_iter, alpha):
    """Serial BP: checks update one after another in the given order, each one
    immediately using the freshest beliefs."""
    M = check_nbrs.shape[0]
    N = len(llr)
    L = llr.copy()
    msg = np.zeros(check_nbrs.shape)
    e_hat = np.zeros(N, dtype=np.int8)
    for it in range(1, max_iter + 1):
        for i in range(M):
            c = order[i]
            m, _, _, _ = update_check(L, msg, check_nbrs, check_deg, syndrome, c, alpha)
            for k in range(check_deg[c]):
                v = check_nbrs[c, k]
                L[v] = L[v] - msg[c, k] + m[k]     # swap old message for new one
                msg[c, k] = m[k]
        if hard_decision(L, check_nbrs, check_deg, syndrome, e_hat) == 0:
            return e_hat, True, float(it)
    return e_hat, False, float(max_iter)


@njit
def decode_scheduled(check_nbrs, check_deg, var_nbrs, var_deg, syndrome, llr, w,
                     max_iter, alpha, noise, seed):
    """
    Serial BP where the next check is chosen on the fly by a score:

        score(c) = w0*residual + w1*unsatisfied + w2*min1 + w3*margin
                 + w4*age - w5*visit_rate + w6*trap_density

    The check with the highest score is updated. With w = [1,0,0,0,0,0,0] this is
    exactly "residual BP" (always update the check whose messages would change most).
    'noise' adds a random number to every score, so ensemble members differ.
    One "iteration" here means M single-check updates (same work as one serial sweep).
    """
    if noise > 0.0:
        np.random.seed(seed)
    M = check_nbrs.shape[0]
    N = len(llr)
    max_updates = M * max_iter
    llr_scale = 1.0 / max(llr[0], 1e-6)            # makes features comparable across p

    L = llr.copy()
    msg = np.zeros(check_nbrs.shape)
    candidate = np.zeros(check_nbrs.shape)         # messages each check WOULD send now
    residual = np.zeros(M)
    min1_arr = np.zeros(M)
    margin_arr = np.zeros(M)
    last_update = np.zeros(M)
    visits = np.zeros(M)

    e_hat = np.zeros(N, dtype=np.int8)
    unsat = np.zeros(M, dtype=np.int8)             # is check c currently violated?
    unsat_at_qubit = np.zeros(N, dtype=np.int32)   # how many violated checks touch qubit v
    n_unsat = 0

    for c in range(M):
        if syndrome[c] == 1:
            unsat[c] = 1
            n_unsat += 1
            for k in range(check_deg[c]):
                unsat_at_qubit[check_nbrs[c, k]] += 1
        m, r, m1, mg = update_check(L, msg, check_nbrs, check_deg, syndrome, c, alpha)
        for k in range(check_deg[c]):
            candidate[c, k] = m[k]
        residual[c] = r * llr_scale
        min1_arr[c] = m1 * llr_scale
        margin_arr[c] = mg * llr_scale
    if n_unsat == 0:
        return e_hat, True, 0.0

    for step in range(1, max_updates + 1):
        # ---- pick the check with the highest score ----
        best_c = 0
        best_score = -1e30
        rate_norm = max(step / M, 1.0)
        for c in range(M):
            d = check_deg[c]
            trapped = 0
            for k in range(d):
                if unsat_at_qubit[check_nbrs[c, k]] >= 2:
                    trapped += 1
            trap_density = trapped / d
            age = (step - last_update[c]) / M
            visit_rate = visits[c] / rate_norm
            score = (w[0] * residual[c] + w[1] * unsat[c] + w[2] * min1_arr[c]
                     + w[3] * margin_arr[c] + w[4] * age - w[5] * visit_rate
                     + w[6] * trap_density)
            if noise > 0.0:
                score += np.random.randn() * noise
            if score > best_score:
                best_score = score
                best_c = c

        # ---- update that check and keep the bookkeeping up to date ----
        d = check_deg[best_c]
        for k in range(d):
            v = check_nbrs[best_c, k]
            L[v] = L[v] - msg[best_c, k] + candidate[best_c, k]
            msg[best_c, k] = candidate[best_c, k]
            new_bit = 1 if L[v] < 0.0 else 0
            if new_bit != e_hat[v]:                # this qubit's guess flipped,
                e_hat[v] = new_bit                 # so every check on it flips status
                for j in range(var_deg[v]):
                    c2 = var_nbrs[v, j]
                    if unsat[c2] == 1:
                        unsat[c2] = 0
                        n_unsat -= 1
                        for kk in range(check_deg[c2]):
                            unsat_at_qubit[check_nbrs[c2, kk]] -= 1
                    else:
                        unsat[c2] = 1
                        n_unsat += 1
                        for kk in range(check_deg[c2]):
                            unsat_at_qubit[check_nbrs[c2, kk]] += 1
        if n_unsat == 0:
            return e_hat, True, step / M

        residual[best_c] = 0.0
        last_update[best_c] = step
        visits[best_c] += 1.0

        # ---- recompute candidates of checks that share a qubit with best_c ----
        for k in range(d):
            v = check_nbrs[best_c, k]
            for j in range(var_deg[v]):
                c2 = var_nbrs[v, j]
                if c2 != best_c:
                    m, r, m1, mg = update_check(L, msg, check_nbrs, check_deg, syndrome, c2, alpha)
                    for kk in range(check_deg[c2]):
                        candidate[c2, kk] = m[kk]
                    residual[c2] = r * llr_scale
                    min1_arr[c2] = m1 * llr_scale
                    margin_arr[c2] = mg * llr_scale
    return e_hat, False, float(max_iter)


@njit
def is_logical_error(e_hat, error, LZ):
    """The leftover error (guess XOR truth) is harmless unless it anticommutes with a logical Z."""
    for r in range(LZ.shape[0]):
        parity = 0
        for j in range(LZ.shape[1]):
            if LZ[r, j] == 1 and (e_hat[j] ^ error[j]) == 1:
                parity ^= 1
        if parity == 1:
            return True
    return False


@njit
def ensemble_random(check_nbrs, check_deg, syndrome, llr, n_ens, max_iter, alpha, seed):
    """Run n_ens serial decoders with different random orders; keep the converged
    answer with the fewest flipped qubits."""
    M = check_nbrs.shape[0]
    best = np.zeros(len(llr), dtype=np.int8)
    best_weight = 10 ** 9
    best_iters = float(max_iter)
    found = False
    for s in range(n_ens):
        np.random.seed(seed + 1000 * s)
        order = np.random.permutation(M)
        e, ok, it = decode_serial(check_nbrs, check_deg, syndrome, llr, order, max_iter, alpha)
        if ok:
            weight = 0
            for j in range(len(e)):
                weight += e[j]
            if weight < best_weight:
                best_weight = weight
                best = e
                best_iters = it
                found = True
    return best, found, best_iters


@njit
def ensemble_scheduled(check_nbrs, check_deg, var_nbrs, var_deg, syndrome, llr, w,
                       n_ens, noise, max_iter, alpha, seed):
    """Same idea, but each member is the scheduled decoder. Member 0 has no noise."""
    best = np.zeros(len(llr), dtype=np.int8)
    best_weight = 10 ** 9
    best_iters = float(max_iter)
    found = False
    for s in range(n_ens):
        member_noise = 0.0 if s == 0 else noise
        e, ok, it = decode_scheduled(check_nbrs, check_deg, var_nbrs, var_deg, syndrome, llr,
                                     w, max_iter, alpha, member_noise, seed + 1000 * s + 1)
        if ok:
            weight = 0
            for j in range(len(e)):
                weight += e[j]
            if weight < best_weight:
                best_weight = weight
                best = e
                best_iters = it
                found = True
    return best, found, best_iters


# ---------------------------------------------------------------
# 4. Shots and failure counting
# ---------------------------------------------------------------
def make_shots(code, p, n_shots, seed):
    """Random X errors (each qubit flips with probability p) and their syndromes."""
    rng = np.random.RandomState(seed)
    errors = (rng.rand(n_shots, code["n_qubits"]) < p).astype(np.int8)
    syndromes = ((errors.astype(np.int32) @ code["HZ"].T) % 2).astype(np.int8)
    llr = np.full(code["n_qubits"], np.log((1 - p) / p))
    return syndromes, errors, llr


def wilson(k, n, z=1.96):
    """95% confidence interval for a failure rate k/n."""
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(centre - half, 0.0), min(centre + half, 1.0)


def run(code, method, syndromes, errors, llr, w=None, seed=0):
    """
    Decode every shot with the given method. Returns (failures, mean iterations).
    methods: flooded, fixed, random, scheduled, ens_random, ens_scheduled
    A shot fails if BP did not converge OR the leftover error is a logical error.
    """
    cn, cd, vn, vd, LZ = (code["check_nbrs"], code["check_deg"], code["var_nbrs"],
                          code["var_deg"], code["LZ"])
    M = code["n_checks"]
    if w is None:
        w = np.zeros(N_FEATURES)
    fixed_order = np.arange(M)
    failures = 0
    total_iters = 0.0
    for i in range(len(syndromes)):
        s = syndromes[i]
        if method == "flooded":
            e, ok, it = decode_flooded(cn, cd, s, llr, MAX_ITER, ALPHA)
        elif method == "fixed":
            e, ok, it = decode_serial(cn, cd, s, llr, fixed_order, MAX_ITER, ALPHA)
        elif method == "random":
            np.random.seed(seed + i)
            e, ok, it = decode_serial(cn, cd, s, llr, np.random.permutation(M), MAX_ITER, ALPHA)
        elif method == "scheduled":
            e, ok, it = decode_scheduled(cn, cd, vn, vd, s, llr, w, MAX_ITER, ALPHA, 0.0, 0)
        elif method == "ens_random":
            e, ok, it = ensemble_random(cn, cd, s, llr, N_ENS, MAX_ITER, ALPHA, seed + 7 * i)
        else:  # ens_scheduled
            e, ok, it = ensemble_scheduled(cn, cd, vn, vd, s, llr, w, N_ENS, JITTER,
                                           MAX_ITER, ALPHA, seed + 7 * i)
        if (not ok) or is_logical_error(e, errors[i], LZ):
            failures += 1
        total_iters += it
    return failures, total_iters / len(syndromes)


def run_osd(code, p, syndromes, errors, osd_order):
    """BP-OSD from the 'ldpc' package, used as an outside reference."""
    if osd_order == 0:
        dec = BpOsdDecoder(code["HZ"].astype(np.uint8), error_rate=p, bp_method="minimum_sum",
                           ms_scaling_factor=ALPHA, max_iter=MAX_ITER, schedule="serial",
                           osd_method="osd_0")
    else:
        dec = BpOsdDecoder(code["HZ"].astype(np.uint8), error_rate=p, bp_method="minimum_sum",
                           ms_scaling_factor=ALPHA, max_iter=MAX_ITER, schedule="serial",
                           osd_method="osd_cs", osd_order=osd_order)
    failures = 0
    for i in range(len(syndromes)):
        if syndromes[i].any():
            e = np.asarray(dec.decode(syndromes[i].astype(np.uint8))).astype(np.int8)
        else:
            e = np.zeros(code["n_qubits"], dtype=np.int8)
        if is_logical_error(e, errors[i], code["LZ"]):
            failures += 1
    return failures


def show(name, k, n, iters=None):
    lo, hi = wilson(k, n)
    text = f"  {name:14s} LER = {k / n:.4f}  [{lo:.4f}, {hi:.4f}]"
    if iters is not None:
        text += f"   avg iterations {iters:.2f}"
    print(text)


# ---------------------------------------------------------------
# 5. Training the scheduler
# ---------------------------------------------------------------
@njit
def mean_reward(check_nbrs, check_deg, var_nbrs, var_deg, LZ, syndromes, errors, llr, w,
                max_iter, alpha):
    """Average reward of the scheduled decoder over a batch of shots.
    +12 (minus a little for slowness) for a correct decode, -6 for converging to a wrong
    answer, -10 for not converging."""
    total = 0.0
    for b in range(syndromes.shape[0]):
        e, ok, it = decode_scheduled(check_nbrs, check_deg, var_nbrs, var_deg, syndromes[b],
                                     llr, w, max_iter, alpha, 0.0, 0)
        if ok:
            if is_logical_error(e, errors[b], LZ):
                total += -6.0 - 0.1 * it
            else:
                total += 12.0 - 0.25 * it
        else:
            total += -10.0
    return total / syndromes.shape[0]


def pool_reward(code, w, syndromes, errors, p):
    llr = np.full(code["n_qubits"], np.log((1 - p) / p))
    return mean_reward(code["check_nbrs"], code["check_deg"], code["var_nbrs"], code["var_deg"],
                       code["LZ"], syndromes, errors, llr, w, MAX_ITER, ALPHA)


@njit
def count_successes(check_nbrs, check_deg, LZ, syndromes, errors, llr, orders, max_iter, alpha):
    """For every shot: with how many of the given random orders does serial BP succeed?"""
    B = syndromes.shape[0]
    K = orders.shape[0]
    wins = np.zeros((B, K), dtype=np.int8)
    for b in range(B):
        for k in range(K):
            e, ok, it = decode_serial(check_nbrs, check_deg, syndromes[b], llr, orders[k],
                                      max_iter, alpha)
            if ok and not is_logical_error(e, errors[b], LZ):
                wins[b, k] = 1
    return wins


def random_orders(M, K):
    return np.array([np.random.RandomState(1000 + k).permutation(M) for k in range(K)])


def mine_hard_shots(code, p, n_try, K, target, seed):
    """
    Training only on easy shots teaches nothing, and shots that nothing can fix teach
    nothing either. We keep the SCHEDULE-SENSITIVE shots (some of K random orders succeed,
    some fail) plus a few easy ones so the policy does not forget them.
    """
    syn, err, llr = make_shots(code, p, n_try, seed)
    wins = count_successes(code["check_nbrs"], code["check_deg"], code["LZ"], syn, err, llr,
                           random_orders(code["n_checks"], K), MAX_ITER, ALPHA)
    n_win = wins.sum(axis=1)
    nonzero = syn.any(axis=1)
    sensitive = np.where(nonzero & (n_win > 0) & (n_win < K))[0][:target]
    easy = np.where(nonzero & (n_win == K))[0][:max(1, len(sensitive) // 4)]
    idx = np.concatenate([sensitive, easy])
    np.random.RandomState(seed).shuffle(idx)
    return syn[idx], err[idx], wins, nonzero


def split_train_val(shots, frac=0.7):
    syn, err = shots
    cut = int(len(syn) * frac)
    return (syn[:cut], err[:cut]), (syn[cut:], err[cut:])


def train_scheduler(pools, p, seed, epochs, n_pairs=10, sigma=0.15, step=0.12, batch=64):
    """
    Evolution strategies, in words:
      1. take the current weights w
      2. try w + sigma*eps and w - sigma*eps for random directions eps
      3. move w towards the directions whose '+' version scored better than the '-' version
      4. every 5 epochs test w on held-out validation shots and remember the best w
    pools : list of (code, (train syn, train err), (val syn, val err)); one entry per graph
    """
    rng = np.random.RandomState(seed)
    w = np.zeros(N_FEATURES)
    w[0] = 1.0                                    # start as plain residual BP

    def val_reward(weights):
        return np.mean([pool_reward(c, weights, vs, ve, p) for c, tr, (vs, ve) in pools])

    best_w = w.copy()
    best_val = val_reward(w)
    start_val = best_val
    history = [best_val]
    for epoch in range(1, epochs + 1):
        minibatches = []
        for code, (ts, te), val in pools:
            idx = rng.choice(len(ts), min(batch, len(ts)), replace=False)
            minibatches.append((code, ts[idx], te[idx]))
        directions = [rng.randn(N_FEATURES) for _ in range(n_pairs)]
        plus_minus = []
        for eps in directions:
            r_plus = np.mean([pool_reward(c, w + sigma * eps, s, e, p) for c, s, e in minibatches])
            r_minus = np.mean([pool_reward(c, w - sigma * eps, s, e, p) for c, s, e in minibatches])
            plus_minus.append((r_plus, r_minus))
        all_r = np.array(plus_minus).flatten()
        scale = all_r.std() + 1e-6
        gradient = sum((rp - rm) / (2 * scale) * eps
                       for (rp, rm), eps in zip(plus_minus, directions)) / n_pairs
        w = w + step * gradient / (np.linalg.norm(gradient) + 1e-8)   # fixed-length step
        w[0] = max(w[0], 0.1)                     # keep residual positive
        w = w / np.linalg.norm(w) * 2.0           # keep the weights at a fixed overall size
        if epoch % 5 == 0 or epoch == epochs:
            v = val_reward(w)
            history.append(v)
            if v > best_val:
                best_val, best_w = v, w.copy()
            print(f"    seed {seed} epoch {epoch:3d}  validation reward {v:+.3f}"
                  f"  (best {best_val:+.3f}, plain RBP {start_val:+.3f})")
    return best_w, best_val, start_val, history


def train_with_seeds(pools, p, seeds, epochs):
    """Train once per seed, return the seed that is best on validation, plus all weights."""
    results = [train_scheduler(pools, p, s, epochs) for s in seeds]
    all_w = np.array([r[0] for r in results])
    best = int(np.argmax([r[1] for r in results]))
    return all_w[best], all_w, [r[3] for r in results], results[0][2]


FEATURES = ["residual", "unsatisfied", "min1", "margin", "age", "anti-visits", "trap density"]


# ---------------------------------------------------------------
# 6. Experiments
# ---------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    print(f"N_SHOTS={N_SHOTS} EPOCHS={EPOCHS} MAX_ITER={MAX_ITER} alpha={ALPHA} BP-OSD={HAS_LDPC}\n")

    codes = {name: make_code(name) for name in CODES}
    for name, c in codes.items():
        print(f"code {name}: {c['n_checks']} checks, {c['n_qubits']} qubits, k = {c['k']}")
        assert c["k"] > 0
    c72, c90, c108, c144 = codes["72"], codes["90"], codes["108"], codes["144"]
    W_RBP = np.zeros(N_FEATURES)
    W_RBP[0] = 1.0                                 # weights that make 'scheduled' = residual BP

    # ---- Task A: flooded vs fixed serial vs random serial on [[72,12,6]] ----
    print("\n=== TASK A: baselines on the [[72,12,6]] code ===")
    taskA = {m: [] for m in ["flooded", "fixed", "random", "scheduled"]}
    for p in P_LIST:
        syn, err, llr = make_shots(c72, p, N_SHOTS, 100 + int(p * 1000))
        print(f"p = {p}")
        for m in taskA:
            k, it = run(c72, m, syn, err, llr, W_RBP, seed=5)
            taskA[m].append(k / N_SHOTS)
            show("RBP" if m == "scheduled" else m, k, N_SHOTS, it)

    # ---- Task B: same shots, many random orders ----
    print(f"\n=== TASK B: effect of the random order (30 seeds, p = {P_MAIN}) ===")
    n_try = max(N_SHOTS, 2000)
    s72, e72, wins, nonzero = mine_hard_shots(c72, P_MAIN, n_try, 30, 400, seed=2026)
    n_win = wins.sum(axis=1)
    sensitive = nonzero & (n_win > 0) & (n_win < 30)
    per_seed_ler = (nonzero[:, None] & (wins == 0)).sum(axis=0) / n_try
    oracle_k = (nonzero & (n_win == 0)).sum()
    print(f"  shots where the order decides success: {sensitive.sum()} of {n_try}"
          f" ({100 * sensitive.mean():.1f}%)")
    print(f"  LER of a single fixed random order: min {per_seed_ler.min():.4f}, "
          f"max {per_seed_ler.max():.4f}, mean {per_seed_ler.mean():.4f}")
    lo, hi = wilson(oracle_k, n_try)
    print(f"  best-of-30 orders (needs the true error, only a bound): {oracle_k / n_try:.4f} [{lo:.4f}, {hi:.4f}]")

    s90, e90, _, _ = mine_hard_shots(c90, P_MAIN, n_try, 16, 300, seed=90)
    s108, e108, _, _ = mine_hard_shots(c108, P_MAIN, n_try, 16, 300, seed=108)
    pool72, pool90, pool108 = (s72, e72), (s90, e90), (s108, e108)
    print(f"  training shots mined: 72 -> {len(s72)}, 90 -> {len(s90)}, 108 -> {len(s108)}")

    # ---- Task C: train on ONE graph ----
    print("\n=== TASK C: scheduler trained on the [[72,12,6]] code only ===")
    pools_C = [(c72,) + split_train_val(pool72)]
    w_single, all_w_C, hist_C, start_C = train_with_seeds(pools_C, P_MAIN, TRAIN_SEEDS, EPOCHS)

    # ---- Task D: train on a MIXTURE of graphs ----
    print("\n=== TASK D: scheduler trained on a mixture of 72 + 90 + 108 ===")
    pools_D = [(c72,) + split_train_val(pool72), (c90,) + split_train_val(pool90),
               (c108,) + split_train_val(pool108)]
    w_multi, all_w_D, hist_D, start_D = train_with_seeds(pools_D, P_MAIN, TRAIN_SEEDS, EPOCHS)
    print("\n  learned weights (mean +- std over seeds):")
    for i, name in enumerate(FEATURES):
        print(f"    {name:13s} {all_w_D[:, i].mean():+.3f} +- {all_w_D[:, i].std():.3f}")

    # ---- Task E part 1: all four codes (144 was never seen in training) ----
    print(f"\n=== TASK E: all codes at p = {P_MAIN}  (144 is unseen) ===")
    methods = [("flooded", "flooded", None), ("fixed", "fixed", None), ("random", "random", None),
               ("RBP", "scheduled", W_RBP), ("RL single", "scheduled", w_single),
               ("RL multi", "scheduled", w_multi), ("Rand x8", "ens_random", None),
               ("RBP x8", "ens_scheduled", W_RBP), ("RL x8", "ens_scheduled", w_multi)]
    E1 = {name: [] for name, _, _ in methods}
    E1["OSD-0"] = []
    E1["OSD-CS7"] = []
    labels = ["72", "90", "108", "144*"]
    for label, code in zip(labels, [c72, c90, c108, c144]):
        syn, err, llr = make_shots(code, P_MAIN, N_SHOTS, 555)
        print(f"code {label}")
        for name, method, w in methods:
            k, it = run(code, method, syn, err, llr, w, seed=9)
            E1[name].append(k / N_SHOTS)
            show(name, k, N_SHOTS, it)
        if HAS_LDPC:
            for name, order in [("OSD-0", 0), ("OSD-CS7", 7)]:
                k = run_osd(code, P_MAIN, syn, err, order)
                E1[name].append(k / N_SHOTS)
                show(name, k, N_SHOTS)

    # ---- Task E part 2: other error rates on the unseen code ----
    print("\n=== TASK E: other error rates on the unseen [[144,12,12]] code ===")
    E2 = {"random": [], "RBP": [], "RL multi": [], "Rand x8": [], "RBP x8": [], "RL x8": []}
    n_e2 = 2 * N_SHOTS
    for p in P_LIST:
        syn, err, llr = make_shots(c144, p, n_e2, 800 + int(p * 1000))
        row = []
        for name, method, w in [("random", "random", None), ("RBP", "scheduled", W_RBP),
                                ("RL multi", "scheduled", w_multi), ("Rand x8", "ens_random", None),
                                ("RBP x8", "ens_scheduled", W_RBP), ("RL x8", "ens_scheduled", w_multi)]:
            k, it = run(c144, method, syn, err, llr, w, seed=1)
            E2[name].append(k / n_e2)
            row.append(f"{name} {k / n_e2:.4f}")
        if HAS_LDPC:
            k = run_osd(c144, p, syn, err, 7)
            row.append(f"OSD-CS7 {k / n_e2:.4f}")
        print(f"  p = {p:.2f}  " + " | ".join(row))

    # ---- Task E part 3: which features matter? ----
    print(f"\n=== TASK E: which features matter? (switch one off, [[144,12,12]], p = {P_MAIN}) ===")
    syn, err, llr = make_shots(c144, P_MAIN, N_SHOTS * 2, 4242)
    k_full, _ = run(c144, "scheduled", syn, err, llr, w_multi)
    print(f"  all features on: LER = {k_full / (N_SHOTS * 2):.4f}")
    ablation = []
    for i, name in enumerate(FEATURES):
        w_off = w_multi.copy()
        w_off[i] = 0.0
        k_off, _ = run(c144, "scheduled", syn, err, llr, w_off)
        ablation.append((k_off - k_full) / (N_SHOTS * 2))
        print(f"  without {name:13s}: LER = {k_off / (N_SHOTS * 2):.4f}   change {ablation[-1]:+.4f}")

    # ---------------------------------------------------------------
    # 7. Figure
    # ---------------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    for m, label in [("flooded", "flooded"), ("fixed", "fixed serial"), ("random", "random serial"),
                     ("scheduled", "residual BP")]:
        ax[0, 0].semilogy(P_LIST, taskA[m], "o-", label=label)
    ax[0, 0].set_title("Task A: baselines, [[72,12,6]]")
    ax[0, 0].set_xlabel("physical error rate p")
    ax[0, 0].set_ylabel("logical error rate")
    ax[0, 0].legend()

    ax[0, 1].hist(n_win[nonzero] / 30, bins=15, edgecolor="black")
    ax[0, 1].set_title("Task B: fraction of 30 random orders that succeed, per shot")
    ax[0, 1].set_xlabel("fraction of orders that succeed")
    ax[0, 1].set_ylabel("number of shots")

    for h in hist_C:
        ax[0, 2].plot(range(0, 5 * len(h) - 4, 5)[:len(h)], h, "b--")
    for h in hist_D:
        ax[0, 2].plot(range(0, 5 * len(h) - 4, 5)[:len(h)], h, "g-")
    ax[0, 2].set_title("Training: validation reward (blue = Task C, green = Task D)")
    ax[0, 2].set_xlabel("epoch")
    ax[0, 2].set_ylabel("reward")

    x = np.arange(len(labels))
    single = ["flooded", "random", "RBP", "RL single", "RL multi"]
    for j, name in enumerate(single):
        ax[1, 0].bar(x + (j - 2) * 0.16, E1[name], 0.16, label=name)
    ax[1, 0].set_xticks(x)
    ax[1, 0].set_xticklabels(labels)
    ax[1, 0].set_title(f"Single decoders, p = {P_MAIN}")
    ax[1, 0].set_ylabel("logical error rate")
    ax[1, 0].legend(fontsize=8)

    ens = ["Rand x8", "RBP x8", "RL x8"] + (["OSD-0", "OSD-CS7"] if HAS_LDPC else [])
    for j, name in enumerate(ens):
        ax[1, 1].bar(x + (j - len(ens) / 2 + 0.5) * 0.15, E1[name], 0.15, label=name)
    ax[1, 1].set_xticks(x)
    ax[1, 1].set_xticklabels(labels)
    ax[1, 1].set_title(f"Ensembles of {N_ENS} vs BP-OSD, p = {P_MAIN}")
    ax[1, 1].legend(fontsize=8)

    ax[1, 2].bar(range(N_FEATURES), all_w_D.mean(axis=0), yerr=all_w_D.std(axis=0), capsize=3)
    ax[1, 2].set_xticks(range(N_FEATURES))
    ax[1, 2].set_xticklabels(FEATURES, rotation=30, fontsize=8)
    ax[1, 2].axhline(0, color="black", lw=0.8)
    ax[1, 2].set_title("Learned weights (mean +- std over seeds)")
    plt.tight_layout()
    plt.savefig("results.png", dpi=200)
    print(f"\nDone in {time.time() - t0:.0f} s. Figure saved to results.png")