#!/usr/bin/env python3
"""Generate periodic reference meshes for the flat dilation controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import Voronoi, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr

import model

N = len(model.fibonacci_sphere())
AREA = model.nominal_area()
SIDE = np.sqrt(AREA)
EDGES = 10022
OUT = Path(__file__).resolve().parent / "results" / "modes"
SEEDS = (42, 43, 44, 45, 46, 47)


def lloyd_step(x):
    # Add a halo of images. The circumradius check certifies omitted sites
    # cannot truncate any central cell. Fall back to all images if necessary.
    for halo in (8.0, SIDE):
        tiles = [x]
        for shift in product((-1, 0, 1), repeat=2):
            if shift != (0, 0):
                y = x + SIDE * np.asarray(shift)
                tiles.append(y[np.all((y >= -halo) & (y <= SIDE + halo), axis=1)])
        vor = Voronoi(np.concatenate(tiles))
        cells = [vor.regions[r] for r in vor.point_region[:N]]
        lengths = np.array(list(map(len, cells)))
        ids = np.concatenate(cells)
        if np.min(ids) < 0:
            continue
        starts = np.cumsum(np.r_[0, lengths[:-1]])
        a = vor.vertices[ids] - np.repeat(x, lengths, axis=0)
        if 2 * np.sqrt(np.max(np.sum(a * a, axis=1))) >= halo:
            continue
        b = np.roll(a, -1, axis=0)
        b[starts + lengths - 1] = a[starts]
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        offsets = np.add.reduceat((a + b) * cross[:, None], starts, axis=0)
        return (x + offsets / (3 * np.add.reduceat(cross, starts)[:, None])) % SIDE
    raise ValueError("uncertified Voronoi cells")


def flat_graph(x, matching):
    """Return minimum-image bonds at the fixed or degree-matched cutoff."""
    pairs = np.asarray(sorted(cKDTree(x, boxsize=SIDE).query_pairs(3.3)))
    delta = x[pairs[:, 1]] - x[pairs[:, 0]]
    shifts = -np.rint(delta / SIDE).astype(int)
    vectors = delta + SIDE * shifts
    lengths = np.linalg.norm(vectors, axis=1)
    rc = np.sort(lengths)[EDGES - 1 : EDGES + 1].mean() if matching else model.BASE_CUTOFF_NM
    use = lengths <= rc
    if matching and np.count_nonzero(use) != EDGES:
        raise ValueError("distance tie at coordination cutoff")
    return pairs[use], vectors[use], shifts[use], rc


def compatibility(pairs, ui, uj):
    i, j = pairs.T
    columns = np.column_stack([2 * i, 2 * i + 1, 2 * j, 2 * j + 1])
    values = np.column_stack([-ui, uj])
    return coo_matrix(
        (values.ravel(), (np.repeat(np.arange(len(i)), 4), columns.ravel())),
        shape=(len(i), 2 * N),
    ).tocsr()


def curvature(C, lengths, k):
    """Compute the relaxed zero-strain curvature from a weighted least-squares residual."""
    A = C.multiply(np.sqrt(k)[:, None]).tocsr()
    target = lengths * np.sqrt(k) / 2
    sol = lsmr(A, target, atol=1e-12, btol=1e-12, maxiter=15000)
    if sol[1] not in (1, 2):
        raise ArithmeticError(sol[1])
    residual = target - A @ sol[0]
    return model.C_MNM_PER_OMM / AREA * (residual @ residual)


def sweep(seed, steps):
    x = np.random.default_rng(seed).uniform(0, SIDE, (N, 2))
    for iteration in range(1, max(steps) + 1):
        x = lloyd_step(x)
        if iteration in steps:
            name = f"lloyd{iteration}_{seed}"
            np.save(OUT / (name + ".npy"), x)
            p, v, _, rc = flat_graph(x, True)
            t = np.linalg.norm(v, axis=1)
            C = compatibility(p, v / t[:, None], v / t[:, None])
            k0 = curvature(C, t, np.ones(len(t)))
            print(
                name,
                rc,
                "uniform loss fraction",
                1 - k0 / (model.C_MNM_PER_OMM / AREA * (t @ t) / 4),
                flush=True,
            )


def match_uniform(seed, target):
    """Select jitter amplitude using only uniform-spring loss at matched degree."""
    # The toroidal lattice has determinant 49*51+2*7=N. The first inverse
    # column (51,-7)/N generates all N sites, with square-like local order.
    grid = ((np.arange(N)[:, None] * np.array([51, -7])) % N) * SIDE / N
    noise = np.random.default_rng(seed).normal(size=(N, 2))
    samples = {}

    def evaluate(amplitude):
        x = (grid + amplitude * noise) % SIDE
        p, v, _, _ = flat_graph(x, True)
        d = np.linalg.norm(v, axis=1)
        C = compatibility(p, v / d[:, None], v / d[:, None])
        K0 = curvature(C, d, np.ones(len(d)))
        loss = 1 - K0 / (model.C_MNM_PER_OMM / AREA * (d @ d) / 4)
        samples[amplitude] = loss

    for amp in np.linspace(0.01, 0.31, 16):
        evaluate(amp)
    for width in (0.02, 0.002):
        best = min(samples, key=lambda a: abs(samples[a] - target))
        for amp in np.linspace(best - width, best + width, 21):
            if amp > 0 and amp not in samples:
                evaluate(amp)
    best = min(samples, key=lambda a: abs(samples[a] - target))
    np.save(OUT / f"jitter_{seed}.npy", (grid + best * noise) % SIDE)
    np.savetxt(
        OUT / f"jitter_search_{seed}.csv",
        sorted(samples.items()),
        delimiter=",",
        header="coordinate_sd_nm,uniform_loss_fraction",
        comments="",
    )
    print("jitter", seed, best, samples[best], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    OUT.mkdir(exist_ok=True, parents=True)
    x = model.fibonacci_sphere()
    p, lengths = model.build_spring_graph(x, model.BASE_CUTOFF_NM)
    net = model.build_network(np.zeros(N), p, lengths)
    target = 1 - model.tangent_curvature(net, x)["K0_mNm"] / model.K_affine(net)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = []
        for seed in SEEDS:
            jobs.append(
                pool.submit(sweep, seed, [45, 200, 500, 1000] if seed == 42 else [45])
            )
            jobs.append(pool.submit(match_uniform, seed, target))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
