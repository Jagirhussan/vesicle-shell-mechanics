#!/usr/bin/env python3
"""Dilation spectra, geometric and disorder forces, and spherical mode projections."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, lsmr
from scipy.spatial import cKDTree

import model
from periodic_control import (
    AREA,
    N,
    OUT,
    SEEDS,
    SIDE,
    compatibility,
    curvature,
    flat_graph,
)

SCALE = model.C_MNM_PER_OMM / AREA
RULES = ("harmonic", "arithmetic")
PATTERNS = ("SEEDED", "SPONTANEOUS")


@lru_cache(maxsize=2)
def geometry(mesh, construction):
    """Build bond vectors, rest lengths and the tangent compatibility matrix."""
    if mesh == "sphere":
        x = model.fibonacci_sphere()
        p, t = model.build_spring_graph(x, model.BASE_CUTOFF_NM)
        i, j = p.T
        v = x[j] - x[i]
        basis = model.tangent_bases(x)
        unit = v / t[:, None]
        C = compatibility(
            p,
            np.einsum("ei,eij->ej", unit, basis[i]),
            np.einsum("ei,eij->ej", unit, basis[j]),
        )
        tree, rc = cKDTree(x), model.BASE_CUTOFF_NM
    else:
        x = np.load(OUT / (mesh + ".npy"))
        p, v, _, rc = flat_graph(x, construction == "matched")
        t = np.linalg.norm(v, axis=1)
        unit = v / t[:, None]
        C = compatibility(p, unit, unit)
        tree = cKDTree(x, boxsize=SIDE)
    return x, p, v, t, C, tree, rc


def assignment(mesh, pattern, rep, x, tree):
    """Use the same label stream for cutoffs derived from one point set."""
    master = model.MAP_MASTER_SEED
    if mesh not in (
        "sphere",
        "lloyd45_42",
        "lloyd200_42",
        "lloyd500_42",
        "lloyd1000_42",
    ):
        family, seed = mesh.split("_")
        master = np.random.SeedSequence(
            [master, int(seed), int(family == "jitter")]
        ).generate_state(1)[0]
    rng = np.random.default_rng(
        model.derive_map_seed(rep, 0.5, pattern, master_seed=master)
    )
    return model.assign_labels(x, 0.5, pattern, rng, tree=tree)


def flat_fit(v, p, t, k):
    """Relax the periodic cell at imposed dilation and fit its F2 curvature."""
    i, j = p.T
    energies, norms = [], []
    strains = model.STRAINS[model.STRAINS <= model.PRIMARY_WINDOW]
    for eps in strains:
        affine = v * np.sqrt(1 + eps)

        # v includes the reference integer image shift. u is unwrapped.
        def objective(y):
            u = y.reshape(N, 2)
            r = affine + u[j] - u[i]
            length = np.linalg.norm(r, axis=1)
            extension = length - t
            edge = (k * extension / length)[:, None] * r
            g = np.column_stack(
                [
                    np.bincount(j, weights=w, minlength=N)
                    - np.bincount(i, weights=w, minlength=N)
                    for w in edge.T
                ]
            )
            return 0.5 * np.dot(k * extension, extension), (g - g.mean(0)).ravel()

        sol = minimize(
            objective,
            np.zeros(2 * N),
            jac=True,
            method="L-BFGS-B",
            options=dict(ftol=1e-17, gtol=1e-7, maxiter=6000),
        )
        norms.append(np.linalg.norm(sol.jac) / np.sqrt(N))
        energies.append(sol.fun)
    assert max(norms) <= model.PG_TARGET
    fit = model.fit_modulus(strains, np.array(energies), model.PRIMARY_WINDOW)
    return fit["K_mNm"], max(norms)


def min_force(C, f, tol=1e-13):
    # Minimum-norm solution C^T b=f gives f^T(C^TC)^+ f = ||b||^2.
    sol = lsmr(C.T, f, atol=tol, btol=tol, maxiter=15000)
    if np.linalg.norm(C.T @ sol[0] - f) > 1e-8 * np.linalg.norm(f):
        raise ArithmeticError("Green function residual")
    return sol[0]


def map_springs(mesh, pattern, rule, rep, child, x, pairs, lengths, tree):
    """Return the node labels and edge stiffnesses for a map or its shuffled child."""
    labels = assignment(mesh, pattern, rep, x, tree)
    k = model.build_network(labels, pairs, lengths, "B", rule).k
    if child >= 0:
        k = model.shuffle_stiffness(k, model.length_rank_bins(lengths), pattern, rep, child)
    return labels, k


def compute(task):
    """Store a map curvature and, for a spectral run, its positive-mode arrays."""
    mesh, graph, pattern, rule, rep, child, dense = task
    directory = OUT / ("spectra" if dense else "sweep") / mesh / graph
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{pattern}_{rule}_{rep}_{child}.npz"
    if path.exists():
        return
    x, p, v, t, C, tree, rc = geometry(mesh, graph)
    labels, k = map_springs(mesh, pattern, rule, rep, child, x, p, t, tree)
    ka = SCALE * np.dot(k, t * t) / 4
    k0 = curvature(C, t, k)
    stats = dict(
        mesh=mesh,
        graph=graph,
        pattern=pattern,
        rule=rule,
        rep=rep,
        child=child,
        rc=rc,
        Kaff=ka,
        K0=k0,
        L0=ka - k0,
        q=k0 / ka,
    )
    data = {}
    if dense:
        if mesh != "sphere" and rep == 0:
            f2, rms = flat_fit(v, p, t, k)
            stats.update(KF2=f2, rms=rms)
            assert abs(f2 - k0) < 0.05
        f = C.T @ (k * t / 2)
        fg = k.mean() * (C.T @ (t / 2))
        fh = f - fg
        i, j = p.T
        boundary = np.unique(p[labels[i] != labels[j]])
        both = np.intersect1d(np.unique(p[k == k.min()]), np.unique(p[k == k.max()]))
        stiff = labels.astype(bool)
        a = coo_matrix((np.ones(len(i)), (i, j)), shape=(N, N)).tocsr()[stiff][:, stiff]
        _, components = connected_components(a, directed=False)
        Rdom = np.sqrt(np.bincount(components) * AREA / (N * np.pi)).mean()
        g = min_force(C, fg)
        h = min_force(C, fh)
        green = SCALE / k.mean()
        H = (C.T @ C.multiply(k[:, None])).toarray(order="F")
        lam, u = eigh(H, driver="evd", overwrite_a=True, check_finite=False)
        n0 = 3 if mesh == "sphere" else 2
        assert (
            np.count_nonzero(abs(lam) < 1e-11 * lam[-1]) == n0
            and lam[0] > -1e-11 * lam[-1]
        )
        gap = lam[n0] / lam[-1]
        proj = u.T @ f
        norm = f @ f
        orth = np.abs(proj[:n0]).max() / np.sqrt(norm)
        w = lam[n0:]
        power = proj[n0:] ** 2
        parseval = abs(power.sum() / norm - 1)
        losses = SCALE * power / w
        err = abs(ka - losses.sum() - k0)
        assert gap > 1e-7 and orth < 1e-12 and parseval < 1e-12 and err < 1e-10
        cdf = np.cumsum(losses) / losses.sum()
        soft = np.empty_like(w)
        ipr = np.empty_like(w)
        for start in range(0, len(w), 128):
            sl = slice(start, min(start + 128, len(w)))
            field = u[:, n0 + start : n0 + sl.stop].reshape(N, 2, -1)
            mass = np.einsum("ijk,ijk->ik", field, field)
            soft[sl] = mass[~stiff].sum(axis=0)
            ipr[sl] = np.einsum("ij,ij->j", mass, mass)
        low = int(0.05 * len(w))
        D = SCALE * norm
        lp = green * np.dot(g + h, g + h)
        stats.update(
            Df=D,
            chi=losses.sum() / D,
            F5=cdf[low - 1],
            lambda50=w[np.searchsorted(cdf, 0.5)],
            soft_low=np.average(soft[:low], weights=losses[:low]),
            participation_low=np.average(1 / (N * ipr[:low]), weights=losses[:low]),
            Rdom=Rdom,
            boundary_fraction=len(boundary) / N,
            parent_boundary_fhet_fraction=(fh.reshape(N, 2)[boundary] ** 2).sum()
            / (fh @ fh),
            both_extremes_fraction=len(both) / N,
            Lpert=lp,
            Lpert_geom=green * np.dot(g, g),
            Lpert_het=green * np.dot(h, h),
            Lpert_cross=2 * green * np.dot(g, h),
            loss_ratio=(ka - k0) / lp,
            Dgeom=SCALE * (fg @ fg),
            Dhet=SCALE * (fh @ fh),
            Dcross=2 * SCALE * (fg @ fh),
            null_gap=gap,
            null_orth=orth,
            parseval=parseval,
            K0_error=err,
        )
        data.update(
            eigenvalue=w,
            power=power,
            loss=losses,
            cumulative=cdf,
            parent_soft_weight=soft,
            ipr=ipr,
        )
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as out:
        np.savez_compressed(out, stats=json.dumps(stats), **data)
    temporary.replace(path)


def tasks(mode):
    """Enumerate mesh, graph, pattern, mixing rule, replicate, child and spectral flag."""
    if mode == "sweep":
        meshes = [f"lloyd{n}_42" for n in (45, 200, 500, 1000)]
    else:
        meshes = ["sphere"] + [
            f"{family}_{s}" for s in SEEDS for family in ("lloyd45", "jitter")
        ]
    for mesh in meshes:
        for graph in ("sphere",) if mesh == "sphere" else ("fixed", "matched"):
            for pattern in PATTERNS:
                for rep in range(12):
                    for rule in RULES if mode != "sweep" else ("harmonic",):
                        children = (
                            (-1, 0, 1, 2)
                            if mesh == "sphere" and rep in (0, 5, 11)
                            else (-1,)
                        )
                        for child in children:
                            yield (
                                mesh,
                                graph,
                                pattern,
                                rule,
                                rep,
                                child,
                                mode != "sweep",
                            )


def neighbour_roughness(force, x, pairs):
    """Connection-graph Dirichlet energy divided by z_mean and total node power."""
    field = force.reshape(N, 2)
    i, j = pairs.T
    if x.shape[1] == 3:
        normal = x / np.linalg.norm(x, axis=1)[:, None]
        field = np.einsum("nij,nj->ni", model.tangent_bases(x), field)
        # Parallel transport j->i along the minor great-circle arc.
        a, b = normal[j], normal[i]
        factor = np.einsum("ij,ij->i", field[j], b) / (1 + np.einsum("ij,ij->i", a, b))
        diff = field[i] - (field[j] - factor[:, None] * (a + b))
    else:
        diff = field[i] - field[j]
    return np.sum(diff**2) / ((2 * len(i) / N) * np.dot(force, force))


def decompose(task):
    """Resolve the exact loss into geometric, disorder and signed cross terms."""
    mesh, graph, pat, rule, rep, child, _ = task
    x, p, _, t, C, tree, _ = geometry(mesh, graph)
    _, k = map_springs(mesh, pat, rule, rep, child, x, p, t, tree)
    f = C.T @ (k * t / 2)
    g = k.mean() * (C.T @ (t / 2))
    h = f - g
    A = C.multiply(np.sqrt(k)[:, None]).tocsr()
    a, b = min_force(A, g, tol=1e-15), min_force(A, h, tol=1e-15)
    return dict(
        mesh=mesh,
        graph=graph,
        pattern=pat,
        rep=rep,
        rule=rule,
        child=child,
        L0_geom=SCALE * np.dot(a, a),
        L0_het=SCALE * np.dot(b, b),
        L0_cross=2 * SCALE * np.dot(a, b),
        force_roughness=neighbour_roughness(f, x, p),
        disorder_roughness=neighbour_roughness(h, x, p),
    )


def band_projections(path):
    """Recover the drive projections at spherical positive-mode ranks 99–105."""
    pattern, rule, replicate, child = path.stem.split("_")
    x, pairs, _, lengths, C, tree, _ = geometry("sphere", "sphere")
    _, k = map_springs("sphere", pattern, rule, int(replicate), int(child),
                       x, pairs, lengths, tree)

    with np.load(path) as archive:
        eig = archive["eigenvalue"]
        modal_loss = archive["loss"]
    ranks = np.arange(99, 106)
    target = eig[ranks - 1]
    H = C.T @ C.multiply(k[:, None])
    # Recover interior eigenvectors without repeating a full dense eigensolve.
    spectrum, vectors = eigsh(
        H,
        k=32,
        sigma=(target[0] + target[-1]) / 2,
        v0=np.random.default_rng(17).normal(size=H.shape[0]),
    )
    indices = np.argmin(np.abs(target[:, None] - spectrum), axis=1)
    np.testing.assert_allclose(spectrum[indices], target, rtol=1e-10)
    assert len(set(indices)) == len(ranks)
    band = vectors[:, indices]
    geom = band.T @ (k.mean() * (C.T @ (lengths / 2)))
    disorder = band.T @ (C.T @ ((k - k.mean()) * lengths / 2))
    scale = SCALE / target
    loss = scale * (geom + disorder) ** 2
    np.testing.assert_allclose(loss, modal_loss[ranks - 1], atol=1e-8, rtol=1e-8)
    return [
        dict(
            pattern=pattern,
            replicate=replicate,
            child=child,
            rank=rank,
            eigenvalue=lam,
            loss=total,
            geom=g,
            disorder=h,
            cross=c,
            map_loss=modal_loss.sum(),
        )
        for rank, lam, total, g, h, c in zip(
            ranks,
            target,
            loss,
            scale * geom**2,
            scale * disorder**2,
            2 * scale * geom * disorder,
        )
    ]


def spherical_rank_band():
    """Resolve the geometric and disorder losses at positive-mode ranks 99–105."""
    paths = sorted((OUT / "spectra" / "sphere" / "sphere").glob("*_harmonic_*.npz"))
    if len(paths) != 42:
        raise ValueError(f"Expected 42 harmonic spherical spectra, found {len(paths)}")
    rows = [row for path in paths for row in band_projections(path)]
    with (OUT / "spherical_rank_band.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name, help_text in (
        ("sweep", "compute harmonic curvatures across Lloyd iteration counts"),
        ("spectra", "compute positive modes and their dilation losses for each map"),
        ("forces", "decompose the geometric and disorder contributions to loss"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--workers", type=int, default=4, help="concurrent maps")
    commands.add_parser("band", help="resolve the spherical harmonic-mixing rank band")
    args = parser.parse_args(argv)
    if args.mode == "band":
        spherical_rank_band()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "forces":
            rows = list(pool.map(decompose, tasks("spectra"), chunksize=12))
            with (OUT / "drive_fields.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        else:
            for count, _ in enumerate(pool.map(compute, tasks(args.mode)), 1):
                if count % 48 == 0:
                    print(f"{count} maps processed", flush=True)


if __name__ == "__main__":
    main()
