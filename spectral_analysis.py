"""Mesh baselines and map-, mesh- and parent-level statistics for dilation spectra."""

import json

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from periodic_control import AREA, N, OUT, SEEDS, curvature
from modes import PATTERNS, SCALE, assignment, geometry, tasks
import model

DRAWS = 15000
RANK = np.geomspace(1 / (2 * N - 3), 1, 90)  # positive spherical mode ranks


def write(rows, name):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def mesh_table():
    """Measure the uniform-spring and structural baselines for each mesh."""
    rows = []
    for mesh in ["sphere"] + [p.stem for p in sorted(OUT.glob("*.npy"))]:
        for graph in ["sphere"] if mesh == "sphere" else ["fixed", "matched"]:
            x, p, v, l, C, tree, rc = geometry(mesh, graph)
            z = np.bincount(p.ravel(), minlength=N)
            ka = SCALE * (l @ l) / 4
            k0 = curvature(C, l, np.ones_like(l))
            if mesh != "sphere":
                shift = np.rint((v - (x[p[:, 1]] - x[p[:, 0]])) / np.sqrt(AREA)).astype(
                    "i1"
                )
                np.savez_compressed(
                    OUT / f"bonds_{mesh}_{graph}.npz", pairs=p, image_shift=shift
                )
            radius = []
            adj = coo_matrix((np.ones(len(p)), p.T), shape=(N, N)).tocsr()
            for rep in range(12):
                lab = assignment(mesh, "SEEDED", rep, x, tree).astype(bool)
                _, cc = connected_components(adj[lab][:, lab], directed=False)
                radius.append(np.sqrt(np.bincount(cc) * AREA / (N * np.pi)).mean())
            # Local angular order is invariant to rotations of a node's basis.
            i, j = p.T
            if mesh == "sphere":
                basis = model.tangent_bases(x)
                t1, t2 = basis[:, :, 0], basis[:, :, 1]
                theta = np.concatenate(
                    [
                        np.arctan2(
                            np.einsum("ij,ij->i", sg * v, t2[idx]),
                            np.einsum("ij,ij->i", sg * v, t1[idx]),
                        )
                        for sg, idx in [(1, i), (-1, j)]
                    ]
                )
            else:
                theta = np.arctan2(v[:, 1], v[:, 0])
                theta = np.r_[theta, theta + np.pi]
            idx = np.r_[i, j]

            def angular_order(n):
                a = np.bincount(idx, weights=np.cos(n * theta))
                b = np.bincount(idx, weights=np.sin(n * theta))
                return np.mean(np.hypot(a, b) / z)

            rows.append(
                dict(
                    mesh=mesh,
                    graph=graph,
                    rc_nm=rc,
                    edges=len(l),
                    bond_order4=angular_order(4),
                    bond_order6=angular_order(6),
                    mean_degree=z.mean(),
                    degree_sd=z.std(),
                    degree_histogram=json.dumps(np.bincount(z).tolist()),
                    length_variance_nm2=l.var(),
                    sum_l2_nm2=l @ l,
                    mean_clustered_radius_nm=np.mean(radius),
                    uniform_loss_fraction=1 - k0 / ka,
                )
            )
    write(rows, "meshes")
    return pd.DataFrame(rows)


def load_maps(mode):
    """Read per-map results and verify the modal sum rules before resampling."""
    rows = []
    curves = []
    for mesh, graph, pat, rule, rep, child, dense in tasks(mode):
        with np.load(
            OUT / mode / mesh / graph / f"{pat}_{rule}_{rep}_{child}.npz"
        ) as z:
            row = json.loads(str(z["stats"]))
            if dense:
                c = z["cumulative"]
                assert len(c) == 2 * N - (3 if mesh == "sphere" else 2)
                assert row["null_gap"] > 1e-7 and row["null_orth"] < 1e-12
                assert row["parseval"] < 1e-12 and row["K0_error"] < 1e-10
                assert (
                    np.all(z["loss"] >= 0)
                    and abs(np.sum(z["loss"]) - row["L0"]) < 1e-10
                )
                assert np.allclose(
                    c, np.cumsum(z["loss"]) / row["L0"], atol=1e-11, rtol=0
                )
                assert np.all(np.diff(z["eigenvalue"]) >= 0)
                if mesh != "sphere" and rep == 0:
                    assert (
                        abs(row["KF2"] - row["K0"]) < 0.05
                        and row["rms"] <= model.PG_TARGET
                    )
                low = int(0.05 * len(c))
                power = z["power"]
                row["drive_low5"] = power[:low].sum() / power.sum()
                soft_fraction = (N - int(0.5 * N)) / N
                row["soft_low_excess"] = row["soft_low"] - soft_fraction
                enriched = z["parent_soft_weight"][:low] > soft_fraction
                row["soft_enriched_mode_fraction_low"] = enriched.mean()
                row["soft_enriched_loss_fraction_low"] = np.average(
                    enriched, weights=z["loss"][:low]
                )
                curves.append(np.interp(RANK, np.arange(1, len(c) + 1) / len(c), c))
                assert np.isclose(
                    row["Lpert"],
                    sum(row["Lpert_" + i] for i in ("geom", "het", "cross")),
                )
                assert np.isclose(
                    row["Df"], sum(row[i] for i in ("Dgeom", "Dhet", "Dcross"))
                )
            rows.append(row)
    frame = pd.DataFrame(rows)
    if mode == "spectra":
        keys = ["mesh", "graph", "pattern", "rep", "rule", "child"]
        frame = frame.merge(
            pd.read_csv(OUT / "drive_fields.csv"),
            on=keys,
            validate="one_to_one",
            how="left",
        )
        assert np.allclose(
            frame.L0, frame.L0_geom + frame.L0_het + frame.L0_cross, atol=1e-9, rtol=0
        )
        frame["Kpert"] = frame.Kaff - frame.Lpert
        frame["disorder_loss_ratio"] = frame.L0_het / frame.Lpert_het
    frame["family"] = frame.mesh.str.split("_").str[0]
    return frame, np.array(curves)


def sweep_summary(meshes):
    frame, _ = load_maps("sweep")
    a = frame.groupby(["mesh", "graph", "pattern"]).mean(numeric_only=True).K0.unstack()
    a["delta_K0"] = a.SEEDED - a.SPONTANEOUS
    a.reset_index().merge(meshes, on=["mesh", "graph"]).to_csv(
        OUT / "lloyd_sweep.csv", index=False
    )


def resampling():
    rng = np.random.default_rng(20261214)
    # Within a mesh, graph and rule reuse the same map. Sphere and Lloyd seed
    # 42 share map seed streams. Resample their replicate indices together.
    weights = {}
    for family in ("sphere", "lloyd45", "jitter"):
        for seed in (0,) if family == "sphere" else SEEDS:
            mesh = "sphere" if family == "sphere" else f"{family}_{seed}"
            for pat in PATTERNS:
                weights[mesh, pat] = (
                    weights["sphere", pat]
                    if mesh == "lloyd45_42"
                    else rng.multinomial(12, np.full(12, 1 / 12), size=DRAWS) / 12
                )
    outer = rng.multinomial(
        len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), size=DRAWS
    ) / len(SEEDS)
    return weights, outer


def ci(a):
    return np.percentile(a, [2.5, 97.5], axis=0)


def summaries(frame, curves):
    """Bootstrap architecture, geometry and shuffle contrasts in their sampling blocks."""
    weights, outer = resampling()
    metrics = [
        "Kaff",
        "L0",
        "K0",
        "q",
        "Df",
        "chi",
        "F5",
        "lambda50",
        "loss_ratio",
        "Lpert",
        "Lpert_geom",
        "Lpert_het",
        "Lpert_cross",
        "Dgeom",
        "Dhet",
        "Dcross",
        "soft_low",
        "participation_low",
        "parent_boundary_fhet_fraction",
        "boundary_fraction",
        "both_extremes_fraction",
        "Rdom",
        "drive_low5",
        "soft_low_excess",
        "soft_enriched_mode_fraction_low",
        "soft_enriched_loss_fraction_low",
        "force_roughness",
        "disorder_roughness",
        "L0_geom",
        "L0_het",
        "L0_cross",
        "disorder_loss_ratio",
        "Kpert",
    ]
    contrast, interactions, group_rows, curve_rows = [], [], [], []
    sphere = {}
    base = frame[frame.child == -1]
    per_mesh = []
    mechanical = ["Kaff", "L0", "K0", "q"]
    for (mesh, graph, rule), group in base.groupby(["mesh", "graph", "rule"]):
        clustered, random = (
            group[group.pattern == pat].sort_values("rep")[mechanical].to_numpy()
            for pat in PATTERNS
        )
        means = clustered.mean(axis=0) - random.mean(axis=0)
        random_draws = weights[mesh, "SPONTANEOUS"] @ random
        draws = weights[mesh, "SEEDED"] @ clustered - random_draws
        means = np.r_[means, means[2] / random.mean(axis=0)[0]]
        draws = np.column_stack((draws, draws[:, 2] / random_draws[:, 0]))
        for metric, value, lo, hi in zip(
            mechanical + ["delta_K0_over_random_Kaff"], means, *ci(draws)
        ):
            per_mesh.append(
                dict(
                    mesh=mesh,
                    graph=graph,
                    rule=rule,
                    metric=metric,
                    estimate=value,
                    lower=lo,
                    upper=hi,
                )
            )
    write(per_mesh, "per_mesh_contrasts")
    for (family, graph, rule), group in base.groupby(
        ["family", "graph", "rule"], sort=False
    ):
        boots = {}
        avg = {}
        for pat, pg in group.groupby("pattern"):
            map_avgs = []
            pooled = None
            for m, (mesh, g) in enumerate(pg.groupby("mesh", sort=True)):
                g = g.sort_values("rep")
                vals = np.column_stack((g[metrics], curves[g.index]))
                w = weights[mesh, pat]
                boot = w @ vals
                if family != "sphere":
                    boot *= outer[:, m, None]
                pooled = boot if pooled is None else pooled + boot
                map_avgs.append(vals.mean(0))
            mean = np.mean(map_avgs, axis=0)
            lo, hi = ci(pooled)
            for name, value, l, h in zip(metrics, mean, lo, hi):
                group_rows.append((family, graph, rule, pat, name, value, l, h))
            for r, value, l, h in zip(
                RANK, mean[len(metrics) :], lo[len(metrics) :], hi[len(metrics) :]
            ):
                curve_rows.append((family, graph, rule, pat, r, value, l, h))
            boots[pat] = pooled[:, : len(metrics)]
            avg[pat] = mean[: len(metrics)]
        diff = avg["SEEDED"] - avg["SPONTANEOUS"]
        boot = boots["SEEDED"] - boots["SPONTANEOUS"]
        names = metrics + ["delta_K0_over_random_Kaff"]
        diff = np.r_[diff, diff[2] / avg["SPONTANEOUS"][0]]
        boot = np.column_stack((boot, boot[:, 2] / boots["SPONTANEOUS"][:, 0]))
        for name, v, l, h in zip(names, diff, *ci(boot)):
            contrast.append((family, graph, rule, name, v, l, h))
        if family == "sphere":
            sphere[rule] = (diff, boot)
        else:
            delta = sphere[rule][0] - diff
            for name, v, l, h in zip(names, delta, *ci(sphere[rule][1] - boot)):
                interactions.append((family, graph, rule, name, v, l, h))
    cols = ["family", "graph", "rule", "metric", "estimate", "lower", "upper"]
    for data, name in [
        (contrast, "architecture_contrasts"),
        (interactions, "sphere_minus_flat"),
    ]:
        pd.DataFrame(data, columns=cols).to_csv(OUT / (name + ".csv"), index=False)
    pd.DataFrame(group_rows, columns=cols[:3] + ["pattern"] + cols[3:]).to_csv(
        OUT / "group_means.csv", index=False
    )
    shuffle = []
    for (pat, rule), grp in frame[
        (frame.mesh == "sphere") & frame.rep.isin([0, 5, 11])
    ].groupby(["pattern", "rule"]):
        rng = np.random.default_rng(20261214)
        ix = rng.integers(3, size=(DRAWS, 3))
        par = grp[grp.child == -1].sort_values("rep")
        ch = grp[grp.child >= 0]
        child = ch.groupby("rep")[metrics].mean().to_numpy()
        diff = par[metrics].to_numpy() - child
        for name, v0, v1, l, h in zip(
            metrics, par[metrics].mean(), child.mean(0), *ci(diff[ix].mean(1))
        ):
            shuffle.append((pat, rule, name, v0, v1, v0 - v1, l, h))
        c = np.stack([curves[g.index].mean(0) for _, g in ch.groupby("rep")])
        for r, v, l, h in zip(RANK, c.mean(0), *ci(c[ix].mean(1))):
            curve_rows.append(("sphere", "sphere", rule, "shuffled_" + pat, r, v, l, h))
    pd.DataFrame(
        shuffle,
        columns=[
            "pattern",
            "rule",
            "metric",
            "parent",
            "child",
            "parent_minus_child",
            "lower",
            "upper",
        ],
    ).to_csv(OUT / "paired_shuffles.csv", index=False)
    pd.DataFrame(
        curve_rows,
        columns=[
            "family",
            "graph",
            "rule",
            "pattern",
            "rank",
            "mean",
            "lower",
            "upper",
        ],
    ).to_csv(OUT / "cumulative_curves.csv", index=False)


def validate_curvatures(frame, data):
    net = pd.read_csv(data / "network_summary.csv")
    sh = pd.read_csv(data / "shuffle_children.csv")
    tangent = (
        pd.read_csv(data / "fit_and_tangent_checks.csv")
        .query("kind=='hessian'")
        .set_index("setting_id")
    )
    for row in frame[frame.mesh == "sphere"].itertuples():
        if row.child < 0:
            obs = net[
                (net.pattern == row.pattern)
                & (net.interface_rule == row.rule)
                & (net.phi == 0.5)
                & (net.stiffness_set == "B")
                & (net.replicate == row.rep)
            ].iloc[0]
            assert abs(tangent.loc[obs.setting_id, "K_mNm"] - row.K0) < 1e-9
            k, f2 = obs.K_aff_mNm, obs.K_rel_F2_mNm
        else:
            obs = sh[
                (sh.parent_pattern == row.pattern)
                & (sh.interface_rule == row.rule)
                & (sh.parent_replicate == row.rep)
                & (sh.shuffle_id == row.child)
            ].iloc[0]
            k, f2 = obs.K_aff_child_mNm, obs.K_rel_F2_mNm
        assert abs(row.Kaff - k) < 1e-9 and abs(row.K0 - f2) < 0.05
        frame.loc[row.Index, "KF2"] = f2
    frame["L_F2"] = frame.Kaff - frame.KF2


def build(data, mesh_only=False):
    """Summarise the reference meshes, regularity sweep and saved map spectra."""
    meshes = mesh_table()
    sweep_summary(meshes)
    if not mesh_only:
        frame, curves = load_maps("spectra")
        validate_curvatures(frame, data)
        frame.to_csv(OUT / "map_metrics.csv", index=False)
        summaries(frame, curves)
