#!/usr/bin/env python3
"""Render manuscript Figures 1–7 from saved data.

The figure numbers follow the manuscript. Multi-panel figures use one PDF per
panel (for example, fig02a_factorial.pdf). LaTeX supplies the panel letters.
See README.md for the data sources for each figure and table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import FancyBboxPatch

import model

BLUE = "#0072B2"      # Okabe–Ito colourblind-safe palette
ORANGE = "#D55E00"
COLORS = [BLUE, ORANGE]

plt.rcParams.update({
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
})

EPS_MAIN = 0.02
AFFINE_STRAIN_LINE = (np.sqrt(1.02) - 1) * 100
CLASS_ORDER = ["soft-soft", "interface", "stiff-stiff"]
CLASS_LABELS = ["Soft–soft", "Interface", "Stiff–stiff"]

# Publication typography — every panel title, x-axis label and y-axis label
# (including colour-bar labels) is sized from these three variables.
TITLE_FONTSIZE = 16
XLABEL_FONTSIZE = 14
YLABEL_FONTSIZE = 14


# ------------------------------------------------------------- panel helpers --
def save_panel(fig, out: Path, stem: str, letter: str = "") -> None:
    """Save a numbered vector PDF, with a letter for a multi-panel figure."""
    family, name = stem.split("_", 1)
    fig.savefig(out / f"{family}{letter}_{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def hemisphere(ax, xyz, pairs=None, values=None, cmap=None, norm=None,
               scatter_c=None, s=4):
    """Front-hemisphere (z>0) view: nodes coloured by ``values``/``scatter_c``,
    or edges coloured by ``values`` when ``pairs`` is given."""
    visible = xyz[:, 2] > 0
    if values is not None and pairs is not None:
        mask = visible[pairs].all(1)
        seg = xyz[pairs[mask], :2]
        lc = LineCollection(seg, array=values[mask], cmap=cmap, norm=norm,
                            linewidth=0.55)
        ax.add_collection(lc)
        obj = lc
    else:
        c = scatter_c[visible] if scatter_c is not None else (
            values[visible] if values is not None else None)
        obj = ax.scatter(xyz[visible, 0], xyz[visible, 1], c=c, s=s,
                         cmap=cmap, norm=norm, linewidths=0)
    ax.set(xlim=(-21, 21), ylim=(-21, 21), aspect="equal")
    ax.axis("off")
    return obj


def interval(ax, group, x, offset=0.0, color=BLUE, metric="estimate"):
    v = group[metric].to_numpy()
    lo = group.ci_lo.to_numpy()
    hi = group.ci_hi.to_numpy()
    ax.errorbar(np.asarray(x) + offset, v, yerr=[v - lo, hi - v],
                fmt="o" if color == BLUE else "s", color=color,
                capsize=3, ms=4, lw=1)


def load_states(data: Path):
    """The two saved replicate-0 maps with their eps=0.02 relaxed states and
    every derived spatial field used by fig01/fig03."""
    z = np.load(data / "representative_states.npz")
    states = []
    for tag, title in (("mapA", "Clustered"), ("mapB", "Random")):
        net = model.network_from_arrays(
            z[f"{tag}_xyz0"], z[f"{tag}_pairs"], z[f"{tag}_l0"], None,
            z[f"{tag}_k_harmonic"], z[f"{tag}_bond_class"])
        x_rel = z[f"{tag}_x_rel_eps0.020"]
        x_aff = model.affine_positions(z[f"{tag}_xyz0"], EPS_MAIN)
        _, tangent = model.tangential_displacement(x_rel, x_aff)
        u_mag = np.linalg.norm(tangent, axis=1)
        strain, _l = net.extensions(x_rel)
        strain = strain / net.l0
        states.append({"tag": tag, "title": title, "xyz0": z[f"{tag}_xyz0"],
                       "pairs": net.pairs, "labels": z[f"{tag}_phase_labels"],
                       "u_tangent": u_mag, "strain": strain,
                       "map_id": str(z[f"{tag}_id"][0])})
    return states


def node_legend(ax):
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=l)
                       for c, l in [(BLUE, "Stiff node"), (ORANGE, "Soft node")]],
              frameon=False, fontsize=7, loc="lower right",
              handletextpad=0.1, borderaxespad=0.1)


# ------------------------------------------------------------------- figures --
def fig01(states, out: Path):
    """(a) clustered labels (b) random labels (c) defined mechanical test."""
    for letter, j in (("a", 0), ("b", 1)):
        fig, ax = plt.subplots(figsize=(3.2, 3.4), layout="constrained")
        hemisphere(ax, states[j]["xyz0"], scatter_c=states[j]["labels"],
                   cmap=ListedColormap([ORANGE, BLUE]))
        ax.set_title(f"{states[j]['title']} labels", loc="left",
                     fontsize=TITLE_FONTSIZE)
        ax.plot([-19, -9], [-19, -19], color="k", lw=2)
        ax.text(-14, -22, "10 nm", ha="center", fontsize=8)
        node_legend(ax)
        save_panel(fig, out, "fig01_model", letter)
    fig, ax = plt.subplots(figsize=(3.65, 3.4), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.set_title("Conceptual sequence", fontsize=TITLE_FONTSIZE)
    steps = [
        (0.82, "Plant EV lipid heterogeneity", "Motivation; no measured domain map"),
        (0.50, "Quenched stiff / soft graph", r"Affine dilation: radius $\times\,\sqrt{1+\epsilon_s}$"),
        (0.18, "Tangential relaxation on target sphere", "Compare energy curvature and bond strain"),
    ]
    for y, title, detail in steps:
        ax.add_patch(FancyBboxPatch((0.03, y - 0.075), 0.94, 0.15,
                                    boxstyle="round,pad=0.012,rounding_size=0.018",
                                    facecolor="#F2F5F7", edgecolor="#9BA7AF", linewidth=0.8))
        ax.text(0.5, y + 0.026, title, ha="center", va="center", fontsize=10)
        ax.text(0.5, y - 0.032, detail, ha="center", va="center", fontsize=8.5, color="0.35")
    for top, bottom in zip(steps, steps[1:]):
        ax.annotate("", xy=(0.5, bottom[0] + 0.088), xytext=(0.5, top[0] - 0.088),
                    arrowprops=dict(arrowstyle="-|>", color="0.3", lw=0.9))
    save_panel(fig, out, "fig01_model", "c")


def fig02(results: Path, out: Path):
    """a–c factorial contrasts; d exact bond-class affine accounting."""
    cts = pd.read_csv(results / "fig2_factorial_contrasts.csv")
    aff = pd.read_csv(results / "fig2_affine_classes.csv")
    base = cts[cts.study == "stage2_main"]
    order = [(0.15, "A"), (0.15, "B"), (0.5, "A"), (0.5, "B")]
    for letter, metric, title in (
            ("a", "K_aff", "Affine inventory"),
            ("b", "L", "Operational relaxation loss"),
            ("c", "K_rel", "Relaxed curvature (F2)")):
        fig, ax = plt.subplots(figsize=(3.6, 3.3), layout="constrained")
        for j, rule in enumerate(("harmonic", "arithmetic")):
            g = base[(base.rule == rule) & (base.metric == metric)].set_index(
                ["phi", "stiffness_set"]).loc[order]
            interval(ax, g, np.arange(4), (j - 0.5) * 0.16, COLORS[j])
        ax.axhline(0, color="gray", lw=0.7)
        ax.set_xticks(range(4), ["0.15 / A", "0.15 / B", "0.50 / A", "0.50 / B"])
        ax.set_xlabel("Stiff-node fraction / stiffness set", fontsize=XLABEL_FONTSIZE)
        ax.set_ylabel("Contrast (mN m⁻¹)", fontsize=YLABEL_FONTSIZE)
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
        save_panel(fig, out, "fig02_factorial", letter)
    fig, ax = plt.subplots(figsize=(3.6, 3.3), layout="constrained")
    for j, rule in enumerate(("harmonic", "arithmetic")):
        g = aff[aff.interface_rule == rule].set_index("pattern")[
            ["K_aff_soft_mNm", "K_aff_interface_mNm", "K_aff_stiff_mNm"]]
        vals = (g.loc["SEEDED"] - g.loc["SPONTANEOUS"])[
            ["K_aff_soft_mNm", "K_aff_interface_mNm", "K_aff_stiff_mNm"]]
        ax.bar(np.arange(3) + (j - 0.5) * 0.32, vals, width=0.30,
               color=COLORS[j], label=rule.capitalize())
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_xticks(range(3), CLASS_LABELS)
    ax.set_ylabel("Affine contribution (mN m⁻¹)", fontsize=YLABEL_FONTSIZE)
    ax.set_title("Exact bond-class accounting", fontsize=TITLE_FONTSIZE)
    ax.legend(frameon=False, fontsize=8)
    save_panel(fig, out, "fig02_factorial", "d")


def fig03(states, results: Path, out: Path):
    """a–f spatial panels; g,h class dot plots; i global competition."""
    cm = pd.read_csv(results / "fig3_class_means.csv")
    cts = pd.read_csv(results / "fig3_local_contrasts.csv")

    # shared, *signed* colour limits spanning the real minima/maxima of both
    # saved maps (no clipping of compressive bonds)
    u_hi = max(float(s["u_tangent"].max()) for s in states)
    s_lo = min(float(s["strain"].min()) for s in states)
    s_hi = max(float(s["strain"].max()) for s in states)
    unorm = Normalize(0, u_hi)
    snorm = Normalize(s_lo, s_hi)
    col_titles = ["Labels", "Tangential motion", "Signed bond strain"]

    letter = "a"
    for r, st in enumerate(states):
        # labels panel
        fig, ax = plt.subplots(figsize=(3.3, 3.4), layout="constrained")
        hemisphere(ax, st["xyz0"], scatter_c=st["labels"],
                   cmap=ListedColormap([ORANGE, BLUE]))
        ax.set_title(col_titles[0], loc="left", fontsize=TITLE_FONTSIZE)
        ax.text(-0.12, 0.5, st["title"], rotation=90, va="center",
                fontsize=TITLE_FONTSIZE, transform=ax.transAxes)
        node_legend(ax)
        save_panel(fig, out, "fig03_local", letter)
        letter = chr(ord(letter) + 1)
        # tangential motion panel
        fig, ax = plt.subplots(figsize=(4.0, 3.4), layout="constrained")
        obj = hemisphere(ax, st["xyz0"], values=st["u_tangent"],
                         cmap="viridis", norm=unorm)
        ax.set_title(col_titles[1], loc="left", fontsize=TITLE_FONTSIZE)
        cbar = fig.colorbar(obj, ax=ax, shrink=0.75, pad=0.02)
        cbar.set_label("nm", fontsize=YLABEL_FONTSIZE)
        save_panel(fig, out, "fig03_local", letter)
        letter = chr(ord(letter) + 1)
        # signed bond strain panel
        fig, ax = plt.subplots(figsize=(4.0, 3.4), layout="constrained")
        obj = hemisphere(ax, st["xyz0"], pairs=st["pairs"], values=st["strain"],
                         cmap="coolwarm", norm=snorm)
        ax.set_title(col_titles[2], loc="left", fontsize=TITLE_FONTSIZE)
        cbar = fig.colorbar(obj, ax=ax, shrink=0.75, pad=0.02)
        cbar.set_label("Δℓ / ℓ₀", fontsize=YLABEL_FONTSIZE)
        save_panel(fig, out, "fig03_local", letter)
        letter = chr(ord(letter) + 1)

    for letter, rule in (("g", "harmonic"), ("h", "arithmetic")):
        fig, ax = plt.subplots(figsize=(3.6, 3.3), layout="constrained")
        g = cm[cm.interface_rule == rule]
        for p, pat in enumerate(["SEEDED", "SPONTANEOUS"]):
            for i, cl in enumerate(CLASS_ORDER):
                y = g[(g.pattern == pat) & (g.bond_class == cl)].strain_mean.to_numpy() * 100
                ax.scatter(i + (p - 0.5) * 0.18 + np.linspace(-0.035, 0.035, len(y)),
                           y, s=10, color=COLORS[p], alpha=0.7)
                ax.plot([i + (p - 0.5) * 0.18 - 0.07, i + (p - 0.5) * 0.18 + 0.07],
                        [y.mean()] * 2, color="k", lw=1.5)
        ax.axhline(AFFINE_STRAIN_LINE, color="gray", ls="--", lw=0.8)
        ax.set_xticks(range(3), CLASS_LABELS, rotation=25)
        ax.set_ylabel("Map mean bond strain (%)", fontsize=YLABEL_FONTSIZE)
        ax.set_title(f"{rule.capitalize()}; n = 12/group", loc="left",
                     fontsize=TITLE_FONTSIZE)
        ax.set_ylim(0.45, 1.6)
        if rule == "harmonic":
            ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=l)
                               for c, l in zip(COLORS, ["Clustered", "Random"])],
                      frameon=False, fontsize=6, loc="upper right")
        save_panel(fig, out, "fig03_local", letter)

    fig, ax = plt.subplots(figsize=(3.5, 3.3), layout="constrained")
    g = cts[(cts.study == "stage2_main") & (cts.stiffness_set == "B")]
    for j, rule in enumerate(("harmonic", "arithmetic")):
        s = g[g.rule == rule].set_index("metric").loc[["K_aff", "L", "K_rel"]]
        interval(ax, s, [0, 1, 2], (j - 0.5) * 0.15, COLORS[j])
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_xticks([0, 1, 2], ["ΔKaff", "ΔL", "ΔKrel"])
    ax.set_ylabel("Contrast (mN m⁻¹)", fontsize=YLABEL_FONTSIZE)
    ax.set_title("Global competition; F2", loc="left", fontsize=TITLE_FONTSIZE)
    ax.legend(handles=[plt.Line2D([], [], marker=m, ls="", color=c, label=l)
                       for m, c, l in zip(["o", "s"], COLORS,
                                          ["Harmonic", "Arithmetic"])],
              frameon=False, fontsize=6, loc="lower left")
    save_panel(fig, out, "fig03_local", "i")


def fig04(results: Path, out: Path):
    """a,b parent-level shuffle effects; c parent-level contrasts."""
    pars = pd.read_csv(results / "fig4_parents.csv")
    child = pd.read_csv(results / "fig4_children.csv")
    sh = pd.read_csv(results / "fig4_contrasts.csv")
    sh["state"] = sh["state"].fillna("null")  # pandas reads the literal "null" as NaN
    for letter, rule in (("a", "harmonic"), ("b", "arithmetic")):
        fig, ax = plt.subplots(figsize=(3.4, 3.3), layout="constrained")
        g = pars[pars.interface_rule == rule]
        for pi, pat in enumerate(("SEEDED", "SPONTANEOUS")):
            for r, row in enumerate(
                    g[g.pattern == pat].sort_values("replicate").itertuples()):
                xx = pi + (r - 1) * 0.13
                ax.scatter(xx, row.L_excess_mNm, marker=["o", "s", "^"][r],
                           color=COLORS[pi], s=35)
                ch = child[(child.parent_assignment_id == row.parent_assignment_id)
                           & (child.interface_rule == rule)]
                ax.scatter(np.full(len(ch), xx),
                           row.L_mNm - ch.L_child_mNm,
                           color=COLORS[pi], s=8, alpha=0.35)
        ax.axhline(0, color="gray", lw=0.7)
        ax.set_xticks([0, 1], ["Clustered", "Random"])
        ax.set_ylabel("Lparent − Lshuffle (mN m⁻¹)", fontsize=YLABEL_FONTSIZE)
        ax.set_title(rule.capitalize(), fontsize=TITLE_FONTSIZE)
        ax.text(0.04, 0.60, "3 parents/group\nSmall dots: 3 children/parent",
                transform=ax.transAxes, va="top", fontsize=7)
        save_panel(fig, out, "fig04_shuffle", letter)
    fig, ax = plt.subplots(figsize=(3.6, 3.3), layout="constrained")
    for j, rule in enumerate(("harmonic", "arithmetic")):
        g = sh[sh.rule == rule].set_index("state").loc[["original", "null", "excess"]]
        interval(ax, g, np.arange(3), (j - 0.5) * 0.15, COLORS[j])
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_xticks(range(3), ["Original", "Null", "Difference"], rotation=25)
    ax.set_title("Parent-level contrasts", fontsize=TITLE_FONTSIZE)
    ax.set_ylabel("Relaxation-loss contrast\n(mN m⁻¹)", fontsize=YLABEL_FONTSIZE)
    ax.legend(handles=[plt.Line2D([], [], marker=m, ls="", color=c, label=l)
                       for m, c, l in zip(["o", "s"], COLORS,
                                          ["Harmonic", "Arithmetic"])],
              frameon=False, fontsize=6, loc="upper right")
    save_panel(fig, out, "fig04_shuffle", "c")


def fig05(data: Path, results: Path, out: Path):
    """a connectivity; b clustered morphology; c,d F2 relaxed contrasts."""
    dc = pd.read_csv(data / "density_controls.csv")
    cts = pd.read_csv(results / "fig5_contrasts.csv")
    rhos = [0.35, 0.5, 0.75]
    fig, ax = plt.subplots(figsize=(3.5, 3.1), layout="constrained")
    for j, construction in enumerate(("fixed_cutoff", "coordination_matched")):
        g = dc[dc.construction == construction]
        base = dc[(dc.construction == "balanced_baseline")
                  & (dc.interface_rule == "harmonic")]
        g = pd.concat([g, base])
        ax.plot(rhos, g.groupby("rho_nodes_per_nm2").mean_degree.mean(),
                marker=["o", "s"][j], color=COLORS[j],
                label=["Fixed cutoff", "Coordination matched"][j])
    ax.set_xticks(rhos)
    ax.set_xlabel("Node density (nm⁻²)", fontsize=XLABEL_FONTSIZE)
    ax.set_ylabel("Mean graph degree", fontsize=YLABEL_FONTSIZE)
    ax.set_title("Connectivity", fontsize=TITLE_FONTSIZE)
    ax.legend(frameon=False, fontsize=8)
    save_panel(fig, out, "fig05_density", "a")
    fig, ax = plt.subplots(figsize=(3.5, 3.1), layout="constrained")
    for j, construction in enumerate(("fixed_cutoff", "coordination_matched")):
        g = dc[dc.construction == construction]
        base = dc[(dc.construction == "balanced_baseline")
                  & (dc.interface_rule == "harmonic")]
        g = pd.concat([g, base])
        ax.plot(rhos, g[g.pattern == "SEEDED"].groupby(
            "rho_nodes_per_nm2").domain_mean_r_eq_nm.mean(),
            marker=["o", "s"][j], color=COLORS[j])
    ax.set_xticks(rhos)
    ax.set_xlabel("Node density (nm⁻²)", fontsize=XLABEL_FONTSIZE)
    ax.set_ylabel("Mean domain radius (nm)", fontsize=YLABEL_FONTSIZE)
    ax.set_title("Clustered morphology", fontsize=TITLE_FONTSIZE)
    save_panel(fig, out, "fig05_density", "b")
    for letter, k, rule in (("c", 0, "harmonic"), ("d", 1, "arithmetic")):
        fig, ax = plt.subplots(figsize=(3.5, 3.1), layout="constrained")
        for j, construction in enumerate(("fixed_cutoff", "coordination_matched")):
            s = cts[((cts.construction == construction)
                     | (cts.construction == "balanced_baseline"))
                    & (cts.rule == rule) & (cts.metric == "K_rel")].sort_values("rho")
            interval(ax, s, s.rho.to_numpy(), (j - 0.5) * 0.006, COLORS[j])
        ax.set_xticks(rhos)
        ax.set_xlabel("Node density (nm⁻²)", fontsize=XLABEL_FONTSIZE)
        ax.set_ylabel("ΔKrel (mN m⁻¹)", fontsize=YLABEL_FONTSIZE)
        ax.set_title(f"{rule.capitalize()}; F2, n = 4/group",
                     fontsize=TITLE_FONTSIZE)
        ax.axhline(0, color="gray", lw=0.7)
        save_panel(fig, out, "fig05_density", letter)


def fig06(results: Path, out: Path):
    """a relaxed contrasts; b,c cumulative harmonic loss on the sphere and torus."""
    contrasts = pd.read_csv(results / "modes" / "architecture_contrasts.csv")
    curves = pd.read_csv(results / "modes" / "cumulative_curves.csv")
    graphs = [("sphere", "sphere"), ("lloyd45", "fixed"), ("lloyd45", "matched"),
              ("jitter", "fixed"), ("jitter", "matched")]
    labels = ["Sphere", "Lloyd, fixed", "Lloyd, matched", "Jittered, fixed", "Jittered, matched"]
    fig, ax = plt.subplots(figsize=(4.3, 3.3), layout="constrained")
    for rule, offset, marker, color in zip(("harmonic", "arithmetic"), (-0.12, 0.12),
                                          ("o", "s"), COLORS):
        subset = contrasts[(contrasts.rule == rule) & (contrasts.metric == "K0")]
        ordered = subset.set_index(["family", "graph"]).loc[graphs]
        ax.errorbar(ordered.estimate, np.arange(len(graphs)) + offset,
                    xerr=[ordered.estimate - ordered.lower, ordered.upper - ordered.estimate],
                    fmt=marker, color=color, ms=4, capsize=3, label=rule.capitalize())
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_yticks(np.arange(len(graphs)), labels)
    ax.set_ylim(5.6, -0.6)
    ax.set_xlabel(r"$\Delta K_0$ (mN m$^{-1}$)", fontsize=XLABEL_FONTSIZE)
    ax.set_title("Dilation contrast", fontsize=TITLE_FONTSIZE)
    ax.legend(fontsize=9, loc="lower left", frameon=False)
    save_panel(fig, out, "fig06_spectra", "a")

    for letter, title in (("b", "Sphere, harmonic"), ("c", "Flat, harmonic")):
        fig, ax = plt.subplots(figsize=(3.6, 3.3), layout="constrained")
        for pattern, name, color in zip(("SEEDED", "SPONTANEOUS"), ("Clustered", "Random"), COLORS):
            if letter == "b":
                series = [("sphere", "sphere", pattern, name, "-"),
                          ("sphere", "sphere", "shuffled_" + pattern, "Shuffled " + name.lower(), "--")]
            else:
                series = [("lloyd45", "matched", pattern, "Lloyd, " + name.lower(), "-"),
                          ("jitter", "matched", pattern, "Jittered, " + name.lower(), "--")]
            for family, graph, source, label, style in series:
                subset = curves[(curves.family == family) & (curves.graph == graph)
                                & (curves.rule == "harmonic") & (curves.pattern == source)]
                ax.plot(subset["rank"], subset["mean"], style, label=label, color=color, lw=1.4)
                ax.fill_between(subset["rank"].to_numpy(), subset.lower.to_numpy(),
                                subset.upper.to_numpy(), color=color, alpha=0.13)
        ax.set(xscale="log", ylim=(0, 1.04))
        ax.set_xlabel("Fraction of positive modes", fontsize=XLABEL_FONTSIZE)
        if letter == "b":
            ax.set_ylabel("Cumulative fraction of loss", fontsize=YLABEL_FONTSIZE)
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
        ax.legend(fontsize=8.5, loc="upper left", frameon=False)
        save_panel(fig, out, "fig06_spectra", letter)


def fig07(results: Path, out: Path):
    """Harmonic spherical parents and their children in drive–compliance space."""
    maps = pd.read_csv(results / "modes" / "map_metrics.csv")
    group = maps[(maps.mesh == "sphere") & (maps.rule == "harmonic")
                 & maps.rep.isin([0, 5, 11])]
    fig, ax = plt.subplots(figsize=(4.4, 3.3), layout="constrained")
    drive = np.linspace(1.15, 3.4, 140)
    for loss in (40, 60, 80):
        ax.plot(drive, loss / (10 * drive), color="0.86", lw=0.8, zorder=0)
        ax.text(drive[-1], loss / (10 * drive[-1]), str(loss), color="0.4",
                ha="right", va="bottom", fontsize=8)
    for pattern, label, color in zip(("SEEDED", "SPONTANEOUS"), ("Clustered", "Random"), COLORS):
        for rep, block in group[group.pattern == pattern].groupby("rep"):
            parent = block[block.child == -1].iloc[0]
            children = block[block.child >= 0]
            x0, y0 = parent.Df / 1e4, parent.chi * 1e3
            for row in children.itertuples():
                ax.plot([x0, row.Df / 1e4], [y0, row.chi * 1e3],
                        color=color, alpha=0.45, lw=0.8, zorder=1)
            ax.scatter(children.Df / 1e4, children.chi * 1e3, facecolor="white",
                       edgecolor=color, s=28, zorder=2)
            ax.scatter(x0, y0, color=color, s=32, label=label if rep == 0 else None, zorder=3)
    ax.set_xlabel(r"Force-imbalance drive $D_f$" + "\n"
                  + r"[$10^4$ (mN m$^{-1}$)(kJ mol$^{-1}$ nm$^{-2}$)]", fontsize=XLABEL_FONTSIZE)
    ax.set_ylabel(r"$\chi_{\rm eff}$ ($10^{-3}$ nm$^2$ mol kJ$^{-1}$)", fontsize=YLABEL_FONTSIZE)
    ax.set_ylim(0.9, 6.1)
    ax.scatter([], [], facecolor="white", edgecolor="0.3", s=28, label="Shuffled children")
    ax.legend(frameon=False, fontsize=9)
    save_panel(fig, out, "fig07_compliance")


# ------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render manuscript Figures 1–7")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--group", choices=("all", "spherical", "modes"),
                    default="all", help="render all figures (default), Figs. 1–5 (spherical) or Figs. 6–7 (modes)")
    args = ap.parse_args(argv)
    data, results, out = Path(args.data), Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.group in ("all", "spherical"):
        states = load_states(data)
        fig01(states, out)
        fig02(results, out)
        fig03(states, results, out)
        fig04(results, out)
        fig05(data, results, out)
    if args.group in ("all", "modes"):
        fig06(results, out)
        fig07(results, out)
    print(f"Figures written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
