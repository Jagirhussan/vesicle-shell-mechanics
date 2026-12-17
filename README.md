# Vesicle shell mechanics

Code and data for *Clustering-induced softening through non-affine relaxation in heterogeneous spherical networks*. The model dilates a permanently bonded spring network and lets its nodes relax on the target sphere. Periodic planar networks provide a comparison at the same reference area and node density. In both geometries the central question is whether the increase in relaxation loss caused by clustering exceeds the increase in affine stiffness.

## Reproduce the figures and tables

Run these commands from the directory containing this README, with Python 3.10 or later.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py check
python analysis.py build
python figures.py
```

The figures command reads the saved data and results, including the spectral summaries supplied in `results/modes/`. By default it writes the 27 vector PDFs for Figures 1–7 to `figures/`. Use `--group spherical` for Figures 1–5 or `--group modes` for Figures 6–7. Multi-panel figures use filenames such as `fig02a_factorial.pdf`. Fig. 7 is a single plot, `fig07_compliance.pdf`.

`analysis.py check` verifies the spherical input hashes and refits the saved strain curves. `analysis.py build` computes the spherical contrasts and tables and compares them with the rounded manuscript values. To regenerate the mesh baselines and bootstrap summaries underlying Figs. 6–7 and Tables A5–A6 from the saved per-map arrays, run:

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python analysis.py modes
```

| Manuscript item | Data and figure sources |
| --- | --- |
| Fig. 1. Reference maps and imposed dilation | `data/representative_states.npz` supplies the two maps. The model schematic is drawn by `fig01` in `figures.py`. |
| Fig. 2. Factorial contrasts and affine contributions | `results/fig2_factorial_contrasts.csv`, `results/fig2_affine_classes.csv` |
| Fig. 3. Local deformation and global competition | `data/representative_states.npz`, `results/fig3_class_means.csv`, `results/fig3_local_contrasts.csv` |
| Fig. 4. Length-stratified stiffness shuffles | `results/fig4_parents.csv`, `results/fig4_children.csv`, `results/fig4_contrasts.csv` |
| Fig. 5. Density and connectivity | `data/density_controls.csv`, `results/fig5_contrasts.csv` |
| Fig. 6. Relaxed contrasts and cumulative spectral loss | `results/modes/architecture_contrasts.csv`, `results/modes/cumulative_curves.csv` |
| Fig. 7. Force-imbalance drive and compliance | `results/modes/map_metrics.csv`, filtered to spherical harmonic parents and their children |
| Tables 1–2. Biological interpretation and study design | Descriptive tables in the manuscript |
| Table 3. Class-resolved bond strain | `results/table_local_strain.csv` |
| Tables A1–A4. Factorial, shuffle, density and fit-window comparisons | `results/table_factorial.csv`, `results/table_shuffle.csv`, `results/table_density.csv`, `results/table_fit_validation.csv` |
| Table A5. Spherical and flat architecture contrasts | `results/modes/architecture_contrasts.csv` |
| Table A6. Mesh baselines and degree distributions | `results/modes/meshes.csv` (one row per graph, flat ensembles averaged over six meshes) |

## Run the model

`model.py` implements the Fibonacci mesh, spring and label assignments, constrained relaxation, finite-window fits and tangent-space curvature. The same assignment and stiffness rules apply to the periodic networks. Stiff and soft are prescribed mechanical classes. `SEEDED` identifies active-front clustered maps and `SPONTANEOUS` identifies uniformly random maps. Replicates are indexed from zero. The study and map identifiers in the spherical input files also serve as join keys for the raw data.

```sh
python model.py self-test
python model.py example --out results/example --verify
python model.py run --phi 0.5 --pattern SEEDED --rep 0 --set B --rule harmonic
```

The self-test compares energies, gradients and moduli to saved reference states. Installing OpenMM also enables an independent energy and force comparison. The example writes its settings, seed, code hash and results to `results/example/`. To compute the 192 spherical factorial evaluations, use `python model.py run-full --confirm-expensive --out results/campaign`.

### Periodic meshes and dilation modes

The following commands reproduce the periodic geometries and mode calculations from the seed recipes. A dense diagonalisation runs for each weighted network in the spectral ensemble. Set the process count with `--workers` and give each process one BLAS thread.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python periodic_control.py --workers 4
python modes.py sweep --workers 4
python modes.py spectra --workers 4
python modes.py forces --workers 4
python modes.py band
python analysis.py modes
python figures.py --group modes
```

The sweep computes harmonic curvatures at four Lloyd iteration counts for seed 42. The main ensemble contains 48 spherical originals, 36 spherical shuffled children and 1,152 flat maps across two mesh families, six seeds per family, two cutoffs, two architectures, twelve replicates and two mixing rules. The six spherical parent maps evaluated under each mixing rule are already among the originals. The spectra and sweep commands resume from completed map files in `results/modes/`. For a fresh simulation with a changed mesh or parameters, move the existing `results/modes/` directory aside before running the sequence.

### Read the spectral results

All paths below are relative to `results/modes/`. Moduli and relaxation losses are in mN/m, eigenvalues in kJ/mol/nm², drive in (mN/m)(kJ/mol/nm²) and compliance in nm² mol/kJ.

| File | Contents |
| --- | --- |
| `meshes.csv`, `lloyd_sweep.csv` | Geometry, degree histogram (array index equals degree), bond-length variance, angular order, mean equivalent stiff-component radius and uniform-spring loss. Periodic coordinates and integer bond image shifts accompany the tables. `jitter_search_*.csv` records all amplitudes used in the uniform-loss calibration. |
| `map_metrics.csv` | One row per weighted network. `Kaff` and `K0` are the affine and relaxed zero-strain curvatures. `L0 = Kaff − K0` and `q = K0/Kaff`. `KF2` is the finite-window estimate where measured. `Df` and `chi` give the drive and compliance, `F5` the low-mode loss fraction and `lambda50` the loss-weighted median eigenvalue. `Kpert = Kaff − Lpert` uses the uniform-stiffness inverse at the full measured drive. |
| `spectra/` | One compressed NPZ per weighted network. Arrays give positive eigenvalues in ascending order, squared drive, modal loss, cumulative loss fraction, soft-node weight and inverse participation ratio. A child index of −1 identifies an original. Soft-node weights for shuffled children refer to the parent mask. Sums within a degenerate eigenspace are invariant to the choice of basis. |
| `drive_fields.csv`, `spherical_rank_band.csv` | Geometric, disorder and signed cross contributions. The first table also reports neighbour roughness with parallel transport on the sphere. The rank-band table resolves positive-mode ranks 99–105 in the 42 harmonic spherical originals and children. |
| `architecture_contrasts.csv`, `sphere_minus_flat.csv`, `per_mesh_contrasts.csv` | Clustered-minus-random contrasts, sphere-minus-flat differences of contrasts and contrasts conditional on each reference mesh. |
| `group_means.csv`, `paired_shuffles.csv`, `cumulative_curves.csv` | Architecture means, paired parent–child results and cumulative curves with pointwise 95% intervals. |

