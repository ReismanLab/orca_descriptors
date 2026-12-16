# Lessons from running orca_descriptors (Sept–Dec 2026)

This file condenses the working sessions behind this repo: what was measured, what was decided and why,
and what went wrong. The docs say how the code works. This file says what to expect from it in practice.

## Decisions (do not undo without asking)

- **One repo, one environment.** bceg (conformer ensembles) was merged in from B-CEG-MCD as `bceg/`.
  `orcadesc` imports it directly. LoQI lives in `gp_env`, which needs RDKit ≥ 2026.3.
- **Hash stability.** Any new optional key stays out of the `params.json` hash while it is unset, so
  existing libraries keep their hash. Resources (`workers`, `threads`, `mem`, `slurm.*`, `batch_size`)
  are recorded but never hashed.
- **Stages 5–6 use the config's own `post_optimization` lot.** There is no "latest lot" and no
  `dft.from_lot`.
- **CREST defaults stay CREST's own.** `shake: 0, tstep: 2.0, crossing: false` is opt-in. Use it with
  `freeze`, because without it frozen atoms drift: SHAKE moves N donors, and the genetic crossing
  rebuilds atoms from free ones.
- **UMA `workers` defaults to one per allocated CPU.** CPUs are billed, so use them all. The memory
  default is `(workers+1)×3.6+2 GB` and tolerates up to ~300 atoms.
- **g-xTB batches never span molecules,** so cost stays attributable per molecule. `molden` is on by
  default. `--rerun-completed` keeps the previous outputs until the new run has condensed.
- **The noise filter is opt-in** (`filter.enabled: false`). The default table keeps every descriptor.
- **`all` never stops on a bad conformer.** It warns and writes `conformers_to_check.csv`.
- **DescriPyTor follows upstream's whole-complex convention.** It auto-bonds metals, so Sterimol along
  bonds toward Ni describes the whole complex.
- **CM5 was removed (Dec 2026).** It was Hirshfeld with a zero correction. Use `hirshfeld`.
- **NBO chemical naming** has these rules:
  - Keys are type + class + labels. Rydbergs are dropped.
  - A bond with ≥ 90 % of its density on one atom is keyed as that atom's LP.
  - Raw px/py/pz and basis coefficients are excluded because they depend on axis and basis.
  - A named d orbital needs ≥ 60 % character in the `frame`.
  - `$CHOOSE` is not used: forcing a Lewis structure across a library can turn bonds into antibonds
    without any warning.
- **Orbitals for the modelling app** come from the submit config (`dft.nbo_json`, every conformer), not
  from the spec.
- **No feeder job to drip-feed arrays under the SLURM limit** (user decision). The fix is the `deferred`
  status plus the up-front warning.
- **Off-git analyses (for example DATA/ensembles) stay off git.**

## Measured numbers

| What | Value |
|---|---|
| UMA memory per worker process | ~2 GB up to ~100 atoms, +~15 kB·N² above that; the model load peaks at ~5 GB (workers load one at a time) |
| `uma-conv` (fmax 0.01) continued from `uma-s-1p2` | 139 905 conformers, all converged, 852 CPU-h vs ~6 800 for the first lot |
| g-xTB single point + both redox states (35-atom Ni complex) | ~6 s (ORCA: hours); production 0.7–1.7 s per conformer |
| g-xTB numerical Hessian (same complex) | 14 min, and it fails on Ni complexes (`not symmetric`). Keep `freq_calc` off |
| g-xTB batching (`batch_size 50, workers 8`) | 195 conformers: 195→4 jobs, 5.96→1.51 core-h |
| g-xTB redox at 8 threads | N±1 energies vary run to run by up to 0.025 Eh (several nearby open-shell SCF solutions). At 1 thread the result is identical every run |
| NLMO rerun (`MORead NoIter`, NBO-only) | ~3 min per conformer on 4 cores (library_002: ~70 CPU-h). NoIter gives no Fock matrix, so energies and E(2) come from the original single point |
| Descriptor extraction | 308 conformers: 205 s serial, 60 s at `--jobs 8`; ~1 CPU-h per 1 000 conformers on the cluster; small sets get slower in parallel |
| Condensed file | 0.4–1.5 MB per conformer vs ~70 MB raw folder |
| NBO 2nd-order print threshold | 0.50 kcal/mol (closed shell), 0.25 per spin (open shell). A missing pair is filled with 0 when both orbitals exist |
| Pruning kept counts (nih2, same window) | rmsd 19 / cregen 6 / tfd(0.02) 3 of 26. cregen's extra removals are rotamers, not duplicates. TFD has no calibrated threshold |
| RMSD symmetry cap `max_automorphisms` | 10 000. One molecule has 20 736 automorphisms, so its kept count is an upper bound |

## Pitfalls already hit

- **SLURM per-user limit (10 000).** Seven g-xTB libraries submitted at once stranded 52 647 conformers
  at `prepared`, and nothing reported it. Today the dry run warns and refusals are recorded as `deferred`.
- **Code loads when a job starts.** A pull 4 minutes after a submit mixed code versions in GOAT jobs.
- **GOAT on split allocations.** With `ntasks: 4` and no `nodes: 1`, runs were spread over several
  nodes, and 43/80 runs launched only 1–3 of 8 workers while still reporting a minimum. That is now
  refused.
- **Spin.** fairchem's `atoms.info["spin"]` is the multiplicity. Passing the unpaired count (2/0
  instead of 3/1) gives wrong energies and geometries.
- **Weights on compute nodes.** Jobs cannot download, so fetch once on the login node.
  - fairchem reads only `FAIRCHEM_CACHE_DIR`, not `HF_HUB_CACHE`.
  - Conda's OpenSSL can't verify huggingface.co, so set `SSL_CERT_FILE` to certifi (`fetch-weights` does this).
  - If you move the cache, move it whole, including the root `blobs/` directory.
- **libstdc++ on EL9.** Import `sqlite3` before torch, and export `LD_LIBRARY_PATH=$CONDA_PREFIX/lib`.
- **OpenBLAS "Detect OpenMP Loop" flood.** `OPENBLAS_NUM_THREADS=1` is set for child processes.
- **ORCA keywords.** ORCA 6.1 rejects `b3lyp-d4` and bare `THF`.
- **NBO 7 limits.** 999 atoms / 5 000 basis functions. A large `FILE.47` needs `ulimit -s unlimited`.
- **cclib cannot read ORCA 6.1 compound outputs.** The in-house parsers read `*.property.json` and
  `calcParam.out` instead.
- **`module load python` on compute nodes** fails because of a missing `tar/1.34` module. Condense uses
  the system `python3`.
- **rsync.**
  - A trailing slash on the source nests or spills the folder.
  - macOS openrsync hangs on large trees; use gp_env's rsync 3.x.
  - Some prod folders still show an accidental `DATA/<LIB>/<LIB>/` nesting from this.
- **PyYAML keeps the last of duplicated keys silently.** `load_spec` now refuses duplicates. An old spec
  with two `numbering:` blocks gave all-NaN energies.
- **Placeholders.** `level_of_theory: {...}` parses as `{'...': None}`. It is accepted as "not set yet"
  and can be filled in later.
- **Open Babel perception.** It gives wrong tautomers and Ni–N bonds for metal complexes, so the
  descriptor SMILES comes from `molecule_registry.json` (`numbering.smiles.source: registry`).
- **`match_selection: first`** swapped A1/A2 in 5 BnCl molecules × 20 conformers. Use `lowest_indices`
  plus an extra stage for non-equivalent ortho atoms (3-pyridyl C2 vs C4).
- **Unsanitizable SDF** (Open Babel writes five-valent C). It is loaded without sanitization, so
  connectivity-only SMARTS still match.
- **Pyramidalization on long M–N contacts.** It used to crash a whole parallel run. It now returns NaN
  with a warning.
- **Two sessions in one working tree** silently reverted a fix once. Give parallel work its own worktree.
- **Removing a worktree with the DescriPyTor submodule** can deinit it for all worktrees. Run
  `git submodule init` again afterwards.

## Descriptor caveats (read before interpreting a table)

- **Energies.** Energies are in Hartree, HOMO/LUMO in eV. IP = E(cation) − E(neutral) and EA =
  E(neutral) − E(anion), both positive when the electron is bound. Fukui `f+ = q(N) − q(N+1)`.
- **Boltzmann averages** use the SCF energy of the single point (no thermal correction). Enthalpy and
  Gibbs columns are empty.
- **g-xTB libraries.** `charge_NBO_*` / `nbo_charge` slots hold Mulliken-type charges (see
  `charges.note`). NBO/NMR/polarizability/solvation columns are NaN and dropped. Redox from runs at
  8 threads is noisy on hard open-shell Ni cases.
- **`vib_freq_Ni-N*`** pick the strongest A–B axial mode in 1 400–3 500 cm⁻¹, which is a ligand mode (for
  example the oxazoline C=N stretch), not a Ni–N stretch. They are kept by decision.
- **DescriPyTor `B1_Ni-H*` / `B5_Ni-H*`** are constant across conformers. This is a modelling-side
  filter, not a bug.
- **Sterimol.** morfeus `Sterimol_*` and DescriPyTor `B1_/B5_/L_` use different radii and axes (B about
  +0.1 Å, L about +0.5 Å), so they are not interchangeable.
- **The B1–B5 angle** is unsigned (0–180°), can jump about 90°, and means nothing for a single-atom
  substituent.
- **`drop_atoms=[]`** in DescriPyTor Sterimol gives different values than the default. The adapter
  forwards `drop_atoms` only when atoms are listed.
- **Dihedrals.**
  - The sign is arbitrary for achiral backbones (for example LNiH2 N1–C1–C2–N2); use |dihedral| or
    cos/sin.
  - `handed_dihedrals` fixes the sign for one stereocentre.
  - Wrap-around at ±180° needs cos/sin.
- **Rank NBO names** (`nbo_hm3_*`, `nbo_lp2_*`) count from the highest NBO with occupancy ≥ 0.1, which
  is often an antibond, so ranks drift between conformers. Prefer `naming: chemical`.
- **Chemical NBO columns** exist only for conformers where NBO found that orbital. A d-orbital name
  under the 60 % cutoff falls back to `LP_d_<metal>`.
- **`trans:` labelling** must be on before you compare H1/H2 columns across molecules. Tables built
  before it (for example `20261019_LNiH2_library_002_*`) use arbitrary H1/H2.
- **Topology.** Some nih2 ensembles contain H₂ elimination and decoordinated Ni–N (up to 281 flagged
  conformers in one library). Enable `pruning.topology` / `numbering.topology` when this matters.

## Known open issues (Dec 2026)

- **Pre-existing test failures:** 2 slow regression tests fail because 6 LNiH2_library_001 conformers
  lack `optimization.xyz`. The bceg spawn-worker timing test is flaky.
- **CREST `reftopo: false` / `cluster: true`** have never been verified under CREST 3.0.2. Treat them as
  untested.
- **SIGTERM** stops a bceg step right away, so the last ~10 minutes of the allocation are lost. A grace
  alarm was proposed but not built.
- **Per-atom basis sets** (ORCA `NewGTO <index>`) can't be expressed: `extra_basis` is keyed by element.
- **Cancel-at-start** does not cover bceg ensemble jobs.
