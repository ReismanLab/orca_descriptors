# From condensed ORCA files to the descriptor tables

The laptop half of the pipeline: one **spec** per molecule family drives atom numbering, extraction with
the two engines and the Boltzmann aggregation. The short version is in the [README](../README.md); this
page is the reference. The spec sections and defaults live in `desc_utils/spec.py::DEFAULTS`.

```
ORCA compound job per conformer                                                            (cluster)
        │  optimization.xyz, *.property.json, singlepoint.json (GBW dump), calcParam.out (NBO, frequencies)
        ▼
[1] condense  ──►  <conf>/orca_condensed.json      (standard-library Python, ~0.4 to 1.5 MB per conformer)
        │  rsync optimization.xyz + orca_condensed.json                                        (laptop)
        ▼
[2] spec  ──►  [3] number  ──►  [4] extract  ──►  [5] aggregate (+ optional filter)
     <date>_<name>_atom_numbering_results.csv   <date>_<name>_combined_descriptors.csv   <date>_<name>_descriptors.csv
```

## Commands

All stages read the same spec. From the repository root, in `gp_env`:

```bash
python -m desc_utils.run validate  --spec specs/lnih2_pyox.yaml
python -m desc_utils.run condense  --spec specs/lnih2_pyox.yaml            # -> <conf>/orca_condensed.json (normally run on the cluster)
python -m desc_utils.run number    --spec specs/lnih2_pyox.yaml            # -> <date>_<name>_atom_numbering_results.csv
python -m desc_utils.run extract   --spec specs/lnih2_pyox.yaml            # -> <date>_<name>_combined_descriptors.csv (per conformer)
python -m desc_utils.run aggregate --spec specs/lnih2_pyox.yaml            # -> <date>_<name>_descriptors.csv
python -m desc_utils.run all       --spec specs/lnih2_pyox.yaml --jobs 4   # number -> extract -> aggregate
```

`python -m desc_utils.run <command> --help` lists the options (`--numbering` to reuse an existing table,
`--families` to run a subset of descriptor families, `--strict` to fail on any numbering problem,
`--filter` to apply the spec's noise filter, `--overwrite-xyz-json`).

`--jobs N` spreads the per-conformer work (Open Babel and SMARTS numbering, morfeus geometry, ORCA and
DescriPyTor extraction) over N processes; `--jobs 0` takes every core, the default is one. The tables
are the same whatever N. The first run of a library is the one to parallelise: the morfeus results are
cached in `<conf>/xyz.json` (`<conf>/xyz_<stem>.json` when `data.geometry_file` is not `optimization.xyz`)
and read back on the next runs.

Output names carry the date of the run and the spec name so that nothing is overwritten from one run
to the next (`output` section of the spec).

### Re-run after changing the spec or adding conformers

| You changed | Run |
|---|---|
| Descriptor terms only | `python -m desc_utils.run extract --spec S` then `aggregate --spec S` (morfeus geometry is cached in `<conf>/xyz.json`; add `--overwrite-xyz-json` if you changed `vbur_radii`, or set `use_cached_json: false` if you changed the **numbering** - the cache check compares column NAMES, and a relabelled `N1` changes which atom a column describes without changing one name, so nothing can detect it. Adding `quadrants` is detected.) |
| Atom labels or numbering rules | `all --spec S`, or `number --spec S` then `all --spec S --numbering <csv>` after hand corrections |
| Added conformer folders on the cluster | condense on the cluster (existing files are skipped), rsync, then `all --spec S` |
| Only the aggregation temperature | `aggregate --spec S` |
| The `prune` block (another energy window or RMSD threshold) | `extract --spec S` then `aggregate --spec S`; the prune runs between numbering and extraction, so the numbering table is reused as it is |
| You want the noise filter (correlation / variance pruning) for a modelling set | `aggregate --spec S --filter`, or set `filter.enabled: true` in the spec; needs enough molecules for correlations to mean anything (with two molecules every column is perfectly correlated and one survives) |

### Conformers that need a look

The run never stops for a bad conformer. One that could not be numbered, or whose ORCA job is
running, failed or absent, is left out or NaN in the tables, the molecule gets
`all_conformers_completed = False` in the spreadsheet, and the conformer is listed in
`<today>_<LIB>_conformers_to_check.csv` with the reason (`numbering_status`, `numbering_notes`,
`orca_job_status`). Correcting a few atom indices by hand in the numbering table is a normal outcome;
rerun with the corrected table instead of re-deriving it:

```bash
python -m desc_utils.run all --spec specs/<LIB>.yaml --numbering <date>_<LIB>_atom_numbering_results.csv
```

## The spec

A spec has these sections:

| Section | Content |
|---|---|
| `name` | the library name, used in the output file names |
| `data` | `root` folder (`DATA/<LIB>`), `layout: molecule/conformer`, `conformer_glob`, `geometry_file` (the xyz every stage reads: numbering, morfeus, comment-line energy), `molecule_id_column`, `condensed_file` (`null` = raw ORCA files only). |
| `atoms` | Ordered map `label -> expected element` (`null` = any). Labels are the only way descriptors refer to atoms. |
| `numbering` | `backend` (`smarts`, `manual`, `first_n`, `molalign`), `index_base`, per-backend block, optional `orient` rules, `annotators`, `smiles` mode, `energy` (`source: orca`, the SCF energy of `basename`, column `SCF_energy`; or `source: xyz_comment`, the `key=` value of the extended-xyz comment line in `units`, converted to Hartree, with a mandatory `column` name that may not be `SCF_energy`). |
| `descriptors.orca` | Four families with label lists: `xyz` (atoms, bonds, angles, dihedrals, `handed_dihedrals` (dihedral times the handedness of a stereocentre, see `docs/descriptors.md`), [quadrants](#quadrant-and-octant-frames), `vbur_radii`), `charges`, `nbo` (`homo_lumo_rank_range`, `nbo_block_index`, `spin`), `redox` (Fukui `prefixes`, `nbo_block_map`). |
| `descriptors.descripytor` | DescriPyTor "Schema B" keys with label tuples: `charges`, `charge_diff`, `sterimol`, `bond_length`, `bond_angle`, `stretching_vibration`, `bending_vibration`, `dipole`, plus thresholds, `radii`, `drop_atoms`. |
| `aggregate` | `group_by`, `energy_column` (defaults to `numbering.energy.column`), `temperature_K`, `kB_hartree_per_K`, `stats`, `carry_first`. |
| `geometry` | The shape the site labels assume (`shape`, `donors` around `centre`, `max_deviation` in tau4 / tau5); a conformer further from it is `geometry_rejected`. Off by default. See [Geometry gate](#geometry-gate-the-geometry-block). |
| `hemisphere` | How `N1`/`N2` are told apart: by SMARTS match order (off, the default) or by BUNNY's steric convention (on). See [Donor labelling](#donor-labelling-the-hemisphere-block). |
| `trans` | Which labels of a pair sit opposite which donors (`H1` trans to `N2`, `H2` to `N1`), by L-M-L angle, per conformer. Off by default. See [Trans labelling](#trans-labelling-the-trans-block). |
| `prune` | Which conformers of the finished library are described: `energy_window_kcal_mol` (per molecule) and `rmsd_threshold_angstrom` (heavy-atom RMSD, lowest-energy conformer kept), on `energy_column`. Off by default. Not stage 5 — see [stages/5_pruning.md](stages/5_pruning.md#the-other-prune-choosing-conformers-of-a-library-that-is-already-computed). |
| `filter` | Every option of `filter_numeric_descriptors`, plus `metal_label` (the metal label, or `null` for organic molecules). |
| `output` | File names of the three stage outputs and of `check_csv`, the list of conformers to look at; `{date}` and `{name}` are filled in at run time. |

`validate` reports every problem at once (unknown labels, wrong arity, SMARTS that do not parse, roles
outside the SMARTS, labels never assigned). Quote every SMARTS string: `#` starts a YAML comment.

### Adding a new molecule family

Copy the closest shipped spec (`specs/lnih2_pyox.yaml` for metal complexes, `specs/test_molecules_at1_at2.yaml`
for small organics), then edit `atoms`, `numbering` (SMARTS stages, or `manual` with your CSV, or `first_n`),
the label lists under `descriptors` (delete the terms you do not need), and `filter.metal_label`. Run
`validate`, then `number` and check the `numbering_status` column before `extract`.

### Geometry-only descriptors from UMA structures

The morfeus family (`descriptors.orca.xyz`: SASA, %Vbur, bond lengths, angles, dihedrals, Sterimol,
pyramidalisation, quadrants) needs nothing but an xyz file, so a library pre-optimised with UMA can be
described before, or without, any ORCA job and without condensing (no `orca_condensed.json`). In a library
prepared by `orcadesc` the UMA geometry of every conformer is `conf_N/input.xyz`, whose comment line carries
`energy=<Hartree>`: add `--include='input.xyz'` to the rsync, set `data.geometry_file: input.xyz`, keep
`descriptors.orca.xyz` as the only family, and take the energy for the Boltzmann weighting from that
comment line:

```yaml
numbering:
  energy: {source: xyz_comment, key: energy, units: hartree, column: uma_energy_hartree}
```

`specs/test_molecules_uma_only.yaml` is the template; it reads the extended xyz of the previous workflow
(`optimized_uma-s-1p1.xyz`, `units: eV`), the only difference being the file name and the units.

`column` is mandatory here and may not be `SCF_energy`: the value is a UMA energy converted to Hartree, and
the table must say so. The other families (`charges`, `nbo`, `redox`, `descripytor`) read ORCA output and
cannot run on an xyz; when none of them is requested the tables carry no `orca_job_status`, no
`all_conformers_completed` flag, and nothing is listed as "ORCA job missing".

## Atom numbering

`number` writes one row per conformer folder with the 1-based index of every label, plus `path`,
`inchikey`, `SCF_energy`, `smiles`, `smiles_noH` (implicit hydrogens),
annotator columns (e.g. `ligand_class`), `numbering_backend`,
`numbering_status` (`ok`, `incomplete`, `failed`, `element_mismatch`, `inconsistent`,
`topology_changed`, `geometry_rejected`) and `numbering_notes`. The table is a plain CSV so it can be inspected or corrected
by hand; rows whose status is not `ok` are skipped downstream.

### Quadrant and octant frames

A `quadrants` entry asks for the buried volume split into four quadrants and eight octants
around one atom. Unlike every other term it needs more than a list of labels, because the
frame is a construction: which atom is the centre, which two define the z axis, which fixes
the xz plane, which atoms are taken **out** of the volume, and at what radius.

```yaml
quadrants:
  - label: Ni                  # the column name: `%Vbur_Ni_octant_+,+,+`
    atoms: [Ni, N1, N2, N2]    # centre, z-axis pair, then the xz-plane atom(s)
    exclude: [H1, H2]          # removed from the volume
    radius: 5.0
```

The older positional form (`[Ni, N1, N2, N2]` with no settings) still works and takes the
class defaults - 6.5 A with nothing excluded. **Say the radius and the exclusions
explicitly** if you are reproducing a published library: the column name carries neither,
so a frame that differs from the one the names imply is not visible anywhere in the output.
The block above is BUNNY's, from its own `get_vbur_quadrants_octants` call site.

Octant columns are the only descriptors whose value depends on the ligand's handedness:
reflection permutes the eight labels, and which permutation depends on this frame. Record
it wherever the library's metadata lives, or the columns cannot be transferred to a mirror
image later.

### Geometry gate (the `geometry` block)

The labels after numbering carry geometric claims: `H1` is the hydride opposite `N2`, the
octant frame puts `N1`/`N2` in the coordination plane. They hold for the shape the library
was built as and for nothing else. `numbering.topology` removes the conformers that became
another species; this block states the shape and removes the ones that kept their bonds but
left it (a twist towards tetrahedral, a seesaw).

```yaml
geometry:
  enabled: true
  centre: Ni
  donors: [H1, H2, N1, N2]     # as many as the shape's index is defined for
  shape: square_planar         # square_planar | tetrahedral (tau4), square_pyramidal | trigonal_bipyramidal (tau5)
  max_deviation: 0.3           # |index - ideal|: tau4 <= 0.3 here; 1 - tau4 <= 0.3 for tetrahedral
```

The index is metal-agnostic and computed from the labelled donors only: Houser's
`tau4 = (360 - a - b) / 141` with `a`, `b` the two largest of the six L-M-L angles (0 square
planar, 1 tetrahedral, ~0.43 seesaw), or Addison's `tau5 = (b - a) / 60` over the ten angles
of a five-coordinate centre (0 square pyramidal, 1 trigonal bipyramidal). Six-coordinate
shapes need a continuous shape measure, which is not implemented yet: it is one function in
`desc_utils.geometry.INDICES` and its shapes in `SHAPES`, and the spec and the gate take it
from there.

A conformer outside `max_deviation` becomes `geometry_rejected`, with the measured value in
`numbering_notes`, so it is skipped downstream like any other status but keeps its row (and
appears in `conformers_to_check`). A conformer already flagged by another check
(`topology_changed`, `incomplete`, ...) is measured and recorded but keeps its status; one
that cannot be measured (a missing label, an unreadable geometry) is recorded with the reason
and left alone. The gate owns its status: run again with a looser `max_deviation` on the
written-back table and a conformer it rejected goes back to `ok`.

It runs after numbering and before the hemisphere and trans passes, writes the corrected
numbering table back like they do, and writes `<date>_<name>_geometry.csv`. On the nih2 g-xTB
libraries (48.7k numbered conformers, before the topology check) tau4 has a median of 0.05
and a 99.9th percentile of 0.15; two conformers are above 0.3. After `numbering.topology`
on the DFT libraries every kept conformer is at or below 0.18, so with 0.3 the gate removes
nothing today: it is the stated assumption, and the safety net for the next complex.

### Donor labelling (the `hemisphere` block)

The SMARTS stages number a complex in whatever order the pattern matched. That is
reproducible - `match_selection: lowest_indices` makes one molecule get the same labels in
all of its conformers - but it is **arbitrary**, so `N1` is not the same position from one
molecule to the next and a descriptor named for it does not mean one thing across a library.

`hemisphere.enabled: true` replaces that with BUNNY's convention (SI S4.3.1): **the
sterically bulkier donor is `N2`**, with `C1`/`C2` following their nitrogens. The rule is
taken from BUNNY's own property-collection code rather than from the SI prose, and three
details differ from what the prose alone suggests:

* the hemispheres are **quadrant sums** in the morfeus octant frame - north is `+,+` plus
  `+,-`, south is `-,-` plus `-,+`;
* the deciding sphere is **6.5 A**, while the octant *descriptors* are computed at 5.0 A
  (the SI quotes 5 A, which is the descriptor radius, not this one);
* the decision is made once on each molecule's **lowest-energy conformer** and applied to
  every conformer of it. Per conformer it would give one ligand different labels in
  different conformers, which is what `lowest_indices` exists to prevent.

`skip_classes` holds the families that keep their own convention; for PyOx the SI fixes
`N1` as the aromatic nitrogen, so sterics get no vote.

```yaml
hemisphere:
  enabled: true
  centre: Ni
  pairs: [[N1, N2], [C1, C2]]   # swapped together; the FIRST pair decides
  exclude: [H1, H2]             # taken out of the volume, as BUNNY does
  radius: 6.5                   # the deciding sphere, not the descriptor one
  skip_classes: [pyox]
  class_column: ligand_class
  energy_column: null           # defaults to numbering.energy.column
```

The pass runs between `number` and the prune, and **writes the corrected table back over
the numbering CSV**: anything reading the old one would mark a different atom than the
descriptors were computed on. It is a fixed point - once the bulkier donor is `N2` the
frame flips with it and a second pass swaps nothing - so re-running a spec is safe.

Two things to watch in the record. A molecule that could not be decided keeps the numbering
it had and is **not** counted as a swap. And a near-tie is a real state: on a
constitutionally symmetric ligand the two donors are equivalent, so the margin is ~0 and
the label is close to arbitrary - harmless, because the descriptors on the two sides are
then near-equal too. Measured on the 114-molecule `nih2` set: 69 PyOx held out, 45 decided,
22 swapped, and 37 of the 38 two-donor ligands are constitutionally symmetric, so their
labels come from 3D alone.

### Trans labelling (the `trans` block)

The SMARTS stages number the two hydrides in match order, i.e. their position in the xyz.
`trans.enabled: true` names them by the donor each one sits opposite, per conformer, after
the hemisphere pass has fixed `N1`/`N2`:

```yaml
trans:
  enabled: true
  centre: Ni
  pairs: [[H1, H2]]              # H1 is the one trans to trans_to[0]
  trans_to: [N2, N1]
  min_margin_degrees: 20         # the two H-Ni-N2 angles must differ by this much
  min_trans_angle_degrees: 150   # and each H's trans partner must be its donor, at least this far round
  ligands: null                  # trans-partner candidates; null = the pair and trans_to
```

The decision is two tests. The **margin**: the hydride at the larger angle from
`trans_to[0]` becomes `pairs[0][0]`, unless the two angles are within `min_margin_degrees`
(no trans pair: tetrahedral, five-coordinate), when the conformer is undecided and keeps its
labels. The **partner**: each atom of the pair must have its `trans_to` donor as its trans
partner, the ligand of `ligands` at the largest L-M-L angle, at least
`min_trans_angle_degrees`. In a square-planar complex the partner test adds nothing (on the
48.7k nih2 g-xTB conformers it changed no label and no decision), but in an octahedral one
the hydride cis to `N2` can sit opposite a third ligand rather than `N1`, and the margin test
alone would name it "trans to N1". List the other ligands in `ligands` to see who its partner
is in the record; the conformer is undecided whether or not they are listed.
`min_trans_angle_degrees: null` is the margin test alone.

The pass writes `<date>_<name>_trans.csv` (`decided`, `swapped`, the two angles and their
`margin`, each atom's `partner_*` and `angle_*_to_partner`, and the `reason` when undecided)
and the corrected table back over the numbering csv.

### Connectivity check (`numbering.topology`)

Off by default. With `numbering: {topology: true}` (or a block: `allow`, `max_metal_ligand_distance`,
`agostic_max`, `new_bond_tolerance`; the defaults and the kinds of change are those of `pruning.topology`,
[stages/5_pruning.md](stages/5_pruning.md)), every numbered geometry (`data.geometry_file`, e.g. the DFT
`optimization.xyz`) is compared with the molecule's graph, `<molecule>/structure.mol` written by
`orcadesc submit`. A change not in `allow` (a decoordinated Ni-N, H-H after a reductive elimination, an
inverted stereocentre) makes the row `topology_changed`, whatever the numbering found, with the changes
in `numbering_notes`. Every change, allowed ones included (e.g. agostic contacts), goes to the
`topology_changes` column. Folders without `structure.mol` (data from before `orcadesc`) are not
checked; geometry atoms that differ from the graph's make the row `failed`.

Where the two SMILES columns come from is `numbering.smiles.source`:

| `source` | `smiles` / `smiles_noH` |
|---|---|
| `registry` (default) | the SMILES the molecule was submitted with, from `<data.root>/molecule_registry.json` (written by `orcadesc submit`) / its RDKit canonical form |
| `file` | as `registry`, from the SMILES list `numbering.smiles.file` (`.csv` with a `smiles` column, or one SMILES per line), matched to the folders by InChIKey |
| `geometry` | perceived from the xyz (Open Babel bond orders), all hydrogens explicit / removed; with `mode: strip_atoms` the `strip` labels are removed first and the ligand fragment is kept |

Data made before `orcadesc` has no registry and must say where its SMILES come from: `file` with the
list it was submitted from (e.g. `specs/lnih2_pyox.yaml`), or `geometry`. A spec on such data without a
`source` stops before numbering anything. Keep `geometry` for organic molecules only: bond orders
perceived from a metal complex's geometry are unreliable. An N bound to the metal is taken for an
amine, so after `strip_atoms` an L-NiH2 pyox ligand comes out as a dihydro tautomer with two N–H, and
its InChIKey no longer matches the folder. Atom numbering is not affected: its SMARTS use `~` (any
bond). A molecule missing from the source gets no SMILES, and a note in `numbering_notes`.

Backends:

- `smarts`: ordered stages, each with one or several SMARTS alternatives and a `roles: {label: match position}`
  map; later stages override earlier labels (used to orient PyOx ligands). Conformers are converted
  `xyz -> sdf` with Open Babel and matched with RDKit.
- `manual`: read the indices from an existing CSV (`csv`, `key_column`).
- `first_n`: label the first N atoms in file order (small test molecules).
- `molalign`: reserved for alignment-based numbering, not implemented yet.

## Extraction

`extract` resolves every labelled term of the spec to atom indices per conformer and calls the two
engines. Column names embed the labels, never the indices (`%Vbur_atom_Ni_radius_3.5`, `B1_Ni-N1`,
`charge_NBO_C1`, ...):

- ORCA side (`desc_utils/extract/orca.py`): `xyz` (morfeus on `optimization.xyz`, cached in
  `<conf>/xyz.json` and recomputed when the spec asks for columns the cache lacks), `charges`
  (`singlepoint.property.json`, `nmr.property.json`), `nbo` (NBO 7 block of `calcParam.out`),
  `redox` (`singlepoint`/`oxidation`/`reduction`); all of them from `orca_condensed.json` when it exists.
- DescriPyTor side (`desc_utils/extract/descripytor.py`): one `Molecules` object per conformer, loaded
  from `orca_condensed.json` (`input.kind: json`),
  one call per family; the `FAMILIES` table maps DescriPyTor's index-based column names to label-based
  names. `python -m desc_utils.run to-schema-b --spec ... --row 0` prints the index-based JSON that
  DescriPyTor's own tools consume for one conformer.

The result is `<date>_<name>_combined_descriptors.csv`, one row per conformer, merged on `path`.

## Aggregation and filtering

`aggregate` groups conformers by molecule (`group_by: inchikey`) and writes, for every numeric descriptor,
`<name>_min`, `<name>_max`, `<name>_lowE` (lowest-energy conformer) and `<name>_boltz`, the Boltzmann
average at `temperature_K` with weights `exp(-ΔE / kB T)` computed from `energy_column` (by default the
column of `numbering.energy`: the SCF energy of the `singlepoint` step, no thermal correction, or the
comment-line energy of the geometry file for a geometry-only run; always Hartree). Only conformers whose
`numbering_status` is `ok` are aggregated: one that is `topology_changed`, `geometry_rejected` or failed has no
descriptors, and counted it would inflate `n_conformers` and, as the lowest in energy, empty every `_lowE` (the
prune already leaves them out; this covers a spec without one). `n_conformers`, the per-molecule conformer counts
(`n_conformers_total`, `n_topology_changed`, `n_geometry_rejected`, `n_numbering_failed`, `n_above_energy_window`,
`n_duplicates`, `n_no_energy`; `extract` / `all` only), the `carry_first` columns,
the completeness columns and the cost columns (`dft_cpu_hours`, `dft_<step>_cpu_hours`: the per-conformer
`orca_*` cost columns summed, never aggregated as descriptors) are kept. This complete table is the default output. Optionally, with `filter.enabled: true` in the spec or
`aggregate --filter`, `filter_numeric_descriptors` then removes: non-numeric and all-NaN columns, NBO orbitals whose
Boltzmann occupancy is below `occupancy_boltz_threshold`, Rydberg orbitals (except on `metal_label`),
metal 4f Rydbergs, core orbitals, anisotropic NMR terms, NHO φ/θ angles, near-constant columns
(`ratio_threshold`) and one member of every pair above `corr_threshold`. The output is
`<date>_<name>_descriptors.csv` with `inchikey_folder`, `inchikey`, `smiles`, `smiles_noH`, `ligand_class` in front.

## What you get

| File | One row per | Content |
|---|---|---|
| `<date>_<name>_atom_numbering_results.csv` | conformer | 1-based index of every label, SCF energy, SMILES, `numbering_status` |
| `<date>_<name>_combined_descriptors.csv` | conformer | `orca_job_status` (`completed`, `running`, `failed`; `unknown` for files condensed before 2026-09-23, `missing` for a folder with no file), `n_conformer_folders` of its molecule, what its ORCA job cost (`orca_run_time_s`, `orca_nprocs`, `orca_cpu_hours`, `orca_step_<step>_s` per compound step; empty for files condensed before 2026-10-02), then every descriptor of both engines, columns named by label (`charge_NBO_Ni`, `%Vbur_atom_Ni_radius_3.5`, `B1_Ni-N1`, ...) |
| `<date>_<name>_descriptors.csv` | molecule | the spreadsheet: `inchikey`, `smiles`, `smiles_noH` (implicit hydrogens), `n_conformers` (conformers described and aggregated), then the counts of `<date>_<name>_conformer_counts.csv` (`n_conformers_total` and why each one not described was left out), `n_conformers_completed`, `n_conformer_folders` (folders on disk), `all_conformers_completed` (`True` / `False`; empty when a status is `unknown`), `dft_cpu_hours` and `dft_<step>_cpu_hours` (core-hours of the molecule's ORCA jobs, summed; the ensemble's cost is in `orcadesc cost --csv`, joinable on `inchikey`), then `<descriptor>_min`, `_max`, `_lowE` (lowest-energy conformer) and `_boltz` (Boltzmann average at `temperature_K`); every descriptor is kept unless `--filter` is given |
| `<date>_<name>_hemisphere.csv` | molecule | only with `hemisphere.enabled`: `decided`, `swapped`, the `north`/`south` buried volumes, the `conformer` they were measured on, the `ligand_class`, and a `reason` when the molecule was not decided |
| `<date>_<name>_geometry.csv` | conformer | only with `geometry.enabled`: the `shape`, its `index` (`tau4`, `tau5`) and measured `value`, the `deviation` from the ideal against `max_deviation`, `checked`, `passed`, `numbering_status_before` / `numbering_status`, and a `reason` when rejected or not measured |
| `<date>_<name>_trans.csv` | conformer | only with `trans.enabled`: `decided`, `swapped`, the angles to `trans_to[0]` and their `margin`, each atom's trans `partner_*` and its angle, and a `reason` when undecided |
| `<date>_<name>_pruning.csv` | conformer | only with `prune.enabled`: `prune_status` (`kept`, `above_energy_window`, `duplicate`, `no_energy`, or `not_numbered` for a conformer whose `numbering_status` is not `ok`: it takes no part, so it neither sets the molecule's energy minimum nor leads an RMSD cluster, and it does not reach the per-conformer table), `prune_delta_e_kcal_mol` (against the lowest cleanly numbered conformer), and for a duplicate the `prune_leader` it collapsed onto with `prune_rmsd_to_leader` |
| `<date>_<name>_conformer_counts.csv` | molecule | `extract` / `all`: `n_conformers_total`, then why each conformer not described was left out, counted once by the first stage that removed it (`n_topology_changed`, `n_geometry_rejected`, `n_numbering_failed`, `n_above_energy_window`, `n_duplicates`, `n_no_energy`), and `n_conformers_described`. Unlike the spreadsheet it also lists molecules with no conformer described |
| `<date>_<name>_conformers_to_check.csv` | conformer needing a look | only written when there is one (today's copy is removed otherwise): `path`, `reason`, `numbering_status`, `numbering_notes`, `orca_job_status`. Conformers the prune left out as `not_numbered` are listed from the numbering table |

Conventions worth knowing when reading the spreadsheet: energies are in Hartree, HOMO/LUMO in eV,
IP and EA are positive for bound electrons (`IP = E(cation) - E(neutral)`), Fukui functions follow
`f+ = q(N) - q(N+1)`, `cm5_*` equals `hirshfeld_*` (the CM5 correction is not implemented), and
DescriPyTor Sterimol values (`B1_*`, `B5_*`, `L_*`) differ from the morfeus ones (`Sterimol_*`).
The full list of columns is in [descriptors.md](descriptors.md).

## Tests

```bash
pytest tests -m "not slow"     # unit tests: descriptors, bceg (tests/bceg), the ORCA stage (tests/test_submit.py); seconds
pytest tests -m slow           # regression: reproduces tests/reference/atom_numbering_results.csv, the DescriPyTor
                               # per-conformer reference and the reference aggregated CSVs (minutes)
```

Three bceg tests need `xtb` on `PATH` (start-geometry pre-optimisation) or the hydride SMILES of a newer
RDKit than `gp_env`'s; they are skipped on a laptop without xtb and run in the cluster environment.

The regression tests and the condensed-file round trip need the LNiH2 library under
`DATA/LNiH2_library_001_to_download_2026_03_24/` (raw ORCA folders for the round trip) and the
submodule; they are skipped otherwise.
