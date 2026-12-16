---
name: orca-descriptors-pipeline
description: Run orca_descriptors end to end, from a SMILES list to the per-molecule descriptor table. Covers the cluster side (library config, orcadesc submit, status, recovery, condense) and the laptop side (rsync, spec, desc_utils.run number/extract/aggregate), plus the checks before trusting a table. Use it to start a new library or molecule family, rerun or extend one, recover failed or stranded jobs, re-extract after a spec change, or work out why a descriptor column looks wrong.
---

# orca_descriptors: from SMILES to descriptors

Two YAML files drive the whole pipeline, and each runs on its own machine:

| File | One per | Where it runs | Command |
|---|---|---|---|
| **library config** `<LIB>.yaml` (template `configs/orca_library_example.yaml`) | campaign of calculations | cluster | `orcadesc submit / status / cost / cancel` |
| **spec** `specs/<family>.yaml` | molecule family | laptop (or a cluster CPU job for large sets) | `python -m desc_utils.run validate / number / extract / aggregate / all` |

```
cluster  SMILES ─► 1 transformation ─► 2 pre_refinement ─► 3 conformer_search ─► 4 post_optimization   (bceg)
              ─► 5 pruning ─► 6 dft (ORCA compound job or g-xTB) per conformer ─► conf_N/orca_condensed.json
            │ rsync  <LIB>/<InChIKey>/conf_N/{optimization.xyz, orca_condensed.json}
laptop   number ─► extract (in-house ORCA readers + DescriPyTor + morfeus) ─► aggregate ─► <date>_<LIB>_descriptors.csv
```

The repo documents every option. This skill is the order of work, the choices to make, and what earlier
runs taught. Read the linked doc before touching a block you haven't used before:

- `README.md`: install and the two halves in short.
- `docs/library_workflow.md`: the config, what `submit` does, `status` states, the job limit, cancel, and sharing an ensembles tree.
- `docs/stages/1_…6_*.md`: every key of every stage, with defaults and whether it is hashed.
- `docs/condense.md`: the ORCA compound job, condensing, transfer, and the condensed-file schema.
- `docs/descriptor_pipeline.md`: the spec reference, numbering, re-run rules, and output columns.
- `docs/descriptors.md`: every column and its status.
- `docs/troubleshooting.md`: symptom → cause → fix tables (check these first).
- `docs/cluster_setup.md`: shared env, weight caches, env pitfalls.

[reference/lessons.md](reference/lessons.md) collects the measured numbers, past decisions and pitfalls
from earlier work on this repo. Check it before changing defaults or explaining odd results.

## 0. Pick the route

| Want | Stage 6 | Laptop families |
|---|---|---|
| Full electronic descriptors (NBO, NMR, polarizability, solvation, redox, Fukui) | `dft.engine: orca` (hours per conformer) | all |
| Fast charges / HOMO-LUMO / dipole / redox / Fukui / Wiberg, no NBO/NMR/solvation | `dft.engine: gxtb` (~1 s per conformer; batch it) | all; NBO/NMR columns come out NaN and are dropped |
| Geometry only (Sterimol, %Vbur, SASA, distances, angles, dihedrals) | `orca: on` so that `prepare` writes `conf_N/input.xyz`, no condensing needed | `descriptors.orca.xyz` only, `data.geometry_file: input.xyz`, energy from the xyz comment line |

You can compute one ensemble once and describe it twice: two configs share `ensembles_dir`, with stages
1–4 copied verbatim and `run_bceg: false` on the second. `conf_N` numbering then matches across the two
libraries (`docs/library_workflow.md` §5). A tighter refinement of an existing ensemble is a new `lot`
with `post_optimization.continue_from: <old lot>`.

## 1. Cluster: write the config

```bash
source /groups/ReismanLab/miniconda3/etc/profile.d/conda.sh && conda activate gp_env
cd /groups/ReismanLab/orca_descriptors && git pull      # jobs load the code at START: pull before submitting, never while jobs are queued
mkdir -p ~/libraries/<LIB> && cd ~/libraries/<LIB>
cp /groups/ReismanLab/orca_descriptors/configs/orca_library_example.yaml <LIB>.yaml
```

Checklist for the config:

- [ ] `library_dir` absolute; `smiles` list has one SMILES per line, optional name, `#` comments.
- [ ] `transformation`: `charge` / `multiplicity` are right for **every** later stage (UMA takes the
      multiplicity, not the unpaired-electron count). A wrong spin moved energies by 17–42 kcal/mol and changed geometries.
- [ ] `conformer_search.name` is unique for this parameter set. Under an existing name, changing a
      parameter gets refused, so rename instead. Freeze metal + first shell with
      `constraints.freeze: [{element: Ni, neighbors: 1}]` or SMARTS `[Ni]~[#7]`. Metal bonds are dative,
      so `[Ni]-*` matches nothing. With CREST + freeze, add `params: {shake: 0, tstep: 2.0, crossing: false}`,
      otherwise frozen atoms drift (Ni–N up to 0.3 Å).
- [ ] GOAT / any `ntasks > 1` step: keep it on one node (`nodes: 1` is the default; do not override).
- [ ] `post_optimization`: `uma` needs `FAIRCHEM_CACHE_DIR` + `HF_HUB_OFFLINE=1` in `slurm.setup` and the
      weights fetched once (`orcadesc fetch-weights --model uma-s-1p2` on the login node). Leave `mem`
      unset: the default `(workers+1)×3.6+2 GB` covers molecules up to ~300 atoms.
- [ ] `pruning`: `energy_window_kcal_mol` (null = all), optional `method: rmsd|tfd|cregen|marc`
      (`docs/stages/5_pruning.md`), and `topology: true` to drop conformers whose bonding changed.
- [ ] `dft.level_of_theory`: ORCA 6.1 spelling. Write `b3lyp d4`, **not** `b3lyp-d4`, and `CPCM(THF)`,
      **not** bare `THF` (combined names like `wb97m-d4` are fine). `extra_basis: {Ni: def2-tzvp}` for a
      metal basis. It may stay `{...}` while building ensembles with `orca: off` and be filled in later.
- [ ] `slurm.setup`: `module load orca/6.1.0`, the NBO exports (`NBOEXE`/`GENEXE`), `ulimit -s unlimited`,
      `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib`, and the weight caches. Copy them from the example.
- [ ] Partitions: CPU work goes on `expansion` (account `reismanlab`). **Never** send CPU jobs to the
      `gpu` partition, even when `expansion` is slow; wait instead.
- [ ] g-xTB stage 6: set `dft.gxtb.batch_size` (e.g. 50) and `workers` (e.g. 8). This means 3–5× fewer
      core-hours, ~40× fewer jobs, and 1 thread per xtb, which is what makes redox reproducible.
      Leave `freq_calc` off on metal complexes.

The six stage blocks are hashed into `$LIB/params.json` on the first submit. Changing one afterwards
gets a `REFUSED` with a diff, so a new choice means a new `library_dir`. The `slurm.*`, `orca`,
`run_bceg`, paths and `condense` keys are recorded only and can change freely.

## 2. Cluster: submit, watch, recover

```bash
orcadesc submit <LIB>.yaml --dry-run     # counts per state + "queue: this submit adds at most N job(s)" vs the per-user limit
orcadesc submit <LIB>.yaml
orcadesc status <LIB>.yaml               # per molecule, one column per stage; per-stage counts; "needs a look"
orcadesc cost   <LIB>.yaml [--csv f]     # core-h / GPU-h per molecule and stage
squeue -u $USER ; python3 /groups/ReismanLab/orca_descriptors/scripts-for-orca-computations/check_jobs.py $LIB
```

- **Job limit:** QOS `normal` allows 10 000 submitted jobs per user, and every array element counts.
  If the dry run warns, raise `batch_size` (`slurm.orca_batch.batch_size` or `dft.gxtb.batch_size`) or
  submit libraries one after another. Conformers that sbatch refuses are recorded `deferred` and need
  another `orcadesc submit` once the queue drains. `status` counts them, along with older `stranded`
  ones (left at `prepared` with no job id).
- **Recovery is just `orcadesc submit` again.** It skips completed work and resubmits `failed`,
  `timeout`, `deferred` and cancelled conformers. A post-optimisation that ran out of time resumes from
  its checkpoint. Use `--force` **only** for records stuck at `in_progress` / `running` whose job is
  gone (two writers in one folder otherwise). Don't use it to retry failures.
- To stop a library, run `orcadesc cancel <LIB>.yaml`, not `scancel` by hand, which would leave records at `in_progress`.
- `timeout` / OOM: raise `slurm.orca.time` / `mem_per_cpu` (recorded, not hashed), then submit again.
  A rerun moves the old `calcParam.out` to `calcParam.out.prev`.
- `ESTALE OSError(116)` is a filesystem glitch: submit again.
- g-xTB only: `--rerun-completed` reruns finished conformers. Try it on one molecule with `--dry-run` first.
- Unknown error: check `docs/troubleshooting.md`, then `$LIB/<InChIKey>/metadata.json` and
  `$LIB/_jobs/<timestamp>/slurm_logs/`.

**Condense.** ORCA jobs condense themselves when they end. For jobs that died, or after a parser change,
rebuild on a compute node; finished files are skipped unless you pass `--overwrite`:

```bash
cd $LIB && sbatch /groups/ReismanLab/orca_descriptors/scripts-for-orca-computations/slurm-condense.sh $LIB [--overwrite]
```

Condensing needs only the system `python3` (stdlib). **Do not** `module load python` on compute nodes:
that module depends on a missing `tar/1.34` module. Re-condense with `--overwrite` before using
`naming: chemical` on files condensed before the lone-pair parser.

## 3. Transfer

Copy `library_dir` (not `ensembles_dir`). Put no trailing slash after `<LIB>`, or the content spills
straight into `DATA/`:

```bash
conda activate gp_env                    # its rsync 3.x; macOS /usr/bin/rsync (openrsync) hangs on big trees
rsync -avz --exclude='ensembles/' --exclude='_jobs/' \
      --include='*/' --include='optimization.xyz' --include='orca_condensed.json' \
      --exclude='*' <user>@<cluster>:/path/to/<LIB>  DATA/
```

Add `--include='input.xyz'` for the geometry-only route and `--include='nlmo.out'` for NLMO columns.
Also copy `molecule_registry.json` (the spec's default SMILES source is `registry`) and `metadata.json`.
Full production data lives in the prod worktree (`~/Desktop/orca_descriptors_prod/DATA`), not in the dev checkout.

## 4. Laptop: write the spec

```bash
cp specs/lnih2_pyox.yaml specs/<LIB>.yaml      # metal complexes; organics: specs/test_molecules_at1_at2.yaml;
                                               # benzyl fragments: specs/BnCl_molassembler_rot30.yaml; g-xTB: specs/*_gxtb_*.yaml
```

- [ ] `name: <LIB>`. It names the output files, so a copied spec with the old name mislabels everything.
- [ ] `data.root: DATA/<LIB>`. Use `data.molecule_id_column: inchikey`, since folders are InChIKeys.
- [ ] `atoms`: one label per atom of interest (`label: element`, `null` = any). Descriptors refer to
      atoms only by label.
- [ ] `numbering.smarts` stages run in order, and later stages overwrite earlier ones. Quote every SMARTS
      (`#` starts a YAML comment). Use `~` for metal bonds. If a fragment can match more than one way
      (symmetric rings, two equivalent ortho C), set `match_selection: lowest_indices`. Otherwise RDKit's
      first match can swap labels between conformers of the same molecule: 100 BnCl conformers failed this way.
- [ ] Two H on a metal: add a `trans:` block (H1 trans to N2, H2 trans to N1). For N1/N2 by steric
      convention, add `hemisphere:`. For a shape check (tau4/tau5), add `geometry:`. To catch broken
      bonds, add `numbering.topology: true`.
- [ ] `descriptors.orca.nbo`: `naming: chemical` gives stable, chemically named NBO columns (rank names
      drift between conformers). Add `frame: [Ni, N1, N2]` for named d orbitals, and
      `nlmo_basename: nlmo` only if the NLMO rerun produced `conf_N/nlmo.out`.
- [ ] `descriptors.orca.redox.prefixes`: use `[nbo_charge]` or `[hirshfeld]` for ORCA and `[mulliken]` for
      g-xTB. `cm5` is rejected: it was a copy of Hirshfeld and has been removed.
- [ ] `filter.metal_label`: the metal label, or `null` for organics. Leave `filter.enabled: false`
      unless you are building a modelling set with many molecules.

## 5. Laptop: run

```bash
python -m desc_utils.run validate --spec specs/<LIB>.yaml          # reports every problem at once
python -m desc_utils.run number   --spec specs/<LIB>.yaml --jobs 4
#   → open <date>_<LIB>_atom_numbering_results.csv: every numbering_status should be ok; fix SMARTS or hand-edit indices
python -m desc_utils.run all      --spec specs/<LIB>.yaml --jobs 4 [--numbering <date>_<LIB>_atom_numbering_results.csv]
```

What to rerun after a change (full table in `docs/descriptor_pipeline.md`):

- Descriptor terms only: `extract` + `aggregate`.
- Labels or numbering: `all`. Also set `use_cached_json: false`, because the morfeus cache in
  `conf_N/xyz.json` can't tell that a label now points at a different atom.
- Temperature only: `aggregate`.
- New conformers: condense on the cluster, rsync, then `all`.

Run the pipeline from a script file, not from stdin, because the `--jobs` spawn pool hangs on `<stdin>`.
Large libraries run fine as a 16-CPU cluster job (about 1 CPU-hour per 1 000 conformers, ~5–7 GB).

## 6. Check before handing the table over

1. **Coverage.** Check `<date>_<LIB>_conformer_counts.csv` and `_conformers_to_check.csv`. Conformers
   that fail numbering are left out, so Boltzmann weights cover the survivors only. Look at any
   molecule with `all_conformers_completed = False` or low `n_conformers`.
2. **Labels are consistent.** Spot-check a few molecules: the same label should give the same
   chemistry (for example C–Cl vs C–C distances, or Ni–H trans E(2) around 50 kcal/mol for the
   trans pair and about 0 for the cis one).
3. **Know the columns that mislead.** See reference/lessons.md §Descriptor caveats:
   - In g-xTB libraries, `charge_NBO_*` holds Mulliken-type charges.
   - `vib_freq_Ni-N*` are ligand modes, not Ni–N stretches.
   - DescriPyTor `B1/B5_Ni-H*` are constant (a modelling-side filter).
   - Sterimol comes in two versions that differ: morfeus `Sterimol_*` and DescriPyTor `B1_/B5_/L_`.
   - Dihedrals of achiral backbones have an arbitrary sign.
4. Report the output paths, the molecule and conformer counts, and anything left out with its reason.

## Never

- `pip install` DescriPyTor into `gp_env`: its `numpy<2` pin downgrades the environment. It is a submodule (`git submodule update --init`).
- CPU jobs on the `gpu` partition.
- `--force` to retry failures, or `scancel` instead of `orcadesc cancel`.
- `git pull` on the cluster clone while a library's jobs are queued.
- Committing library configs, DATA or result CSVs. Configs live untracked next to their library, and
  `DATA/` and `/*.csv` are ignored.
- Two libraries writing the same `ensembles_dir` at the same time.
