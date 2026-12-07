"""Load and validate a descriptor specification file.

A spec is a YAML (or JSON) document with these top-level sections:

``name``          dataset name, used in output file names
``data``          where conformer folders live and how they are laid out
``atoms``         ordered map ``label -> expected element`` (``null`` = unconstrained)
``numbering``     how the ``label -> atom index`` table is produced (backend + options)
``descriptors``   ``orca`` and ``descripytor`` families, every term written with labels
``aggregate``     Boltzmann aggregation over conformers of one molecule
``filter``        keyword arguments for ``data_extraction.filter_numeric_descriptors``
``output``        output file names

Everything downstream of the numbering table works with the contract
``{label: 1-based atom index}`` per conformer; :func:`atom_map` and
:func:`resolve_terms` are the two helpers that apply it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# --------------------------------------------------------------------------- constants

#: DescriPyTor "Schema B" keys that take atom terms, with their arity.
DESCRIPYTOR_TERM_ARITY: dict[str, int] = {
    "charges": 1,
    "charge_diff": 2,
    "sterimol": 2,
    "bond_length": 2,
    "stretching_vibration": 2,
    "bending_vibration": 2,
    "dipole": 3,
    "bond_angle": 3,
}
#: DescriPyTor scalar options accepted next to the term keys.
DESCRIPYTOR_SCALAR_KEYS: dict[str, Any] = {
    "stretch_threshold": 1400,
    "upper_stretch_threshold": 3500,
    "bend_threshold": 1300,
    "radii": "CPK",
    "drop_atoms": [],
    "input": {"kind": "json"},  # the molecule file DescriPyTor reads: <conf>/<data.condensed_file>
}

#: ORCA-side (morfeus / OrcaReader) families and the arity of each term list.
ORCA_XYZ_TERM_ARITY: dict[str, int | None] = {
    "atoms": 1,
    "bonds": 2,
    # Through-space distances. `bonds` would also give each pair a Sterimol vector, which is
    # only meaningful along an actual bond.
    "distances": 2,
    "angles": 3,
    "dihedrals": 4,
    "quadrants": None,  # >= 4 labels
}
ORCA_FAMILIES = ("xyz", "charges", "nbo", "redox")
NBO_SPIN_CHOICES = ("alpha", "beta", "both")  # od.NBOProps.SPIN_CHOICES

NUMBERING_BACKENDS = ("smarts", "manual", "first_n", "molalign")
#: Where the per-conformer energy of the numbering table comes from (see ``numbering.energy``):
#: ``orca`` reads the SCF energy of ``<basename>`` from the ORCA outputs (property JSON or condensed file);
#: ``xyz_comment`` reads ``<key>=<value>`` from the comment line of the geometry file (extended xyz, as
#: written by ASE / UMA / fairchem) and converts it from ``units`` to Hartree, so that a library optimised with a
#: machine-learned potential can be aggregated without any ORCA run.
ENERGY_SOURCES = ("orca", "xyz_comment")
ENERGY_UNITS = ("hartree", "eV", "kcal/mol", "kJ/mol")
AGGREGATE_STATS = ("min", "max", "lowE", "boltz")

DEFAULTS: dict[str, Any] = {
    "data": {
        "layout": "molecule/conformer",
        "conformer_glob": "conf_*",
        "geometry_file": "optimization.xyz",
        "molecule_id_column": "inchikey",
        # desc_utils.condense output read instead of the raw ORCA files when present; null = raw files only
        "condensed_file": "orca_condensed.json",
    },
    "numbering": {
        "index_base": 1,
        "consistency": "per_molecule",
        "orient": [],
        "annotators": [],
        "smiles": {"mode": "whole_molecule", "strip": [], "source": "registry"},
        # `source: orca` -> `basename` and `column`; `source: xyz_comment` -> `key`, `units` and an explicit
        # `column` that must not be called SCF_energy, so the table always says where its energies come from.
        "energy": {"source": "orca", "basename": "singlepoint", "column": "SCF_energy", "key": "energy", "units": "eV"},
        "smarts": {"match_selection": "first"},
        # connectivity check of the numbered geometry against <molecule>/structure.mol (bceg.topology);
        # null = off, true = the defaults, or a block {allow, max_metal_ligand_distance, agostic_max,
        # new_bond_tolerance}. A conformer with a change the block does not allow is `topology_changed`.
        "topology": None,
    },
    "orca_xyz": {
        "vbur_radii": [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
        "use_cached_json": True,
        "quadrants": [],
        "distances": [],
        "angles": [],
        "dihedrals": [],
        # Dihedrals made comparable across enantiomers: each entry {atoms: [4 labels],
        # chirality: [center, a, b, c]} also gives Dihed_<atoms>_handed, the dihedral times the
        # sign of (a-center).((b-center)x(c-center)). See _validate_handed_dihedrals.
        "handed_dihedrals": [],
        # Ring-level geometry (desc_utils.rings): one entry per ring, its `atoms` written as
        # the connectivity WALK because the puckering phase is defined against position
        # around the ring. `ring_pairs` names two declared rings; `ring_probes` puts an atom
        # against a ring's plane and centroid.
        "rings": [],
        "ring_pairs": [],
        "ring_probes": [],
    },
    "orca_charges": {"basename": "singlepoint"},
    # `spin`: which NBO spin set to read from open-shell blocks (alpha | beta | both); see od.NBOProps.
    # `naming`: `rank` names an NBO by its number relative to the highest occupied one (the
    # historical columns, kept so existing libraries reproduce); `chemical` by its type, sigma/pi
    # class and atoms (desc_utils.nbo_keys), the same orbital under the same name in every
    # molecule. `frame: [centre, x_atom, y_atom]` (chemical only): d character of the centre's
    # NBOs in that frame, x towards x_atom, y towards y_atom in their plane, z perpendicular.
    # `nlmo_basename` (chemical only): read NLMOs from <conf>/<nlmo_basename>.out, an NBO rerun
    # with $NBO NLMO $END (configs/orca_library_example.yaml has the recipe).
    # `p_frames` (either naming): [{centre, plane: [a, b, c], y_atom}] - the centre's p NAO occupancies
    # with x normal to the plane of a, b, c (e.g. a radical carbon's p orbital, perpendicular to its three
    # neighbours), y towards y_atom; read from <conf>/<pblocks_file>, written by desc_utils.nao_frame from
    # an NBO rerun with $NBO DMNAO $END. Columns nao_<centre>_<Type>-<n>p<x|y|z>_frame_<occupancy|spin>.
    "orca_nbo": {"basename": "singlepoint", "homo_lumo_rank_range": [1, 2, 3, 4, 5], "drop_analysis_info": True,
                 "nbo_block_index": 0, "spin": "alpha", "naming": "rank", "frame": None,
                 "nlmo_basename": None, "p_frames": [], "pblocks_file": "nao_pblocks.json"},
    "orca_redox": {"prefixes": ["hirshfeld"], "nbo_block_map": {"singlepoint": 1, "oxidation": 2, "reduction": 3}},
    "aggregate": {
        "group_by": "inchikey",
        "energy_column": "SCF_energy",
        "temperature_K": 298.15,
        "kB_hartree_per_K": 3.166811563e-6,
        "stats": list(AGGREGATE_STATS),
        "carry_first": ["smiles", "smiles_noH", "ligand_class"],
        "exclude_columns": [],
    },
    # Which conformers of a finished library are described (desc_utils.prune). Off by default, and
    # NOT stage 5: stage 5 decides which conformers get a job and is hashed into the library's
    # identity, this decides which of the ones it already holds are described, and is a property of
    # the descriptor run - the same library may legitimately be extracted twice under two windows.
    # The shape the site labels assume (desc_utils.geometry). Runs after numbering and before
    # the hemisphere / trans passes: a conformer whose centre is further than `max_deviation`
    # from `shape` (in the shape's index: tau4 for 4 donors, tau5 for 5) is `geometry_rejected`.
    "geometry": {
        "enabled": False,
        "centre": "Ni",
        "donors": ["H1", "H2", "N1", "N2"],
        "shape": "square_planar",
        "max_deviation": 0.3,
    },
    # BUNNY's N1/N2 convention, applied to the numbering table after numbering. See
    # desc_utils/hemisphere.py for why it is a per-molecule post-pass and not an
    # `orient` rule, and where each number comes from.
    "hemisphere": {
        "enabled": False,
        "centre": "Ni",
        # the first pair decides; every pair is swapped together, so C1/C2 follow
        # their nitrogens as the SI requires
        "pairs": [["N1", "N2"], ["C1", "C2"]],
        "exclude": ["H1", "H2"],
        "radius": 6.5,                      # the DECIDING sphere, not the descriptor one
        "skip_classes": ["pyox"],           # N1 is the aromatic nitrogen there by definition
        "class_column": "ligand_class",
        "energy_column": None,              # defaults to numbering.energy.column
        # the labelled numbering csv of another library of the same conformers: copy each
        # molecule's N1/N2 (and other pairs) from it, so the two tables label them alike
        # (see desc_utils/hemisphere.py)
        "follow": None,
    },
    # Which donor each hydride sits opposite (desc_utils.trans). Runs after the
    # hemisphere pass, because it is stated in terms of the N1/N2 it fixes.
    "trans": {
        "enabled": False,
        "centre": "Ni",
        # the labels to assign; pairs[0][0] is the one trans to trans_to[0]
        "pairs": [["H1", "H2"]],
        "trans_to": ["N2", "N1"],
        # below this the complex has no trans pair and the conformer keeps its
        # match-order labels rather than being given an invented assignment
        "min_margin_degrees": 20.0,
        # each atom of the pair must then have its trans_to donor as its trans partner: the
        # one of `ligands` (null = the pair and trans_to) at the largest L-M-L angle, at
        # least this many degrees. null = the margin test alone (the pass before 2026-12).
        "min_trans_angle_degrees": 150.0,
        "ligands": None,
    },
    "prune": {
        "enabled": False,
        # defaults to numbering.energy.column, so the prune, `_lowE` and the Boltzmann weights
        # cannot end up on different energies without the spec saying so
        "energy_column": None,
        "energy_window_kcal_mol": None,     # kcal/mol above each molecule's own lowest conformer
        "rmsd_threshold_angstrom": None,    # symmetric heavy-atom RMSD; the lowest-energy conformer is kept
        "energy_gate_kcal_mol": 0.2,        # pairs further apart in energy are never compared; see prune.py
        "max_automorphisms": 10000,
    },
    # The noise filter (correlation / variance pruning) is opt-in: the library should stay complete and
    # reproducible; enable it in the spec or with `aggregate --filter` when preparing a modelling set.
    "filter": {"enabled": False},
    # `{date}` (YYYYMMDD of the run) and `{name}` (the spec name) are filled in by desc_utils.run, so that
    # a new run never overwrites the tables of an earlier one. When a command needs the numbering table
    # and today's does not exist, it takes the most recent one matching the pattern.
    "output": {
        "numbering_csv": "{date}_{name}_atom_numbering_results.csv",
        "per_conformer_csv": "{date}_{name}_combined_descriptors.csv",
        "aggregated_csv": "{date}_{name}_descriptors.csv",
        # written by `extract` / `all` only when some conformer needs a human look (numbering not ok,
        # ORCA job not completed); today's copy is removed again when everything is fine
        "check_csv": "{date}_{name}_conformers_to_check.csv",
        # written by `extract` / `all` whenever the prune block is enabled: one row per conformer,
        # kept or dropped, so the counts in the library's provenance can be checked afterwards
        "pruning_csv": "{date}_{name}_pruning.csv",
        # written by `extract` / `all`: one row per molecule, how many conformers it had and why each
        # one not described was left out (numbering, geometry, energy window, RMSD duplicate)
        "conformer_counts_csv": "{date}_{name}_conformer_counts.csv",
    },
}


class SpecError(ValueError):
    """Raised with every problem found in a spec, not just the first one."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("Invalid spec:\n  - " + "\n  - ".join(self.problems))


@dataclass(frozen=True)
class Spec:
    name: str
    data: dict
    atoms: dict[str, str | None]
    numbering: dict
    orca: dict | None
    descripytor: dict | None
    aggregate: dict
    prune: dict
    hemisphere: dict
    trans: dict
    geometry: dict
    filter: dict
    output: dict
    path: Path | None = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def labels(self) -> list[str]:
        return list(self.atoms.keys())

    @property
    def root(self) -> Path:
        return Path(self.data["root"])


# --------------------------------------------------------------------------- helpers

def _merge_defaults(cfg: Mapping | None, defaults: Mapping) -> dict:
    out = dict(defaults)
    out.update(cfg or {})
    return out


def _is_label_list(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value)


def term_label(term: Sequence[str], sep: str = "_") -> str:
    """Join labels into the column token used by the ORCA-side readers (``C1_N1``)."""
    return sep.join(term)


def atom_map(row: Mapping[str, Any], labels: Iterable[str]) -> dict[str, int]:
    """``{label: int(row[label])}``, the contract every extractor consumes."""
    return {label: int(row[label]) for label in labels}


def resolve_terms(terms: Sequence[Sequence[str] | str], row: Mapping[str, Any]) -> list[tuple[int, ...]]:
    """Turn label terms into index tuples for one conformer row.

    A bare string is treated as a 1-tuple, so ``charges: [H1, H2]`` and
    ``bonds: [[C1, N1]]`` both work.
    """
    out: list[tuple[int, ...]] = []
    for term in terms:
        if isinstance(term, str):
            term = (term,)
        out.append(tuple(int(row[label]) for label in term))
    return out


# --------------------------------------------------------------------------- validation

def _check_terms(section: str, key: str, terms: Any, arity: int | None, labels: set[str], problems: list[str]) -> list[list[str]]:
    """Normalise a term list to ``list[list[str]]`` and record problems."""
    if terms is None:
        return []
    if not isinstance(terms, (list, tuple)):
        problems.append(f"{section}.{key}: expected a list, got {type(terms).__name__}")
        return []
    norm: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for i, term in enumerate(terms):
        if isinstance(term, str):
            term = [term]
        if isinstance(term, dict):
            # A quadrant/octant frame needs more than a list of atoms: which atoms are
            # EXCLUDED from the volume and at what radius. BUNNY excludes the two
            # hydrides and uses 5.0 A, and neither could be said in the list form.
            bad = [k for k in term if k not in ("label", "atoms", "exclude", "radius")]
            if bad:
                problems.append(f"{section}.{key}[{i}]: unknown setting(s) {bad}; "
                                f"a quadrant entry takes label, atoms, exclude, radius")
            for sub in ("atoms", "exclude"):
                vals = term.get(sub) or []
                unknown = [l for l in vals if l not in labels]
                if unknown:
                    problems.append(f"{section}.{key}[{i}].{sub}: unknown atom label(s) "
                                    f"{unknown}; declare them under `atoms`")
            if len(term.get("atoms") or []) < 4:
                problems.append(f"{section}.{key}[{i}].atoms: quadrants need at least "
                                f"4 labels, got {len(term.get('atoms') or [])}")
            norm.append(dict(term))
            continue
        if not _is_label_list(term):
            problems.append(f"{section}.{key}[{i}]: expected atom labels, got {term!r}")
            continue
        term = list(term)
        if arity is not None and len(term) != arity:
            problems.append(f"{section}.{key}[{i}]: expected {arity} labels, got {len(term)} ({term})")
        if arity is None and len(term) < 4:
            problems.append(f"{section}.{key}[{i}]: quadrants need at least 4 labels, got {len(term)}")
        unknown = [l for l in term if l not in labels]
        if unknown:
            problems.append(f"{section}.{key}[{i}]: unknown atom label(s) {unknown}; declare them under `atoms`")
        if tuple(term) in seen:
            problems.append(f"{section}.{key}[{i}]: duplicate term {term}")
        seen.add(tuple(term))
        norm.append(term)
    return norm


def _validate_handed_dihedrals(xyz: dict, labels: set[str], problems: list[str]) -> None:
    """Validate ``handed_dihedrals``: ``{atoms: [4 labels], chirality: [center, a, b, c]}`` entries.

    A signed dihedral around a stereocentre has the opposite sign in the mirror image, so a library
    whose ensembles are one enantiomer for some molecules and the other for the rest (an achiral
    SMILES embedded at random) gets values that mean opposite things in different rows. The
    handedness of ``center`` is the sign of ``(a-center).((b-center)x(c-center))``; multiplying by it
    reports every molecule as if it were the enantiomer where that triple product is positive.
    This is a reference hand, not CIP R/S: it depends on which three neighbours are named.
    """
    section = "descriptors.orca.xyz.handed_dihedrals"
    entries = xyz.get("handed_dihedrals") or []
    if not isinstance(entries, (list, tuple)):
        problems.append(f"{section}: expected a list, got {type(entries).__name__}")
        xyz["handed_dihedrals"] = []
        return
    norm: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            problems.append(f"{section}[{i}]: expected {{atoms: [4 labels], chirality: [center, a, b, c]}}, "
                            f"got {entry!r}")
            continue
        bad = [k for k in entry if k not in ("atoms", "chirality")]
        if bad:
            problems.append(f"{section}[{i}]: unknown setting(s) {bad}; an entry takes atoms, chirality")
        atoms = [str(l) for l in (entry.get("atoms") or [])]
        chir = [str(l) for l in (entry.get("chirality") or [])]
        for key, vals in (("atoms", atoms), ("chirality", chir)):
            if len(vals) != 4:
                problems.append(f"{section}[{i}].{key}: needs exactly 4 labels, got {len(vals)}")
            if len(set(vals)) != len(vals):
                problems.append(f"{section}[{i}].{key}: repeats a label")
            unknown = [l for l in vals if l not in labels]
            if unknown:
                problems.append(f"{section}[{i}].{key}: unknown atom label(s) {unknown}; declare them under `atoms`")
        if tuple(atoms) in seen:
            problems.append(f"{section}[{i}]: duplicate dihedral {atoms}")
        seen.add(tuple(atoms))
        norm.append({"atoms": atoms, "chirality": chir})
    xyz["handed_dihedrals"] = norm


def _validate_rings(xyz: dict, labels: set[str], problems: list[str]) -> None:
    """Validate the ``rings`` / ``ring_pairs`` / ``ring_probes`` entries of an xyz block.

    ``homa`` is REQUIRED rather than defaulted. HOMA measures bond lengths against reference
    lengths for an ideal AROMATIC bond, so on a saturated ring it returns a large negative
    number rather than failing - a number that would sit in a model beside a real HOMA looking
    like the same measurement. Whether a ring is aromatic is chemistry the spec author knows
    and this file cannot infer from a list of labels.
    """
    section = "descriptors.orca.xyz"
    rings = xyz.get("rings") or []
    if not isinstance(rings, (list, tuple)):
        problems.append(f"{section}.rings: expected a list, got {type(rings).__name__}")
        xyz["rings"] = []
        return
    norm: list[dict] = []
    seen: set[str] = set()
    for i, entry in enumerate(rings):
        if not isinstance(entry, Mapping):
            problems.append(f"{section}.rings[{i}]: expected a block with label, atoms and homa, "
                            f"got {entry!r}")
            continue
        bad = [k for k in entry if k not in ("label", "atoms", "homa")]
        if bad:
            problems.append(f"{section}.rings[{i}]: unknown setting(s) {bad}; "
                            f"a ring takes label, atoms, homa")
        label = str(entry.get("label") or "")
        if not label:
            problems.append(f"{section}.rings[{i}]: needs a `label`, used to name its columns")
        elif label in seen:
            problems.append(f"{section}.rings[{i}]: duplicate ring label {label!r}")
        seen.add(label)
        atoms = list(entry.get("atoms") or [])
        unknown = [l for l in atoms if l not in labels]
        if unknown:
            problems.append(f"{section}.rings[{i}].atoms: unknown atom label(s) {unknown}; "
                            f"declare them under `atoms`")
        if len(atoms) < 3:
            problems.append(f"{section}.rings[{i}].atoms: a ring needs at least 3 labels, "
                            f"got {len(atoms)}")
        if len(set(atoms)) != len(atoms):
            problems.append(f"{section}.rings[{i}].atoms: repeats a label; the atoms are the "
                            f"ring walk, so each appears once")
        if "homa" not in entry:
            problems.append(f"{section}.rings[{i}]: needs `homa: true` or `homa: false`. HOMA is "
                            f"an aromaticity index; on a saturated ring it returns a confident "
                            f"large negative number, so it is never defaulted")
        elif not isinstance(entry.get("homa"), bool):
            problems.append(f"{section}.rings[{i}].homa: expected true or false, "
                            f"got {entry.get('homa')!r}")
        norm.append({"label": label, "atoms": atoms, "homa": bool(entry.get("homa", False))})
    xyz["rings"] = norm

    pairs = xyz.get("ring_pairs") or []
    norm_pairs: list[list[str]] = []
    for i, pair in enumerate(pairs):
        if not _is_label_list(pair) or len(list(pair)) != 2:
            problems.append(f"{section}.ring_pairs[{i}]: expected two ring labels, got {pair!r}")
            continue
        pair = list(pair)
        unknown = [r for r in pair if r not in seen]
        if unknown:
            problems.append(f"{section}.ring_pairs[{i}]: unknown ring(s) {unknown}; "
                            f"declared rings are {sorted(seen)}")
        if pair[0] == pair[1]:
            problems.append(f"{section}.ring_pairs[{i}]: a ring's angle to itself is always 0")
        norm_pairs.append(pair)
    xyz["ring_pairs"] = norm_pairs

    probes = xyz.get("ring_probes") or []
    norm_probes: list[dict] = []
    for i, probe in enumerate(probes):
        if not isinstance(probe, Mapping):
            problems.append(f"{section}.ring_probes[{i}]: expected a block with ring and atom, "
                            f"got {probe!r}")
            continue
        bad = [k for k in probe if k not in ("ring", "atom")]
        if bad:
            problems.append(f"{section}.ring_probes[{i}]: unknown setting(s) {bad}; "
                            f"a probe takes ring, atom")
        if probe.get("ring") not in seen:
            problems.append(f"{section}.ring_probes[{i}].ring: unknown ring "
                            f"{probe.get('ring')!r}; declared rings are {sorted(seen)}")
        if probe.get("atom") not in labels:
            problems.append(f"{section}.ring_probes[{i}].atom: unknown atom label "
                            f"{probe.get('atom')!r}; declare it under `atoms`")
        norm_probes.append({"ring": probe.get("ring"), "atom": probe.get("atom")})
    xyz["ring_probes"] = norm_probes


def _validate_smarts_stages(numbering: dict, labels: list[str], problems: list[str]) -> None:
    smarts_cfg = _merge_defaults(numbering.get("smarts"), DEFAULTS["numbering"]["smarts"])
    numbering["smarts"] = smarts_cfg
    if smarts_cfg.get("match_selection") not in ("first", "lowest_indices"):
        problems.append("numbering.smarts.match_selection must be 'first' or 'lowest_indices'")
    stages = smarts_cfg.get("stages")
    if not stages:
        problems.append("numbering.smarts.stages must list at least one stage")
        return
    try:
        from rdkit import Chem  # noqa: WPS433 (optional at validation time)
    except ImportError:  # pragma: no cover
        Chem = None
    assigned: set[str] = set()
    for i, stage in enumerate(stages):
        where = f"numbering.smarts.stages[{i}]"
        if not isinstance(stage, dict):
            problems.append(f"{where}: expected a mapping")
            continue
        stage.setdefault("name", f"stage_{i}")
        stage.setdefault("required", True)
        patterns = stage.get("smarts")
        if isinstance(patterns, str):
            patterns = [patterns]
        if not patterns or not all(isinstance(p, str) for p in patterns):
            problems.append(f"{where}: `smarts` must be a quoted SMARTS string or a list of them")
            continue
        stage["smarts"] = list(patterns)
        roles = stage.get("roles")
        if not isinstance(roles, dict) or not roles:
            problems.append(f"{where}: `roles` must map atom labels to match positions")
            continue
        for label, pos in roles.items():
            if label not in labels:
                problems.append(f"{where}.roles: unknown label {label!r}")
            if not isinstance(pos, int) or pos < 0:
                problems.append(f"{where}.roles.{label}: position must be a non-negative integer")
        positions = [p for p in roles.values() if isinstance(p, int)]
        if len(set(positions)) != len(positions):
            problems.append(f"{where}.roles: two labels share one match position")
        if Chem is not None:
            for p in patterns:
                patt = Chem.MolFromSmarts(p)
                if patt is None:
                    problems.append(f"{where}: SMARTS does not parse: {p!r} (is it quoted? '#' starts a YAML comment)")
                    continue
                n = patt.GetNumAtoms()
                bad = [f"{l}:{pos}" for l, pos in roles.items() if isinstance(pos, int) and pos >= n]
                if bad:
                    problems.append(f"{where}: positions {bad} exceed the {n} atoms of SMARTS {p!r}")
        assigned.update(roles.keys())
    missing = [l for l in labels if l not in assigned]
    if missing:
        problems.append(f"numbering.smarts: labels {missing} are never assigned by any stage")


def _validate_numbering(numbering: dict, labels: list[str], problems: list[str]) -> dict:
    numbering = _merge_defaults(numbering, DEFAULTS["numbering"])
    backend = numbering.get("backend")
    if backend not in NUMBERING_BACKENDS:
        problems.append(f"numbering.backend must be one of {NUMBERING_BACKENDS}, got {backend!r}")
    if numbering.get("index_base") not in (0, 1):
        problems.append("numbering.index_base must be 0 or 1")
    if numbering.get("consistency") not in ("per_molecule", "none"):
        problems.append("numbering.consistency must be 'per_molecule' or 'none'")
    if backend == "smarts":
        _validate_smarts_stages(numbering, labels, problems)
    elif backend == "manual":
        manual = numbering.get("manual") or {}
        if not manual.get("csv"):
            problems.append("numbering.manual.csv is required for the manual backend")
        manual.setdefault("key_column", "path")
        manual.setdefault("index_base", 1)
        numbering["manual"] = manual
    elif backend == "molalign":
        molalign = numbering.get("molalign") or {}
        if not molalign.get("reference"):
            problems.append("numbering.molalign.reference (path to the reference structure) is required")
        numbering["molalign"] = molalign
    for i, rule in enumerate(numbering.get("orient") or []):
        where = f"numbering.orient[{i}]"
        if not isinstance(rule, dict) or rule.get("rule") != "closest":
            problems.append(f"{where}: only rule 'closest' is supported")
            continue
        move, to = rule.get("move") or [], rule.get("to") or []
        if len(move) != len(to) or not move:
            problems.append(f"{where}: `move` and `to` must be non-empty lists of equal length")
        for l in list(move) + list(to):
            if l not in labels:
                problems.append(f"{where}: unknown label {l!r}")
    smiles = _merge_defaults(numbering.get("smiles"), DEFAULTS["numbering"]["smiles"])
    if smiles.get("mode") not in ("whole_molecule", "strip_atoms"):
        problems.append("numbering.smiles.mode must be 'whole_molecule' or 'strip_atoms'")
    for l in smiles.get("strip") or []:
        if l not in labels:
            problems.append(f"numbering.smiles.strip: unknown label {l!r}")
    if smiles.get("source") not in ("geometry", "registry", "file"):
        problems.append("numbering.smiles.source must be 'geometry', 'registry' or 'file'")
    elif smiles["source"] == "file" and not smiles.get("file"):
        problems.append("numbering.smiles.file (the SMILES list) is required with source: file")
    numbering["smiles"] = smiles
    numbering["energy"] = _validate_energy(numbering.get("energy"), problems)
    if numbering.get("topology") in (None, False):
        numbering["topology"] = None
    else:
        from bceg.topology import check_params
        try:
            numbering["topology"] = check_params(numbering["topology"], "numbering.topology")
        except ValueError as exc:
            problems.append(str(exc))
    return numbering


def _validate_energy(cfg: Mapping | None, problems: list[str]) -> dict:
    """``numbering.energy``: the ORCA SCF energy by default, or the energy of the xyz comment line.

    With ``source: xyz_comment`` the column name is mandatory and may not be ``SCF_energy``: the value is
    not an SCF energy, and a reader of the table must be able to tell (``uma_energy_hartree`` says it all).
    Whatever the source, the column holds Hartree, which is what the Boltzmann weighting expects.
    """
    given = dict(cfg or {})
    out = _merge_defaults(given, DEFAULTS["numbering"]["energy"])
    source = out.get("source")
    if source not in ENERGY_SOURCES:
        problems.append(f"numbering.energy.source must be one of {ENERGY_SOURCES}, got {source!r}")
        return out
    if not isinstance(out.get("column"), str) or not out["column"].strip():
        problems.append("numbering.energy.column must be a non-empty column name")
        return out
    if source == "xyz_comment":
        if "column" not in given:
            problems.append("numbering.energy.column is required with source xyz_comment: name it after the method "
                            "that wrote the geometry, e.g. uma_energy_hartree, so the provenance is unequivocal")
        elif out["column"] == DEFAULTS["numbering"]["energy"]["column"]:
            problems.append(f"numbering.energy.column may not be {out['column']!r} with source xyz_comment: "
                            "the value is not an SCF energy; use e.g. uma_energy_hartree")
        if not isinstance(out.get("key"), str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", out["key"]):
            problems.append(f"numbering.energy.key must be an extended-xyz key such as 'energy' or 'free_energy', got {out.get('key')!r}")
        if out.get("units") not in ENERGY_UNITS:
            problems.append(f"numbering.energy.units must be one of {ENERGY_UNITS}, got {out.get('units')!r}")
    return out


def _validate_orca(orca: dict | None, labels: set[str], problems: list[str]) -> dict | None:
    if orca is None:
        return None
    out: dict = {}
    for fam in orca:
        if fam not in ORCA_FAMILIES:
            problems.append(f"descriptors.orca: unknown family {fam!r}; expected {ORCA_FAMILIES}")
    xyz = orca.get("xyz")
    if xyz is not None:
        xyz = _merge_defaults(xyz, DEFAULTS["orca_xyz"])
        for key, arity in ORCA_XYZ_TERM_ARITY.items():
            xyz[key] = _check_terms("descriptors.orca.xyz", key, xyz.get(key, []), arity, labels, problems)
        if not xyz["atoms"]:
            problems.append("descriptors.orca.xyz.atoms must list at least one label")
        xyz["atoms"] = [t[0] for t in xyz["atoms"]]
        _validate_rings(xyz, labels, problems)
        _validate_handed_dihedrals(xyz, labels, problems)
        out["xyz"] = xyz
    for fam, defaults in (("charges", DEFAULTS["orca_charges"]), ("nbo", DEFAULTS["orca_nbo"]), ("redox", DEFAULTS["orca_redox"])):
        cfg = orca.get(fam)
        if cfg is None:
            continue
        cfg = _merge_defaults(cfg, defaults)
        atoms = _check_terms(f"descriptors.orca.{fam}", "atoms", cfg.get("atoms"), 1, labels, problems)
        if not atoms:
            problems.append(f"descriptors.orca.{fam}.atoms must list at least one label")
        cfg["atoms"] = [t[0] for t in atoms]
        if fam == "redox" and "cm5" in (cfg.get("prefixes") or []):
            problems.append("descriptors.orca.redox.prefixes: cm5 was removed (it was a copy of hirshfeld, the "
                            "CM5 correction was never implemented); use hirshfeld")
        if fam == "nbo" and cfg.get("spin") not in NBO_SPIN_CHOICES:
            problems.append(f"descriptors.orca.nbo.spin must be one of {list(NBO_SPIN_CHOICES)}, got {cfg.get('spin')!r}")
        if fam == "nbo":
            if cfg.get("naming") not in ("rank", "chemical"):
                problems.append(f"descriptors.orca.nbo.naming must be 'rank' or 'chemical', got {cfg.get('naming')!r}")
            frame = cfg.get("frame")
            if frame is not None:
                if not (isinstance(frame, list) and len(frame) == 3 and all(f in labels for f in frame)
                        and len(set(frame)) == 3):
                    problems.append("descriptors.orca.nbo.frame must be three different atom labels "
                                    f"[centre, x_atom, y_atom], got {frame!r}")
                elif cfg.get("naming") != "chemical":
                    problems.append("descriptors.orca.nbo.frame needs naming: chemical")
            nb = cfg.get("nlmo_basename")
            if nb is not None:
                if not isinstance(nb, str) or not nb or "/" in nb:
                    problems.append(f"descriptors.orca.nbo.nlmo_basename must be a bare file stem, got {nb!r}")
                elif cfg.get("naming") != "chemical":
                    problems.append("descriptors.orca.nbo.nlmo_basename needs naming: chemical")
        if fam == "nbo":
            _validate_p_frames(cfg, labels, problems)
        if fam == "redox":
            bm = cfg.get("nbo_block_map") or {}
            if not isinstance(bm, Mapping) or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in bm.values()):
                problems.append("descriptors.orca.redox.nbo_block_map: 1-based NBO block number per state "
                                "(e.g. {singlepoint: 1, oxidation: 2, reduction: 3}); every value must be an integer >= 1")
        out[fam] = cfg
    return out


def _validate_p_frames(cfg: dict, labels: set[str], problems: list[str]) -> None:
    """``descriptors.orca.nbo.p_frames``: ``{centre, plane: [3 labels], y_atom}`` entries, every label
    declared, the plane three different atoms, y_atom not the centre."""
    section = "descriptors.orca.nbo.p_frames"
    frames = cfg.get("p_frames") or []
    if not isinstance(frames, list):
        problems.append(f"{section} must be a list of {{centre, plane, y_atom}} entries")
        cfg["p_frames"] = []
        return
    norm = []
    for i, fr in enumerate(frames):
        if not isinstance(fr, Mapping) or set(fr) - {"centre", "plane", "y_atom"} or not {"centre", "plane", "y_atom"} <= set(fr):
            problems.append(f"{section}[{i}] must have exactly the keys centre, plane, y_atom, got {fr!r}")
            continue
        plane = fr["plane"]
        if not (isinstance(plane, list) and len(plane) == 3 and len(set(plane)) == 3):
            problems.append(f"{section}[{i}].plane must be three different atom labels, got {plane!r}")
            continue
        unknown = [lab for lab in (fr["centre"], fr["y_atom"], *plane) if lab not in labels]
        if unknown:
            problems.append(f"{section}[{i}] names undeclared atom label(s) {unknown}")
            continue
        if fr["y_atom"] == fr["centre"]:
            problems.append(f"{section}[{i}].y_atom must differ from the centre")
            continue
        norm.append({"centre": fr["centre"], "plane": list(plane), "y_atom": fr["y_atom"]})
    cfg["p_frames"] = norm
    pf = cfg.get("pblocks_file")
    if not isinstance(pf, str) or not pf or "/" in pf:
        problems.append(f"descriptors.orca.nbo.pblocks_file must be a bare file name, got {pf!r}")


def _validate_descripytor(cfg: dict | None, labels: set[str], problems: list[str]) -> dict | None:
    if cfg is None:
        return None
    out = dict(DESCRIPYTOR_SCALAR_KEYS)
    out["drop_atoms"] = list(DESCRIPYTOR_SCALAR_KEYS["drop_atoms"])
    out["input"] = dict(DESCRIPYTOR_SCALAR_KEYS["input"])
    for key, value in cfg.items():
        if key in DESCRIPYTOR_TERM_ARITY:
            out[key] = _check_terms("descriptors.descripytor", key, value, DESCRIPYTOR_TERM_ARITY[key], labels, problems)
        elif key in DESCRIPYTOR_SCALAR_KEYS:
            out[key] = value
        elif key == "connectivity":
            out[key] = value
        else:
            problems.append(
                f"descriptors.descripytor: unknown key {key!r}; expected one of "
                f"{sorted(DESCRIPYTOR_TERM_ARITY) + sorted(DESCRIPYTOR_SCALAR_KEYS)}"
            )
    for key in DESCRIPYTOR_TERM_ARITY:
        out.setdefault(key, [])
    for l in out.get("drop_atoms") or []:
        if l not in labels:
            problems.append(f"descriptors.descripytor.drop_atoms: unknown label {l!r}")
    if not isinstance(out["input"], dict) or out["input"].get("kind") != "json":
        problems.append("descriptors.descripytor.input.kind must be 'json' (the condensed file; the feather path was removed)")
    if not any(out[k] for k in DESCRIPYTOR_TERM_ARITY):
        problems.append("descriptors.descripytor: no descriptor terms given")
    return out


OUTPUT_PLACEHOLDERS = ("date", "name")


def _validate_hemisphere(cfg, numbering, labels, problems) -> dict:
    """The hemisphere block. Every label it names must be one the numbering produces."""
    out = _merge_defaults(cfg, DEFAULTS["hemisphere"])
    unknown = [k for k in (cfg or {}) if k not in DEFAULTS["hemisphere"]]
    if unknown:
        problems.append(f"hemisphere: unknown key(s) {unknown}; "
                        f"allowed: {sorted(DEFAULTS['hemisphere'])}")
    if not out.get("enabled"):
        return out
    pairs = [list(p) for p in (out.get("pairs") or [])]
    if not pairs or any(len(p) != 2 for p in pairs):
        problems.append("hemisphere.pairs: each entry is a pair of labels to swap together")
    named = [out.get("centre")] + [l for p in pairs for l in p] + list(out.get("exclude") or [])
    unknown = sorted({l for l in named if l and l not in labels})
    if unknown:
        problems.append(f"hemisphere: unknown atom label(s) {unknown}; "
                        f"declare them under the numbering `roles`")
    if out.get("energy_column") in (None, ""):
        # the same rule as prune: the deciding conformer is the lowest on the SAME
        # energy the ensemble is ranked by, never a second one chosen here
        out["energy_column"] = numbering["energy"]["column"]
    try:
        if float(out["radius"]) <= 0:
            raise ValueError
    except (TypeError, ValueError):
        problems.append("hemisphere.radius must be a positive number of angstrom")
    if out.get("follow") is not None and not (isinstance(out["follow"], str) and out["follow"].strip()):
        problems.append("hemisphere.follow must be the path of another library's numbering csv")
    return out

def _validate_geometry(cfg, labels, problems) -> dict:
    """The geometry block. The donors must be distinct labels, as many as the shape's index needs."""
    from desc_utils.geometry import SHAPES

    out = _merge_defaults(cfg, DEFAULTS["geometry"])
    unknown = [k for k in (cfg or {}) if k not in DEFAULTS["geometry"]]
    if unknown:
        problems.append(f"geometry: unknown key(s) {unknown}; "
                        f"allowed: {sorted(DEFAULTS['geometry'])}")
    if not out.get("enabled"):
        return out
    shape = out.get("shape")
    donors = list(out.get("donors") or [])
    if shape not in SHAPES:
        problems.append(f"geometry.shape {shape!r} is not one of {sorted(SHAPES)}; "
                        f"six-coordinate shapes need a continuous shape measure, not yet implemented")
    elif len(donors) != SHAPES[shape].n_donors:
        problems.append(f"geometry.donors: {shape} is measured by {SHAPES[shape].index}, "
                        f"defined for {SHAPES[shape].n_donors} donors; got {len(donors)}")
    if len(set(donors)) != len(donors):
        problems.append("geometry.donors: a donor is listed twice")
    if out.get("centre") in donors:
        problems.append("geometry: the centre cannot be one of its own donors")
    named = [out.get("centre")] + donors
    unknown = sorted({l for l in named if l and l not in labels})
    if unknown:
        problems.append(f"geometry: unknown atom label(s) {unknown}; "
                        f"declare them under the numbering `roles`")
    v = out.get("max_deviation")
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1:
        problems.append(f"geometry.max_deviation must be a number in (0, 1] (the index runs "
                        f"0..1 between ideal shapes), got {v!r}")
    return out


def _validate_trans(cfg, labels, problems) -> dict:
    """The trans block. Every label it names must be one the numbering produces."""
    out = _merge_defaults(cfg, DEFAULTS["trans"])
    unknown = [k for k in (cfg or {}) if k not in DEFAULTS["trans"]]
    if unknown:
        problems.append(f"trans: unknown key(s) {unknown}; "
                        f"allowed: {sorted(DEFAULTS['trans'])}")
    if not out.get("enabled"):
        return out
    pairs = [list(p) for p in (out.get("pairs") or [])]
    if len(pairs) != 1 or len(pairs[0]) != 2:
        problems.append("trans.pairs: exactly one pair of labels to assign, e.g. [[H1, H2]]")
    ref = list(out.get("trans_to") or [])
    if len(ref) != 2:
        problems.append("trans.trans_to: the two donors the pair sits opposite, in the "
                        "same order as `pairs[0]`")
    if len(pairs) == 1 and len(pairs[0]) == 2 and len(ref) == 2 and set(pairs[0]) & set(ref):
        problems.append("trans: a label cannot be trans to itself")
    ligands = out.get("ligands")
    if ligands is not None:
        ligands = list(ligands)
        missing = [l for l in [l for p in pairs for l in p] + ref if l not in ligands]
        if missing:
            problems.append(f"trans.ligands must include the pair and trans_to; missing {missing}")
        if out.get("centre") in ligands:
            problems.append("trans.ligands: the centre is not one of its own ligands")
    named = [out.get("centre")] + [l for p in pairs for l in p] + ref + list(ligands or [])
    unknown = sorted({l for l in named if l and l not in labels})
    if unknown:
        problems.append(f"trans: unknown atom label(s) {unknown}; "
                        f"declare them under the numbering `roles`")
    t = out.get("min_trans_angle_degrees")
    if t is not None and (isinstance(t, bool) or not isinstance(t, (int, float))
                          or not 90 < t <= 180):
        problems.append(f"trans.min_trans_angle_degrees must be in (90, 180] or null, got {t!r}")
    try:
        if not 0 < float(out["min_margin_degrees"]) < 180:
            raise ValueError
    except (TypeError, ValueError):
        problems.append("trans.min_margin_degrees must be between 0 and 180")
    return out


def _validate_prune(cfg: Mapping | None, numbering: Mapping, problems: list[str]) -> dict:
    """The ``prune`` block (:mod:`desc_utils.prune`): which conformers of a finished library are described."""
    from desc_utils.prune import ENERGY_GATE_VALID_BELOW

    out = _merge_defaults(cfg, DEFAULTS["prune"])
    unknown = [k for k in (cfg or {}) if k not in DEFAULTS["prune"]]
    if unknown:
        problems.append(f"prune: unknown key(s) {unknown}; allowed: {sorted(DEFAULTS['prune'])}")
    if out.get("energy_column") in (None, ""):
        # never guessed: the prune, `_lowE` and the Boltzmann weights must be on one energy
        out["energy_column"] = numbering["energy"]["column"]
    for key in ("energy_window_kcal_mol", "rmsd_threshold_angstrom"):
        v = out.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            problems.append(f"prune.{key} must be a non-negative number or null, got {v!r}")
    gate = out.get("energy_gate_kcal_mol")
    if gate is not None and (isinstance(gate, bool) or not isinstance(gate, (int, float)) or gate <= 0):
        problems.append(f"prune.energy_gate_kcal_mol must be a positive number or null, got {gate!r}")
    t = out.get("rmsd_threshold_angstrom")
    if (out.get("enabled") and t is not None and t > ENERGY_GATE_VALID_BELOW
            and gate is not None and gate == DEFAULTS["prune"]["energy_gate_kcal_mol"]):
        # The gate is an empirical shortcut, measured only for tight thresholds; above them it would
        # quietly declare distant-in-energy pairs distinct. Say so rather than extrapolating it.
        problems.append(
            f"prune.rmsd_threshold_angstrom {t} is above {ENERGY_GATE_VALID_BELOW} A, where the "
            f"default energy gate of {gate} kcal/mol was measured to be safe. Set "
            f"prune.energy_gate_kcal_mol explicitly (null compares every pair) to say which you want.")
    if out.get("enabled") and t is None and out.get("energy_window_kcal_mol") is None:
        problems.append("prune.enabled is true but neither energy_window_kcal_mol nor "
                        "rmsd_threshold_angstrom is set, so it would do nothing")
    return out


def _validate_output(cfg: Mapping | None, problems: list[str]) -> dict:
    """File names of the stage outputs: known keys only, and only ``{date}`` / ``{name}`` as placeholders."""
    import string

    out = _merge_defaults(cfg, DEFAULTS["output"])
    for key in cfg or {}:
        if key not in DEFAULTS["output"]:
            problems.append(f"output: unknown key {key!r}; expected one of {sorted(DEFAULTS['output'])}")
    for key, value in out.items():
        if not isinstance(value, str) or not value.strip():
            problems.append(f"output.{key} must be a non-empty file name")
            continue
        try:
            fields = [f for _, f, _, _ in string.Formatter().parse(value) if f is not None]
        except ValueError as exc:
            problems.append(f"output.{key}: {exc}")
            continue
        bad = [f for f in fields if f not in OUTPUT_PLACEHOLDERS]
        if bad:
            problems.append(f"output.{key}: unknown placeholder(s) {bad}; only {list(OUTPUT_PLACEHOLDERS)} are filled in")
    return out


def validate_spec(raw: Mapping[str, Any], path: Path | None = None) -> Spec:
    """Validate a parsed spec document and return a :class:`Spec` with defaults filled in."""
    problems: list[str] = []
    if not isinstance(raw, Mapping):
        raise SpecError(["spec document must be a mapping"])

    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        problems.append("`name` is required")
        name = "unnamed"
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", name):
        problems.append("`name` may only contain letters, digits, '_', '-' and '.' (it is used in file names)")

    data = _merge_defaults(raw.get("data"), DEFAULTS["data"])
    if not data.get("root"):
        problems.append("data.root is required")
    if data.get("layout") not in ("molecule/conformer", "flat"):
        problems.append("data.layout must be 'molecule/conformer' or 'flat'")

    atoms_raw = raw.get("atoms")
    atoms: dict[str, str | None] = {}
    if not isinstance(atoms_raw, Mapping) or not atoms_raw:
        problems.append("`atoms` must be a non-empty mapping label -> element (or null)")
    else:
        for label, element in atoms_raw.items():
            if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", label):
                problems.append(f"atoms: label {label!r} must be alphanumeric and start with a letter")
            if element is not None and not (isinstance(element, str) and re.fullmatch(r"[A-Z][a-z]?", element)):
                problems.append(f"atoms.{label}: element must be a symbol like 'Ni' or null, got {element!r}")
            atoms[str(label)] = element
    labels = list(atoms)
    label_set = set(labels)

    numbering = _validate_numbering(raw.get("numbering") or {}, labels, problems)
    if numbering["smiles"].get("source") in ("registry", "file") and data.get("molecule_id_column") != "inchikey":
        problems.append("numbering.smiles.source registry/file looks molecules up by InChIKey: "
                        "it needs data.molecule_id_column: inchikey")

    descriptors = raw.get("descriptors") or {}
    for key in descriptors:
        if key not in ("orca", "descripytor"):
            problems.append(f"descriptors: unknown engine {key!r}; expected 'orca' and/or 'descripytor'")
    orca = _validate_orca(descriptors.get("orca"), label_set, problems)
    descripytor = _validate_descripytor(descriptors.get("descripytor"), label_set, problems)
    if orca is None and descripytor is None:
        problems.append("descriptors: at least one of `orca` or `descripytor` is required")

    aggregate = _merge_defaults(raw.get("aggregate"), DEFAULTS["aggregate"])
    if "energy_column" not in (raw.get("aggregate") or {}):
        # the numbering table's energy column is what the aggregation weights with unless the spec says otherwise
        aggregate["energy_column"] = numbering["energy"]["column"]
    bad_stats = [s for s in aggregate.get("stats", []) if s not in AGGREGATE_STATS]
    if bad_stats:
        problems.append(f"aggregate.stats: unsupported {bad_stats}; choose from {AGGREGATE_STATS}")
    if not (isinstance(aggregate.get("temperature_K"), (int, float)) and aggregate["temperature_K"] > 0):
        problems.append("aggregate.temperature_K must be a positive number")

    prune = _validate_prune(raw.get("prune"), numbering, problems)
    hemisphere = _validate_hemisphere(raw.get("hemisphere"), numbering,
                                      set(labels), problems)
    trans = _validate_trans(raw.get("trans"), set(labels), problems)
    geometry = _validate_geometry(raw.get("geometry"), set(labels), problems)
    filt = _merge_defaults(raw.get("filter"), DEFAULTS["filter"])
    output = _validate_output(raw.get("output"), problems)

    if problems:
        raise SpecError(problems)
    return Spec(
        name=name, data=data, atoms=atoms, numbering=numbering, orca=orca,
        descripytor=descripytor, aggregate=aggregate, prune=prune, hemisphere=hemisphere,
        trans=trans, geometry=geometry,
        filter=filt, output=output,
        path=path, raw=dict(raw),
    )


def _yaml_load_no_duplicates(text: str):
    """``yaml.safe_load`` that refuses a mapping with a repeated key.

    PyYAML silently keeps the last value, so a spec with two ``numbering:`` sections (a block pasted
    from a template next to the original one) loads without a word and runs with the wrong one:
    that once put every energy of a library in an all-NaN column.
    """
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    def construct_mapping(loader, node, deep=False):
        seen: dict = {}
        for key_node, _ in node.value:
            key = loader.construct_object(key_node, deep=True)
            if key in seen:
                raise SpecError([f"line {key_node.start_mark.line + 1}: key {key!r} appears twice in the same mapping "
                                 f"(first at line {seen[key]}); YAML would silently keep the last one, so merge or "
                                 "delete one of the two blocks"])
            seen[key] = key_node.start_mark.line + 1
        return yaml.SafeLoader.construct_mapping(loader, node, deep)

    Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    return yaml.load(text, Loader=Loader)


def load_spec(path: str | Path) -> Spec:
    """Read a YAML or JSON spec file and validate it."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            raw = _yaml_load_no_duplicates(text)
    except SpecError:
        raise
    except Exception as exc:  # yaml.YAMLError / json.JSONDecodeError
        hint = ""
        if "[" in text and "smarts" in text and "'[" not in text and '"[' not in text:
            hint = " (hint: SMARTS strings must be quoted; '#' starts a YAML comment and '[' starts a list)"
        raise SpecError([f"{path}: could not parse file{hint}: {str(exc).splitlines()[0]}"]) from exc
    return validate_spec(raw, path=path)
