"""Boltzmann aggregation of per-conformer descriptors and the post-aggregation filter.

``aggregate_conformers`` is an exact port of the aggregation cell that used to live in
``notebooks/make_descriptor_descripytor.ipynb``: for every molecule (group) and every numeric
column it writes ``<col>_min``, ``<col>_max``, ``<col>_lowE`` (value at the lowest-energy
conformer) and ``<col>_boltz`` (Boltzmann-weighted mean at ``temperature_K``).
"""
from __future__ import annotations

import inspect
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from desc_utils.spec import Spec

_CONF_SUFFIX = re.compile(r"/conf_\d+/?$")


def boltzmann_weights(energies: pd.Series, temperature_K: float = 298.15, kB: float = 3.166811563e-6) -> pd.Series:
    """Normalised Boltzmann weights from energies in Hartree; NaN energies get NaN weight."""
    e = pd.to_numeric(energies, errors="coerce")
    if e.notna().sum() == 0:
        return pd.Series(np.nan, index=energies.index)
    w = np.exp(-((e - e.min()) / (kB * temperature_K)))
    return w / np.nansum(w)


def molecule_folder(path: str) -> str:
    """``DATA/lib/<id>/conf_3`` -> ``DATA/lib/<id>`` (a trailing slash is accepted)."""
    p = str(path).replace("\\", "/")
    return _CONF_SUFFIX.sub("", p.rstrip("/"))


#: per-conformer bookkeeping columns that are summarised, never aggregated as descriptors
JOB_COLUMNS = ("n_conformer_folders", "orca_run_time_s", "orca_nprocs", "orca_cpu_hours")
_STEP_COLUMN = re.compile(r"^orca_step_(.+)_s$")
#: the summary columns ``completeness`` adds to every aggregated row
COMPLETENESS_COLUMNS = ("n_conformers_completed", "n_conformer_folders", "all_conformers_completed")


#: per-molecule counts of what happened to its conformers (:func:`conformer_counts`), after ``n_conformers``
CONFORMER_COUNT_COLUMNS = ("n_conformers_total", "n_topology_changed", "n_geometry_rejected",
                           "n_numbering_failed", "n_above_energy_window", "n_duplicates", "n_no_energy")


def conformer_counts(numbered: pd.DataFrame, prune_record: pd.DataFrame | None,
                     molecule_column: str) -> pd.DataFrame:
    """One row per molecule: how many conformers it had and why each one not described was left out.

    ``numbered`` is the numbering table after the geometry, hemisphere and trans passes (every
    conformer, ``numbering_status`` set); ``prune_record`` the prune's per-conformer record, or
    None when the spec prunes nothing. Each conformer is counted once, by the first stage that
    removed it: numbering (``topology_changed``, ``geometry_rejected``, any other non-ok status as
    ``n_numbering_failed``), then the prune (energy window, RMSD duplicate, no energy).
    ``n_conformers_described`` is what is left, the ``n_conformers`` of the aggregated table.
    Molecules with no described conformer are kept here, although they have no aggregated row.
    """
    status = numbered["numbering_status"] if "numbering_status" in numbered.columns \
        else pd.Series("ok", index=numbered.index)
    df = pd.DataFrame({molecule_column: numbered[molecule_column].values, "status": status.values})
    out = df.groupby(molecule_column).size().rename("n_conformers_total").to_frame()
    for col, mask in (("n_topology_changed", df["status"] == "topology_changed"),
                      ("n_geometry_rejected", df["status"] == "geometry_rejected"),
                      ("n_numbering_failed", ~df["status"].isin(["ok", "topology_changed", "geometry_rejected"]))):
        out[col] = mask.groupby(df[molecule_column]).sum().reindex(out.index, fill_value=0)
    for col, value in (("n_above_energy_window", "above_energy_window"), ("n_duplicates", "duplicate"),
                       ("n_no_energy", "no_energy")):
        if prune_record is not None and len(prune_record):
            m = prune_record["prune_status"] == value
            out[col] = m.groupby(prune_record[molecule_column]).sum().reindex(out.index, fill_value=0)
        else:
            out[col] = 0
    out["n_conformers_described"] = out["n_conformers_total"] - out[list(CONFORMER_COUNT_COLUMNS[1:])].sum(axis=1)
    return out.astype(int).reset_index()


def is_cost_column(name: str) -> bool:
    """Aggregated cost column: ``dft_cpu_hours`` or ``dft_<step>_cpu_hours`` (see :func:`cost_summary`)."""
    return name == "dft_cpu_hours" or (name.startswith("dft_") and name.endswith("_cpu_hours"))


def cost_summary(g: pd.DataFrame) -> dict:
    """What the ORCA jobs of one molecule cost, summed over its conformer rows.

    ``dft_cpu_hours``: sum of ``orca_cpu_hours`` (ORCA's run time x ``nprocs``). ``dft_<step>_cpu_hours``
    for every ``orca_step_<step>_s`` column: that step's wall time x ``nprocs``, summed. NaN when no
    conformer carries the figure (files condensed before the timings were recorded).
    """
    out: dict = {}
    if "orca_cpu_hours" in g:
        v = pd.to_numeric(g["orca_cpu_hours"], errors="coerce")
        out["dft_cpu_hours"] = round(float(v.sum()), 5) if v.notna().any() else np.nan
    nprocs = pd.to_numeric(g["orca_nprocs"], errors="coerce") if "orca_nprocs" in g else None
    for col in g.columns:
        m = _STEP_COLUMN.match(col)
        if not m or nprocs is None:
            continue
        s = pd.to_numeric(g[col], errors="coerce") * nprocs / 3600
        out[f"dft_{m.group(1)}_cpu_hours"] = round(float(s.sum()), 5) if s.notna().any() else np.nan
    return out


def completeness(g: pd.DataFrame) -> dict:
    """Conformer-set completeness of one molecule from its per-conformer rows (see :func:`aggregate_frame`)."""
    status = g["orca_job_status"].astype(str)
    n_completed = int((status == "completed").sum())
    folders = pd.to_numeric(g["n_conformer_folders"], errors="coerce") if "n_conformer_folders" in g else pd.Series(dtype=float)
    n_folders = int(folders.max()) if folders.notna().any() else int(len(g))
    n_folders = max(n_folders, len(g))
    if (status == "unknown").any():
        flag = pd.NA
    else:
        flag = bool(n_completed == n_folders)
    return {"n_conformers_completed": n_completed, "n_conformer_folders": n_folders, "all_conformers_completed": flag}


def aggregate_frame(
    df: pd.DataFrame,
    group_by: str,
    energy_column: str,
    temperature_K: float = 298.15,
    kB: float = 3.166811563e-6,
    stats: Sequence[str] = ("min", "max", "lowE", "boltz"),
    carry_first: Iterable[str] = (),
    exclude_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Aggregate every numeric column of ``df`` per ``group_by`` value.

    Groups without a single valid energy are skipped, as in the original notebook cell.
    ``exclude_columns`` are numeric columns that must not be aggregated (label index
    columns, bookkeeping columns).

    When the per-conformer table carries ``orca_job_status`` (see
    ``desc_utils.extract.job_status_columns``) every row also gets ``n_conformers_completed``,
    ``n_conformer_folders`` and the flag ``all_conformers_completed``: True when every conformer
    folder of the molecule holds a completed ORCA job, False when at least one is running, failed
    or absent, and empty (NA) when a status is ``unknown`` (files condensed before the status
    was recorded) so that an old library is not reported as broken; and the cost columns of
    :func:`cost_summary` (``dft_cpu_hours``, ``dft_<step>_cpu_hours``), summed over the conformers.
    The per-conformer cost columns themselves are bookkeeping, never aggregated as descriptors.
    """
    if energy_column not in df.columns:
        raise KeyError(f"energy column {energy_column!r} not found; available: {list(df.columns)[:10]}...")
    exclude = set(exclude_columns) | {group_by} | set(JOB_COLUMNS) | {c for c in df.columns if _STEP_COLUMN.match(c)}
    has_status = "orca_job_status" in df.columns
    # Numeric columns with at least one value. Descriptors that are empty for every conformer (e.g.
    # Enthalpy without a thermochemistry step) are dropped here so the library is the same whether the
    # per-conformer table comes from memory (object column of None) or from a CSV (float column of NaN).
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude and df[c].notna().any()]
    carry_first = [c for c in carry_first if c in df.columns]

    rows = []
    for key, g in df.groupby(group_by, dropna=True, sort=True):
        e = pd.to_numeric(g[energy_column], errors="coerce")
        if e.notna().sum() == 0:
            continue
        idx_low = e.idxmin()
        w = boltzmann_weights(e, temperature_K, kB)
        out: dict = {group_by: key, "n_conformers": int(len(g))}
        if has_status:
            out.update(completeness(g))
            out.update(cost_summary(g))
        for c in carry_first:
            out[c] = g[c].iloc[0]
        for col in numeric_cols:
            v = pd.to_numeric(g[col], errors="coerce")
            if "min" in stats:
                out[f"{col}_min"] = v.min()
            if "max" in stats:
                out[f"{col}_max"] = v.max()
            if "lowE" in stats:
                out[f"{col}_lowE"] = g.loc[idx_low, col]
            if "boltz" in stats:
                valid = v.notna() & w.notna()
                out[f"{col}_boltz"] = np.average(v[valid], weights=w[valid]) if valid.any() else np.nan
        rows.append(out)
    return pd.DataFrame(rows).reset_index(drop=True)


def aggregate_conformers(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Spec-driven wrapper around :func:`aggregate_frame`.

    Adds ``inchikey_folder`` (molecule folder derived from ``path``) when a ``path`` column is
    present, excludes the atom-label index columns from aggregation, and carries the
    molecule id plus ``aggregate.carry_first`` columns through.
    """
    cfg = spec.aggregate
    df = df.copy()
    group_by = cfg["group_by"]
    if group_by not in df.columns and group_by == "inchikey" and "inchi" in df.columns:
        # per-conformer tables written before 2026-09-30 named the InChIKey column "inchi"
        df = df.rename(columns={"inchi": "inchikey"})
    if "path" in df.columns:
        df["inchikey_folder"] = df["path"].map(molecule_folder)
        if group_by not in df.columns:
            df[group_by] = df["inchikey_folder"].str.rsplit("/", n=1).str[-1]
    if group_by not in df.columns:
        raise KeyError(f"aggregate.group_by column {group_by!r} not found in the per-conformer table")
    if "numbering_status" in df.columns:
        # a conformer that is not numbered cleanly has no descriptors: counted in n_conformers it
        # inflates the count, and as the lowest in energy it would make every _lowE NaN. The prune
        # already leaves them out; this covers a spec without one, and older per-conformer tables.
        df = df[df["numbering_status"] == "ok"]
    carry = list(cfg.get("carry_first", []))
    if "inchikey_folder" in df.columns and "inchikey_folder" not in carry:
        carry.insert(0, "inchikey_folder")
    exclude = set(cfg.get("exclude_columns", [])) | set(spec.labels) | {"n_loaded"}
    agg = aggregate_frame(
        df, group_by=group_by, energy_column=cfg["energy_column"], temperature_K=cfg["temperature_K"],
        kB=cfg["kB_hartree_per_K"], stats=cfg["stats"], carry_first=carry, exclude_columns=exclude,
    )
    # Column order: inchikey_folder, inchikey, smiles, ligand_class, then descriptors.
    front = [c for c in ["inchikey_folder", group_by] + [c for c in carry if c != "inchikey_folder"] if c in agg.columns]
    rest = [c for c in agg.columns if c not in front]
    return agg[front + rest]


def filter_kwargs_from_spec(spec: Spec) -> dict:
    """Translate the spec ``filter`` section into ``filter_numeric_descriptors`` kwargs."""
    from desc_utils.data_extraction import filter_numeric_descriptors

    accepted = set(inspect.signature(filter_numeric_descriptors).parameters)
    kwargs = {k: v for k, v in spec.filter.items() if k in accepted and k != "df"}
    kwargs.setdefault("atom_labels", spec.labels)
    unknown = [k for k in spec.filter if k not in accepted and k != "enabled"]
    if unknown:
        raise KeyError(f"filter: unknown option(s) {unknown}; filter_numeric_descriptors accepts {sorted(accepted)}")
    return kwargs


def apply_filter(agg: pd.DataFrame, spec: Spec) -> tuple[pd.DataFrame, dict]:
    """Run ``filter_numeric_descriptors`` and re-attach the non-numeric metadata columns."""
    from desc_utils.data_extraction import filter_numeric_descriptors

    # bookkeeping: kept, but not a descriptor to filter
    cost = [c for c in agg.columns if is_cost_column(c) or c in CONFORMER_COUNT_COLUMNS]
    filtered, report = filter_numeric_descriptors(agg.drop(columns=cost), **filter_kwargs_from_spec(spec))
    meta = [c for c in ["smiles", spec.aggregate["group_by"], "inchikey_folder", "ligand_class", "n_conformers",
                        *COMPLETENESS_COLUMNS, *cost]
            if c in agg.columns and c not in filtered.columns]
    for c in meta:
        filtered[c] = agg[c].values
    return filtered, report
