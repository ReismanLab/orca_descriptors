"""The geometry gate (the spec's ``geometry`` block): is the metal centre the shape the labels assume?

The site labels downstream of numbering carry geometric claims. `trans` says "H1 is the
hydride opposite N2", the octant frame says "N1 and N2 span the coordination plane", and
both are only true of a complex that is actually square planar. `numbering.topology`
already removes the conformers that became another species (an H2 sigma-complex, a
decoordinated donor); this gate states the shape itself, so a conformer whose centre has
distorted far from it is taken out before anything labels it, rather than described under
names that no longer mean what they say.

Three things about it, each a deliberate choice:

* **The test is a shape index of the labelled donors, not a distance or an angle.**
  Houser's tau4 (4-coordinate) and Addison's tau5 (5-coordinate) are the two largest
  L-M-L angles mapped onto 0..1 between the ideal shapes, so one number and one threshold
  hold for every metal and every ligand set. A shape is an index and its ideal value
  (`SHAPES`); `deviation = |index - ideal|` is what `max_deviation` bounds, so
  `square_planar` passes at small tau4 and `tetrahedral` at tau4 near 1 with the same key.
  Six-coordinate shapes need a continuous shape measure (CShM, ideal 0): add its function
  to `INDICES` and its shapes to `SHAPES`, nothing else changes.
* **A failing conformer is marked, never deleted.** Its `numbering_status` becomes
  `geometry_rejected` with the measured value in `numbering_notes`, so `usable_rows`
  drops it from extraction while the row, its metadata and its record stay. The gate owns
  that status: a conformer it rejected that passes on a re-run (a looser threshold) goes
  back to `ok`, and a conformer another check already flagged (`topology_changed`,
  `incomplete`, ...) keeps that status - it is measured and recorded, not re-labelled.
* **A conformer it cannot measure is left alone** (missing label, unreadable geometry):
  recorded with the reason, its status untouched. An incomplete numbering is already
  dropped by `usable_rows`, and a missing geometry fails extraction on its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np
import pandas as pd

from .prune import read_xyz

# the same strings as desc_utils.numbering.base, which is not imported for them: importing the
# numbering package pulls in RDKit and morfeus, and this module needs neither
STATUS_OK = "ok"
STATUS_REJECTED = "geometry_rejected"
NOTE_PREFIX = "geometry:"


def ligand_angles(X: np.ndarray, centre: int, donors: list[int]) -> np.ndarray:
    """Every L-M-L angle, in degrees, sorted largest first."""
    v = X[list(donors)] - X[centre]
    v = v / np.linalg.norm(v, axis=1)[:, None]
    out = [float(np.degrees(np.arccos(np.clip(np.dot(v[i], v[j]), -1.0, 1.0))))
           for i, j in combinations(range(len(donors)), 2)]
    return np.array(sorted(out, reverse=True))


def tau4(angles: np.ndarray) -> float:
    """Houser's tau4 = (360 - (a + b)) / 141, a and b the two largest of the six angles.

    0 for square planar, 1 for tetrahedral, about 0.43 for a seesaw. (L. Yang, D. R. Powell,
    R. P. Houser, Dalton Trans. 2007, 955.)
    """
    a, b = angles[:2]
    return float((360.0 - (a + b)) / 141.0)


def tau5(angles: np.ndarray) -> float:
    """Addison's tau5 = (b - a) / 60, b >= a the two largest of the ten angles.

    0 for square pyramidal, 1 for trigonal bipyramidal. (A. W. Addison et al., J. Chem.
    Soc., Dalton Trans. 1984, 1349.)
    """
    b, a = angles[:2]
    return float((b - a) / 60.0)


#: index name -> (number of donors it is defined for, function of the sorted angles)
INDICES: dict[str, tuple[int, Callable[[np.ndarray], float]]] = {
    "tau4": (4, tau4),
    "tau5": (5, tau5),
}


@dataclass(frozen=True)
class Shape:
    index: str          # a key of INDICES
    ideal: float        # the index of the ideal shape

    @property
    def n_donors(self) -> int:
        return INDICES[self.index][0]


SHAPES: dict[str, Shape] = {
    "square_planar": Shape("tau4", 0.0),
    "tetrahedral": Shape("tau4", 1.0),
    "square_pyramidal": Shape("tau5", 0.0),
    "trigonal_bipyramidal": Shape("tau5", 1.0),
}


def measure(X: np.ndarray, centre: int, donors: list[int], shape: str) -> tuple[float, float]:
    """(index value, deviation from the shape's ideal) for one centre."""
    s = SHAPES[shape]
    value = INDICES[s.index][1](ligand_angles(X, centre, donors))
    return value, abs(value - s.ideal)


def _indices(row, labels, base: int):
    """0-based coordinate rows for `labels`, or None if any is missing (None, NaN, pd.NA, '')."""
    out = []
    for label in labels:
        v = row.get(label)
        if v is None or (not isinstance(v, str) and pd.isna(v)) or v == "":
            return None
        out.append(int(float(v)) - base)
    return out


def _without_geometry_notes(notes) -> str:
    """`numbering_notes` with this gate's earlier entries removed, so a re-run does not stack them."""
    if notes is None or (not isinstance(notes, str) and pd.isna(notes)):
        return ""
    return "; ".join(p for p in str(notes).split("; ") if p and not p.startswith(NOTE_PREFIX))


def gate(df: pd.DataFrame, cfg: dict, geometry_file: str, index_base: int = 1
         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mark the conformers whose centre is too far from `cfg['shape']` as `geometry_rejected`.

    Returns the numbering table (every row kept) and a per-conformer record of the measurement.
    """
    centre, donors, shape = cfg["centre"], list(cfg["donors"]), cfg["shape"]
    limit = float(cfg["max_deviation"])
    index_name = SHAPES[shape].index

    out = df.copy()
    if "numbering_status" not in out.columns:          # legacy table: every row was usable
        out["numbering_status"] = STATUS_OK
    if "numbering_notes" not in out.columns:
        out["numbering_notes"] = ""
    out["numbering_notes"] = out["numbering_notes"].astype(object)

    rows = []
    for i, row in df.iterrows():
        status = out.at[i, "numbering_status"]
        rec = {"path": row.get("path"), "xyz_name": row.get("xyz_name"), "shape": shape,
               "index": index_name, "value": None, "deviation": None, "max_deviation": limit,
               "checked": False, "passed": None, "numbering_status_before": status,
               "numbering_status": status, "reason": ""}
        idx = _indices(row, [centre, *donors], index_base)
        if idx is None:
            rec["reason"] = "the conformer has no complete numbering"
            rows.append(rec)
            continue
        try:
            _, X = read_xyz(f"{row['path']}/{geometry_file}")
            value, deviation = measure(X, idx[0], idx[1:], shape)
        except Exception as exc:                                        # noqa: BLE001
            rec["reason"] = f"{type(exc).__name__}: {exc}"
            rows.append(rec)
            continue
        passed = deviation <= limit
        rec.update(value=value, deviation=deviation, checked=True, passed=bool(passed))
        notes = _without_geometry_notes(out.at[i, "numbering_notes"])
        if not passed:
            rec["reason"] = (f"{index_name} {value:.3f} is {deviation:.3f} from {shape} "
                             f"({SHAPES[shape].ideal:g}), over the {limit:g} allowed")
            notes = "; ".join(filter(None, [notes, f"{NOTE_PREFIX} {rec['reason']}"]))
            if status in (STATUS_OK, STATUS_REJECTED):
                out.at[i, "numbering_status"] = STATUS_REJECTED
        elif status == STATUS_REJECTED:
            out.at[i, "numbering_status"] = STATUS_OK                   # rejected earlier, passes now
        out.at[i, "numbering_notes"] = notes
        rec["numbering_status"] = out.at[i, "numbering_status"]
        rows.append(rec)
    return out, pd.DataFrame(rows)


def summary(record: pd.DataFrame) -> dict:
    """Counts for the run log. Only a conformer that was `ok` and failed counts as rejected here."""
    if not len(record):
        return {"n_conformers": 0, "n_checked": 0, "n_failed": 0, "n_rejected": 0,
                "n_unchecked": 0, "largest_deviation_passed": None,
                "smallest_deviation_failed": None}
    checked = record[record["checked"].astype(bool)]
    passed = checked[checked["passed"].astype(bool)]
    failed = checked[~checked["passed"].astype(bool)]
    return {
        "n_conformers": int(len(record)),
        "n_checked": int(len(checked)),
        "n_failed": int(len(failed)),
        # a conformer already dropped by another check (topology_changed, ...) is measured
        # and recorded but keeps its status, so it is not counted as one this gate removed
        "n_rejected": int((record["numbering_status"] == STATUS_REJECTED).sum()),
        "n_unchecked": int(len(record) - len(checked)),
        "largest_deviation_passed": float(passed["deviation"].max()) if len(passed) else None,
        "smallest_deviation_failed": float(failed["deviation"].min()) if len(failed) else None,
    }
