"""Cut an ORCA JSON wavefunction down to the orbitals a viewer draws, for shipping a library.

``singlepoint.json`` (``jsongbwfile true``) and ``singlepoint_nbo.json`` (``orca_2json`` of the run's
``singlepoint.nbo``) hold every orbital with a coefficient on every basis function: ~19 MB each for a
736-function L-Ni(H)2 complex, almost all of it orbitals nobody looks at. A viewer draws the frontier
MOs (and a few occupied ones below the HOMO, which the modelling app uses to check the basis
conventions) and the NBOs a descriptor column names. This keeps

* MOs: ``window`` orbitals below the HOMO through ``window`` above the LUMO, per spin set;
* NBOs: every NBO listed in the conformer's ``nbo_keys.json`` (written by the chemical-naming
  extraction), with its neighbours ``pad`` either side (the app checks an NBO against them),

and records each kept orbital's position in the full list as ``Index`` (alpha 0..nbf-1, then beta),
with ``Subset: true`` and ``NBasisFunctions`` in the ``MolecularOrbitals`` block, so NBO i is still
orbital i. Atoms and basis are kept whole; coefficients are rounded to ``digits`` significant figures
(the app's orthonormality check passes at 1e-3, six figures leave ~1e-6).

    python -m desc_utils.orbital_subset <conf_dir> [...]     # rewrites the two files in place
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MO_FILE = "singlepoint.json"
NBO_FILE = "singlepoint_nbo.json"
KEYS_FILE = "nbo_keys.json"


_SHELL_L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5}


def n_basis(data: dict) -> int:
    """Basis functions per spin set, counted from the basis (ORCA's JSON is spherical from d up).
    Not from ``OrbitalLabels``: an unrestricted file lists the labels once per spin."""
    return sum(2 * _SHELL_L[str(sh["Shell"]).lower()] + 1
               for a in data["Molecule"]["Atoms"] for sh in a.get("Basis") or [])


def _sets(data: dict) -> tuple[list[dict], int, int]:
    mo = data["Molecule"]["MolecularOrbitals"]
    nbf = n_basis(data)
    mos = mo["MOs"]
    if mo.get("Subset"):
        raise ValueError("already a subset")
    if not nbf or len(mos) % nbf:
        raise ValueError(f"{len(mos)} orbitals for {nbf} basis functions")
    return mos, nbf, len(mos) // nbf


def frontier_indices(data: dict, window: int = 10) -> list[int]:
    """Positions of the frontier window in each spin set (orbitals are in energy order per set)."""
    mos, nbf, nspin = _sets(data)
    keep: set[int] = set()
    for s in range(nspin):
        occ = [k for k in range(nbf) if float(mos[s * nbf + k].get("Occupancy", 0)) > 0.5]  # 2 or 1 occupied
        homo = max(occ) if occ else -1
        keep.update(s * nbf + k for k in range(max(0, homo - window), min(nbf, homo + 2 + window)))
    return sorted(keep)


def nbo_indices(data: dict, keys: dict, pad: int = 1) -> list[int]:
    """Positions of every NBO in ``nbo_keys.json`` (1-based NBO numbers per spin), +- ``pad``."""
    _, nbf, nspin = _sets(data)
    keep: set[int] = set()
    for members in keys.values():
        for m in members:
            base = nbf if (m.get("spin") == "beta" and nspin == 2) else 0
            n = int(m["nbo_num"]) - 1
            keep.update(base + k for k in range(max(0, n - pad), min(nbf, n + pad + 1)))
    return sorted(keep)


def subset(data: dict, indices: list[int], digits: int = 6) -> dict:
    mos, nbf, _ = _sets(data)
    mol = data["Molecule"]
    block = mol["MolecularOrbitals"]
    kept = [{"Index": i,
             "MOCoefficients": [float(f"{c:.{digits}g}") for c in mos[i]["MOCoefficients"]],
             "OrbitalEnergy": mos[i].get("OrbitalEnergy"), "Occupancy": mos[i].get("Occupancy")}
            for i in indices]
    return {"ORCA Header": data.get("ORCA Header"), "Molecule": {
        **{k: mol[k] for k in ("CoordinateUnits", "Multiplicity", "Charge", "HFTyp", "BaseName") if k in mol},
        "Atoms": [{k: a[k] for k in ("Idx", "ElementLabel", "ElementNumber", "NuclearCharge", "Coords", "Basis")
                   if k in a} for a in mol["Atoms"]],
        "MolecularOrbitals": {"EnergyUnit": block.get("EnergyUnit"), "OrbitalLabels": block.get("OrbitalLabels"),
                              "Subset": True, "NBasisFunctions": nbf, "NOrbitals": len(mos), "MOs": kept}},
        "_subset": (f"{len(kept)} of {len(mos)} orbitals kept (desc_utils.orbital_subset); Index is the "
                    f"position in the full list, alpha then beta; coefficients to {digits} significant figures")}


def subset_conformer(conf: str | Path, window: int = 10, pad: int = 1) -> dict:
    """Rewrite ``singlepoint.json`` / ``singlepoint_nbo.json`` of one conformer folder in place."""
    conf = Path(conf)
    done = {}
    p = conf / MO_FILE
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if not data["Molecule"]["MolecularOrbitals"].get("Subset"):
            p.write_text(json.dumps(subset(data, frontier_indices(data, window)), separators=(",", ":")))
        done["mo"] = p.stat().st_size
    p, k = conf / NBO_FILE, conf / KEYS_FILE
    if p.is_file():
        if not k.is_file():
            raise FileNotFoundError(f"{k} is needed to choose the NBOs (run the extraction with naming: chemical)")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not data["Molecule"]["MolecularOrbitals"].get("Subset"):
            keys = json.loads(k.read_text(encoding="utf-8"))["keys"]
            p.write_text(json.dumps(subset(data, nbo_indices(data, keys, pad)), separators=(",", ":")))
        done["nbo"] = p.stat().st_size
    return done


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(arg, subset_conformer(arg))
