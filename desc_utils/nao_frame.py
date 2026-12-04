"""Natural atomic p orbitals of one atom in a frame fixed by its neighbours, not by the Cartesian axes.

NBO labels an atom's p NAOs px, py and pz along the axes of the input geometry, so the occupancy of
"2px" is a different physical quantity in every molecule and every conformer: it depends on how the
geometry happened to be oriented. For a planar (or nearly planar) three-coordinate centre such as a
benzylic radical carbon the meaningful p orbital is the one perpendicular to the plane of its three
neighbours, which carries the unpaired electron.

The NAOs are built rotation-invariantly (NBO averages the occupancy weights over the m components of
a shell), so a shell's three p NAOs share one radial part and transform under a rotation like the
vector (x, y, z). The occupancy of the p orbital along a unit vector ``u`` is then ``u . P . u``,
where ``P`` is the 3x3 block of the NAO density matrix over that shell's px, py, pz. That needs the
off-diagonal elements, which the "Natural atomic orbital occupancies" table does not print; NBO's
``DMNAO`` keyword prints the whole NAO density matrix (per spin for an open-shell density). This is
the same number NBO reports for the 2px NAO of a geometry rotated so that ``u`` lies along x.

The density matrix comes from an NBO rerun on the converged singlepoint wavefunction, no new SCF::

    ! <same method, basis and solvent as the singlepoint> NBO MORead NoIter
    %moinp "singlepoint_in.gbw"
    %nbo NBOKEYLIST = "$NBO DMNAO $END" end
    * xyzfile <charge> <multiplicity> optimization.xyz

``write_pblocks`` keeps only what the frames need from that 25,000-line output - every atom's p
blocks per spin set - as ``<conf>/nao_pblocks.json`` (a few kB), which is what the extraction reads.

Frame (``frame_axes``): x is the normal of the plane through the three ``plane`` atoms (sign
irrelevant: occupancies are quadratic in ``u``), y is the direction from the centre to ``y_atom``
projected into that plane, z = x cross y. Columns, per p shell of the centre (``Val-2p``, ``Ryd-3p``,
...): ``nao_<centre>_<Type>-<n>p<axis>_frame_occupancy`` (alpha + beta) and, for an open-shell
density, ``..._frame_spin`` (alpha - beta). ``nao_<centre>_<Type>-<n>px_frame_occupancy`` is the
p orbital perpendicular to the plane.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping

import numpy as np

PBLOCKS_FILE = "nao_pblocks.json"
PBLOCKS_VERSION = 1

_SPIN_BANNER_RE = re.compile(r"\*{5,}\s+(Alpha|Beta)\s+spin orbitals\s+\*{5,}")
_HEADER = "NAO density matrix:"
# "   6.  C 1( 2px)    0.0000 -0.0066 ..." - NAO number, element, atom number, (shell label), values.
# Atom numbers past 99 abut the element ("C100("), so the element is letters and the number digits.
_ROW_RE = re.compile(r"^\s*(\d+)\.\s+([A-Z][a-z]?)\s*(\d+)\(\s*(\d+)([a-z]+\d*)\s*\)\s+(.*)$")
_COLS_RE = re.compile(r"^\s*NAO\s+([\d\s]+)$")


def parse_dmnao(text: str) -> dict[str, dict]:
    """Every NAO density matrix printed in an NBO output, keyed by spin set.

    Returns ``{"total"|"alpha"|"beta": {"rows": [(nao, element, atom, n, angular)], "matrix": ndarray}}``.
    A closed-shell output has one matrix, ``total``; an open-shell one has ``alpha`` and ``beta``
    (the matrix is printed in each spin section). Only the first NBO block of the output is read.
    """
    out: dict[str, dict] = {}
    starts = [m.start() for m in re.finditer(re.escape(_HEADER), text)]
    banners = [(m.start(), m.group(1).lower()) for m in _SPIN_BANNER_RE.finditer(text)]
    for start in starts:
        spin = "total"
        for pos, name in banners:
            if pos < start:
                spin = name
        if spin in out:          # a second NBO block (another job in the same output): not read
            continue
        out[spin] = _parse_one(text[start:])
    return out


def _parse_one(text: str) -> dict:
    rows: dict[int, tuple] = {}
    cells: dict[tuple[int, int], float] = {}
    cols: list[int] | None = None
    seen_rows_in_block = False
    for line in text.splitlines()[1:]:
        m = _COLS_RE.match(line)
        if m:
            cols = [int(c) for c in m.group(1).split()]
            seen_rows_in_block = False
            continue
        r = _ROW_RE.match(line)
        if r and cols is not None:
            i = int(r.group(1))
            rows[i] = (i, r.group(2), int(r.group(3)), int(r.group(4)), r.group(5))
            vals = r.group(6).split()
            for j, v in zip(cols, vals):
                cells[(i, j)] = float(v)
            seen_rows_in_block = True
            continue
        if line.strip().startswith("---") or not line.strip():
            continue
        if seen_rows_in_block:   # the first line that is neither a row nor a header ends the matrix
            break
    if not rows:
        raise ValueError("no NAO density matrix rows found")
    n = max(rows)
    mat = np.full((n, n), np.nan)
    for (i, j), v in cells.items():
        mat[i - 1, j - 1] = v
    if np.isnan(mat).any():
        raise ValueError(f"NAO density matrix incomplete: {int(np.isnan(mat).sum())} of {n * n} elements missing")
    return {"rows": [rows[i] for i in range(1, n + 1)], "matrix": mat}


def p_blocks(dm: Mapping) -> dict[int, dict[str, list[list[float]]]]:
    """``{atom: {"2p": 3x3, "3p": 3x3, ...}}``: each p shell's block over px, py, pz, in that order."""
    shells: dict[tuple[int, int], dict[str, int]] = {}
    for idx, (_, _el, atom, n, ang) in enumerate(dm["rows"]):
        if ang in ("px", "py", "pz"):
            shells.setdefault((atom, n), {})[ang] = idx
    out: dict[int, dict[str, list[list[float]]]] = {}
    for (atom, n), comp in sorted(shells.items()):
        if set(comp) != {"px", "py", "pz"}:
            continue
        ix = [comp["px"], comp["py"], comp["pz"]]
        out.setdefault(atom, {})[f"{n}p"] = dm["matrix"][np.ix_(ix, ix)].tolist()
    return out


def write_pblocks(out_file: str | Path, json_file: str | Path | None = None) -> Path:
    """Parse ``out_file`` (an NBO rerun with ``DMNAO``) and write its p blocks to ``nao_pblocks.json``
    beside it (or ``json_file``). The shell types (Val/Ryd) come from the output's NAO table."""
    out_file = Path(out_file)
    text = out_file.read_text(errors="replace")
    dms = parse_dmnao(text)
    if not dms:
        raise ValueError(f"{out_file} has no NAO density matrix (was DMNAO in the $NBO keylist?)")
    types = _shell_types(text)
    payload = {
        "version": PBLOCKS_VERSION,
        "source": out_file.name,
        # the geometry the density was computed on, in its own orientation: the frame must be built
        # from these coordinates, not from a file that may have been rotated or re-optimised since
        "coordinates_angstrom": _coordinates(text),
        "spin_sets": {spin: {str(a): blocks for a, blocks in p_blocks(dm).items()} for spin, dm in dms.items()},
        "shell_types": {str(a): t for a, t in types.items()},
    }
    dest = Path(json_file) if json_file else out_file.with_name(PBLOCKS_FILE)
    dest.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return dest


def _coordinates(text: str) -> list[list[float]]:
    """The first "CARTESIAN COORDINATES (ANGSTROEM)" block of an ORCA output."""
    start = text.find("CARTESIAN COORDINATES (ANGSTROEM)")
    if start == -1:
        raise ValueError("no CARTESIAN COORDINATES (ANGSTROEM) block")
    coords = []
    for line in text[start:].splitlines()[2:]:
        parts = line.split()
        if len(parts) != 4:
            break
        coords.append([float(v) for v in parts[1:]])
    return coords


def _shell_types(text: str) -> dict[int, dict[str, str]]:
    """``{atom: {"2p": "Val", "3p": "Ryd"}}`` from the first NAO occupancy table of the output."""
    start = text.find("NATURAL POPULATIONS:  Natural atomic orbital occupancies")
    end = text.find("Summary of Natural Population Analysis", start)
    if start == -1:
        return {}
    row = re.compile(r"^\s*\d+\s+([A-Z][a-z]?)\s*(\d+)\s+p[xyz]\s+(\w+)\(\s*(\d+)p\)")
    out: dict[int, dict[str, str]] = {}
    for line in text[start:end].splitlines():
        m = row.match(line)
        if m:
            out.setdefault(int(m.group(2)), {})[f"{m.group(4)}p"] = m.group(3)
    return out


def frame_axes(centre: np.ndarray, plane: list[np.ndarray], y_atom: np.ndarray) -> np.ndarray:
    """Rows x, y, z: x normal to the plane through ``plane`` (three points), y from ``centre`` towards
    ``y_atom`` projected into that plane, z = x cross y."""
    a, b, c = (np.asarray(p, float) for p in plane)
    x = np.cross(b - a, c - a)
    if np.linalg.norm(x) < 1e-8:
        raise ValueError("the three plane atoms are collinear")
    x /= np.linalg.norm(x)
    v = np.asarray(y_atom, float) - np.asarray(centre, float)
    y = v - (v @ x) * x
    if np.linalg.norm(y) < 1e-8:
        raise ValueError("y_atom lies on the plane normal through the centre")
    y /= np.linalg.norm(y)
    return np.array([x, y, np.cross(x, y)])


def frame_occupancies(pblocks: Mapping, atom: int, axes: np.ndarray, label: str) -> dict[str, float]:
    """Columns for one centre from a loaded ``nao_pblocks.json``: occupancy (and spin for an
    open-shell density) of each p shell along each frame axis."""
    sets = pblocks["spin_sets"]
    types = (pblocks.get("shell_types") or {}).get(str(atom), {})
    if "total" in sets:
        blocks = {"occupancy": sets["total"].get(str(atom), {})}
    else:
        alpha, beta = sets["alpha"].get(str(atom), {}), sets["beta"].get(str(atom), {})
        blocks = {"occupancy": {s: np.add(alpha[s], beta[s]) for s in alpha if s in beta},
                  "spin": {s: np.subtract(alpha[s], beta[s]) for s in alpha if s in beta}}
    flat: dict[str, float] = {}
    for kind, shells in blocks.items():
        for shell, block in shells.items():
            P = np.asarray(block, float)
            shell_name = f"{types.get(shell, 'NAO')}-{shell[:-1]}p"
            for name, u in zip("xyz", axes):
                flat[f"nao_{label}_{shell_name}{name}_frame_{kind}"] = float(u @ P @ u)
    return flat


def frame_columns(pblocks: Mapping, atom_map: Mapping[str, int], frames: list[Mapping]) -> dict[str, float]:
    """Every declared frame of one conformer: ``frames`` entries ``{centre, plane: [a, b, c], y_atom}``
    (labels), ``atom_map`` label -> 1-based atom number."""
    coords = np.asarray(pblocks["coordinates_angstrom"], float)
    at = lambda lab: coords[int(atom_map[lab]) - 1]  # noqa: E731
    flat: dict[str, float] = {}
    for fr in frames:
        axes = frame_axes(at(fr["centre"]), [at(p) for p in fr["plane"]], at(fr["y_atom"]))
        flat.update(frame_occupancies(pblocks, int(atom_map[fr["centre"]]), axes, fr["centre"]))
    return flat


def load_pblocks(conf_dir: str | Path, name: str = PBLOCKS_FILE) -> dict | None:
    p = Path(conf_dir) / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


if __name__ == "__main__":  # python -m desc_utils.nao_frame <dmnao.out> [...]: write nao_pblocks.json beside each
    import sys

    for arg in sys.argv[1:]:
        print(write_pblocks(arg))
