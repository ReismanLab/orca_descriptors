"""desc_utils.nao_frame: the DMNAO parser, the neighbour-plane frame, and the p_frames spec option.

The physics was checked once against ORCA itself (2026-12-04, a benzylic radical, B3LYP-D4/def2-TZVP(-f)
CPCM(THF)): the perpendicular 2p occupancy projected from the unrotated DMNAO rerun, 0.92826 (spin
+0.61345), against the 2px NAO of a full SCF + NBO on the geometry rotated so the plane normal is x,
0.92819 (+0.61349) - equal to the four decimals DMNAO prints. These tests pin the pieces that made it so.
"""

import copy
import json

import numpy as np
import pytest

from desc_utils import nao_frame as nf
from desc_utils.spec import validate_spec


def _matrix_text(rows, mat, spin_banner=None, cols_per_block=8):
    """A printout in NBO's DMNAO layout: blocks of 8 columns, one row per NAO."""
    lines = []
    if spin_banner:
        lines.append(f" *******         {spin_banner} spin orbitals         *******")
    lines.append(" NAO density matrix:")
    n = len(rows)
    for c0 in range(0, n, cols_per_block):
        cols = range(c0 + 1, min(n, c0 + cols_per_block) + 1)
        lines.append("           NAO       " + "".join(f"{c:8d}" for c in cols))
        lines.append("      ------------ " + " ".join("-------" for _ in cols))
        for i, (el, atom, shell) in enumerate(rows, start=1):
            vals = "".join(f"{mat[i - 1, c - 1]:8.4f}" for c in cols)
            lines.append(f"{i:4d}.  {el}{atom:2d}( {shell:<3s})  {vals}")
        lines.append("")
    lines.append(" NATURAL BOND ORBITALS (Summary):")
    return "\n".join(lines) + "\n"


ROWS = [("C", 1, "1s"), ("C", 1, "2s"), ("C", 1, "2px"), ("C", 1, "2py"), ("C", 1, "2pz"),
        ("C", 1, "3px"), ("C", 1, "3py"), ("C", 1, "3pz"), ("H", 2, "1s")]


def _sym(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(scale=0.1, size=(n, n))
    return np.round((a + a.T) / 2 + np.eye(n) * 0.5, 4)


def test_parse_dmnao_reads_every_block_and_spin():
    a, b = _sym(9, 1), _sym(9, 2)
    text = _matrix_text(ROWS, a, "Alpha") + _matrix_text(ROWS, b, "Beta")
    dms = nf.parse_dmnao(text)
    assert set(dms) == {"alpha", "beta"}
    assert np.allclose(dms["alpha"]["matrix"], a) and np.allclose(dms["beta"]["matrix"], b)
    blocks = nf.p_blocks(dms["alpha"])
    assert set(blocks) == {1} and set(blocks[1]) == {"2p", "3p"}
    assert np.allclose(blocks[1]["2p"], a[2:5, 2:5])


def test_parse_dmnao_closed_shell_is_total():
    m = _sym(9, 3)
    assert set(nf.parse_dmnao(_matrix_text(ROWS, m))) == {"total"}


def test_atom_numbers_past_99_abut_the_element():
    rows = [("C", 100, "2px"), ("C", 100, "2py"), ("C", 100, "2pz")]
    m = _sym(3, 4)
    text = _matrix_text(rows, m)          # "C100(": no space between element and number
    assert set(nf.p_blocks(nf.parse_dmnao(text)["total"])) == {100}


def test_frame_axes():
    centre = np.zeros(3)
    plane = [np.array([1.0, 0, 0]), np.array([-0.5, 0.8, 0]), np.array([-0.5, -0.8, 0])]
    axes = nf.frame_axes(centre, plane, plane[0])
    assert np.allclose(abs(axes[0]), [0, 0, 1])        # x: normal to the plane
    assert np.allclose(axes[1], [1, 0, 0])             # y: towards y_atom
    assert np.allclose(axes @ axes.T, np.eye(3))
    with pytest.raises(ValueError):
        nf.frame_axes(centre, [np.zeros(3), np.ones(3), 2 * np.ones(3)], plane[0])


def _pblocks(alpha, beta, coords):
    return {"version": 1, "coordinates_angstrom": coords.tolist(),
            "spin_sets": {"alpha": {"1": {"2p": alpha.tolist()}}, "beta": {"1": {"2p": beta.tolist()}}},
            "shell_types": {"1": {"2p": "Val"}}}


def test_frame_columns_are_rotation_invariant():
    """Rotating the molecule and its p block together leaves every frame column unchanged - the
    property the raw Cartesian nao columns lack."""
    coords = np.array([[0, 0, 0], [1.08, 0, 0.05], [-0.7, 1.2, -0.03], [-0.7, -1.2, 0.02]])
    rng = np.random.default_rng(7)
    a = rng.normal(size=(3, 3)); A = a @ a.T / 10
    b = rng.normal(size=(3, 3)); B = b @ b.T / 10
    amap = {"Ca": 1, "Ha": 2, "Calk": 3, "Cipso": 4}
    frames = [{"centre": "Ca", "plane": ["Ha", "Calk", "Cipso"], "y_atom": "Cipso"}]
    ref = nf.frame_columns(_pblocks(A, B, coords), amap, frames)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rot = nf.frame_columns(_pblocks(q @ A @ q.T, q @ B @ q.T, coords @ q.T), amap, frames)
    assert set(ref) == {f"nao_Ca_Val-2p{ax}_frame_{k}" for ax in "xyz" for k in ("occupancy", "spin")}
    for k in ref:
        assert rot[k] == pytest.approx(ref[k], abs=1e-12)
    # and the three occupancies keep the trace
    assert sum(ref[f"nao_Ca_Val-2p{ax}_frame_occupancy"] for ax in "xyz") == pytest.approx(np.trace(A + B))


def test_frame_x_is_the_perpendicular_p():
    """A p block with all its spin along z, in a molecule lying in the xy plane: x of the frame is z."""
    coords = np.array([[0, 0, 0], [1.0, 0, 0], [-0.5, 0.9, 0], [-0.5, -0.9, 0]])
    A = np.diag([0.5, 0.5, 1.0]); B = np.diag([0.5, 0.5, 0.0])
    cols = nf.frame_columns(_pblocks(A, B, coords), {"Ca": 1, "Ha": 2, "Calk": 3, "Cipso": 4},
                            [{"centre": "Ca", "plane": ["Ha", "Calk", "Cipso"], "y_atom": "Cipso"}])
    assert cols["nao_Ca_Val-2px_frame_spin"] == pytest.approx(1.0)
    assert cols["nao_Ca_Val-2px_frame_occupancy"] == pytest.approx(1.0)
    assert cols["nao_Ca_Val-2py_frame_spin"] == pytest.approx(0.0)


def test_write_pblocks_roundtrip(tmp_path):
    a, b = _sym(9, 5), _sym(9, 6)
    head = ("CARTESIAN COORDINATES (ANGSTROEM)\n---------------------------------\n"
            "  C      0.000000    0.000000    0.000000\n  H      1.080000    0.000000    0.000000\n\n"
            " NATURAL POPULATIONS:  Natural atomic orbital occupancies\n\n"
            "   3    C  1  px     Val( 2p)     1.00000     0.50000\n"
            "   6    C  1  px     Ryd( 3p)     0.00100     0.00000\n"
            " Summary of Natural Population Analysis:\n")
    out = tmp_path / "dmnao.out"
    out.write_text(head + _matrix_text(ROWS, a, "Alpha") + _matrix_text(ROWS, b, "Beta"))
    pb = json.loads(nf.write_pblocks(out).read_text())
    assert pb["coordinates_angstrom"] == [[0, 0, 0], [1.08, 0, 0]]
    assert pb["shell_types"]["1"] == {"2p": "Val", "3p": "Ryd"}
    assert np.allclose(pb["spin_sets"]["beta"]["1"]["3p"], b[5:8, 5:8])


def _raw_spec():
    return {
        "name": "t", "spec_version": 1,
        "data": {"root": "DATA/t"},
        "atoms": {"Ca": "C", "Ha": "H", "Calk": "C", "Cipso": "C"},
        "numbering": {"backend": "first_n"},
        "descriptors": {"orca": {"nbo": {"atoms": ["Ca"], "p_frames": [
            {"centre": "Ca", "plane": ["Ha", "Calk", "Cipso"], "y_atom": "Cipso"}]}}},
    }


def test_spec_p_frames_valid():
    spec = validate_spec(_raw_spec())
    assert spec.orca["nbo"]["p_frames"] == [{"centre": "Ca", "plane": ["Ha", "Calk", "Cipso"], "y_atom": "Cipso"}]
    assert spec.orca["nbo"]["pblocks_file"] == "nao_pblocks.json"


@pytest.mark.parametrize("bad", [
    {"centre": "Ca", "plane": ["Ha", "Calk"], "y_atom": "Cipso"},          # two plane atoms
    {"centre": "Ca", "plane": ["Ha", "Ha", "Cipso"], "y_atom": "Cipso"},   # repeated
    {"centre": "Ca", "plane": ["Ha", "Calk", "Nope"], "y_atom": "Cipso"},  # undeclared label
    {"centre": "Ca", "plane": ["Ha", "Calk", "Cipso"], "y_atom": "Ca"},    # y_atom is the centre
    {"centre": "Ca", "plane": ["Ha", "Calk", "Cipso"]},                    # missing key
])
def test_spec_p_frames_invalid(bad):
    raw = _raw_spec()
    raw["descriptors"]["orca"]["nbo"]["p_frames"] = [bad]
    with pytest.raises(Exception, match="p_frames"):
        validate_spec(copy.deepcopy(raw))
