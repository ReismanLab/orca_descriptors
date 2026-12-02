"""The geometry gate (``desc_utils.geometry``, the spec's ``geometry`` block).

The failure it guards against: a conformer whose metal centre has left the shape the site
labels assume - an H2 sigma-complex at tau4 ~0.4, a seesaw, a tetrahedral twist - being
described under names (`H1` trans to `N2`, the N1/N2 octant frame) that no longer mean what
they say. The gate must remove such a conformer from extraction without losing its row,
must not touch a conformer another check already flagged, and must not reject what it
cannot measure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from desc_utils import geometry as geo

CFG = {"enabled": True, "centre": "Ni", "donors": ["H1", "H2", "N1", "N2"],
       "shape": "square_planar", "max_deviation": 0.3}

SYM = ["Ni", "N", "N", "H", "H"]
# square planar in the xy plane: N1 on +x, N2 on -y, H1 trans to N2, H2 trans to N1
PLANAR = np.array([[0.0, 0.0, 0.0],
                   [1.9, 0.0, 0.0],
                   [0.0, -1.9, 0.0],
                   [0.0, 1.5, 0.0],
                   [-1.5, 0.0, 0.0]])


def _unit(theta_deg, phi_deg):
    t, p = np.radians(theta_deg), np.radians(phi_deg)
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


def _twisted(theta):
    """Two donor pairs opened symmetrically about z; theta = 90 is planar, 54.7 tetrahedral.

    The two largest angles are both 2*theta, so tau4 = (360 - 4*theta) / 141.
    """
    X = np.zeros((5, 3))
    X[1] = 1.9 * _unit(theta, 0)          # N1
    X[4] = 1.5 * _unit(theta, 180)        # H2, opposite N1 in the planar limit
    X[2] = 1.9 * _unit(180 - theta, 90)   # N2
    X[3] = 1.5 * _unit(180 - theta, 270)  # H1, opposite N2
    return X


def _row(tmp_path, xyz, conf="conf_1", status="ok", notes="", **labels):
    folder = tmp_path / "MOL1" / conf
    folder.mkdir(parents=True, exist_ok=True)
    lines = [str(len(SYM)), "energy=-1.0"]
    lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(SYM, xyz)]
    (folder / "geometry.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    row = {"path": str(folder), "xyz_name": "geometry", "inchikey": "MOL1",
           "Ni": 1, "N1": 2, "N2": 3, "H1": 4, "H2": 5,
           "numbering_status": status, "numbering_notes": notes}
    row.update(labels)
    return row


def _gate(rows, cfg=CFG):
    return geo.gate(pd.DataFrame(rows), cfg, geometry_file="geometry.xyz")


# ---------------------------------------------------------------------------- the indices

def test_tau4_of_the_ideal_shapes():
    """Houser's limits: 0 square planar, 1 tetrahedral, and a seesaw in between."""
    assert geo.measure(PLANAR, 0, [1, 2, 3, 4], "square_planar") == pytest.approx((0.0, 0.0), abs=1e-9)
    tet = geo.measure(_twisted(np.degrees(np.arccos(-1 / 3)) / 2), 0, [1, 2, 3, 4], "tetrahedral")
    assert tet == pytest.approx((1.0, 0.0), abs=1e-3)
    assert geo.tau4(np.array([180.0, 120.0, 90, 90, 90, 90])) == pytest.approx(60 / 141)


def test_tau5_of_the_ideal_shapes():
    """Addison's limits: 0 square pyramidal (two 180-degree angles), 1 trigonal bipyramidal."""
    sqp = np.array([[0, 0, 0], [2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2]], float)
    tbp = np.array([[0, 0, 0], [0, 0, 2], [0, 0, -2], [2, 0, 0],
                    [-1, np.sqrt(3), 0], [-1, -np.sqrt(3), 0]], float)
    assert geo.measure(sqp, 0, [1, 2, 3, 4, 5], "square_pyramidal")[0] == pytest.approx(0.0, abs=1e-9)
    assert geo.measure(tbp, 0, [1, 2, 3, 4, 5], "trigonal_bipyramidal") == pytest.approx((1.0, 0.0), abs=1e-9)


# ---------------------------------------------------------------------------- the gate

def test_a_square_planar_conformer_passes_and_keeps_everything(tmp_path):
    out, record = _gate([_row(tmp_path, PLANAR, notes="annotator: fine")])
    assert out["numbering_status"].iloc[0] == "ok"
    assert out["numbering_notes"].iloc[0] == "annotator: fine"
    assert record["checked"].iloc[0] and record["passed"].iloc[0]
    assert record["value"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_a_distorted_conformer_is_rejected_but_keeps_its_row(tmp_path):
    """tau4 ~0.41, the value measured on the nih2 H2 sigma-complexes: off the plane,
    so `usable_rows` must drop it, while its row and metadata stay for the report."""
    theta = (360 - 0.41 * 141) / 4
    rows = [_row(tmp_path, PLANAR, conf="flat"),
            _row(tmp_path, _twisted(theta), conf="bent", notes="annotator: fine")]
    out, record = _gate(rows)
    assert len(out) == 2 and list(out["inchikey"]) == ["MOL1", "MOL1"]
    assert list(out["numbering_status"]) == ["ok", "geometry_rejected"]
    assert record["value"].iloc[1] == pytest.approx(0.41, abs=1e-6)
    assert not record["passed"].iloc[1]
    note = out["numbering_notes"].iloc[1]
    assert note.startswith("annotator: fine; geometry: tau4 0.410")
    assert geo.summary(record)["n_rejected"] == 1

    from desc_utils.numbering import usable_rows
    from desc_utils.spec import validate_spec

    spec = validate_spec({"name": "t", "data": {"root": "x"},
                          "atoms": {"Ni": "Ni", "N1": "N", "N2": "N", "H1": "H", "H2": "H"},
                          "numbering": {"backend": "first_n"},
                          "descriptors": {"orca": {"xyz": {"atoms": ["Ni"]}}}})
    kept = usable_rows(out, spec, quiet=True)
    assert list(kept["path"]) == [rows[0]["path"]]


def test_the_threshold_is_the_shape_deviation(tmp_path):
    """Just under the limit passes, just over fails: the comparison is on |tau4 - ideal|."""
    under = (360 - 0.29 * 141) / 4
    over = (360 - 0.31 * 141) / 4
    out, _ = _gate([_row(tmp_path, _twisted(under), conf="a"),
                    _row(tmp_path, _twisted(over), conf="b")])
    assert list(out["numbering_status"]) == ["ok", "geometry_rejected"]


def test_a_tetrahedral_gate_passes_what_a_planar_one_rejects(tmp_path):
    tet = _twisted(np.degrees(np.arccos(-1 / 3)) / 2)
    cfg = dict(CFG, shape="tetrahedral")
    assert _gate([_row(tmp_path, tet)], cfg)[0]["numbering_status"].iloc[0] == "ok"
    assert _gate([_row(tmp_path, tet)])[0]["numbering_status"].iloc[0] == "geometry_rejected"


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, ""])
def test_a_conformer_with_a_missing_label_is_recorded_not_rejected(tmp_path, missing):
    """An incomplete numbering is already dropped by `usable_rows`; the gate must not crash
    on it (pd.NA included, as read from a nullable column) nor give it a second status."""
    row = _row(tmp_path, PLANAR, status="incomplete", H2=missing)
    out, record = _gate([row])
    assert out["numbering_status"].iloc[0] == "incomplete"
    assert not record["checked"].iloc[0]
    assert "no complete numbering" in record["reason"].iloc[0]
    assert geo.summary(record)["n_unchecked"] == 1


def test_a_nullable_integer_column_with_na_is_handled(tmp_path):
    """The table as `read_csv(dtype_backend=...)` or a merge can hand it over: Int64 with <NA>."""
    df = pd.DataFrame([_row(tmp_path, PLANAR, conf="a"),
                       _row(tmp_path, PLANAR, conf="b", status="incomplete", H1=None)])
    df["H1"] = df["H1"].astype("Int64")
    out, record = geo.gate(df, CFG, geometry_file="geometry.xyz")
    assert list(out["numbering_status"]) == ["ok", "incomplete"]
    assert list(record["checked"]) == [True, False]


def test_an_unreadable_geometry_is_recorded_not_rejected(tmp_path):
    row = _row(tmp_path, PLANAR)
    row["path"] = str(tmp_path / "nowhere")
    out, record = _gate([row])
    assert out["numbering_status"].iloc[0] == "ok"
    assert not record["checked"].iloc[0] and "FileNotFoundError" in record["reason"].iloc[0]


def test_a_status_set_by_another_check_is_kept(tmp_path):
    """A topology_changed sigma-complex is measured and recorded, but stays topology_changed:
    the count of conformers THIS gate removed must not include it."""
    theta = (360 - 0.41 * 141) / 4
    out, record = _gate([_row(tmp_path, _twisted(theta), status="topology_changed",
                              notes="topology: H-H bond")])
    assert out["numbering_status"].iloc[0] == "topology_changed"
    assert not record["passed"].iloc[0]
    info = geo.summary(record)
    assert info["n_failed"] == 1 and info["n_rejected"] == 0


def test_the_gate_is_idempotent_and_reversible(tmp_path):
    """Written back over the numbering table, so a re-run must not stack notes, and a looser
    threshold on that table must give the conformer back."""
    theta = (360 - 0.41 * 141) / 4
    once, _ = _gate([_row(tmp_path, _twisted(theta))])
    twice, _ = geo.gate(once, CFG, geometry_file="geometry.xyz")
    assert twice["numbering_notes"].iloc[0] == once["numbering_notes"].iloc[0]
    assert twice["numbering_status"].iloc[0] == "geometry_rejected"
    loose, _ = geo.gate(twice, dict(CFG, max_deviation=0.5), geometry_file="geometry.xyz")
    assert loose["numbering_status"].iloc[0] == "ok"
    assert loose["numbering_notes"].iloc[0] == ""


def test_a_legacy_table_without_status_columns(tmp_path):
    row = _row(tmp_path, _twisted((360 - 0.41 * 141) / 4))
    del row["numbering_status"], row["numbering_notes"]
    out, _ = _gate([row])
    assert out["numbering_status"].iloc[0] == "geometry_rejected"


# ---------------------------------------------------------------------------- the spec

def _spec_problems(block):
    from desc_utils.spec import _validate_geometry

    problems = []
    _validate_geometry(block, {"Ni", "H1", "H2", "N1", "N2", "X1"}, problems)
    return problems


def test_the_spec_block_defaults_off_and_validates_when_on():
    assert _spec_problems(None) == []
    assert _spec_problems({"enabled": True}) == []


@pytest.mark.parametrize("block, fragment", [
    ({"enabled": True, "donors": ["H1", "H2", "N1"]}, "defined for 4 donors"),
    ({"enabled": True, "shape": "octahedral"}, "continuous shape measure"),
    ({"enabled": True, "donors": ["H1", "H1", "N1", "N2"]}, "listed twice"),
    ({"enabled": True, "donors": ["H1", "H2", "N1", "Q9"]}, "unknown atom label"),
    ({"enabled": True, "max_deviation": 0}, "max_deviation"),
    ({"enabled": True, "max_tau4": 0.3}, "unknown key"),
    ({"enabled": True, "shape": "square_pyramidal", "donors": ["H1", "H2", "N1", "N2"]},
     "defined for 5 donors"),
])
def test_the_spec_refuses_a_block_it_cannot_measure(block, fragment):
    assert any(fragment in p for p in _spec_problems(block))


# ---------------------------------------------------------------------------- the run step

def _run_spec(tmp_path, numbering_csv):
    from desc_utils.spec import validate_spec

    return validate_spec({
        "name": "t", "data": {"root": str(tmp_path), "geometry_file": "geometry.xyz"},
        "atoms": {"Ni": "Ni", "N1": "N", "N2": "N", "H1": "H", "H2": "H"},
        "numbering": {"backend": "first_n"},
        "descriptors": {"orca": {"xyz": {"atoms": ["Ni"]}}},
        "geometry": {"enabled": True},
        "output": {"numbering_csv": str(tmp_path / numbering_csv)},
    })


@pytest.mark.parametrize("name, record_name", [
    ("{date}_{name}_atom_numbering_results.csv", "_t_geometry.csv"),
    ("numbers.csv", "numbers_geometry.csv"),     # a name without the usual stem
])
def test_the_run_step_writes_its_record_and_the_table_back(tmp_path, name, record_name):
    """Like hemisphere/trans: a per-conformer record beside the numbering csv, and the
    numbering csv rewritten so the table on disk says which rows are used. The record must
    never land on the numbering csv itself, whatever the spec calls it."""
    from desc_utils import run

    spec = _run_spec(tmp_path, name)
    df = pd.DataFrame([_row(tmp_path, PLANAR, conf="a"),
                       _row(tmp_path, _twisted((360 - 0.41 * 141) / 4), conf="b")])
    table = run._resolve(run._output_name(spec, "numbering_csv"))
    df.to_csv(table, index=False)
    out = run._apply_geometry(spec, df, None, tmp_path)
    assert list(out["numbering_status"]) == ["ok", "geometry_rejected"]
    assert list(pd.read_csv(table)["numbering_status"]) == ["ok", "geometry_rejected"]
    records = [p for p in tmp_path.iterdir() if p.name.endswith(record_name)]
    assert len(records) == 1 and records[0] != table
    assert list(pd.read_csv(records[0])["passed"]) == [True, False]
