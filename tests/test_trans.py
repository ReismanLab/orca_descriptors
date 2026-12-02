"""H1/H2 by the donor each hydride is trans to (``desc_utils.trans``, the spec's ``trans`` block).

The failure this guards against is the one the pass was written for: before it, the two
hydride labels were the two atoms' positions in the xyz file, so `Ni-H1` named a
different site on every molecule and no model could use it. A pass that swapped the
wrong way, or that invented an assignment on a complex with no trans pair, would be
worse - it would wear a chemical name while still being arbitrary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from desc_utils import trans as tr

CFG = {"enabled": True, "centre": "Ni", "pairs": [["H1", "H2"]],
       "trans_to": ["N2", "N1"], "min_margin_degrees": 20.0}

# A square-planar L-Ni(H)2 sketch in the xy plane: the donors on +x and -y, each hydride
# directly opposite one of them.
SYM = ["Ni", "N", "N", "H", "H"]
XYZ = np.array([[0.0, 0.0, 0.0],       # Ni
                [1.9, 0.0, 0.0],       # the donor labelled N1
                [0.0, -1.9, 0.0],      # the donor labelled N2
                [0.0, 1.5, 0.0],       # the hydride trans to N2
                [-1.5, 0.0, 0.0]])     # the hydride trans to N1


def _row(tmp_path, h1, h2, xyz=XYZ, name="MOL1", conf="conf_1"):
    """One conformer whose H1/H2 columns are the 1-based rows given."""
    folder = tmp_path / name / conf
    folder.mkdir(parents=True, exist_ok=True)
    lines = [str(len(SYM)), "energy=-1.0 units=hartree"]
    lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(SYM, xyz)]
    (folder / "geometry.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"path": str(folder), "xyz_name": "geometry", "inchikey": name,
            "Ni": 1, "N1": 2, "N2": 3, "H1": h1, "H2": h2}


def _relabel(rows):
    return tr.relabel(pd.DataFrame(rows), CFG, geometry_file="geometry.xyz")


def test_the_hydride_trans_to_n2_becomes_h1_whichever_way_it_came_in(tmp_path):
    """The guard: the labels must follow the geometry, not the order the SMARTS matched."""
    right = _row(tmp_path, h1=4, h2=5, conf="a")      # already correct
    wrong = _row(tmp_path, h1=5, h2=4, conf="b")      # the other way round
    out, record = _relabel([right, wrong])
    assert list(out["H1"]) == [4, 4] and list(out["H2"]) == [5, 5]
    assert list(record["swapped"]) == [False, True]
    assert record["decided"].all()


def test_the_decision_is_the_angle_and_not_the_distance(tmp_path):
    """A distorted complex can put the hydride trans to a donor FURTHER from it.

    Deciding on the Ni-H...N distance would then swap the two labels the wrong way.
    """
    xyz = XYZ.copy()
    xyz[3] = [0.0, 2.6, 0.0]        # the trans hydride, pushed out
    xyz[4] = [-1.1, 0.0, 0.0]       # the cis one, pulled in
    assert np.linalg.norm(xyz[3] - xyz[2]) > np.linalg.norm(xyz[4] - xyz[2])
    out, record = _relabel([_row(tmp_path, h1=5, h2=4, xyz=xyz)])
    assert out["H1"].iloc[0] == 4 and out["H2"].iloc[0] == 5


def test_a_complex_with_no_trans_pair_keeps_its_labels_and_says_so(tmp_path):
    """Inventing an assignment on a tetrahedral complex would be the arbitrary label
    this pass removes, now wearing a chemical name."""
    xyz = XYZ.copy()
    xyz[3] = [0.0, 1.1, 1.1]        # both hydrides roughly 90 degrees from N1
    xyz[4] = [0.0, 1.1, -1.1]
    out, record = _relabel([_row(tmp_path, h1=4, h2=5, xyz=xyz)])
    assert out["H1"].iloc[0] == 4 and out["H2"].iloc[0] == 5
    assert not record["decided"].iloc[0] and not record["swapped"].iloc[0]
    assert "no trans pair" in record["reason"].iloc[0]
    assert tr.summary(record)["n_undecided"] == 1


def test_a_conformer_with_no_numbering_is_left_alone(tmp_path):
    """An unnumbered conformer must not be dropped or given a guess."""
    row = _row(tmp_path, h1=4, h2=5)
    row["H1"] = row["N1"] = None
    out, record = _relabel([row])
    assert not record["decided"].iloc[0]
    assert tr.summary(record)["n_without_numbering"] == 1


def test_the_pass_is_idempotent(tmp_path):
    """It is written back over the numbering table, so a re-run must swap nothing."""
    once, _ = _relabel([_row(tmp_path, h1=5, h2=4)])
    twice, record = tr.relabel(once, CFG, geometry_file="geometry.xyz")
    assert not record["swapped"].any()
    assert list(twice["H1"]) == list(once["H1"])


def test_the_spec_refuses_a_label_that_is_trans_to_itself():
    """A typo in `trans_to` must not produce a pass that compares an atom with itself."""
    from desc_utils.spec import SpecError, _validate_trans

    problems = []
    _validate_trans({"enabled": True, "pairs": [["H1", "H2"]], "trans_to": ["H1", "N1"]},
                    {"Ni", "H1", "H2", "N1", "N2"}, problems)
    assert any("trans to itself" in p for p in problems)


# ---------------------------------------------------------------- trans partners (octahedral)
#
# The margin test alone asks only "which hydride is further from N2". In an octahedral
# complex the one that is NOT opposite N2 need not be opposite N1 either - it can sit
# opposite a third ligand - and the margin test would still name it "trans to N1".

OCT_SYM = ["Ni", "N", "N", "H", "H", "Cl", "Cl"]
OCT_CFG = dict(CFG, min_trans_angle_degrees=150.0,
               ligands=["H1", "H2", "N1", "N2", "X1", "X2"])


def _oct_row(tmp_path, xyz, conf, h1=4, h2=5):
    folder = tmp_path / "OCT" / conf
    folder.mkdir(parents=True, exist_ok=True)
    lines = [str(len(OCT_SYM)), "energy=-1.0"]
    lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(OCT_SYM, xyz)]
    (folder / "geometry.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"path": str(folder), "xyz_name": "geometry", "inchikey": "OCT",
            "Ni": 1, "N1": 2, "N2": 3, "H1": h1, "H2": h2, "X1": 6, "X2": 7}


# N1 on +x, N2 on -y, the hydrides on +y and -x (each opposite one donor), X1/X2 on +-z
OCT = np.array([[0, 0, 0], [1.9, 0, 0], [0, -1.9, 0], [0, 1.5, 0], [-1.5, 0, 0],
                [0, 0, 2.2], [0, 0, -2.2]], float)
# the same, but the second hydride moved to +z, opposite X2 (moved to -z) and cis to N1
OCT_FAC = np.array([[0, 0, 0], [1.9, 0, 0], [0, -1.9, 0], [0, 1.5, 0], [0, 0, 1.5],
                    [-2.2, 0, 0], [0, 0, -2.2]], float)


def test_an_octahedral_complex_with_each_hydride_opposite_a_donor_is_labelled(tmp_path):
    rows = [_oct_row(tmp_path, OCT, "a"), _oct_row(tmp_path, OCT, "b", h1=5, h2=4)]
    out, record = tr.relabel(pd.DataFrame(rows), OCT_CFG, geometry_file="geometry.xyz")
    assert list(out["H1"]) == [4, 4] and list(out["H2"]) == [5, 5]
    assert record["decided"].all() and list(record["swapped"]) == [False, True]
    assert list(record["partner_first"]) == ["N2", "N2"]
    assert list(record["partner_second"]) == ["N1", "N1"]
    assert record["angle_second_to_partner"].min() == pytest.approx(180.0)


@pytest.mark.parametrize("ligands", [None, ["H1", "H2", "N1", "N2", "X1", "X2"]])
def test_a_hydride_opposite_a_third_ligand_is_not_named_after_a_donor(tmp_path, ligands):
    """The margin test passes here (180 against 90 degrees to N2), so the old pass named
    the +z hydride "H2, trans to N1" although it is opposite a chloride. Whether or not
    the chlorides are labelled ligands, no donor is opposite it, so it stays undecided."""
    cfg = dict(OCT_CFG, ligands=ligands)
    out, record = tr.relabel(pd.DataFrame([_oct_row(tmp_path, OCT_FAC, "a", h1=5, h2=4)]),
                             cfg, geometry_file="geometry.xyz")
    assert not record["decided"].iloc[0] and not record["swapped"].iloc[0]
    assert out["H1"].iloc[0] == 5 and out["H2"].iloc[0] == 4          # untouched
    assert "not trans to N2/N1" in record["reason"].iloc[0]
    assert record["margin"].iloc[0] == pytest.approx(90.0)
    assert tr.summary(record)["n_partner_mismatch"] == 1
    if ligands:
        assert record["partner_second"].iloc[0] == "X2"


def test_the_partner_check_can_be_switched_off(tmp_path):
    """`min_trans_angle_degrees: null` is the margin test alone, as before 2026-12."""
    cfg = dict(OCT_CFG, min_trans_angle_degrees=None)
    out, record = tr.relabel(pd.DataFrame([_oct_row(tmp_path, OCT_FAC, "a", h1=5, h2=4)]),
                             cfg, geometry_file="geometry.xyz")
    assert record["decided"].iloc[0] and record["swapped"].iloc[0]


def test_square_planar_records_the_partners(tmp_path):
    """The partner check adds nothing on a square-planar complex: same labels, now with
    the evidence in the record."""
    cfg = dict(CFG, min_trans_angle_degrees=150.0, ligands=None)
    out, record = tr.relabel(pd.DataFrame([_row(tmp_path, h1=5, h2=4)]), cfg,
                             geometry_file="geometry.xyz")
    assert out["H1"].iloc[0] == 4 and record["decided"].iloc[0]
    assert (record["partner_first"].iloc[0], record["partner_second"].iloc[0]) == ("N2", "N1")


@pytest.mark.parametrize("block, fragment", [
    ({"ligands": ["H1", "N1", "N2"]}, "must include the pair and trans_to"),
    ({"ligands": ["H1", "H2", "N1", "N2", "Q9"]}, "unknown atom label"),
    ({"min_trans_angle_degrees": 90}, "min_trans_angle_degrees"),
    ({"min_trans_angle_degrees": 181}, "min_trans_angle_degrees"),
])
def test_the_spec_refuses_a_bad_partner_block(block, fragment):
    from desc_utils.spec import _validate_trans

    problems = []
    _validate_trans({"enabled": True, **block}, {"Ni", "H1", "H2", "N1", "N2"}, problems)
    assert any(fragment in p for p in problems)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, ""])
def test_a_missing_label_of_any_kind_is_no_numbering_not_a_crash(tmp_path, missing):
    """Regression: a label column with gaps (rows the topology filter left unlabelled) can be
    nullable Int64, and `pd.NA == ""` is NA, so the old `or` chain raised "boolean value of NA
    is ambiguous" and killed every extraction job. The row must be undecided instead."""
    assert tr._indices({"Ni": 1, "H1": missing}, ["Ni", "H1"], 1) is None
    rows = [_row(tmp_path, h1=4, h2=5, conf="a"), _row(tmp_path, h1=5, h2=4, conf="b")]
    rows[1]["H1"] = missing
    df = pd.DataFrame(rows)
    if missing is pd.NA:
        df["H1"] = df["H1"].astype("Int64")
    out, record = tr.relabel(df, CFG, geometry_file="geometry.xyz")
    assert list(record["decided"]) == [True, False]
    assert "no complete numbering" in record["reason"].iloc[1]
    assert tr.summary(record)["n_without_numbering"] == 1
