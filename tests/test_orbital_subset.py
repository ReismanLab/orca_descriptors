"""desc_utils.orbital_subset: which orbitals are kept, and that each keeps its full-list position."""
import json

from desc_utils import orbital_subset as osub


def _wfn(nbf=30, unrestricted=True, n_occ=(8, 7)):
    mos = []
    for s in range(2 if unrestricted else 1):
        for k in range(nbf):
            occ = (1.0 if unrestricted else 2.0) if k < n_occ[s] else 0.0
            mos.append({"MOCoefficients": [0.123456789 * (k + 1)] * nbf, "OrbitalEnergy": -1 + k * 0.05, "Occupancy": occ})
    # 30 functions: 18 s + 4 p shells (3 each)
    basis = [{"Shell": "s", "Exponents": [1.0], "Coefficients": [1.0]}] * 18 + \
            [{"Shell": "p", "Exponents": [1.0], "Coefficients": [1.0]}] * 4
    # as ORCA writes an unrestricted file: the AO labels once per spin set
    labels = [f"0C {i}" for i in range(nbf)] * (2 if unrestricted else 1)
    return {"Molecule": {"Atoms": [{"ElementLabel": "C", "ElementNumber": 6, "Coords": [0, 0, 0], "Basis": basis}],
                         "CoordinateUnits": "Bohrs", "HFTyp": "UHF" if unrestricted else "RHF",
                         "MolecularOrbitals": {"OrbitalLabels": labels, "MOs": mos}}}


def test_basis_count_ignores_doubled_labels():
    assert osub.n_basis(_wfn()) == 30


def test_frontier_window_per_spin():
    idx = osub.frontier_indices(_wfn(), window=2)
    # alpha HOMO 7 -> 5..10, beta HOMO 6 -> 30+4..30+9
    assert idx == [5, 6, 7, 8, 9, 10, 34, 35, 36, 37, 38, 39]


def test_nbo_indices_from_keys_with_padding():
    keys = {"LP_p_Ca_alpha": [{"nbo_num": 10, "spin": "alpha"}], "LP_p_Ca_beta": [{"nbo_num": 1, "spin": "beta"}]}
    assert osub.nbo_indices(_wfn(), keys, pad=1) == [8, 9, 10, 30, 31]


def test_subset_records_index_and_rounds(tmp_path):
    out = osub.subset(_wfn(), [9, 31], digits=4)
    mo = out["Molecule"]["MolecularOrbitals"]
    assert mo["Subset"] and mo["NBasisFunctions"] == 30 and mo["NOrbitals"] == 60
    assert [m["Index"] for m in mo["MOs"]] == [9, 31]
    assert mo["MOs"][0]["MOCoefficients"][0] == 1.235


def test_subset_conformer_in_place(tmp_path):
    (tmp_path / "singlepoint.json").write_text(json.dumps(_wfn()))
    (tmp_path / "singlepoint_nbo.json").write_text(json.dumps(_wfn()))
    (tmp_path / "nbo_keys.json").write_text(json.dumps({"keys": {"BD_sigma_Ca_Ha_alpha": [{"nbo_num": 3, "spin": "alpha"}]}}))
    osub.subset_conformer(tmp_path)
    nbo = json.loads((tmp_path / "singlepoint_nbo.json").read_text())["Molecule"]["MolecularOrbitals"]
    assert [m["Index"] for m in nbo["MOs"]] == [1, 2, 3]
    osub.subset_conformer(tmp_path)          # a second pass leaves a subset alone
    assert json.loads((tmp_path / "singlepoint_nbo.json").read_text())["Molecule"]["MolecularOrbitals"]["NOrbitals"] == 60
