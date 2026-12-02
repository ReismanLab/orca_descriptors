import numpy as np
import pandas as pd
import pytest

from desc_utils.aggregate import aggregate_conformers, aggregate_frame, boltzmann_weights, molecule_folder
from desc_utils.spec import validate_spec

SPEC = validate_spec({
    "name": "t", "data": {"root": "DATA/x"}, "atoms": {"A": None, "B": None},
    "numbering": {"backend": "first_n"},
    "descriptors": {"descripytor": {"charges": ["A"]}},
    "aggregate": {"carry_first": ["smiles"]},
})


def test_boltzmann_weights_basic_and_nan():
    kB, T = 3.166811563e-6, 298.15
    e = pd.Series([-100.0, -100.0 + 0.001, np.nan])   # 1 mEh above -> exp(-1e-3/(kB T))
    w = boltzmann_weights(e, T, kB)
    assert np.isnan(w.iloc[2])
    assert w.iloc[:2].sum() == pytest.approx(1.0)
    assert w.iloc[1] / w.iloc[0] == pytest.approx(np.exp(-0.001 / (kB * T)))


def test_molecule_folder():
    assert molecule_folder("DATA/lib/ID/conf_12/") == "DATA/lib/ID"
    assert molecule_folder("DATA/lib/ID") == "DATA/lib/ID"


def test_aggregate_frame_stats():
    df = pd.DataFrame({
        "inchikey": ["m", "m", "n"], "SCF_energy": [-10.0, -10.0, -5.0],
        "x": [1.0, 3.0, 7.0], "y": [np.nan, 2.0, np.nan], "smiles": ["s1", "s1", "s2"],
    })
    agg = aggregate_frame(df, "inchikey", "SCF_energy", carry_first=["smiles"]).set_index("inchikey")
    assert agg.loc["m", "x_min"] == 1.0 and agg.loc["m", "x_max"] == 3.0
    assert agg.loc["m", "x_boltz"] == pytest.approx(2.0)       # equal energies -> plain mean
    assert agg.loc["m", "x_lowE"] == 1.0                        # first minimum wins (idxmin)
    assert agg.loc["m", "y_boltz"] == 2.0                       # NaN excluded from the weighted mean
    assert np.isnan(agg.loc["n", "y_boltz"])
    assert agg.loc["m", "n_conformers"] == 2 and agg.loc["m", "smiles"] == "s1"


def test_aggregate_conformers_excludes_label_columns_and_adds_folder():
    df = pd.DataFrame({
        "path": ["DATA/x/M1/conf_1", "DATA/x/M1/conf_2"], "inchikey": ["M1", "M1"],
        "SCF_energy": [-1.0, -1.0], "A": [1, 1], "B": [2, 2], "charge_NBO_A": [0.1, 0.3], "smiles": ["s", "s"],
    })
    agg = aggregate_conformers(df, SPEC)
    assert list(agg.columns[:3]) == ["inchikey_folder", "inchikey", "smiles"]
    assert agg.loc[0, "inchikey_folder"] == "DATA/x/M1"
    assert "A_min" not in agg.columns and "charge_NBO_A_boltz" in agg.columns
    assert agg.loc[0, "charge_NBO_A_boltz"] == pytest.approx(0.2)


def test_aggregate_conformers_ignores_rows_not_numbered_cleanly():
    """A flagged conformer has no descriptors: counted, it inflates n_conformers, and as the lowest
    in energy it would make every `_lowE` NaN."""
    df = pd.DataFrame({
        "path": ["DATA/x/M1/conf_1", "DATA/x/M1/conf_2", "DATA/x/M1/conf_3"], "inchikey": ["M1"] * 3,
        "SCF_energy": [-1.1, -1.0, -1.0], "charge_NBO_A": [np.nan, 0.1, 0.3], "smiles": ["s"] * 3,
        "numbering_status": ["topology_changed", "ok", "ok"],
    })
    agg = aggregate_conformers(df, SPEC)
    assert agg.loc[0, "n_conformers"] == 2
    assert agg.loc[0, "charge_NBO_A_lowE"] == pytest.approx(0.1)


def test_a_molecule_with_no_clean_conformer_is_absent_from_the_aggregate():
    df = pd.DataFrame({
        "path": ["DATA/x/M1/conf_1", "DATA/x/M2/conf_1"], "inchikey": ["M1", "M2"],
        "SCF_energy": [-1.0, -2.0], "charge_NBO_A": [np.nan, 0.2], "smiles": ["s", "t"],
        "numbering_status": ["topology_changed", "ok"],
    })
    agg = aggregate_conformers(df, SPEC)
    assert list(agg["inchikey"]) == ["M2"]


def test_conformer_counts_say_why_each_conformer_was_left_out():
    """Each conformer is counted once, by the first stage that removed it, and what is left is the
    aggregated table's n_conformers. A molecule with nothing described still gets its row."""
    from desc_utils.aggregate import conformer_counts

    numbered = pd.DataFrame({
        "path": [f"M{m}/conf_{i}" for m, i in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 1)]],
        "inchikey": ["M1"] * 6 + ["M2"],
        "numbering_status": ["ok", "ok", "ok", "topology_changed", "geometry_rejected", "failed",
                             "topology_changed"],
    })
    record = numbered[["path", "inchikey"]].copy()
    record["prune_status"] = ["kept", "above_energy_window", "duplicate", "not_numbered", "not_numbered",
                              "not_numbered", "not_numbered"]
    c = conformer_counts(numbered, record, "inchikey").set_index("inchikey")
    assert c.loc["M1"].to_dict() == {
        "n_conformers_total": 6, "n_topology_changed": 1, "n_geometry_rejected": 1, "n_numbering_failed": 1,
        "n_above_energy_window": 1, "n_duplicates": 1, "n_no_energy": 0, "n_conformers_described": 1}
    assert c.loc["M2", "n_conformers_described"] == 0 and c.loc["M2", "n_topology_changed"] == 1


def test_conformer_counts_without_a_prune():
    from desc_utils.aggregate import conformer_counts

    numbered = pd.DataFrame({"inchikey": ["M1", "M1"], "numbering_status": ["ok", "topology_changed"]})
    c = conformer_counts(numbered, None, "inchikey").iloc[0]
    assert c["n_conformers_described"] == 1 and c["n_above_energy_window"] == 0
