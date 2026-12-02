"""The per-conformer records of the geometry, hemisphere and trans passes go beside the numbering
table, never over it, whatever the spec calls that table."""
from desc_utils import run as R
from desc_utils.spec import validate_spec


def _spec(numbering_csv):
    return validate_spec({
        "name": "lib", "data": {"root": "DATA/x"}, "atoms": {"A": None, "B": None},
        "numbering": {"backend": "first_n"},
        "descriptors": {"descripytor": {"charges": ["A"]}},
        "output": {"numbering_csv": numbering_csv},
    })


def test_a_default_numbering_name_gets_its_tag_in_place():
    spec = _spec("{name}_atom_numbering_results.csv")
    assert R._record_path(spec, "trans").name == "lib_trans.csv"


def test_a_custom_numbering_name_is_never_overwritten_by_a_record():
    """`.replace("atom_numbering_results", tag)` on a name without that text returned the table's
    own path, and the hemisphere and trans records were written over the numbering table."""
    spec = _spec("{name}_labels.csv")
    table = R._resolve(R._output_name(spec, "numbering_csv"))
    for tag in ("geometry", "hemisphere", "trans"):
        path = R._record_path(spec, tag)
        assert path != table
        assert path.name == f"lib_labels_{tag}.csv"
