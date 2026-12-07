"""Keep the published fault plans traceable to the design and callable injection points."""

import json
from pathlib import Path
from types import SimpleNamespace

from nano_verl.faults import FAULTS, validate_fault

ROOT = Path(__file__).resolve().parents[1]


def test_fault_catalog_covers_design_and_runtime_injections():
    catalog = json.loads((ROOT / "docs/evidence/fault-cases.json").read_text(encoding="utf-8"))
    cases = catalog["cases"]
    assert [case["id"] for case in cases] == [f"F{n:02}" for n in range(1, 9)]
    assert (ROOT / catalog["source_documents"]["acceptance"]).is_file()
    assert (ROOT / catalog["source_documents"]["design"]).is_file()
    traceability = (ROOT / catalog["source_documents"]["acceptance"]).read_text(encoding="utf-8")
    assert catalog["timing"]["clock"] == "monotonic_ns"
    assert set(catalog["timing"]["fields"]) == {"t_fault", "t_detect", "t_terminate", "t_clean"}
    seen = set()
    for case in cases:
        assert case["status"] == "pending"
        assert case["source"]["design_section"] and case["source"]["requirements"]
        assert all(req in traceability for req in case["source"]["requirements"])
        assert type(case["seed"]) is int and case["seed"] >= 0
        for field in ["stage", "preconditions", "control", "assertions", "cleanup_scope"]:
            assert case[field], (case["id"], field)
        assert (
            {"t_fault", "t_detect"}
            <= set(case["timing_fields"])
            <= set(catalog["timing"]["fields"])
        )
        assert case["triggers"]
        for trigger in case["triggers"]:
            assert trigger["action"]
            plan = trigger.get("fault_plan")
            if plan is None:
                continue
            config = SimpleNamespace(world_size=2, steps=7)
            assert validate_fault(plan, config) == plan
            fault_id = FAULTS[plan["kind"]][0]
            # The recovery case deliberately reuses the old-ACK fault at step 7.
            if case["id"] == "F08":
                assert (fault_id, plan["step"]) == ("F03", 7)
            else:
                assert fault_id == case["id"]
            seen.add(plan["kind"])
    assert seen == set(FAULTS)
