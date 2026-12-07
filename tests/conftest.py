"""Record the fault boundaries actually observed by a test in its JUnit result."""

import json
import os
import time

import pytest


@pytest.fixture
def fault_clock(request):
    readings = dict.fromkeys(("t_fault", "t_detect", "t_terminate", "t_clean"))

    def observe(boundary):
        if boundary not in readings or readings[boundary] is not None:
            raise ValueError(f"unknown or repeated fault boundary: {boundary}")
        readings[boundary] = time.monotonic_ns()

    yield observe
    timing = {
        "observer": f"pytest pid={os.getpid()} {request.node.nodeid}",
        "clock": "monotonic_ns",
        **readings,
    }
    if any(value is None for value in readings.values()):
        timing["unobserved_reason"] = (
            "Only boundaries witnessed by this test process are timestamped. "
            "Other events were inapplicable or occurred inside a separate process."
        )
    request.node.user_properties.append(("fault_timing", json.dumps(timing)))
