"""Robust upper-tail detector; fitted only on reference observations."""
import math
import sys
from statistics import median


def detect(reference, batch, k=3.5, floor_ms=1.0):
    if len(reference)<3 or not math.isfinite(k) or k<=0 or not math.isfinite(floor_ms) or floor_ms<=0:
        raise ValueError("invalid reference size, k or resolution floor")
    if not all(math.isfinite(x) and x>=0 for x in [*reference, *batch]):
        raise ValueError("latencies must be finite, nonnegative milliseconds")
    center = median(reference)
    scale = max(floor_ms, 1.4826 * median([abs(x-center) for x in reference]))
    limit = center + k * scale
    return limit, [(i,v) for i,v in enumerate(batch) if v>limit]


if __name__ == "__main__":
    limit, spikes = detect([98,100,101,99,102], [103,115,100,150])
    if "--check" in sys.argv:
        assert spikes == [(1,115),(3,150)]
        assert detect([10]*3,[13.5,13.6])[1] == [(1,13.6)]
        assert detect([1,2,3],[])[1] == []
        for ref, vals in [([1],[]),([1,2,3],[-1]),([1,2,3],[float('inf')])]:
            try: detect(ref,vals)
            except ValueError: pass
            else: raise AssertionError("validation")
        print("OK: six checks")
    else:
        print(f"threshold={limit:.2f} ms; spikes={spikes}")
