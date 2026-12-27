"""Do the inference engine and the trainer give the same tokens the same probability?

    d[t] = C[t] - A[t]    A: recorded by the engine while sampling
                          C: the trainer, same tokens, same frozen weights
                          B: the engine again, scoring the finished response in one prefill

exp(d) is the ratio between the policy the trainer holds and the one that sampled. A and C are
judged against limits fixed beforehand, B only tells which side to look at next. A difference
is reported where it starts, and a score whose origin was not recorded never passes.
"""

from .capture import Evidence, Row, Trace, from_arrays, from_slime, from_verl, route_id
from .compare import Gate, Result, Stats, calibrate, check
from .prefill import read_sglang, sglang_requests
from .storage import load, save

__all__ = [
    "Evidence",
    "Gate",
    "Result",
    "Row",
    "Stats",
    "Trace",
    "calibrate",
    "check",
    "from_arrays",
    "from_slime",
    "from_verl",
    "load",
    "read_sglang",
    "route_id",
    "save",
    "sglang_requests",
]
