"""측정값 하나만 조금 바꿔 제어기에 넣고 어떤 밸브 신호가 움직이는지 본다(공정은 돌리지 않는다). 사용법: python control_map.py <출력 CSV>"""
import csv
import sys

import numpy as np
from tep_studio import TEP_SCHEMA
from tep_studio.control.controller import RickerMultiLoopController
from tep_studio.simulation.core import TennesseeEastmanProcess

HOURS, DT = 1.0, 0.0005
MEAS, VALVES = [v.name for v in TEP_SCHEMA.measurements], [v.name for v in TEP_SCHEMA.manipulated_variables]
m0, _ = TennesseeEastmanProcess().reset(mode="mode1", seed=1)


def valves(i=None, d=0.0):
    """처음부터 d 만큼 어긋난 측정값을 1시간 보여 준 뒤의 밸브 신호. 목표값은 어긋나기 전 것으로 둔다."""
    c = RickerMultiLoopController()
    c.reset(m0, time=0.0)
    m = m0.copy()
    if i is not None:
        m[i] += d
    for k in range(round(HOURS / DT)):
        a = c.compute_action(m, time=k * DT)[0]
    return a


if __name__ == "__main__":
    base = valves()
    with open(sys.argv[1], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["measurement", "change", *VALVES])
        for i, name in enumerate(MEAS):
            d = 0.001 * abs(m0[i])  # 0.1%: 밸브가 0이나 100에 붙지 않을 만큼 작게
            w.writerow([name, f"{d:.4g}", *[f"{x:.3f}" for x in valves(i, d) - base]])
