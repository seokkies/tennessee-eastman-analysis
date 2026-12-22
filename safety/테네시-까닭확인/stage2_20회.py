"""stage2 감산 실험에서 "정지까지 2~4시간 남았을 때 감산한 20회"가 어떤 운전이었는지 본다.

py stage2_20회.py <chuga_1.zip 경로>
zip 은 저장소 Release data-v1 에 있다. 풀지 않고 안에서 바로 읽는다.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 40)
z = zipfile.ZipFile(sys.argv[1])
T = pd.read_csv(io.BytesIO(z.read("추가데이터/summary.csv")), encoding="utf-8-sig")
C = T[(T.block == "개입") & (T.action == "감산 30%") & T.moved & T.base_stop_h.notna()].copy()
C["left"] = C.base_stop_h - C.move_start_h
for lo, hi in ((0, 2), (2, 4), (4, 99)):  # stage2/README.md 의 세 구간이 다시 나오는지
    g = C[(C.left > lo) & (C.left <= hi)]
    print(f"남은 시간 {lo}~{hi}h: {len(g)}회 중 {int(g.stopped_40h.sum())}회 멈춤")
G = C[(C.left > 2) & (C.left <= 4)].sort_values("left")
assert len(G) == 20
rows = []
for r in G.itertuples():
    with np.load(io.BytesIO(z.read(f"추가데이터/runs/{r.run_id}.npz"))) as f:
        d = pd.DataFrame(f["data"], columns=list(f["cols"])).astype(float)
    j = json.loads(z.read(f"추가데이터/runs/{r.run_id}.json"))
    t, cut = d.time_h, r.move_start_h
    m = lambda c, lo, hi: d[c][(t > cut + lo) & (t <= cut + hi)].mean()
    rows.append({"운전": r.run_id, "호기": r.unit, "사고": r.idv, "사고시각_h": r.onset_h, "남은시간_h": r.left, "멈춤_40h안": bool(r.stopped_40h), "까닭": j["trip"][1].split("!!")[0] if j["trip"] else "",
                 "감산뒤_정지_h": j["trip"][0] - cut if j["trip"] else np.nan, "감산때_압력": m("reactor_pressure", -0.5, 0), "1시간에_오르던_압력": m("reactor_pressure", -0.5, 0) - m("reactor_pressure", -1.5, -1),
                 "감산때_응축기밸브": m("separator_cooling_water_valve", -0.5, 0), "감산때_퍼지B": m("purge_B_concentration", -0.5, 0), "감산뒤_최고압력": d.reactor_pressure[t >= cut].max()})
R = pd.DataFrame(rows)
print(R.round(2).to_string(index=False))
print(R.groupby("사고").agg(운전=("운전", "size"), 멈춤=("멈춤_40h안", "sum")).to_string())
print(f"응축기 밸브가 95% 넘게 열린 채 감산한 운전 {(R.감산때_응축기밸브 > 95).sum()}/20회")
R.to_csv(Path(__file__).with_name("stage2_20회.csv"), index=False, encoding="utf-8-sig", float_format="%.10g")

print("\nc0781(분리기 액위 낮음으로 멈춤)의 시각별 값. 15분 평균, 시각은 감산 뒤 h")
with np.load(io.BytesIO(z.read("추가데이터/runs/c0781.npz"))) as f:
    d = pd.DataFrame(f["data"], columns=list(f["cols"])).astype(float)
h = d.time_h - T.set_index("run_id").move_start_h["c0781"]
see = {"reactor_pressure": "압력", "separator_cooling_water_valve": "응축기밸브", "separator_temperature": "분리기온도", "reactor_level": "반응기액위", "separator_level": "분리기액위", "stripper_level": "스트리퍼액위"}
print(pd.DataFrame({x: d.loc[(h > x - 0.25) & (h <= x), list(see)].mean() for x in (0, 4, 8, 12, 14, 15, 15.5, 16, 16.5)}).T.rename(columns=see).round(1).to_string())
