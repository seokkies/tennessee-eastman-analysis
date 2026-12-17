"""본 실행 전 확인: 같은 시드 재현, 기준값 대조, 외란 세기, 함께 쓸 수 없는 외란. 하나라도 어긋나면 멈춘다."""
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import sim
from sim import CLASH, COLS, channels, job, simulate

# 같은 엔진과 조건을 외란 켜고 끄기만 되는 기본 설정(0x0F)으로 먼저 돌려 얻은 값
TRIPS = {(1, (6, 2), 1): 19.871, (4, (6,), 1): 22.409, (3, (6,), 1): 36.693, (1, (6, 1), 1): 10.436}
VALVES = ["reactor_pressure", "reactor_temperature", "purge_valve", "reactor_cooling_water_valve", "separator_cooling_water_valve"]
NORMAL = {1: (2704.641, 120.401, 44.262, 41.248, 16.829), 2: (2704.586, 120.402, 44.384, 45.435, 16.823),  # 시드 1, 2~8시간 평균
          3: (2704.624, 120.402, 44.326, 43.436, 18.234), 4: (2704.671, 120.401, 44.270, 41.247, 19.851)}


def go(j):
    sim.EVERY = 1 if j["run_id"].startswith("n") else 20  # 기준 평균은 저장 시점이 한 스텝 달라서, 매 스텝 저장한 뒤 같은 시점만 고른다
    with tempfile.TemporaryDirectory() as d:
        r = simulate(j, d)
        return r, np.load(Path(d) / f"{j['run_id']}.npz")["data"]


def ok(name, cond, detail=""):
    print("통과" if cond else "실패", name, detail, flush=True)
    return bool(cond)


if __name__ == "__main__":
    J = [job(f"t{i}", u, s, {n: 1.0 for n in idv}) for i, (u, idv, s) in enumerate(TRIPS)]
    J += [job(f"n{u}", u, 1, hours=8) for u in NORMAL]
    J += [job("again", 1, 1, {6: 1.0, 2: 1.0}), job("onoff", 1, 1, {6: 1.0, 2: 1.0}, ms_flag=0x0F), job("other", 1, 2, {6: 1.0, 2: 1.0})]
    J += [job("half", 1, 1, {6: 1.0, 2: 0.5}, hours=12), job("half_off", 1, 1, {6: 1.0, 2: 0.5}, hours=12, ms_flag=0x0F),
          job("hold", 1, 1, {6: 1.0, 2: 1.0}, hold_h=1), job("swing1", 1, 1, swing=True, hours=12), job("swing2", 1, 1, swing=True, hours=12)]
    with Pool(3) as p:
        R = {r["job"]["run_id"]: (r, d) for r, d in p.map(go, J, chunksize=1)}
    good = []
    for i, (k, want) in enumerate(TRIPS.items()):
        got = R[f"t{i}"][0]["trip"][0]
        good.append(ok(f"{k[0]}호기 IDV{k[1]} 정지 시각", abs(got - want) < 0.001, f"{got:.4f} / 기준 {want}"))
    for u, want in NORMAL.items():
        d = R[f"n{u}"][1][::20]
        got = d[(d[:, 0] >= 2) & (d[:, 0] < 8)][:, [COLS.index(v) for v in VALVES]].astype(float).mean(0)
        good.append(ok(f"{u}호기 정상 2~8시간 평균", (abs(got - want) < 0.001).all(), f"차이 {np.round(got - want, 3)}"))
    same = lambda a, b: np.array_equal(R[a][1], R[b][1])
    good.append(ok("같은 시드를 다시 돌리면 모든 값이 같다", same("t0", "again")))
    good.append(ok("시드가 다르면 값이 다르다", not same("t0", "other")))
    good.append(ok("세기 1.0 은 켜고 끄기 설정과 같다", same("t0", "onoff")))
    good.append(ok("세기 0.5 는 1.0 과 다르고, 켜고 끄기 설정에서는 1.0 으로 취급된다", not np.array_equal(R["half"][1], R["t0"][1][:1200]) and np.array_equal(R["half_off"][1], R["t0"][1][:1200])))
    good.append(ok("흔들리는 냉각도 같은 시드면 같고, 고정 냉각과는 다르다", same("swing1", "swing2") and not np.array_equal(R["swing1"][1][:700, :54], R["n1"][1][19::20][:700, :54])))
    good.append(ok("경보마다 퍼지를 묶는다", len(R["hold"][0]["holds"]) > 1, str(R["hold"][0]["holds"])))
    for n in CLASH:
        try:
            channels(job("x", 1, 1, {n: 1.0}))
            good.append(ok(f"IDV{n} 거르기", False))
        except ValueError:
            good.append(ok(f"IDV{n} 거르기", True))
    raise SystemExit(0 if all(good) else 1)
