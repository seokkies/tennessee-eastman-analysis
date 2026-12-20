"""본 실행 전 확인. python check.py <옛 sim.py 이름(확장자 없이)> <출력 폴더>. 하나라도 어긋나면 멈춘다."""
import importlib
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import sim
from run import FEED, all_jobs

OLD, OUT = sys.argv[1], Path(sys.argv[2])
SAME = {  # 새 기능을 안 쓰면 앞 56열이 옛 것과 같아야 한다
    "s1": dict(unit=3, seed=2, idv={6: 1.0, 2: 0.5}, swing=True),
    "s2": dict(unit=4, seed=1, idv={6: 1.0}, hold_h=1),
    "s3": dict(unit=1, seed=1, hours=30, stick=20, moves=[[24, 24.1, "react_cw", 5.0]]),
    "s4": dict(unit=2, seed=1, hours=30, moves=[[24, 25, "purge", 80.0]]),
}
MOVE2 = dict(unit=1, seed=1, hours=12, moves=[[8, 8.1, "react_cw", 5.0], [10, 10.1, "react_cw", 5.0]])


def go(a):
    which, j = a
    d = OUT / which
    d.mkdir(parents=True, exist_ok=True)
    r = importlib.import_module(which).simulate(j, d)
    with np.load(d / f"{j['run_id']}.npz") as z:
        return which, r, z["data"].astype(float)


if __name__ == "__main__":
    c = {n: i for i, n in enumerate(sim.COLS)}
    assert len(c) == len(sim.COLS) == 65
    a, b = sim.cooling_swing(7, 48), sim.cooling_swing(7, 72)
    assert np.array_equal(a, b[: len(a)]), "흔들림이 실행 길이에 따라 다르다"
    assert np.array_equal(a, importlib.import_module(OLD).cooling_swing(7, 48)), "48시간 흔들림이 옛 것과 다르다"
    # 원료 사고 4종 x 4대, 가장 센 세기에서 하나씩. 본 실행과 같은 설정이다
    feed = {(j["cause"], j["unit"]): j for j in all_jobs() if 0.8 in (*j.get("valve", {}).values(), *j.get("meter", {}).values())}
    assert len(feed) == 16
    work = [(w, sim.job(n, **k)) for n, k in SAME.items() for w in (OLD, "sim")] + [("sim", sim.job("m2", **MOVE2))]
    work += [("sim", j) for j in feed.values()]
    with Pool(4) as p:
        R = {(w, r["job"]["run_id"]): (r, d) for w, r, d in p.map(go, work, chunksize=1)}
    for n in SAME:
        (r0, d0), (r1, d1) = R[OLD, n], R["sim", n]
        d0[:, 42:54] = d0[:, 42:54].clip(0, 100)  # 옛 것은 자르기 전 지령을 남긴다
        assert r0["trip"] == r1["trip"] and np.array_equal(d0, d1[:, :56]), f"{n}: 옛 것과 다르다"
    d = R["sim", "m2"][1]
    v = d[:, c["reactor_cooling_water_valve"]]
    at = lambda t: v[np.searchsorted(d[:, 0], t)]
    assert abs(at(10.05) - at(9.98) - 5) < 1, (at(9.98), at(10.05))  # 두 번째 조작도 그 직전 값에서 5 를 더한다
    print("옛 것과 같음, 조작 두 번 통과", flush=True)
    G = c["stripper_underflow_G_concentration"]
    for (cause, u), j in feed.items():
        r, d = R["sim", j["run_id"]]
        assert not r["error"] and np.isfinite(d).all(), r["error"]
        t, on = d[:, 0], j["onset"]
        for side in ("reactor", "condenser"):  # 새로 저장한 입구 온도가 넣은 흔들림을 따라가는지
            x, y = d[:, c[f"cw_in_{side}_set"]], d[:, c[f"{side}_cooling_water_inlet_temperature"]]
            gap = np.abs(x - y)[t > 1]
            assert np.corrcoef(x[t > 1], y[t > 1])[0, 1] > 0.9, (cause, u, side, gap.max())
        kind, name, _ = FEED[cause]
        before, after = (t > on - 2) & (t < on), (t > on + 0.1) & (t < on + 1)
        flow = {"d": "feed_D_flow", "e": "feed_E_flow"}[name[0]] if kind == "valve" else name
        ratio = d[after, c[flow]].mean() / d[before, c[flow]].mean()
        n = 100  # 1시간
        g = np.convolve(d[:, G], np.ones(n) / n, "valid")
        dev = np.abs(g - d[(t >= 12) & (t < on), G].mean())
        bad = np.flatnonzero((t[n - 1:] > on) & (dev > 5))
        print(f"{u}호기 {cause} -20% | 유량 {ratio:.2f}배 | 입구 온도 차 최대 {gap.max():.2f} | 불량",
              f"{t[n - 1 + bad[0]] - on:.1f}h" if len(bad) else "-", "| 정지", f"{r['trip'][0] - on:.1f}h" if r["trip"] else "-", r["sec"], "초", flush=True)
    print("전부 통과")
