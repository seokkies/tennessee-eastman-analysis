"""기본 실행에 이어 개입 915회, 원인 찾기 1,728회, 튄 값 360회를 돌린다.
사용법: python more.py <기본 실행 폴더> <출력 폴더> [동시에 돌릴 수]. 끊기면 같은 명령으로 남은 것만 돈다."""
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from run import A_LOSS, PAIRS, all_jobs
from sim import ALARM_N, ALARM_P, COLS, channels, job, simulate

T, P = COLS.index("time_h"), COLS.index("reactor_pressure")
HOURS = 72
CUT = ("production", 0.7)
WRONG = {"증산 10%": ("production", 1.1), "퍼지 80%": ("purge", 80.0), "퍼지 20%": ("purge", 20.0)}
SHORT = (0, 49 / 3600, 10 / 60)  # 경보 뒤 바로, 49초, 10분
CAUSES = {  # 원인: (약한 값, 센 값). stage1/run.py 와 같다
    "반응기 열전달 저하": [dict(shift={9: v}) for v in (0.6, 1.0)],
    "응축기 열전달 저하": [dict(shift={10: v}) for v in (0.6, 1.0)],
    "높은 냉각수 온도": [dict(shift={4: v, 5: v}) for v in (2.5, 5.0)],
    "반응기 냉각수 밸브 고착": [dict(stick=v) for v in (10, 20)],
    "원료 조성 변동": [dict(idv={8: v}, from_start=[8]) for v in (0.5, 1.0)],
    "경보마다 퍼지 80%": [dict(hold_h=v) for v in (1, 4)],
}
TOUCH = {  # 짧은 조작: (종류, 길이 h, 작은 값, 큰 값)
    "생산 목표": ("production", 6, 0.95, 0.9),
    "퍼지 밸브": ("purge", 1, 60.0, 80.0),
    "냉각수 밸브": ("react_cw", 0.1, 2.5, 5.0),  # 30분이면 조작만으로 정지해서 6분으로 둔다
}


def first_alarm(path, onset):
    """사고 뒤 압력이 문턱을 5표본 연속 넘은 첫 시각."""
    with np.load(path) as z:
        d = z["data"]
    n = np.convolve(d[:, P] > ALARM_P, np.ones(ALARM_N), "full")[: len(d)]
    return round(float(d[(n >= ALARM_N) & (d[:, T] > onset), T][0]), 4)


def more_jobs(main):
    base = all_jobs()
    J = []

    def cell(unit, idv, n):
        """같은 칸의 기본 실행 앞에서 n개. 정지했는지는 보지 않고 고른다."""
        B = [b for b in base if b["unit"] == unit and b["idv"] == idv and b["block"] in ("A 상실", "겹친 사고")][:n]
        assert len(B) == n, (unit, idv)
        return [(b, first_alarm(Path(main) / f"{b['run_id']}.npz", b["onset"])) for b in B]

    def act(b, alarm, action, move, delay):
        start = alarm + delay
        J.append(b | {"run_id": f"c{len(J) + 1:04d}", "block": "개입", "base": b["run_id"], "action": action, "alarm": alarm,
                      "delay": delay, "moves": [[start, HOURS, *move]]})  # 조작은 운전이 끝날 때까지 간다

    pairs = [{A_LOSS: 1.0, p: lv} for p, lv in PAIRS.items()]
    cells = [(3, {A_LOSS: 1.0}), (4, {A_LOSS: 1.0}), (4, {A_LOSS: 0.95})] + [(u, idv) for idv in pairs for u in (1, 3, 4)]
    for u, idv in cells:
        for b, alarm in cell(u, idv, 10):
            for delay in (1, 4, 8, 12):
                act(b, alarm, "감산 30%", CUT, delay)
            for action, move in WRONG.items():
                act(b, alarm, action, move, 1)
    for b, alarm in cell(1, {A_LOSS: 1.0}, 10):
        for action, move in WRONG.items():
            act(b, alarm, action, move, 1)
    for idv in pairs:
        for b, alarm in cell(1, idv, 5):
            for delay in SHORT:
                act(b, alarm, "감산 30%", CUT, delay)

    taken = len(base)  # 새 운전의 시드는 기본 실행 다음 홀수부터 잇는다

    def new(prefix, unit, **k):
        nonlocal taken
        taken += 1
        seed = 1001 + 2 * taken
        onset = round(float(np.random.default_rng([seed, 5]).uniform(24, 32)), 2)
        j = job(f"{prefix}{taken - len(base):04d}", unit, seed, hours=HOURS, swing=True, **k) | {"onset": onset}
        J.append(j)
        return j

    kinds = [(c, lv, k) for c, levels in CAUSES.items() for lv, k in enumerate(levels, 1) for _ in range(5)] + [("없음", 0, {})] * 12
    for u in (1, 2, 3, 4):
        for h, (cause, level, k) in enumerate(kinds, 1):
            for r in range(6):
                loss = r % 2
                idv = k.get("idv", {}) | ({A_LOSS: 1.0} if loss else {})
                new("h", u, block="원인 찾기", cause=cause, cause_level=level, history=f"{u}-{h:02d}", loss=loss, **(k | {"idv": idv}))
    for action, (kind, length, *values) in TOUCH.items():
        for size, v in enumerate(values, 1):
            for u in (1, 2, 3, 4):
                for _ in range(10):
                    j = new("s", u, block="튄 값", action=action, size=size)
                    j["moves"] = [[j["onset"], j["onset"] + length, kind, v]]
        for u in (1, 2, 3, 4):  # 사고가 번지는 동안 손댄 경우. 네 대 모두 정지하는 사고를 쓴다
            for _ in range(10):
                j = new("s", u, block="튄 값", action=action, size=2, idv={A_LOSS: 1.0, 2: PAIRS[2]})
                start = round(j["onset"] + float(np.random.default_rng([j["seed"], 6]).uniform(1, 8)), 2)
                j["moves"] = [[start, start + length, kind, values[1]]]

    count = Counter(j["block"] for j in J)
    assert count == {"개입": 915, "원인 찾기": 1728, "튄 값": 360}, count
    assert len({j["run_id"] for j in J}) == 3003
    fresh = {j["seed"] for j in J if "base" not in j}
    assert len(fresh) == 2088 and not fresh & {b["seed"] for b in base}
    assert all(j["onset"] < j["moves"][0][0] < HOURS for j in J if j["block"] == "개입")
    for j in J:
        channels(j)
    return J


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    J = more_jobs(sys.argv[1])
    g = np.random.default_rng(0)
    order = {"개입": 0, "원인 찾기": 1, "튄 값": 2}
    J = sorted((J[i] for i in g.permutation(len(J))), key=lambda j: order[j["block"]])  # 묶음 차례대로, 묶음 안에서는 섞는다
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as p:
        for n, r in enumerate(p.imap_unordered(partial(simulate, out=out), J), 1):
            j = r["job"]
            print(f"{n}/{len(J)} {j['run_id']} {j['unit']}호기 {j['block']} {r['trip'] or '정지 없음'} {r['error']} {r['sec']}초", flush=True)
