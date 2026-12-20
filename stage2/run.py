"""본 데이터의 기본 묶음 1,580회와 D·E 원료 사고 240회를 돌린다.
사용법: python run.py <출력 폴더>. 끝난 실행은 파일로 남고, 끊기면 같은 명령으로 남은 것만 돈다."""
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from sim import channels, job, simulate

WORKERS = 4
A_LOSS = 6
MILD = {1: 0.05, 2: 0.25, 13: 0.25, 8: 0.5}  # A/C 비, B 조성, 반응속도, 원료 조성 변동
PAIRS = {n: MILD[n] for n in (1, 2, 13)}
FEED = {  # 이름: (설정 종류, 열, 원인 쪽). 원인 쪽은 이름표일 뿐 예측 입력으로 쓰지 않는다
    "D 밸브 고착": ("valve", "d_feed_valve", "설비"),
    "E 밸브 고착": ("valve", "e_feed_valve", "설비"),
    "D 유량계 오차": ("meter", "feed_D_flow", "사람"),
    "E 유량계 오차": ("meter", "feed_E_flow", "사람"),
}


def all_jobs():
    J = []

    def add(block, n, **k):
        for u in (1, 2, 3, 4):
            for _ in range(n[u] if isinstance(n, dict) else n):
                i = len(J) + 1
                seed = 1001 + 2 * i  # 실행마다 다른 홀수. 호기·묶음끼리 겹치지 않는다
                onset = round(float(np.random.default_rng([seed, 5]).uniform(24, 32)), 2)
                J.append(job(f"b{i:04d}", u, seed, hours=72, swing=True, block=block, **k) | {"onset": onset})

    add("정상", 40)
    for n, lv in MILD.items():
        add("멀쩡한 흔들림", 15, idv={n: lv})
    for lv, n in ((0.9, 20), (0.95, 40), (1.0, 40)):
        add("A 상실", n, idv={A_LOSS: lv})
    for lv in (0.9, 0.95, 1.0):
        for p, plv in PAIRS.items():
            add("겹친 사고", {1: 40 if lv == 1.0 else 20, 2: 20, 3: 20, 4: 20}, idv={A_LOSS: lv, p: plv})
    for cause, (kind, name, side) in FEED.items():
        for f in (0.95, 0.9, 0.8):
            add("D·E 원료 사고", 5, cause=cause, side=side, **{kind: {name: f}})
    count = Counter(j["block"] for j in J)
    assert count == {"정상": 160, "멀쩡한 흔들림": 240, "A 상실": 400, "겹친 사고": 780, "D·E 원료 사고": 240}, count
    assert len({j["seed"] for j in J}) == len(J) == 1820
    for j in J:
        channels(j)
    return J


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    J = all_jobs()
    # 순서를 섞어 두면 중간까지만 끝나도 모든 묶음이 고르게 들어 있다
    J = [J[i] for i in np.random.default_rng(0).permutation(len(J))]
    with Pool(WORKERS) as p:
        for n, r in enumerate(p.imap_unordered(partial(simulate, out=out), J), 1):
            j = r["job"]
            print(f"{n}/{len(J)} {j['run_id']} {j['unit']}호기 {j['block']} {r['trip'] or '정지 없음'} {r['error']} {r['sec']}초", flush=True)
