"""1단계 실행 목록을 만들어 병렬로 돌린다. 사용법: python run.py <출력 폴더>. 끊기면 같은 명령으로 남은 것만 돈다."""
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from sim import channels, job, simulate

WORKERS = 3
A_LOSS = 6  # A 원료 상실. 세기 1.0 이면 유량이 0 이다
PAIRS = {1: "A/C 비", 2: "B 조성", 13: "반응속도 변동"}
CAUSES = {  # 원인: (약한 값, 센 값)
    "반응기 열전달 저하": [dict(shift={9: v}) for v in (0.6, 1.0)],  # 21%, 35%
    "응축기 열전달 저하": [dict(shift={10: v}) for v in (0.6, 1.0)],  # 15%, 25%
    "높은 냉각수 온도": [dict(shift={4: v, 5: v}) for v in (2.5, 5.0)],  # C
    "반응기 냉각수 밸브 고착": [dict(stick=v) for v in (10, 20)],  # 고착 폭 %
    "원료 조성 변동": [dict(idv={8: v}, from_start=[8]) for v in (0.5, 1.0)],
    "경보마다 퍼지 80%": [dict(hold_h=v) for v in (1, 4)],  # 한 번에 묶는 시간(h)
}


def add_causes(add, block, **more):
    for cause, levels in CAUSES.items():
        for lv, k in enumerate(levels, 1):
            for loss in (0, 1):
                for s in (1, 2):
                    idv = {**k.get("idv", {}), **({A_LOSS: 1.0} if loss else {})}
                    add(block, seed=s, cause=cause, cause_level=lv, **{**k, "idv": idv}, **more)


def main_jobs():
    J = []

    def add(block, **k):
        J.append(job(f"{block[0]}{sum(j['block'] == block for j in J) + 1:02d}", block=block, **k))

    for lv in (0.9, 0.95, 1.0):
        for u in (1, 2, 3, 4):
            for s in (1, 2, 3):
                add("A 원료 상실", unit=u, seed=s, idv={A_LOSS: lv})
    for p in PAIRS:
        for lv in (0.25, 0.5, 1.0):
            for u in (1, 4):
                for s in (1, 2):
                    add("B 겹친 외란", unit=u, seed=s, idv={A_LOSS: 1.0, p: lv})
    for scale in (0.5, 1.5):
        for u in (2, 3, 4):
            for s in (1, 2, 3):
                add("C 호기 차이 크기", unit=u, unit_scale=scale, seed=s, idv={A_LOSS: 1.0})
    add_causes(add, "D 원인")
    for u in (1, 2, 3, 4):
        for s in (1, 2, 3):
            add("E 흔들리는 냉각 정상", unit=u, seed=s, swing=True)
    for u in (1, 2, 3, 4):
        for s in (1, 2):
            add("F 96시간 정상", unit=u, seed=s, hours=96)
    return J


def extra_jobs():
    """위 목록만으로는 답이 나오지 않는 것을 채우는 보충 실행."""
    J = []

    def add(block, **k):
        J.append(job(f"{block[0].lower()}x{sum(j['block'] == block for j in J) + 1:02d}", block=block, **k))

    for u in (1, 2, 3, 4):  # 조작 직후의 튐. 자리잡은 뒤 24시간에 건드린다
        for move in ([24, 30, "production", 0.9], [24, 25, "purge", 80.0], [24, 24.5, "react_cw", 5.0]):
            for s in (1, 2):
                add("O 정상 중 조작", unit=u, seed=s, hours=36, moves=[move])
        for s in (1, 2):
            add("S 밸브 고착", unit=u, seed=s, hours=36, stick=20)
    for lv in (0.95, 1.0):
        for u in (1, 2, 3, 4):
            for s in (1, 2, 3):
                add("W 흔들리는 냉각 A 원료 상실", unit=u, seed=s, idv={A_LOSS: lv}, swing=True)
    for u in (1, 2):
        for s in (1, 2):
            add("L 96시간 A 원료 상실", unit=u, seed=s, idv={A_LOSS: 1.0}, hours=96)
    for lv in (0.05, 0.1):
        for u in (1, 4):
            for s in (1, 2):
                add("R 약한 A/C 비", unit=u, seed=s, idv={A_LOSS: 1.0, 1: lv})
    for u in (1, 2, 3, 4):  # 냉각수 밸브를 30분 잡으면 네 대 모두 정지한다. 정지하지 않는 6분짜리를 따로 본다
        for s in (1, 2):
            add("V 짧은 냉각 밸브 조작", unit=u, seed=s, hours=36, moves=[[24, 24.1, "react_cw", 5.0]])
    add_causes(add, "X 흔들리는 냉각 원인", swing=True)
    return J


if __name__ == "__main__":
    out = Path(sys.argv[1])
    main, extra = main_jobs(), extra_jobs()
    assert len(main) == 158 and sum(j["hours"] for j in main) == 166 * 48
    jobs = main + extra
    assert len({j["run_id"] for j in jobs}) == len(jobs)
    for j in jobs:
        channels(j)  # 같이 쓸 수 없는 외란이 있으면 하나도 돌리기 전에 멈춘다
    for d, part in ((out / "main", main), (out / "extra", extra)):
        d.mkdir(parents=True, exist_ok=True)
        with Pool(WORKERS) as p:
            for n, r in enumerate(p.imap_unordered(partial(simulate, out=d), part), 1):
                print(f"{d.name} {n}/{len(part)} {r['job']['run_id']} {r['trip'] or '정지 없음'} {r['error']} {r['sec']}초", flush=True)
