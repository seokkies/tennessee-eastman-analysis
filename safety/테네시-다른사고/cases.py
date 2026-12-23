"""아직 안 돌린 사고를 돌리고 한 줄씩 모은다. 도커 컨테이너 안에서 돌린다.

python cases.py check          이미 있는 운전을 같은 조건으로 다시 돌려 정지 시각을 찍는다
python cases.py single 7       사고 하나만 (걸리는 시간 재기)
python cases.py single         단독 사고 전부
python cases.py pair           겹친 사고
python cases.py normal         사고를 뺀 짝 운전과 견줘 사고가 정말 들어갔는지 본다
python cases.py collect        결과를 운전별_결과.csv 로 모은다

시뮬레이터(sim.py), 본 운전 목록(run.py), 경보 정의(more.py)는 저장소 것을 그대로 불러 쓴다.
"""
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from more import first_alarm
from run import all_jobs
from sim import ALARM_N, ALARM_P, channels, job, simulate

OUT = Path("/work/out")
WORKERS = 8
HOURS = 72   # stage2 와 같은 운전 길이
SEEDS = 5
SINGLE = [1, 2, 3, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]  # 단독으로 돌릴 사고 번호(IDV)
PAIR = [(1, 8), (1, 13), (8, 13)]  # 단독에서 사고 뒤 최고 압력이 가장 높았던 셋(13, 8, 1)을 둘씩 묶는다
CHECK = ["b0800", "b1424", "b1689"]  # 다시 돌려 볼 본 데이터 운전


def make_jobs(cases, first_seed):
    """사고마다 새 시드 5개, 호기 4대는 같은 시드를 쓴다. 사고 시각은 stage2 처럼 시드로 24~32시간에서 뽑는다."""
    jobs = []
    for c, numbers in enumerate(cases):
        for s in range(SEEDS):
            seed = first_seed + 2 * (c * SEEDS + s)
            onset = round(float(np.random.default_rng([seed, 5]).uniform(24, 32)), 2)
            for unit in (1, 2, 3, 4):
                name = "_".join(f"{n:02d}" for n in numbers)
                j = job(f"idv{name}_u{unit}_s{s + 1}", unit, seed, idv={n: 1.0 for n in numbers}, hours=HOURS, swing=True)
                jobs.append(j | {"onset": onset})
    for j in jobs:
        channels(j)  # 함께 쓸 수 없는 사고가 섞였으면 하나도 돌리기 전에 멈춘다
    return jobs


# 본 데이터와 추가 묶음의 시드는 1003~8817 이다. 겹치지 않게 20001 과 30001 부터 쓴다
def single_jobs():
    return make_jobs([(n,) for n in SINGLE], 20001)


def pair_jobs():
    return make_jobs(PAIR, 30001)


def normal_jobs():
    """사고마다 1호기 첫 시드에서 사고만 뺀 운전. 사고가 정말 들어갔는지 견줄 때만 쓴다."""
    return [j | {"run_id": j["run_id"] + "_none", "idv": {}} for j in single_jobs() if j["run_id"].endswith("u1_s1")]


def compare():
    """사고 전에는 사고 없는 운전과 값이 같고, 사고 뒤에는 달라져야 사고가 제때 들어간 것이다."""
    for j in normal_jobs():
        with np.load(OUT / "정상" / f"{j['run_id']}.npz") as z:
            a, cols = z["data"], list(z["cols"])
        with np.load(OUT / "단독" / f"{j['run_id'].removesuffix('_none')}.npz") as z:
            b = z["data"]
        before = a[:, 0] <= j["onset"]
        spread = a[~before].std(axis=0)
        moved = np.abs(a[~before] - b[~before]).max(axis=0) / np.where(spread > 0, spread, np.inf)
        shift = np.abs(a[~before].mean(axis=0) - b[~before].mean(axis=0)) / np.where(spread > 0, spread, np.inf)
        top = np.argsort(-moved)[:3]
        print(j["run_id"], "사고 전 같음", np.array_equal(a[before], b[before]), "| 차이 큰 열(정상 표준편차의 배수)",
              ", ".join(f"{cols[i]} {moved[i]:.1f}" for i in top), f"| 평균 이동 최대 {cols[shift.argmax()]} {shift.max():.2f}")


def run_all(jobs, folder):
    folder.mkdir(parents=True, exist_ok=True)
    print(f"계획 {len(jobs)}회", flush=True)
    failed = 0
    with Pool(WORKERS) as pool:
        for n, r in enumerate(pool.imap_unordered(partial(simulate, out=folder), jobs), 1):
            failed += r["error"] != ""
            print(f"{n}/{len(jobs)} {r['job']['run_id']} {r['trip'] or '정지 없음'} {r['error']} {r['sec']}초", flush=True)
    print(f"끝: 계획 {len(jobs)} = 끝남 {len(jobs) - failed} + 실패 {failed}")


def collect():
    rows = []
    for kind, jobs in (("단독", single_jobs()), ("겹침", pair_jobs())):
        for j in jobs:
            path = OUT / kind / f"{j['run_id']}.json"
            row = {"묶음": kind, "run_id": j["run_id"], "IDV": "+".join(str(n) for n in j["idv"]), "호기": j["unit"],
                   "시드": j["seed"], "사고시각": j["onset"], "결과": "", "경보시각": None, "정지시각": None, "정지사유": None, "실패이유": None}
            if not path.exists():
                rows.append(row | {"결과": "실패", "실패이유": "결과 파일 없음"})
                continue
            r = json.loads(path.read_text(encoding="utf-8"))
            with np.load(path.with_suffix(".npz")) as z:
                d = pd.DataFrame(z["data"], columns=list(z["cols"]))
            try:
                alarm = first_alarm(path.with_suffix(".npz"), j["onset"])
            except IndexError:  # 저장소 함수는 경보가 없으면 빈 목록의 첫 값을 찾다가 이 오류를 낸다
                alarm = None
            after = d[d["time_h"] > j["onset"]]
            before = d[(d["time_h"] > 2) & (d["time_h"] <= j["onset"])]
            row |= {"경보시각": alarm, "기록끝": float(d["time_h"].iloc[-1]), "사고전_압력최대": before["reactor_pressure"].max(),
                    "사고뒤_압력최대": after["reactor_pressure"].max()}
            # 경보가 켜진 표본: 압력이 문턱을 5표본 연속 넘은 때. 표본 하나는 0.01시간(36초)이다
            on = (d["reactor_pressure"] > ALARM_P).rolling(ALARM_N).sum() == ALARM_N
            last = d["time_h"] > d["time_h"].iloc[-1] - 12
            row |= {"사고전_경보켜짐_h": round(0.01 * float(on[before.index].sum()), 2),
                    "사고뒤_경보켜짐_h": round(0.01 * float(on[after.index].sum()), 2),
                    "끝12h_경보켜짐_h": round(0.01 * float(on[last].sum()), 2),
                    "끝12h_압력최대": d.loc[last, "reactor_pressure"].max()}
            for tank in ("reactor", "separator", "stripper"):
                row[f"사고뒤_{tank}_액위최소"] = after[f"{tank}_level"].min()
                row[f"사고뒤_{tank}_액위최대"] = after[f"{tank}_level"].max()
            if r["error"]:
                row |= {"결과": "실패", "실패이유": r["error"]}
            elif r["trip"]:
                row |= {"결과": "정지", "정지시각": r["trip"][0], "정지사유": r["trip"][1].split("!")[0]}
            else:
                row["결과"] = "기록 끝까지 안 멈춤"
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "운전별_결과.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    print(t.groupby(["묶음", "결과"]).size())


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        run_all([j for j in all_jobs() if j["run_id"] in CHECK], OUT / "check")
    elif what == "single":
        only = [int(n) for n in sys.argv[2:]]
        run_all([j for j in single_jobs() if not only or list(j["idv"])[0] in only], OUT / "단독")
    elif what == "pair":
        run_all(pair_jobs(), OUT / "겹침")
    elif what == "normal":
        run_all(normal_jobs(), OUT / "정상")
        compare()
    elif what == "collect":
        collect()
    else:
        raise SystemExit("check, single, pair, normal, collect 중 하나를 적는다")
