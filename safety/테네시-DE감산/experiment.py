"""D·E 원료 사고(80%)에서 감산을 여러 시각에 시작해 본다. 도커 컨테이너 안에서 돌린다.

python experiment.py base          감산 없는 기준 운전 80회
python experiment.py cut 0.7       감산 30%(생산 목표를 70%로)
python experiment.py same 0.5      감산 50%를 사고 순간에, 칸마다 시드 1개. 30%와 결과가 같은지 본다
python experiment.py fast 0.7      감산 30%를 1시간 만에 내린다(원래 제어기는 24시간에 걸쳐 내린다)
python experiment.py long 0.7      빠른 감산으로 72시간을 버틴 운전 일부를 144시간까지 늘려 본다

시뮬레이터(sim.py), 원인 정의(run.py), 경보 정의(more.py)는 저장소 것을 그대로 불러 쓴다.
"""
import json
import sys
from dataclasses import replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import sim
from more import first_alarm
from run import all_jobs
from sim import RickerMultiLoopController, simulate
from tep_studio.control.registry import RICKER_MODE1

OUT = Path("/work/out")
WORKERS = 8  # 동시에 돌리는 운전 수. 걸리는 시간과 로그의 줄 순서만 바뀐다. docker run 의 --cpus 와 맞춘다
AFTER_ACCIDENT = [0, 1, 2, 3]              # 사고 뒤 몇 시간에 감산을 시작하나
AFTER_ALARM = [10 / 60, 1, 2, 4, 8, 12]   # 압력 경보 뒤 몇 시간 (2 말고는 stage2/more.py 의 감산 실험에도 있던 시각)

FAST_TIMES = [("사고", 0), ("사고", 1), ("사고", 2), ("사고", 3), ("경보", 1), ("경보", 4)]


def fast_controller():
    """생산 목표가 내려가는 속도 제한만 24배로 올린 제어기. 다른 설정은 원래 것과 같다.
    원래 제한은 하루에 30%라서 감산 30%를 시켜도 목표가 다 내려가는 데 24시간이 걸린다."""
    n = RICKER_MODE1.nominal
    n = replace(n, production_sp_rate_limit=24 * n.production_sp_rate_limit)
    return RickerMultiLoopController(registry=replace(RICKER_MODE1, nominal=n))


def base_jobs():
    """본 데이터의 운전 목록에서 D·E 원료 사고 80%만 고른다. 원인 4 x 호기 4 x 시드 5 = 80회."""
    jobs = []
    for j in all_jobs():
        if j["block"] == "D·E 원료 사고":
            factor = list({**j.get("valve", {}), **j.get("meter", {})}.values())[0]
            if factor == 0.8:
                jobs.append(j)
    assert len(jobs) == 80
    return jobs


def alarm_time(j):
    """기준 운전에서 압력 경보가 처음 울린 시각. 정지 전에 안 울렸으면 None."""
    try:
        return first_alarm(OUT / "base" / f"{j['run_id']}.npz", j["onset"])
    except IndexError:  # 저장소 함수는 경보가 없으면 빈 목록의 첫 값을 찾다가 이 오류를 낸다
        return None


def cut_jobs(level):
    """기준 운전마다 감산 시작 시각을 바꾼 운전 목록. 못 돌리는 것도 이유와 함께 남긴다."""
    plan = []
    for b in base_jobs():
        trip = json.loads((OUT / "base" / f"{b['run_id']}.json").read_text(encoding="utf-8"))["trip"][0]
        alarm = alarm_time(b)
        for clock, zero, delays in (("사고", b["onset"], AFTER_ACCIDENT), ("경보", alarm, AFTER_ALARM)):
            for n, delay in enumerate(delays):
                start = None if zero is None else round(zero + delay, 4)
                skip = ""
                if zero is None:
                    skip = "경보 없음"
                elif start >= trip:
                    skip = "감산 전에 정지"  # 감산 전까지는 기준 운전과 똑같으니 돌릴 필요가 없다
                name = f"{b['run_id']}_{'onset' if clock == '사고' else 'alarm'}{n}_{round(level * 100)}"
                plan.append(b | {"run_id": name, "base": b["run_id"], "clock": clock, "delay": round(delay, 4),
                                 "level": level, "alarm": alarm, "skip": skip,
                                 "moves": [] if skip else [[start, b["hours"], "production", level]]})
    return plan


def long_jobs(level):
    """원인 x 호기마다, 빠른 감산으로 72시간을 버틴 첫 운전을 144시간까지 늘린다.
    사고 순간에 감산한 것과, 밸브 고착마다 버틴 것 중 가장 늦게 감산한 것을 본다."""
    latest = {"D 밸브 고착": ("경보", 1), "E 밸브 고착": ("사고", 2)}
    jobs, seen = [], set()
    for j in cut_jobs(level):
        when = (j["clock"], j["delay"])
        cell = (j["cause"], j["unit"], when)
        if when not in (("사고", 0), latest.get(j["cause"])) or cell in seen:
            continue
        r = json.loads((OUT / "fast" / f"{j['run_id']}.json").read_text(encoding="utf-8"))
        if r["trip"] is None and not r["error"]:
            seen.add(cell)
            jobs.append(j | {"run_id": j["run_id"] + "_long", "hours": 144, "moves": [[j["moves"][0][0], 144, "production", level]]})
    return jobs


if __name__ == "__main__":
    kind = sys.argv[1]
    level = float(sys.argv[2]) if len(sys.argv) > 2 else None
    folder = OUT / kind
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "base":
        todo = plan = base_jobs()
    elif kind in ("cut", "fast", "same"):
        plan = cut_jobs(level)
        if kind == "fast":  # 빠른 감산은 FAST_TIMES 의 시각만 돌린다
            plan = [j for j in plan if (j["clock"], j["delay"]) in FAST_TIMES]
        if kind == "same":
            plan = [j for j in plan if j["clock"] == "사고" and j["delay"] == 0 and int(j["base"][1:]) % 5 == 0]
        (OUT / f"plan_{kind}.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        todo = [j for j in plan if not j["skip"]]
        todo.sort(key=lambda j: int(j["base"][1:]) % 5)  # 칸마다 시드를 하나씩 돌아가며 돌려, 중간에 봐도 고르다
    elif kind == "long":
        todo = plan = long_jobs(level)
    else:
        raise SystemExit("base, cut, same, fast, long 중 하나를 적는다")
    if kind in ("fast", "long"):
        sim.RickerMultiLoopController = fast_controller  # simulate() 가 쓰는 제어기를 바꿔 끼운다. 저장소 파일은 그대로다
    print(f"계획 {len(plan)}회, 돌릴 것 {len(todo)}회, 안 돌려도 되는 것 {len(plan) - len(todo)}회", flush=True)
    failed = 0
    with Pool(WORKERS) as pool:
        for n, r in enumerate(pool.imap_unordered(partial(simulate, out=folder), todo), 1):
            failed += r["error"] != ""
            print(f"{n}/{len(todo)} {r['job']['run_id']} {r['trip'] or '정지 없음'} {r['error']} {r['sec']}초", flush=True)
    print(f"끝: 돌릴 것 {len(todo)} = 정상으로 끝남 {len(todo) - failed} + 엔진 오류 {failed}")
