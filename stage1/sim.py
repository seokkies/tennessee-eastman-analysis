"""설비 한 대의 운전 한 번을 돌린다. 실행마다 시계열(npz)과 결과(json)를 하나씩 남긴다."""
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from tep_studio import TEP_SCHEMA
from tep_studio.control.controller import RickerMultiLoopController
from tep_studio.simulation.core import TennesseeEastmanProcess
from tep_studio.simulation.native import lib

DT, EVERY = 0.0005, 20  # 적분 간격(h), 저장 간격(스텝). 20스텝 = 36초
LEVELS_ON = 0x8F  # 엔진 기본값 0x0F 에 0x80 을 더하면 외란 세기를 0~1 실수로 받는다. 없으면 0.5 에서 잘라 켜고 끄기만 한다
PURGE, REACTOR_CW, PRESSURE = 5, 9, 6  # 0부터 센 조작 변수·측정값 번호
PURGE_HOLD = 80.0

# 엔진의 변동 채널: 4 반응기 냉각수 입구 온도(C), 5 응축기 냉각수 입구 온도(C),
# 9 반응기 열전달(1.0 이면 35% 저하), 10 응축기 열전달(1.0 이면 25% 저하)
BASE = {4: 35.0, 5: 40.0, 9: 0.0, 10: 0.0}
UNITS = {1: {}, 2: {9: 0.5}, 3: {4: 3.0, 5: 3.0}, 4: {10: 0.5}}  # 1호기와의 차이
CLASH = {4: 4, 11: 4, 5: 5, 12: 5, 17: 9, 18: 10}  # 외란 번호 → 같은 값을 흔드는 채널

# 정상 운전에서 호기 4대의 압력 최댓값 2,707.8 을 올림한 값(kPa). 5표본(3분) 연속 넘으면 경보다.
ALARM_P, ALARM_N = 2708.0, 5

COLS = ["time_h"] + [v.name for v in TEP_SCHEMA.measurements] + [v.name for v in TEP_SCHEMA.manipulated_variables] + ["cw_in_reactor_set", "cw_in_condenser_set"]
# 뒤에 붙는 9열. 밸브의 실제 위치는 엔진에서 지령과 이름이 같아 _actual 을 붙인다
EXTRA = ["reactor_cooling_water_inlet_temperature", "reactor_cooling_water_flow", "condenser_cooling_water_inlet_temperature", "condenser_cooling_water_flow"]
COST = ["operating_cost_measured_per_hour", "operating_cost_internal_per_hour"]
ACTUAL = ["purge_valve", "reactor_cooling_water_valve", "separator_cooling_water_valve"]
COLS += EXTRA + COST + [n + "_actual" for n in ACTUAL]
EXTRA_I, COST_I, ACTUAL_I = ([[v.name for v in group].index(n) for n in names] for group, names in (
    (TEP_SCHEMA.additional_measurements, EXTRA), (TEP_SCHEMA.process_monitors, COST), (TEP_SCHEMA.states, ACTUAL)))
METER = {v.name: i for i, v in enumerate(TEP_SCHEMA.measurements)}
VALVE = {v.name: i for i, v in enumerate(TEP_SCHEMA.manipulated_variables)}


def channels(job):
    """호기 조건에 원인을 더한 채널 값. 고정한 채널을 흔드는 외란이 섞이면 오류."""
    for n, level in job["idv"].items():
        if n in CLASH:
            raise ValueError(f"{job['run_id']}: IDV{n} 은 호기 조건으로 고정한 채널 {CLASH[n]} 과 같은 값을 흔든다")
        if not 1 <= n <= 28 or not 0 <= level <= 1:
            raise ValueError(f"{job['run_id']}: IDV{n} 세기 {level} 은 범위를 벗어난다")
    ch = dict(BASE)
    for extra, scale in ((UNITS[job["unit"]], job["unit_scale"]), (job["shift"], 1)):
        for c, v in extra.items():
            ch[c] += v * scale
    return ch


def cooling_swing(seed, hours):
    """냉각수 입구 온도의 느린 흔들림(C): 하루 주기 진폭 1.5 + 시정수 3시간, 표준편차 0.5 의 불규칙 변동."""
    g = np.random.default_rng([seed, 4])
    n = round(hours / DT / EVERY) + 1
    h = DT * EVERY
    keep = np.exp(-h / 3)
    x = np.empty(n)
    x[0] = g.normal(0, 0.5)
    for i, e in enumerate(g.normal(0, 0.5 * np.sqrt(1 - keep**2), n - 1)):
        x[i + 1] = keep * x[i] + e
    g = np.random.default_rng([seed, 4])  # 위상은 실행 길이와 무관하게, 48시간 실행이 쓰던 값으로 맞춘다
    g.normal(size=round(48 / DT / EVERY) + 1)
    return x + 1.5 * np.sin(2 * np.pi * (np.arange(n) * h / 24 + g.uniform()))


def simulate(job, out):
    out = Path(out)
    done = out / f"{job['run_id']}.json"
    if done.exists():  # 끝난 실행은 건너뛴다. 설정이 달라졌으면 섞이지 않게 멈춘다
        old = json.loads(done.read_text(encoding="utf-8"))
        if old["job"] != json.loads(json.dumps(job)):
            raise ValueError(f"{job['run_id']}: 저장된 결과와 설정이 다르다")
        return old
    began = time.perf_counter()
    ch = channels(job)
    meter = {METER[n]: f for n, f in job.get("meter", {}).items()}  # 사고 뒤 계기가 참값의 몇 배로 읽는지
    stuck = {VALVE[n]: f for n, f in job.get("valve", {}).items()}  # 사고 뒤 밸브가 직전 지령의 몇 배에 굳는지
    swing = cooling_swing(job["seed"], job["hours"]) if job["swing"] else None
    sim, ctrl = TennesseeEastmanProcess(ms_flag=job.get("ms_flag", LEVELS_ON)), RickerMultiLoopController()
    m, _ = sim.reset(mode="mode1", seed=job["seed"])
    for c, v in ch.items():
        lib.tep_set_walk(sim.kernel._handle, c, v)
    if job["stick"]:
        lib.tep_set_stick(sim.kernel._handle, 9, job["stick"])  # 반응기 냉각수 밸브
    ctrl.reset(m, time=0.0)
    always = np.zeros(28)
    if job["stick"]:
        always[13] = 1
    d_on = always.copy()
    for n, level in job["idv"].items():
        (always if n in job["from_start"] else d_on)[n - 1] = level
        d_on[n - 1] = level

    rows, trip, error, holds = [], None, "", []
    base_sp, held, last_move, frozen = ctrl.setpoints, None, None, None
    over, hold_until, cw = 0, -1.0, (ch[4], ch[5])
    for k in range(round(job["hours"] / DT)):
        t = k * DT
        if swing is not None and k % EVERY == 0:
            cw = ch[4] + swing[k // EVERY], ch[5] + swing[k // EVERY]
            lib.tep_set_walk(sim.kernel._handle, 4, cw[0])
            lib.tep_set_walk(sim.kernel._handle, 5, cw[1])
        move = next((v for v in job["moves"] if v[0] <= t < v[1]), None)  # [시작, 끝, 종류, 값]
        if move is not last_move:
            held, last_move = None, move
        if job["moves"]:
            on = move is not None and move[2] == "production"
            ctrl.setpoints = replace(ctrl.setpoints, production_rate=base_sp.production_rate * (move[3] if on else 1))
        a = ctrl.compute_action(m, time=t)[0]
        if move and move[2] != "production":
            a = a.copy()
            valve = PURGE if move[2] == "purge" else REACTOR_CW
            held = a[valve] if held is None else held  # 손대기 직전 값
            a[valve] = move[3] if move[2] == "purge" else held + move[3]
        if job["hold_h"]:
            if t >= hold_until and over >= ALARM_N:
                holds.append([round(t, 3), round(float(a[PURGE]), 2)])
                hold_until, over = t + job["hold_h"], 0
            if t < hold_until:
                a = a.copy()
                a[PURGE] = PURGE_HOLD
        a = np.clip(a, 0, 100)
        sent = a  # 기록에는 지령 a 가 남고, 굳은 밸브에는 sent 가 간다
        if stuck and t >= job["onset"]:
            frozen = {i: a[i] * f for i, f in stuck.items()} if frozen is None else frozen
            sent = a.copy()
            for i, v in frozen.items():
                sent[i] = v
        try:
            r = sim.advance(sent, control_interval=DT, disturbances=d_on if t >= job["onset"] else always)
        except RuntimeError as e:
            error = str(e)
            break
        m = r.measurements
        if meter and t >= job["onset"]:  # 제어기도 기록도 틀린 계기값을 본다
            m = m.copy()
            for i, f in meter.items():
                m[i] *= f
        end = r.shutdown_status["terminated"]
        if k % EVERY == EVERY - 1 or end:
            rows.append(np.r_[r.time, m, a, cw, r.additional_measurements[EXTRA_I], r.process_monitors[COST_I], r.state[ACTUAL_I]])
            # 2시간까지는 자리잡는 구간이라 경보로 세지 않는다
            over = over + 1 if t >= 2 and t >= hold_until and m[PRESSURE] > ALARM_P else 0
        if end:
            trip = [float(r.time), str(r.shutdown_status["message"])]
            break
    np.savez_compressed(out / f"{job['run_id']}.npz", data=np.array(rows, dtype=np.float32), cols=COLS)
    res = {"job": json.loads(json.dumps(job)), "trip": trip, "error": error, "holds": holds, "sec": round(time.perf_counter() - began, 1)}
    tmp = done.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    tmp.replace(done)
    return res


def job(run_id, unit=1, seed=1, idv=(), hours=48, **k):
    """기본값을 채운 실행 설정. 외란은 8시간에 켜고, from_start 에 적은 외란만 처음부터 켠다."""
    return {"run_id": run_id, "unit": unit, "unit_scale": 1.0, "seed": seed, "idv": dict(idv), "hours": hours, "onset": 8.0, "shift": {},
            "stick": 0, "hold_h": 0, "moves": [], "from_start": [], "swing": False, **k}
