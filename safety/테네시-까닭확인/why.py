"""앞 실험에서 "까닭은 재지 않았다"고 남긴 세 물음을 위해, 같은 운전을 모든 기록을 남기며 다시 돌린다. 도커 컨테이너 안 /work/why 에서 돌린다.

python why.py same     앞 실험의 저장본이 있는 운전을 다시 돌린다 (물음 2 전부와 물음 3의 20회). 정지 시각을 저장본과 견준다
python why.py b        물음 1: B 조성 변화의 크기만 바꾼 운전. 손대지 않음
python why.py bcut     물음 1: 위에서 잰 정지 시각의 2·3·4시간 전에 감산 30%, 그리고 일찍 5·10%만 감산
python why.py split    물음 1: B 조성 변화 1에서 늘어난 B 와 줄어든 A 를 하나씩 되돌린다
python why.py parts    물음 2: 때 카드 + 4호기에 한여름 카드를 셋으로 쪼개 하나씩만 더한다
python why.py level    물음 2: 스트리퍼 액위로 멈춘 운전에서 제어기 값 하나만 바꾼다
python why.py feed     물음 3: 원료 조성 기록에서 A만, B만 그대로 되풀이하고 나머지는 평소 값에 묶는다
python why.py half     물음 3: A 의 흔들림을 사고 전 몫과 사고 뒤 몫으로 나눠 되풀이한다

화면 서버의 Plant(server.py)와 엔진은 저장소 파일을 고치지 않고 불러 쓴다. Session 은 비교 운전과 모델 예측도 같이 돌리므로 여기서는 Plant 만 돌린다.
"""
import json
import sys
import time
from dataclasses import replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import server
from conditions import DEFAULTS, REPRESENTATIVE
from server import DT, EVERY, RECORD, Plant, lib
from sim import RickerMultiLoopController
from tep_studio import TEP_SCHEMA
from tep_studio.control.registry import RICKER_MODE1

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs"
WORKERS = 6
S4 = (7001, 7002, 7003, 7004)
S20 = (*S4, *range(40001, 40017))
SLOW = 24  # 원래 제어기가 생산 목표를 30% 내리는 데 걸리는 시간(h)
SUMMER = {"reactor_cw_rise": 3, "condenser_cw_rise": 3, "cooling_swing": True}  # 한여름 카드가 채우는 값
FOULING = {"reactor_fouling": 0, "condenser_fouling": 12.5}  # 때 카드가 채우는 값
A_B_SHIFT = 0.00243719  # B 조성 변화 1이 A+C 원료의 A 몫에서 빼는 값(엔진 temexd_mod.c 2456줄)
RATIOS = ("r1", "r4", "r5", "r6", "r7")
INSIDE = ["fp", *RATIOS, "separator_temperature_sp", "production_target", "stream4_A", "stream4_B"]
STATES = [v.name for v in TEP_SCHEMA.states][:36]  # 탱크마다 성분이 얼마나 들어 있나(38번부터는 밸브라 뺐다)
COLS = [*RECORD, *INSIDE, *STATES]


def controller_of(ramp, tweak):
    """앞 실험(extend.py)의 controller_of 처럼 생산 목표가 내려가는 속도 제한을 바꾼다. tweak 는 [제어 고리, 값 이름, 값] 하나만 더 바꾼다"""
    n = RICKER_MODE1.nominal
    registry = replace(RICKER_MODE1, nominal=replace(n, production_sp_rate_limit=n.production_sp_rate_limit * SLOW / ramp))
    if tweak:
        loop, name, value = tweak
        registry = replace(registry, **{loop: replace(getattr(registry, loop), **{name: value})})
    return partial(RickerMultiLoopController, registry=registry)


def cut(size, hours, when="alarm"):
    return {"production": 100 - size, "production_when": when, "production_hours": hours, "production_for": None}


def job(name, unit, seed, hours=48, ramp=SLOW, replay=None, tweak=None, keep=None, b=1, **values):
    return {"name": f"{name}_u{unit}_s{seed}", "label": name, "unit": unit, "seed": seed, "hours": hours, "ramp": ramp, "replay": replay, "tweak": tweak, "keep": keep,
            "values": {**REPRESENTATIVE, "accident_2": b, **values}}


def run_one(j):
    done = OUT / f"{j['name']}.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8")) | {"skipped": True}
    start = time.time()
    row = {**j, "error": ""}
    try:
        server.RickerMultiLoopController = RickerMultiLoopController if j["ramp"] == SLOW and not j["tweak"] else controller_of(j["ramp"], j["tweak"])
        c = {**DEFAULTS, **j["values"], "unit": j["unit"], "seed": j["seed"]}
        assert set(j["values"]) <= set(DEFAULTS), "없는 변수 이름"
        p = Plant(c)
        inside = {}
        act, advance = p.controller.compute_action, p.sim.advance

        def compute_action(m, *, time):  # 제어기와 엔진이 낸 값을 옮겨 적기만 하고 바꾸지 않는다
            a, inside["d"] = act(m, time=time)
            return a, inside["d"]

        def step(*a, **k):
            inside["r"] = advance(*a, **k)
            return inside["r"]
        p.controller.compute_action, p.sim.advance = compute_action, step
        path = None
        if j["replay"]:
            with np.load(OUT / f"원료_손대지 않음_u{j['unit']}_s{j['seed']}.npz") as z:
                src, cols = z["data"], list(z["cols"])
            t, a, b = (src[:, cols.index(x)] for x in ("time_h", "stream4_A", "stream4_B"))
            path = {0: a + A_B_SHIFT * c["accident_2"] * (t > 8 + 1e-6) if "A" in j["replay"] else np.full(len(t), 0.485),
                    1: b - 0.005 * c["accident_2"] * (t > 8 + 1e-6) if "B" in j["replay"] else np.full(len(t), 0.005)}
            for part, side in (("사고 전", t > 8 + 1e-6), ("사고 뒤", t <= 8 + 1e-6)):
                if part in j["replay"]:
                    path[0] = np.where(side, 0.485, path[0])
        if j["keep"]:  # B 조성 변화는 A+C 원료의 B 를 늘리면서 A 도 조금 줄인다. 그중 하나를 평소 값으로 되돌린다
            on = np.arange(round(j["hours"] / DT / EVERY)) * DT * EVERY >= 8 - 1e-9
            path = {0: 0.485 + A_B_SHIFT * on} if j["keep"] == "A" else {1: 0.005 - 0.005 * on}
        rows, n = [], 0
        for k in range(round(j["hours"] / DT)):
            if path is not None and k % EVERY == 0:
                for ch, v in path.items():  # 기록이 끝난 뒤(원래 운전이 멈춘 뒤)에는 마지막 값을 쓴다
                    lib.tep_set_walk(p.sim.kernel._handle, ch, float(v[min(k // EVERY, len(v) - 1)]))
            p.step(k)
            if len(p.rows) > n:
                n = len(p.rows)
                d, r = inside["d"], inside["r"]
                rows.append([*p.rows[-1], d.fp, *(d.ratios[x] for x in RATIOS), d.setpoints["separator_temperature"], p.controller._ramped_production,
                             r.disturbance_monitors[0] / 100, r.disturbance_monitors[1] / 100, *r.state[:36]])
            if p.stopped:
                break
        data = np.array(rows, dtype=np.float32)
        assert data.shape[1] == len(COLS)
        np.savez_compressed(OUT / f"{j['name']}.npz", data=data, cols=COLS)
        pr = data[:, COLS.index("reactor_pressure")]
        row |= {"stopped": p.stopped, "end_h": round((k + 1) * DT, 4), "alarm_at": p.alarm_at, "cut_at": p.cut_at, "peak": float(pr.max()), "peak_at": float(data[pr.argmax(), 0]),
                "channels": {str(ch): round(v, 4) for ch, v in p.channels.items()}}
        assert j["values"].get("production", 100) == 100 or p.cut_at is not None or p.stopped, "감산이 안 들어감"
    except Exception as error:  # 실패한 운전도 한 줄로 남겨 계획 = 끝남 + 실패를 맞춘다
        row["error"] = f"{type(error).__name__}: {error}"
    row["sec"] = round(time.time() - start, 1)
    done.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def run_all(todo):
    OUT.mkdir(parents=True, exist_ok=True)
    assert len({j["name"] for j in todo}) == len(todo)
    saved = json.loads((HERE / "saved.json").read_text(encoding="utf-8"))
    print(f"계획 {len(todo)}회", flush=True)
    done, same, differ = [], 0, []
    with Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, todo), 1):
            done.append(r)
            if r["error"]:
                print(f"{i}/{len(todo)} {r['name']} 실패 {r['error']}", flush=True)
                continue
            stop = [r["stopped"]["hours"], r["stopped"]["message"]] if r["stopped"] else None
            note = ""
            if r["name"] in saved:
                ok = saved[r["name"]] == stop
                same += ok
                note = " | 저장본과 같음" if ok else f" | 저장본과 다름 {saved[r['name']]}"
                if not ok:
                    differ.append(r["name"])
            print(f"{i}/{len(todo)} {r['name']} 정지 {stop} 압력 경보 {r['alarm_at'] and round(r['alarm_at'], 2)} 감산 {r['cut_at']} 최고 압력 {r['peak']:.1f} ({r['peak_at']:.1f}h) {r['sec']}초{note}", flush=True)
    failed = sum(r["error"] != "" for r in done)
    print(f"끝: 계획 {len(todo)} = 끝남 {len(todo) - failed} + 실패 {failed} | 새로 돌림 {sum(not r.get('skipped') for r in done)} | 저장본과 견줌 {same + len(differ)}회 가운데 같음 {same}, 다름 {len(differ)} {differ}", flush=True)
    return done


def same_jobs():
    J = [job(f"{name}_손대지 않음", u, s, **v) for u in (3, 4) for s in S4 for name, v in (("카드 없음", {}), ("한여름", SUMMER), ("때", FOULING), ("두 장", SUMMER | FOULING))]
    J += [job("두 장_경보 1시간 뒤 감산", 4, s, **SUMMER, **FOULING, **cut(30, 1)) for s in (40004, 40005, 40001, 40011, 7003)]  # 앞의 둘이 액위로 멈춘 것
    J += [job("두 장_경보 바로 감산", 4, s, **SUMMER, **FOULING, **cut(30, 0)) for s in (40004, 40005)]  # 같은 시드에서 안 멈춘 것
    J += [job("때_경보 4시간 뒤 감산 6시간 만에", 4, s, ramp=6, **FOULING, **cut(30, 4)) for s in (40004, 40006, 7001, 40003, 40009, 7004)]  # 앞의 셋이 액위로 멈춘 것
    J += [job("때_경보 4시간 뒤 감산 1시간 만에", 4, s, ramp=1, **FOULING, **cut(30, 4)) for s in (40004, 40003)]
    J += [job("때_경보 4시간 뒤 감산", 4, s, **FOULING, **cut(30, 4)) for s in (7001, 7003)]
    J += [job("원료_손대지 않음", 1, s, accident_8=1, accident_8_at=0) for s in S20]
    return J


def b_jobs():
    return [job(f"B {b:g}_손대지 않음", u, s, b=b, hours=60 if u == 1 else 48) for u in (4, 1) for b in (0.25, 0.5) for s in S4]


def stop_of(name):
    r = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
    return r["stopped"]["hours"]


def bcut_jobs():
    """손대지 않은 같은 시드의 정지 시각에서 left 시간을 뺀 때에 감산 30%"""
    J = []
    for u, b, lefts, hours in ((4, 0.25, (2, 3, 4), 48), (4, 0.5, (2, 3, 4), 48), (4, 1, (2, 3, 4), 48), (1, 0.25, (3,), 72), (1, 0.5, (3,), 72)):
        for left in lefts:
            for s in S4:
                base = stop_of(f"{'카드 없음' if b == 1 else f'B {b:g}'}_손대지 않음_u{u}_s{s}")
                J.append(job(f"B {b:g}_정지 {left}시간 전 감산", u, s, b=b, hours=hours, **cut(30, round(base - left, 4), "clock")) | {"left": left, "base_stop": base})
    return J + [job(f"B {b:g}_경보 1시간 뒤 감산 {size}%", 4, s, b=b, hours=72, **cut(size, 1)) for b in (0.25, 0.5) for size in (5, 10) for s in S4[:2]]


def parts_jobs():
    parts = {"응축기 물 +3": {"condenser_cw_rise": 3}, "반응기 물 +3": {"reactor_cw_rise": 3}, "하루 흔들림": {"cooling_swing": True}}
    return [job(f"때 + {name}_손대지 않음", 4, s, **FOULING, **v) for name, v in parts.items() for s in S4]


def split_jobs():
    return [job(f"B 1에서 {x}는 평소대로_손대지 않음", 4, s, keep=x) for x in ("A", "B") for s in S4]


def level_jobs():
    """스트리퍼 액위로 멈춘 5회에서 제어기 값 하나만 바꾼다. 60도는 카드 없는 운전의 목표 온도가 내려간 가장 낮은 값(65.1~65.8도)보다 아래라 평소에는 닿지 않는다"""
    tweaks = {"분리기 온도 목표 바닥 60도": ["reactor_level", "lo", 60.0], "스트리퍼 액위 제어 5배": ["stripper_level", "kc", -1e-3]}
    return [j for name, tweak in tweaks.items() for j in (
        *(job(f"두 장_경보 1시간 뒤 감산_{name}", 4, s, tweak=tweak, **SUMMER, **FOULING, **cut(30, 1)) for s in (40004, 40005)),
        *(job(f"때_경보 4시간 뒤 감산 6시간 만에_{name}", 4, s, ramp=6, tweak=tweak, **FOULING, **cut(30, 4)) for s in (40004, 40006, 7001)))]


def feed_jobs():
    """많이 빨라진 5개와 늦어진 5개 시드. 원래 운전의 원료 A·B 기록을 되풀이한다"""
    stop = {s: stop_of(f"원료_손대지 않음_u1_s{s}") for s in S20}
    order = sorted(stop, key=stop.get)
    picked = order[:5] + order[-5:]
    print("고른 시드(빠른 5, 늦은 5):", picked, flush=True)
    return [job(f"원료 {x}만 되풀이", 1, s, replay=x) for x in ("A", "B") for s in picked] + [job("원료 AB 되풀이", 1, s, replay="AB") for s in (picked[0], picked[-1])]


def half_jobs():
    """A 의 흔들림을 사고 전(8시간까지)만, 사고 뒤만 되풀이한다. 가장 빠른 2개와 가장 늦은 3개 시드"""
    stop = {s: stop_of(f"원료_손대지 않음_u1_s{s}") for s in S20}
    order = sorted(stop, key=stop.get)
    return [job(f"원료 A를 {part}만 되풀이", 1, s, replay=f"A {part}") for part in ("사고 전", "사고 뒤") for s in order[:2] + order[-3:]]


JOBS = {"same": same_jobs, "b": b_jobs, "bcut": bcut_jobs, "split": split_jobs, "parts": parts_jobs, "level": level_jobs, "feed": feed_jobs, "half": half_jobs}

if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] in JOBS:
        run_all(JOBS[sys.argv[1]]())
    else:
        raise SystemExit(__doc__)
