"""대표 사고에 조건을 더해 감산 시한이 어떻게 바뀌는지 돌린다. 도커 컨테이너 안 /work/ext 에서 돌린다.

python extend.py check     조건마다 호기 1개·시드 1개. 넣은 값이 엔진까지 갔는지 본다
python extend.py both      상황 1: 한여름 + 때 12.5% 카드를 함께, 호기 1·3·4
python extend.py size      상황 2: 감산 10·20·40·50%. 카드 없음(1·4호기)과 때 12.5% + 4호기
python extend.py fouling   상황 3: 4호기, 때 2.5·5·7.5·10%
python extend.py again     앞 실험과 겹치는 조건을 생산량까지 남기며 다시 (감산 30%와 손대지 않음)
python extend.py more      시드 16개 더: 멈춤이 갈렸거나 시한이 바뀌는 경계의 조건 (MORE 목록). 상황 1의 4호기 경보 바로 감산도 여기서 돌린다
python extend.py more2     시드 16개 더: 상황 1의 3호기 2시간 뒤 감산. more 에서 4시간 뒤가 20회 중 1회 멈춰서 하나 더 이른 때를 늘렸다
python extend.py longer    감산 20%로 48시간까지 안 멈춘 운전을 72시간까지 (LONGER 목록)
python extend.py fastcheck 상황 4: 감산 30%를 24시간 대신 1·3·6시간 만에. 조건마다 1회, 목표가 정말 그 속도로 내려갔는지 본다
python extend.py fast      상황 4를 시드 4개로
python extend.py fastmore  상황 4의 경계(FASTMORE 목록)에 시드 16개 더

화면 서버의 Session 과 조건, 엔진은 저장소 파일을 고치지 않고 불러 쓴다. 압력 경보 구간과 밸브 이름은 앞 실험의 env_cards.py 것을 쓴다.
"""
import copy
import json
import sys
import time
from dataclasses import replace
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import server
from conditions import REPRESENTATIVE
from env_cards import VALVE, WATCH, alarm_spans
from server import DT, RECORD, Session
from sim import RickerMultiLoopController
from tep_studio.control.registry import RICKER_MODE1

OUT = Path(__file__).with_name("runs")
WORKERS = 6
SEEDS = (7001, 7002, 7003, 7004)
SEEDS_MORE = tuple(range(40001, 40017))  # 앞 실험에서 늘릴 때 쓴 것과 같은 16개
RAMP = 1.25  # 제어기가 생산 목표를 내리는 속도(기준 생산량의 %/h). 엔진 registry.py 의 production_sp_rate_limit = 하루 30%
SLOW = 24  # 원래 제어기가 30%를 내리는 데 걸리는 시간(h)
LEVELS = ("reactor_level", "separator_level", "stripper_level", "separator_underflow_valve", "stripper_underflow_valve", VALVE)  # 상황 4에서 0.1시간마다 남기는 것
POINT = round(0.1 / DT)  # 생산량과 목표를 남기는 간격(스텝). 압력 기록과 같은 0.1시간


def controller_of(ramp):
    """생산 목표가 내려가는 속도 제한만 바꾼 제어기. 30%를 ramp 시간 만에 내린다. 앞 실험(테네시-DE감산/experiment.py 의 fast_controller)과 같은 방식이다"""
    n = RICKER_MODE1.nominal
    n = replace(n, production_sp_rate_limit=n.production_sp_rate_limit * SLOW / ramp)
    return partial(RickerMultiLoopController, registry=replace(RICKER_MODE1, nominal=n))


def job(unit, seed, summer=False, fouling=0, cut=0, after=None, hours=48, ramp=SLOW):
    """운전 하나의 조건. fouling 은 때 카드의 응축기 값(%), cut 은 감산 크기(%), after 는 압력 경보 뒤 몇 시간에 줄이나, ramp 는 30%를 내리는 데 걸리는 시간"""
    card = " + ".join([*(["한여름"] if summer else []), *([f"때 {fouling:g}%"] if fouling else [])]) or "카드 없음"
    act = f"경보 {after}시간 뒤 감산 {cut}%{'' if ramp == SLOW else f' {ramp}시간 만에'}" if cut else "손대지 않음"
    return {"name": f"{card}_{act}_u{unit}_s{seed}{'' if hours == 48 else f'_{hours}h'}", "card": card, "act": act, "unit": unit, "seed": seed,
            "summer": summer, "fouling": fouling, "cut": cut, "after": after, "hours": hours, "ramp": ramp}


def many(units, seeds, conditions):
    return [job(u, s, **c) for c in conditions for u in units for s in seeds]


def cuts(size, hours, **card):
    return [{**card, "cut": size, "after": h} for h in hours]


BOTH = [{"summer": True, "fouling": 12.5}, *cuts(30, (1, 2, 4, 6), summer=True, fouling=12.5)]
SIZE_PLAIN = [c for size, hours in ((40, (7, 8)), (50, (7, 8)), (10, (1, 4, 6)), (20, (1, 4, 6))) for c in cuts(size, hours)]
SIZE_FOULED = [c for size in (40, 50) for c in cuts(size, (2, 3, 4), fouling=12.5)]
FOULING = [c for level in (2.5, 5, 7.5, 10) for c in ({"fouling": level}, *cuts(30, (1, 2, 4, 6), fouling=level))]
AGAIN = [((1, 4), [{}, *cuts(30, (1, 4, 6, 7, 8))]), ((4,), [{"fouling": 12.5}, *cuts(30, (2, 3, 4), fouling=12.5)])]
HOT, NOW = {"summer": True, "fouling": 12.5}, cuts(30, (0,), summer=True, fouling=12.5)  # NOW: 4호기는 1시간 뒤 감산도 못 막아서 경보가 울리자마자 줄여 본다
# 시드 4개 결과를 보고 고른 경계. (호기들, 시드들, 조건들)
MORE = [((4,), SEEDS + SEEDS_MORE, NOW),
        ((4,), SEEDS_MORE, [HOT, *cuts(30, (1,), **HOT)]), ((3,), SEEDS_MORE, [HOT, *cuts(30, (4, 6), **HOT)]), ((1,), SEEDS_MORE, [HOT, *cuts(30, (6,), **HOT)]),
        ((4,), SEEDS_MORE, [*cuts(10, (1,)), *cuts(20, (6,)), *cuts(40, (2,), fouling=12.5)]),
        ((4,), SEEDS_MORE, [*cuts(30, (6,), fouling=5), *cuts(30, (4, 6), fouling=7.5), *cuts(30, (2, 4), fouling=10)])]
MORE2 = [((3,), SEEDS_MORE, cuts(30, (2,), **HOT))]
RAMPS = (1, 3, 6)
FAST = [((1, 4), [{**c, "ramp": r} for r in RAMPS for c in cuts(30, (7, 8, 10))]), ((4,), [{**c, "ramp": r} for r in RAMPS for c in cuts(30, (2, 3, 4), fouling=12.5)]),
        ((4,), [{**c, "ramp": r} for r in RAMPS for c in cuts(30, (0, 1, 2), **HOT)])]
SLOW10 = [((1, 4), cuts(30, (10,)))]  # 원래 속도의 10시간 뒤는 앞 실험에 없어서 견주려고 돌린다
# 속도마다 시드 4개에서 막은 가장 늦은 때와, 결과가 갈린 칸(때 카드, 4시간 뒤, 6시간 만에). 모두 4호기.
# 한여름 + 때, 2시간 뒤, 1시간 만에는 압력도 액위도 정지선에서 가장 멀어서 뺐다(새 운전을 300회 아래로 맞추려고)
FASTMORE = [((4,), SEEDS_MORE, [{**c, "ramp": r} for r, c in ((1, cuts(30, (10,))[0]), (3, cuts(30, (10,))[0]), (6, cuts(30, (10,))[0]), *((r, cuts(30, (h,), fouling=12.5)[0]) for r, h in ((1, 4), (3, 4), (6, 4), (6, 3))),
                                                          *((r, cuts(30, (2,), **HOT)[0]) for r in (3, 6)))])]
LONGER = [((1, 4), (7001, 40001), cuts(20, (1, 6)))]  # 감산 20% 는 48시간까지 안 멈췄으니 그 뒤에 멈추는지 본다


def assert_applied(r):
    """넣은 조건이 엔진 채널, 제어기 목표, 감산 시각까지 갔는지. 다르면 AssertionError"""
    u, c = r["unit"], r["controls"]
    warm = 3 * (u == 3) + 3 * r["summer"]
    want = {"4": 35 + warm, "5": 40 + warm, "9": 0.5 * (u == 2), "10": 0.5 * (u == 4) + r["fouling"] / 25}
    assert all(abs(r["channels"][ch] - v) < 1e-3 for ch, v in want.items()), f"엔진 채널 {r['channels']} != {want}"
    assert c["cooling_swing"] == r["summer"] and all(c[k] == v for k, v in REPRESENTATIVE.items()), "하루 흔들림이나 사고 값이 다름"
    assert c["production"] == 100 - r["cut"] and c["production2"] == 100, "감산 크기가 다름"
    if not r["cut"]:
        assert r["cut_at"] is None, "감산하지 않아야 하는데 감산함"
    elif r["cut_at"] is None:
        assert r["stopped"] and r["end_h"] and r["stopped"]["hours"] <= r["pressure_alarm_at"] + r["after"] + DT, "멈추지 않았는데 감산이 안 들어감"
    else:
        assert abs(r["cut_at"] - r["pressure_alarm_at"] - r["after"]) < 2 * DT, "감산 시각이 다름"
        rate = RAMP * SLOW / r.get("ramp", SLOW)  # 상황 1~3의 저장본에는 ramp 가 없다. 모두 원래 속도다
        for i, got in enumerate(r["target"][20:], 21):  # 끝값은 어느 속도든 같아지니 2시간부터 0.1시간마다 모두 본다
            expect = max(100 - r["cut"], 100 - rate * max(0, i * 0.1 - r["cut_at"]))
            assert abs(got - expect) < 0.2, f"{i * 0.1:.1f}시간에 제어기의 생산 목표 {got} != {expect:.2f}"


def run_one(job):
    """운전 하나. 화면에서 호기·시드와 사고를 고르고 카드를 켠 뒤 끝까지 돌린 것과 같다."""
    path = OUT / f"{job['name']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")) | {"skipped": True}
    start = time.time()
    row = {**job, "error": ""}
    try:
        assert job["hours"] == 48 or not job["summer"], "하루 흔들림은 48시간치만 있다"
        server.LAST = round(job["hours"] / DT)
        server.RickerMultiLoopController = RickerMultiLoopController if job["ramp"] == SLOW else controller_of(job["ramp"])  # 저장소 파일은 그대로 두고 Session 이 쓰는 제어기만 바꿔 끼운다
        values = {**REPRESENTATIVE, "unit": job["unit"], "seed": job["seed"]}
        if job["cut"]:
            values |= {"production": 100 - job["cut"], "production_when": "alarm", "production_hours": job["after"], "production_for": None}
        s = Session()
        s.apply("load", {"values": values, "cards": [], "later": "production"})
        if job["summer"]:
            s.apply("card", {"card": "summer", "on": True, "options": {"rise": 3}})
        if job["fouling"]:
            s.apply("card", {"card": "fouling", "on": True, "options": {"reactor": 0, "condenser": job["fouling"]}})
        full, target = s.mine.normal.production_rate, []
        channels = {str(ch): round(v, 4) for ch, v in s.mine.channels.items()}
        while not s.ended:
            s.step()
            if s.k % POINT == 0 and not s.mine.stopped:
                target.append(round(s.mine.controller._ramped_production / full * 100, 3))  # 제어기가 지금 쫓는 생산 목표
        rows = np.array(s.mine.rows)
        t, p, rate, valve = (rows[:, RECORD.index(c)] for c in ("time_h", "reactor_pressure", "stripper_underflow", VALVE))
        before = (t > 2) & (t <= 8)  # 자리잡은 뒤부터 사고 전까지
        usual = rate[before].mean()
        n = len(rate) // 10
        row |= {"controls": {k: v for k, v in s.active.items() if v is not None}, "channels": channels, "stopped": s.mine.stopped, "end_h": round(s.k * DT, 4),
                "pressure_alarm_at": s.mine.alarm_at, "cut_at": s.mine.cut_at, "alarm_spans": alarm_spans(t, p), "model_alarm_at": s.forecast.alarm_at,
                "verdict": s.trials[-1]["verdict"], "reference_kind": s.reference_kind, "reference_stopped": s.reference.stopped,
                "peak": float(p.max()), "peak_at": float(t[p.argmax()]), "valve_max": float(valve[t > 2].max()),
                "cw_mean": rows[:, [RECORD.index("reactor_cooling_water_inlet_temperature"), RECORD.index("condenser_cooling_water_inlet_temperature")]].mean(0).round(3).tolist(),
                "before": {c: round(float(rows[before, RECORD.index(c)].mean()), 3) for c in WATCH}, "rate_before": float(usual),
                "pressure": s.mine.history, "target": target,  # 0.1시간 간격
                "production": (rate[:n * 10].reshape(n, 10).mean(1) / usual * 100).round(3).tolist()}  # 6분 평균 생산량, 사고 전 평균 = 100
        if job["ramp"] != SLOW:
            row["levels"] = {c: rows[::5, RECORD.index(c)].round(3).tolist() for c in LEVELS}  # 기록 36초마다 -> 0.05시간마다
        assert_applied(row)
    except Exception as error:  # 실패한 운전도 한 줄로 남겨 계획 = 끝남 + 실패를 맞춘다
        row["error"] = f"{type(error).__name__}: {error}"
    row["sec"] = round(time.time() - start, 1)
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def run_all(todo):
    OUT.mkdir(parents=True, exist_ok=True)
    assert len({j["name"] for j in todo}) == len(todo)
    print(f"계획 {len(todo)}회", flush=True)
    done = []
    with Pool(WORKERS) as pool:
        for n, r in enumerate(pool.imap_unordered(run_one, todo), 1):
            done.append(r)
            if r["error"]:
                print(f"{n}/{len(todo)} {r['name']} 실패 {r['error']}", flush=True)
                continue
            stop = f"정지 {r['stopped']['hours']}h {r['stopped']['message']}" if r["stopped"] else "정지 없음"
            print(f"{n}/{len(todo)} {r['name']} {stop} | 압력 경보 {r['pressure_alarm_at']:.2f} 감산 {r['cut_at']} | 최고 압력 {r['peak']:.1f} ({r['peak_at']:.1f}h) | "
                  f"응축기 밸브 최대 {r['valve_max']:.1f} | 끝 생산량 {r['production'][-1]:.0f}% 목표 {r['target'][-1]:.1f}% {r['sec']}초{' (저장본)' if r.get('skipped') else ''}", flush=True)
    failed = sum(r["error"] != "" for r in done)
    print(f"끝: 계획 {len(todo)} = 끝남 {len(todo) - failed} + 실패 {failed} | 새로 돌림 {sum(not r.get('skipped') for r in done)}, 저장본 {sum(bool(r.get('skipped')) for r in done)}", flush=True)
    return done


def check():
    done = run_all(many((4,), (7001,), [*BOTH, *SIZE_FOULED, *FOULING]) + many((1,), (7001,), SIZE_PLAIN))
    for r in done:
        assert not r["error"], r["name"]
        print(f"{r['name']}: 채널 {r['channels']} | 냉각수 입구 평균 {r['cw_mean']} 흔들림 {r['controls']['cooling_swing']} | 목표 {r['controls']['production']}% | "
              f"2~8h 응축기 밸브 {r['before'][VALVE]:.1f}% | 압력 경보 {r['pressure_alarm_at']:.3f} 감산 {r['cut_at']}")
    for key, value in (("fouling", 0), ("summer", not done[0]["summer"]), ("cut", 15), ("after", 5)):  # 검사가 정말 걸러 내는지 틀린 값을 하나씩 넣어 본다
        wrong = next(copy.deepcopy(r) for r in done if r["fouling"] and r["cut_at"])
        wrong[key] = value if key != "summer" else not wrong["summer"]
        try:
            assert_applied(wrong)
        except AssertionError as error:
            print(f"일부러 {key} 를 틀리게 넣음 -> 걸림: {error}")
        else:
            raise SystemExit(f"{key} 를 틀리게 넣었는데 검사가 못 걸렀다")
    print(f"조건 {len(done)}가지에 모두 값이 들어감")


def fastcheck():
    done = run_all([j for units, conditions in FAST for j in many(units[-1:], SEEDS[:1], conditions)])
    for r in done:
        assert not r["error"], r["name"]
        at = {h: round(r["cut_at"] + h, 1) for h in (0.5, 1, 3, 6)}
        print(f"{r['name']}: 감산 {r['cut_at']:.2f}h | 목표(%) " + ", ".join(f"{h}h 뒤 {r['target'][round(t * 10) - 1]:.1f}" for h, t in at.items() if round(t * 10) <= len(r["target"])))
    wrong = next(copy.deepcopy(r) for r in done if not r["stopped"] and r["ramp"] == 1)
    for ramp in (3, SLOW):  # 속도 검사가 정말 걸러 내는지 틀린 값을 넣어 본다
        try:
            assert_applied(wrong | {"ramp": ramp})
        except AssertionError as error:
            print(f"1시간 만에 줄인 운전을 {ramp}시간이라고 적음 -> 걸림: {error}")
        else:
            raise SystemExit("속도를 틀리게 적었는데 검사가 못 걸렀다")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        check()
    elif what == "both":
        run_all(many((1, 3, 4), SEEDS, BOTH))
    elif what == "size":
        run_all(many((1, 4), SEEDS, SIZE_PLAIN) + many((4,), SEEDS, SIZE_FOULED))
    elif what == "fouling":
        run_all(many((4,), SEEDS, FOULING))
    elif what == "again":
        run_all([j for units, conditions in AGAIN for j in many(units, SEEDS, conditions)])
    elif what in ("more", "more2"):
        run_all([j for units, seeds, conditions in (MORE if what == "more" else MORE2) for j in many(units, seeds, conditions)])
    elif what == "longer":
        run_all([j for units, seeds, conditions in LONGER for j in many(units, seeds, [{**c, "hours": 72} for c in conditions])])
    elif what == "fastcheck":
        fastcheck()
    elif what == "fast":
        run_all([j for units, conditions in FAST + SLOW10 for j in many(units, SEEDS, conditions)])
    elif what == "fastmore":
        run_all([j for units, seeds, conditions in FASTMORE for j in many(units, seeds, conditions)])
    else:
        raise SystemExit("check, both, size, fouling, again, more, more2, longer, fastcheck, fast, fastmore 중 하나")
