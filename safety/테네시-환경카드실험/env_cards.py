"""환경 카드 셋(한여름, 때가 낀 설비, 원료가 바뀐 공장)을 화면 서버와 같은 코드(Session)로 돌린다. 도커 컨테이너 안 /work/env 에서 돌린다.

python env_cards.py check     1호기·시드 7001 하나로 조건마다 한 번씩. 카드가 정말 들어갔는지 본다
python env_cards.py cards     카드만 켠 운전 (카드 없음도 견주려고 같이 돌린다)
python env_cards.py accident  카드 + 대표 사고, 손대지 않음
python env_cards.py cut       카드 + 대표 사고 + 압력 경보 4·6시간 뒤 감산 30% (카드 없음은 최고 압력을 견주려고 같이 돌린다)
python env_cards.py clock     원료가 바뀐 공장만: 카드 없는 운전이 감산한 것과 같은 시각에 감산 30%. 이 카드는 압력 경보가 사고보다 먼저 울려서
                              "경보 뒤 n시간"이 사고 전이 된다
python env_cards.py early     때가 낀 설비·4호기만: 경보 0·1·2·3시간 뒤 감산 30% (4시간 뒤 감산도 못 막아서)
python env_cards.py more      시드 16개 더: 때·한여름은 4호기(손대지 않음과 감산 때 일부), 원료는 1호기(손대지 않음과 같은 시각 감산)
python env_cards.py more13    시드 16개 더: 때·한여름 1~3호기, 손대지 않음과 6시간 뒤 감산
python env_cards.py valve     4호기, 대표 사고, 손대지 않음을 카드 없음·한여름·때마다 시드 20개. 응축기 냉각수 밸브와 압력을 36초마다 남겨 runs_valve/ 에 따로 둔다

화면의 서버, 조건, 예측, 모델과 엔진은 저장소 파일을 고치지 않고 불러 쓴다. 카드 값도 conditions.py 의 화면 기본값을 그대로 읽는다.
"""
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from conditions import CARDS, REPRESENTATIVE
from server import DT, RECORD, Session
from sim import ALARM_N, ALARM_P

OUT = Path(__file__).with_name("runs")
OUT_VALVE = Path(__file__).with_name("runs_valve")  # valve 묶음. runs/ 에 이름이 같은 운전이 있어 폴더를 나눈다
VALVE, VALVE_FULL = "separator_cooling_water_valve", 99.95  # 화면의 "응축기 냉각수 밸브"와 100%로 치는 값
BEFORE = Path(__file__).with_name("before.csv")  # 앞 카드 실험의 운전별_결과.csv. 카드 없는 대표 사고 운전의 감산 시각을 읽는다
WORKERS = 6
UNITS = (1, 2, 3, 4)
SEEDS = (7001, 7002, 7003, 7004)
SEEDS_MORE = tuple(range(40001, 40017))  # 앞 카드 실험의 경계 실험에서 쓴 것과 같은 16개
CARD = {"카드 없음": None, "한여름": "summer", "때가 낀 설비": "fouling", "원료가 바뀐 공장": "feed"}
ENV_CARDS = [name for name, card in CARD.items() if card]


def cut(hours):
    """늦게 움직인 작업자 카드가 채우는 값과 같다. 카드 선택지에 6시간이 없어 변수로 넣는다."""
    return {**REPRESENTATIVE, "production": 70, "production_when": "alarm", "production_hours": hours, "production_for": None}


SITUATION = {"사고 없음": {}, "대표 사고, 손대지 않음": REPRESENTATIVE, "대표 사고, 경보 4시간 뒤 감산": cut(4), "대표 사고, 경보 6시간 뒤 감산": cut(6)}
EARLY = {f"대표 사고, 경보 {h}시간 뒤 감산": cut(h) for h in (0, 1, 2, 3)}  # 때가 낀 설비·4호기에만 쓴다
SAME_TIME = {f"대표 사고, 카드 없을 때의 경보 {h}시간 뒤 시각에 감산": h for h in (4, 6)}
WATCH = ["reactor_cooling_water_valve", "separator_cooling_water_valve", "reactor_temperature", "separator_temperature"]  # 카드가 공장을 바꿨는지 볼 값


def situation_values(job):
    """상황이 채우는 변수. 같은 시각 감산은 같은 호기·시드의 카드 없는 운전이 실제로 감산한 시각을 읽어 쓴다."""
    if job["situation"] in SITUATION | EARLY:
        return (SITUATION | EARLY)[job["situation"]]
    want = [f"감산 경보 {SAME_TIME[job['situation']]}시간 뒤", str(job["unit"]), str(job["seed"])]
    with open(BEFORE, encoding="utf-8-sig", newline="") as f:
        at, = [float(r["감산시작_h"]) for r in csv.DictReader(f) if [r["카드 선택"], r["호기"], r["시드"]] == want]
    return {**REPRESENTATIVE, "production": 70, "production_when": "clock", "production_hours": at, "production_for": None}


def alarm_spans(t, p):
    """압력이 경보선 위에 5줄(3분) 넘게 이어진 구간들 [울린 시각, 내려온 시각]. 첫 구간의 시작은 서버의 압력 경보 시각과 같다."""
    spans, over = [], 0
    for ti, pi in zip(t, p):
        over = over + 1 if ti > 2 and pi > ALARM_P else 0
        if over == ALARM_N:
            spans.append([round(float(ti), 4), round(float(ti), 4)])
        elif over > ALARM_N:
            spans[-1][1] = round(float(ti), 4)
    return spans


def run_one(job):
    """운전 하나. 화면에서 호기·시드와 사고를 고르고 카드를 켠 뒤 끝까지 돌린 것과 같다."""
    path = (OUT_VALVE if job.get("trace") else OUT) / f"{job['name']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")) | {"skipped": True}
    start = time.time()
    row = {**job, "error": ""}
    try:
        s = Session()
        values = {**situation_values(job), "unit": job["unit"], "seed": job["seed"]}
        s.apply("load", {"values": values, "cards": [], "later": "production"})
        card = CARD[job["card"]]
        if card:
            s.apply("card", {"card": card, "on": True, "options": {v["name"]: v["default"] for v in CARDS[card]["options"]}})
        channels = {str(ch): round(v, 4) for ch, v in s.mine.channels.items()}
        while not s.ended:
            s.step()
        f, trial = s.forecast, s.trials[-1]
        rows = np.array(s.mine.rows)
        t, p, rate = (rows[:, RECORD.index(c)] for c in ("time_h", "reactor_pressure", "stripper_underflow"))
        cw = rows[:, [RECORD.index("reactor_cooling_water_inlet_temperature"), RECORD.index("condenser_cooling_water_inlet_temperature")]]
        before = (t > 2) & (t <= 8)  # 자리잡은 뒤부터 사고 전까지
        row |= {"controls": {k: v for k, v in s.active.items() if v is not None}, "channels": channels, "outside": s.outside,
                "verdict": trial["verdict"], "stopped": s.mine.stopped, "end_h": round(s.k * DT, 4),
                "pressure_alarm_at": s.mine.alarm_at, "cut_at": s.mine.cut_at, "alarm_spans": alarm_spans(t, p),
                "model_alarm_at": f.alarm_at, "forecast_error": f.error, "reference_kind": s.reference_kind, "reference_stopped": s.reference.stopped,
                "horizon": f.horizon, "points": [[x["time_h"], x["probability"], x["alarm"], x["ready"]] for x in f.points],
                "peak": float(p.max()), "peak_at": float(t[p.argmax()]), "pressure_before": float(p[before].mean()), "pressure_before_max": float(p[before].max()),
                "cw_mean": cw.mean(0).round(3).tolist(), "cw_min": cw.min(0).round(3).tolist(), "cw_max": cw.max(0).round(3).tolist(),
                "rate_before": float(rate[before].mean()), "before": {c: round(float(rows[before, RECORD.index(c)].mean()), 3) for c in WATCH},
                "max": {c: round(float(rows[t > 2, RECORD.index(c)].max()), 3) for c in WATCH}, "pressure": s.mine.history}  # pressure 는 0.1시간 간격
        valve = rows[:, RECORD.index(VALVE)]
        full = t[(t > 2) & (valve >= VALVE_FULL)]
        row["valve_full_at"] = round(float(full[0]), 4) if len(full) else None  # 응축기 냉각수 밸브가 처음 100%에 닿은 시각
        if job.get("trace"):
            row["trace"] = {"time_h": t.round(4).tolist(), "valve": valve.round(2).tolist(), "pressure": p.round(1).tolist()}  # 36초 간격
    except Exception as error:  # 실패한 운전도 한 줄로 남겨 계획 = 끝남 + 실패를 맞춘다
        row["error"] = f"{type(error).__name__}: {error}"
    row["sec"] = round(time.time() - start, 1)
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def jobs(cards, situations, units=UNITS, seeds=SEEDS):
    return [{"name": f"{c}_{x}_u{u}_s{s}", "card": c, "situation": x, "unit": u, "seed": s} for x in situations for c in cards for u in units for s in seeds]


def run_all(todo):
    OUT.mkdir(parents=True, exist_ok=True)
    OUT_VALVE.mkdir(exist_ok=True)
    print(f"계획 {len(todo)}회", flush=True)
    done = []
    with Pool(WORKERS) as pool:
        for n, r in enumerate(pool.imap_unordered(run_one, todo), 1):
            done.append(r)
            if r["error"]:
                print(f"{n}/{len(todo)} {r['name']} 실패 {r['error']}", flush=True)
                continue
            stop = f"정지 {r['stopped']['hours']}h {r['stopped']['message']}" if r["stopped"] else "정지 없음"
            print(f"{n}/{len(todo)} {r['name']} {stop} | 압력 경보 {r['pressure_alarm_at']} 감산 {r['cut_at']} 모델 경보 {r['model_alarm_at']} | "
                  f"최고 압력 {r['peak']:.1f} ({r['peak_at']:.1f}h) | 판정 {r['verdict']} {r['sec']}초{' (저장본)' if r.get('skipped') else ''}", flush=True)
    failed = sum(r["error"] != "" for r in done)
    print(f"끝: 계획 {len(todo)} = 끝남 {len(todo) - failed} + 실패 {failed}", flush=True)
    return done


def check():
    """카드가 들어갔는지: 조건 값, 엔진 채널, 냉각수 입구 온도, 카드 없는 운전과의 압력 차이"""
    done = {(r["card"], r["situation"]): r for r in run_all(jobs(CARD, SITUATION, units=(1,), seeds=(7001,)))}
    plain = done["카드 없음", "사고 없음"]
    for name in CARD:
        r = done[name, "사고 없음"]
        n = min(len(r["pressure"]), len(plain["pressure"]))
        diff = np.array(r["pressure"][:n]) - np.array(plain["pressure"][:n])
        extra = {k: v for k, v in r["controls"].items() if plain["controls"].get(k) != v}
        print(f"\n[{name}] 카드 없는 운전과 다른 변수 {extra}\n  엔진 채널(4·5 냉각수 ℃, 9·10 열전달 저하 비율) {r['channels']} | 냉각수 입구 평균 {r['cw_mean']} 최소 {r['cw_min']} 최대 {r['cw_max']}"
              f"\n  2~8h 압력 평균 {r['pressure_before']:.1f} | 압력 차이(같은 시각) 평균 {diff.mean():+.2f}, 최대 {np.abs(diff).max():.2f} kPa | 화면의 배우지 않은 조건: {r['outside']}"
              f"\n  2~8h 평균 {r['before']} (카드 없음과의 차이 {({k: round(v - plain['before'][k], 2) for k, v in r['before'].items()})})", flush=True)
        assert (name == "카드 없음") == (np.abs(diff).max() == 0), f"{name}: 카드가 압력을 바꾸지 않음"
        for situation in SITUATION:
            c = done[name, situation]["controls"]
            assert all(c[k] == v for k, v in extra.items()), f"{name}, {situation}: 카드 값이 빠짐"
            assert all(c.get(k) == v for k, v in SITUATION[situation].items()), f"{name}, {situation}: 사고·감산 값이 빠짐"
    print("\n카드 값과 사고 값이 네 상황에 모두 들어감")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        check()
    elif what == "cards":
        run_all(jobs(CARD, ["사고 없음"]))
    elif what == "accident":
        run_all(jobs(ENV_CARDS, ["대표 사고, 손대지 않음"]))
    elif what == "cut":
        run_all(jobs(CARD, ["대표 사고, 경보 4시간 뒤 감산", "대표 사고, 경보 6시간 뒤 감산"]))
    elif what == "clock":
        run_all(jobs(["원료가 바뀐 공장"], SAME_TIME))
    elif what == "early":
        run_all(jobs(["때가 낀 설비"], EARLY, units=(4,)))
    elif what == "more":
        hands_off = "대표 사고, 손대지 않음"
        run_all(jobs(["때가 낀 설비"], [hands_off, "대표 사고, 경보 1시간 뒤 감산", "대표 사고, 경보 2시간 뒤 감산"], units=(4,), seeds=SEEDS_MORE)
                + jobs(["한여름"], [hands_off, "대표 사고, 경보 6시간 뒤 감산"], units=(4,), seeds=SEEDS_MORE)
                + jobs(["원료가 바뀐 공장"], [hands_off, *SAME_TIME], units=(1,), seeds=SEEDS_MORE))  # 이 카드는 호기 4대가 거의 같은 운전이라 1호기만
    elif what == "more13":
        run_all(jobs(["한여름", "때가 낀 설비"], ["대표 사고, 손대지 않음", "대표 사고, 경보 6시간 뒤 감산"], units=(1, 2, 3), seeds=SEEDS_MORE))
    elif what == "valve":
        run_all([{**job, "trace": True} for job in jobs(["카드 없음", "한여름", "때가 낀 설비"], ["대표 사고, 손대지 않음"], units=(4,), seeds=SEEDS + SEEDS_MORE)])
    else:
        raise SystemExit("check, cards, accident, cut, clock, early, more, more13, valve 중 하나")
