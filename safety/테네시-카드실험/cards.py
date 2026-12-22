"""화면의 상황 카드를 화면 서버와 같은 코드(Session)로 돌린다. 도커 컨테이너 안 /work 에서 돌린다.

python cards.py seeds      대표 사고 카드를 시드 후보 두 벌로 돌려 about.json 의 16회 값과 맞는 시드를 찾는다
python cards.py use 7001 7002 7003 7004   찾은 시드를 적어 둔다. repro, late, wrong 이 이 시드로 돈다
python cards.py repro      찾은 시드로 1·4시간 감산 카드를 돌린다(재현)
python cards.py repro14    같은 1·4시간 감산 카드를 시드 1~4 로도 돌린다
python cards.py late       늦게 움직인 작업자 8·12시간
python cards.py wrong      잘못 만진 작업자 퍼지 20%, 둘 다, 10% 증산
python cards.py boundary   손대지 않음과 경보 4~8시간 뒤 감산 30%, 시드 20개
python cards.py longer     감산 4~7시간 가운데 16회를 72시간까지 (48시간 뒤에 멈추는지)
python cards.py peak       감산 6시간 80회를 48시간까지, 최고 압력을 잰다

화면의 서버(live/server.py), 조건(conditions.py), 예측(forecast.py, predict.py), 모델(model/)과 엔진(stage1/sim.py)은
저장소 파일을 고치지 않고 그대로 불러 쓴다. 화면에서 단추를 누르는 대신 Session.apply 를 부른다.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from conditions import PRESETS
from server import DT, LAST, Session
from sim import job as sim_job, simulate

OUT, OUT48, OUT72 = Path("/work/out"), Path("/work/out48"), Path("/work/out72")  # out48·out72 는 압력까지 남긴 운전
WORKERS = 8
UNITS = (1, 2, 3, 4)
SEED_SETS = {"1~4": (1, 2, 3, 4), "7001~7004": (7001, 7002, 7003, 7004)}  # 화면 기본 시드 1, 시작 단추 시드 7001

# 카드 선택 이름: (카드 이름, 옵션). None 은 대표 사고 카드만(아무것도 안 한 운전)
CHOICES = {
    "대표 사고(손대지 않음)": None,
    "늦게 1시간": ("late", {"hours": 1, "cut": 30}),
    "늦게 4시간": ("late", {"hours": 4, "cut": 30}),
    "늦게 8시간": ("late", {"hours": 8, "cut": 30}),
    "늦게 12시간": ("late", {"hours": 12, "cut": 30}),
    "잘못 퍼지 20%": ("wrong", {"action": "purge", "hours": 0}),
    "잘못 둘 다": ("wrong", {"action": "both", "hours": 0}),
    "잘못 10% 증산": ("wrong", {"action": "boost", "hours": 0}),
}
# 경계 좁히기: 카드 선택지는 1·4·8·12시간뿐이라(check_options 가 막음) 카드가 채우는 값과 같은 변수를 직접 넣는다
BOUNDARY_HOURS = (4, 5, 6, 7, 8)
for h in BOUNDARY_HOURS:
    CHOICES[f"감산 경보 {h}시간 뒤"] = {"production": 70, "production_when": "alarm", "production_hours": h, "production_for": None}
# 시드 20개: 카드 실험의 7001~7004 + 새 16개. 새 16개는 stage2 의 본 데이터·추가 묶음(1003~8817)과 겹치지 않게 40001~40016
SEEDS20 = (7001, 7002, 7003, 7004, *range(40001, 40017))


def run_one(job):
    """운전 하나. 화면에서 호기·시드를 고르고 카드를 켠 뒤 끝까지 돌린 것과 같다."""
    path = OUT / f"{job['name']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")) | {"skipped": True}
    start = time.time()
    row = {**job, "error": ""}
    try:
        s = Session()
        card = CHOICES[job["choice"]]
        base = {"unit": job["unit"], "seed": job["seed"]}
        if card is None:
            s.apply("load", {**PRESETS["대표 사고"], "values": {**PRESETS["대표 사고"]["values"], **base}})
        elif type(card) is dict:  # 대표 사고 + 감산 변수를 직접 넣음 (늦게 움직인 작업자 카드가 채우는 값과 같음)
            s.apply("load", {"values": {**PRESETS["대표 사고"]["values"], **card, **base}, "cards": [], "later": "production"})
        else:
            s.apply("load", {"values": base, "cards": [], "later": "production2"})
            s.apply("card", {"card": card[0], "on": True, "options": card[1]})  # 사고가 없으니 대표 사고 카드도 같이 켜진다
        assert s.active["accident_6"] == 1 and s.active["accident_2"] == 1, "대표 사고가 안 켜짐"
        while not s.ended:
            s.step()
        trial = s.trials[-1]
        f = s.forecast
        row |= {"controls": {k: v for k, v in s.active.items() if v is not None}, "verdict": trial["verdict"],
                "stopped": s.mine.stopped, "end_h": round(s.k * DT, 4), "pressure_alarm_at": s.mine.alarm_at, "cut_at": s.mine.cut_at,
                "model_alarm_at": f.alarm_at, "forecast_error": f.error, "reference_kind": s.reference_kind, "reference_stopped": s.reference.stopped,
                "horizon": f.horizon, "history": f.history,
                "points": [[p["time_h"], p["probability"], p["alarm"], p["ready"]] for p in f.points]}
    except Exception as error:  # 실패한 운전도 한 줄로 남겨 계획 = 끝남 + 실패를 맞춘다
        row["error"] = f"{type(error).__name__}: {error}"
    row["sec"] = round(time.time() - start, 1)
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def jobs(choices, seeds):
    return [{"name": f"{c}_u{u}_s{s}", "choice": c, "unit": u, "seed": s} for c in choices for u in UNITS for s in seeds]


def run_all(todo):
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"계획 {len(todo)}회", flush=True)
    failed = 0
    with Pool(WORKERS) as pool:
        for n, r in enumerate(pool.imap_unordered(run_one, todo), 1):
            failed += r["error"] != ""
            stop = r.get("stopped")
            text = f"{stop['hours']}h {stop['message']}" if stop else "정지 없음"
            print(f"{n}/{len(todo)} {r['name']} {text} | 판정 {r.get('verdict')} {r['error']} {r['sec']}초{' (저장본)' if r.get('skipped') else ''}", flush=True)
    print(f"끝: 계획 {len(todo)} = 끝남 {len(todo) - failed} + 실패 {failed}", flush=True)


def longer(job):
    """경계 실험과 같은 감산을 압력까지 남기며 hours 시간까지 돌린다(경계 실험의 JSON 에는 압력이 없다). sim.simulate 를 쓴다."""
    h, unit, seed, hours = job
    out = OUT72 if hours == 72 else OUT48
    saved = json.loads((OUT / f"감산 경보 {h}시간 뒤_u{unit}_s{seed}.json").read_text(encoding="utf-8"))
    name = f"{h}h_u{unit}_s{seed}"
    r = simulate(sim_job(name, unit, seed, idv={6: 1.0, 2: 1.0}, hours=hours, moves=[[saved["cut_at"], hours, "production", 0.7]]), out)
    with np.load(out / f"{name}.npz") as z:
        d, cols = z["data"], list(z["cols"])
    t, p, rate = (d[:, cols.index(c)] for c in ("time_h", "reactor_pressure", "stripper_underflow"))
    before = rate[(t > 6) & (t <= 8)].mean()  # 사고 전 2시간 평균 생산량
    parts = [f"{at}h 압력 {p[(t > at - 1) & (t <= at)].mean():.0f} 생산 {rate[(t > at - 1) & (t <= at)].mean() / before * 100:.0f}%" for at in (24, 36, 48, 60, 72) if at <= t[-1] + 0.01]
    text = f"{name} 정지 {r['trip']} | 48시간 저장본 정지 {saved['stopped'] and saved['stopped']['hours']} | 최고 압력 {p.max():.1f} ({t[p.argmax()]:.1f}h) | {' / '.join(parts)} {r['error']}"
    return {"text": text, "unit": unit, "stopped": r["trip"] is not None, "saved_stopped": saved["stopped"] is not None, "error": r["error"],
            "peak": float(p.max()), "peak_at": float(t[p.argmax()])}


def seeds_of():
    return tuple(json.loads((OUT / "seeds.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    what = sys.argv[1]
    assert LAST == round(48 / DT)
    if what == "seeds":
        run_all([j for seeds in SEED_SETS.values() for j in jobs(["대표 사고(손대지 않음)"], seeds)])
    elif what == "use":  # python cards.py use 1 2 3 4  : 맞은 시드를 적어 둔다
        (OUT / "seeds.json").write_text(json.dumps([int(x) for x in sys.argv[2:]]), encoding="utf-8")
    elif what == "repro":
        run_all(jobs(["늦게 1시간", "늦게 4시간"], seeds_of()))
    elif what == "repro14":  # 재현 값이 시드 벌에 따라 달라지는지 보려고 시드 1~4 로도 돌린다
        run_all(jobs(["늦게 1시간", "늦게 4시간"], SEED_SETS["1~4"]))
    elif what == "boundary":  # python cards.py boundary [시간...] : 손대지 않음 + 경보 뒤 4~8시간 감산, 시드 20개
        hours = [int(x) for x in sys.argv[2:]] or BOUNDARY_HOURS
        names = ([] if sys.argv[2:] else ["대표 사고(손대지 않음)"]) + [f"감산 경보 {h}시간 뒤" for h in hours]
        for name in names:
            print(f"== {name}", flush=True)
            run_all(jobs([name], SEEDS20))
    elif what == "longer":  # 감산 4·5·6·7시간 x 호기 1·4 x 시드 2개 = 16회를 72시간까지
        OUT72.mkdir(parents=True, exist_ok=True)
        with Pool(WORKERS) as pool:
            for r in pool.imap(longer, [(h, u, s, 72) for h in (4, 5, 6, 7) for u in (1, 4) for s in (7001, 40001)]):
                print(r["text"], flush=True)
    elif what == "peak":  # 감산 6시간 x 호기 4대 x 시드 20개 = 80회를 48시간까지, 최고 압력을 잰다
        OUT48.mkdir(parents=True, exist_ok=True)
        todo, done = [(6, u, s, 48) for u in UNITS for s in SEEDS20], []
        with Pool(WORKERS) as pool:
            for n, r in enumerate(pool.imap(longer, todo), 1):
                done.append(r)
                print(f"{n}/{len(todo)} {r['text']}", flush=True)
        for label, rows in [("전체", done)] + [(f"{u}호기", [r for r in done if r["unit"] == u]) for u in UNITS]:
            peak, at = [r["peak"] for r in rows], [r["peak_at"] for r in rows]
            print(f"{label} {len(rows)}회: 정지 {sum(r['stopped'] for r in rows)}, 저장본과 정지 여부 같음 {sum(r['stopped'] == r['saved_stopped'] for r in rows)}, 오류 {sum(r['error'] != '' for r in rows)} | "
                  f"최고 압력 최소 {min(peak):.1f} 중앙값 {np.median(peak):.1f} 최대 {max(peak):.1f} kPa | 그 시각 {min(at):.1f}~{max(at):.1f}h", flush=True)
    elif what == "late":
        run_all(jobs(["늦게 8시간", "늦게 12시간"], seeds_of()))
    elif what == "wrong":
        run_all(jobs(["잘못 퍼지 20%", "잘못 둘 다", "잘못 10% 증산"], seeds_of()))
    else:
        raise SystemExit("seeds, use, repro, repro14, late, wrong, boundary, longer, peak 중 하나")
