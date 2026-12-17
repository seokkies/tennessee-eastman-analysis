"""실행 결과로 기록표, 설비 특성표 4장, 원인 흔적 표를 만든다. 사용법: python tables.py <run.py 출력 폴더> <표 폴더>"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from tep_studio import TEP_SCHEMA

from sim import ALARM_N, ALARM_P, BASE, DT, EVERY, UNITS, channels

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
UNIT_OF = {v.name: v.unit for v in (*TEP_SCHEMA.measurements, *TEP_SCHEMA.manipulated_variables)}
VALVES = [v.name for v in TEP_SCHEMA.manipulated_variables]
P, T, RCW, CCW, PURGE = "reactor_pressure", "reactor_temperature", "reactor_cooling_water_valve", "separator_cooling_water_valve", "purge_valve"
LIMIT_VARS = [P, T, "separator_level", "stripper_level", "stripper_underflow", PURGE, RCW, CCW]
KO = {P: "반응기 압력", T: "반응기 온도", "reactor_level": "반응기 액위", "separator_level": "분리기 액위", "stripper_level": "스트리퍼 액위",
      "separator_temperature": "분리기 온도", "stripper_underflow": "생산량", PURGE: "퍼지 밸브", RCW: "반응기 냉각수 밸브", CCW: "응축기 냉각수 밸브",
      "feed_A_flow": "A 원료 유량", "feed_D_flow": "D 원료 유량", "feed_E_flow": "E 원료 유량", "feed_AC_flow": "A/C 원료 유량", "purge_flow": "퍼지 유량",
      "separator_underflow": "분리기 아래 유량", "reactor_feed_A_concentration": "반응기 공급 A 농도", "reactor_feed_C_concentration": "반응기 공급 C 농도",
      "a_feed_valve": "A 원료 밸브", "d_feed_valve": "D 원료 밸브", "e_feed_valve": "E 원료 밸브", "ac_feed_valve": "A/C 원료 밸브",
      "separator_underflow_valve": "분리기 아래 밸브", "stripper_underflow_valve": "스트리퍼 아래 밸브", "compressor_recycle_valve": "재순환 밸브",
      "stripper_steam_valve": "스팀 밸브", "reactor_agitator_speed": "교반 속도"}
TRIP = {"high reactor pressure": "반응기 고압", "reactor level": "반응기 액위", "separator": "분리기 액위", "stripper": "스트리퍼 액위", "temperature": "반응기 고온"}
FULL = 95.0  # 밸브가 사실상 다 열린 것으로 보는 값(%)


def reason(msg):
    return next((ko for en, ko in TRIP.items() if en in msg.lower()), msg)


META = {}
for part in ("main", "extra"):
    for f in sorted((DATA / part).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        META[r["job"]["run_id"]] = {**r, "part": part}


@lru_cache(maxsize=80)
def series(run_id):
    z = np.load(DATA / META[run_id]["part"] / f"{run_id}.npz")
    return pd.DataFrame(z["data"], columns=list(z["cols"]))


def find(block, **want):
    return [i for i, r in META.items() if r["job"]["block"] == block and all(r["job"].get(k) == v for k, v in want.items())]


def cut(d, a, b):
    return d[(d.time_h > a) & (d.time_h <= b + 1e-6)]


def alarm(p, t):
    """압력이 경보 문턱을 3분 이상 잇달아 넘은 구간을 경보로 본다. (경보 수, 3분을 채운 첫 시각, 경보 구간 길이의 합 분)"""
    t = t.to_numpy(dtype=float)
    over = (p.to_numpy() > ALARM_P) & (t > 2)
    gap = pd.Series(np.diff(t, prepend=0))  # 정지 순간에 덧붙은 마지막 행은 간격이 36초보다 짧다
    lasted = gap[over].groupby(np.cumsum(~over)[over]).cumsum()  # 잇달아 넘은 시간(h)
    long = lasted[lasted > ALARM_N * EVERY * DT - 1e-4]  # 저장된 시각의 반올림 오차만 봐준다
    runs = long.groupby(np.cumsum(~over)[long.index]).max()
    return len(runs), round(float(t[long.index[0]]), 3) if len(runs) else None, round(float(runs.sum()) * 60, 1)


def first_time(d, col, level):
    hit = d[(d[col] >= level) & (d.time_h > 2)]
    return round(float(hit.time_h.iloc[0]), 2) if len(hit) else None


def record(run_id):
    r, d = META[run_id], series(run_id)
    j = r["job"]
    ch = channels(j | {k: {int(c): v for c, v in j[k].items()} for k in ("idv", "shift")})  # json 은 번호를 글자로 저장한다
    idv = j["idv"]
    late = [k for k in idv if int(k) not in j["from_start"]]
    n, first, minutes = alarm(d[P], d.time_h)
    warm = d[d.time_h > 2]  # 출발 직후의 흔들림은 최대·최소에서 뺀다
    after = cut(d, j["onset"], j["hours"]) if late else d.iloc[:0]
    row = dict(run_id=run_id, block=j["block"], unit=j["unit"], unit_scale=j["unit_scale"], cause=j.get("cause", ""), cause_level=j.get("cause_level"),
               a_loss_level=idv.get("6", 0), other_idv=" ".join(k for k in idv if k != "6"), other_idv_level=next((v for k, v in idv.items() if k != "6"), None),
               seed=j["seed"], hours=j["hours"], runs_48h=j["hours"] / 48, disturbance_start_h=j["onset"] if late else None, cooling_swing=int(j["swing"]),
               reactor_cw_in_C=ch[4], condenser_cw_in_C=ch[5], reactor_heat_loss_pct=ch[9] * 35, condenser_heat_loss_pct=ch[10] * 25, valve_stick_pct=j["stick"],
               purge_hold_h=j["hold_h"], operator_move=" ".join(f"{a}-{b}h {k} {v}" for a, b, k, v in j["moves"]),
               tripped=int(r["trip"] is not None), trip_h=round(r["trip"][0], 3) if r["trip"] else None,
               trip_after_start_h=round(r["trip"][0] - j["onset"], 3) if r["trip"] and late else None, trip_reason=reason(r["trip"][1]) if r["trip"] else "",
               trip_message=r["trip"][1] if r["trip"] else "", last_h=round(float(d.time_h.iloc[-1]), 2), pressure_max=round(float(warm[P].max()), 1),
               pressure_max_h=round(float(warm.time_h[warm[P].idxmax()]), 2), alarms=n, first_alarm_h=first, alarm_min=minutes)
    for v in (P, T, PURGE, RCW, CCW):
        row[f"{v}_mean_2_8h"] = round(float(cut(d, 2, 8)[v].mean()), 3)
        row[f"{v}_mean_after_start"] = round(float(after[v].mean()), 3) if len(after) else None
    row |= dict(reactor_temperature_sd=round(float(warm[T].std()), 3), reactor_level_max=round(float(warm.reactor_level.max()), 1),
                condenser_valve_max=round(float(warm[CCW].max()), 1), condenser_valve_full_h=first_time(d, CCW, FULL), purge_valve_full_h=first_time(d, PURGE, FULL),
                holds=len(r["holds"]), holds_opening=sum(v < 80 for _, v in r["holds"]), holds_closing=sum(v >= 80 for _, v in r["holds"]),
                first_hold_purge_before=r["holds"][0][1] if r["holds"] else None, error=r["error"])
    return row


# ---- 설비 특성표 -------------------------------------------------------------
NORMAL = {"냉각 고정": ("F 96시간 정상", 24, 96), "냉각 흔들림": ("E 흔들리는 냉각 정상", 24, 48)}  # 자리잡은 24시간 뒤만 쓴다


def normal(unit, kind, skip=()):
    block, a, b = NORMAL[kind]
    return pd.concat([cut(series(i), a, b) for i in find(block, unit=unit) if META[i]["job"]["seed"] not in skip])


def limits(d, names):
    return pd.DataFrame({"mean": d[names].mean(), "lo": d[names].mean() - 3 * d[names].std(), "hi": d[names].mean() + 3 * d[names].std()})


def outside(d, lim):
    x = d[lim.index]
    bad = (x < lim.lo) | (x > lim.hi)
    return bad.mean() * 100, bad.any(axis=1).mean() * 100


def out_rates():
    """1호기(또는 자기) 정상 한계를 다른 시드의 정상에 댔을 때 벗어난 시점 비율(%). 시드를 하나씩 빼고 평균한다."""
    rows = []
    for kind, (block, a, b) in NORMAL.items():
        for unit in UNITS:
            for source in dict.fromkeys((1, unit)):
                for s in sorted({META[i]["job"]["seed"] for i in find(block, unit=unit)}):
                    lim = limits(normal(source, kind, skip=(s,)), LIMIT_VARS)
                    each, anyone = outside(cut(series(find(block, unit=unit, seed=s)[0]), a, b), lim)
                    rows.append(dict(cooling=kind, unit=unit, limit_from_unit=source, test_seed=s, any_of_8=round(anyone, 2), **each.round(2)))
    return pd.DataFrame(rows)


def spikes():
    """조작 직후의 튐. 같은 시드로 조작 없이 돈 실행을 같은 시각에 맞춰 뺀 값이라 잡음은 거의 지워진다."""
    rows = []
    for i in find("O 정상 중 조작") + find("V 짧은 냉각 밸브 조작"):
        j = META[i]["job"]
        a, b, kind, value = j["moves"][0]
        base = cut(series(find("F 96시간 정상", unit=j["unit"], seed=j["seed"])[0]), a, 36)
        d = cut(series(i), a, 36).reset_index(drop=True)
        sd = normal(j["unit"], "냉각 고정").std()
        for v in (P, T, "reactor_level", "separator_level", "stripper_level", "stripper_underflow", PURGE, RCW, CCW):
            diff = d[v] - np.interp(d.time_h, base.time_h, base[v])  # 정지 순간의 행은 저장 간격에서 벗어나 있다
            k = diff.abs().idxmax()
            wide = d.time_h[diff.abs() > 3 * sd[v]]  # 그 호기 정상 표준편차의 3배를 넘은 마지막 시각까지를 지속으로 본다
            rows.append(dict(unit=j["unit"], seed=j["seed"], run_id=i, move=kind, move_value=value, move_start_h=a, move_end_h=b, trip_h=META[i]["trip"][0] if META[i]["trip"] else None, variable=v, peak_change=round(float(diff[k]), 3),
                             peak_after_start_h=round(float(d.time_h[k]) - a, 2), low=round(float(d[v].min()), 2), high=round(float(d[v].max()), 2),
                             last_over_3sd_after_start_h=round(float(wide.max()) - a, 2) if len(wide) else 0))
    return pd.DataFrame(rows)


MOVE_KO = {("production", 30): "생산 목표를 6시간 동안 10% 낮춤", ("purge", 25): "퍼지 밸브를 1시간 동안 80%로 엶",
           ("react_cw", 24.1): "반응기 냉각수 밸브를 6분 동안 5%p 더 엶", ("react_cw", 24.5): "반응기 냉각수 밸브를 5%p 더 열고 30분 잡아 두려 함"}


def sheet(unit, runs, rates, spike, cmap):
    rows = []

    def add(section, item, value="", lo="", hi="", u="", note="", source=""):
        rows.append([section, item, value, lo, hi, u, note, source])

    for c, name, u, k in ((4, "반응기 냉각수 입구 온도", "℃", 1), (5, "응축기 냉각수 입구 온도", "℃", 1), (9, "반응기 열전달 저하", "%", 35), (10, "응축기 열전달 저하", "%", 25)):
        add("설비 조건", name, (BASE[c] + UNITS[unit].get(c, 0)) * k, u=u, note="1호기와 다름" if c in UNITS[unit] else "", source="sim.py UNITS")
    for kind, (block, a, b) in NORMAL.items():
        ids = find(block, unit=unit)
        d = normal(unit, kind)
        for v, x in limits(d, [P, T, "reactor_level", "separator_temperature", "separator_level", "stripper_level", "stripper_underflow", PURGE, RCW, CCW]).iterrows():
            add(f"정상 한계({kind})", KO[v], *(round(float(q), 2) for q in x), UNIT_OF[v], f"평균±3σ, {a}~{b}시간, 시드 {len(ids)}개", " ".join(ids))
    for kind in NORMAL:
        for source in dict.fromkeys((1, unit)):
            r = rates[(rates.cooling == kind) & (rates.unit == unit) & (rates.limit_from_unit == source)].any_of_8
            add("정상인데 한계를 벗어난 비율", f"{source}호기 한계, {kind}", round(r.mean(), 1), r.min(), r.max(), "%", f"8개 변수 중 하나라도. 시드 {len(r)}개의 평균과 최소·최대", "limit_check.csv")
    d = normal(unit, "냉각 고정")
    for v in VALVES:
        drivers = cmap.index[cmap[v].abs() >= 0.01]
        if len(drivers):
            x = limits(d, [v]).loc[v]
            add("제어와 밸브", KO[v], *(round(float(q), 2) for q in x), UNIT_OF[v], "이 밸브를 움직이는 측정값: " + ", ".join(KO[m] for m in drivers), "control_map.csv")
        else:
            add("제어와 밸브", KO[v], round(float(d[v].mean()), 2), u=UNIT_OF[v], note="제어기가 움직이지 않는 고정값", source="control_map.csv")
    ids = find("S 밸브 고착", unit=unit)
    x, n = pd.concat([cut(series(i), 24, 36) for i in ids]), pd.concat([cut(series(i), 24, 36) for i in find("F 96시간 정상", unit=unit)])
    for v in (T, RCW, P):
        add("튐 이유", f"반응기 냉각수 밸브 고착(폭 20%) → {KO[v]}", round(float(x[v].mean()), 2), round(float(x[v].min()), 2), round(float(x[v].max()), 2), UNIT_OF[v],
            f"평균과 최소·최대. 표준편차 {x[v].std():.2f}, 고착이 없으면 {n[v].std():.2f}", " ".join(ids))
    for (move, end), name in MOVE_KO.items():
        g = spike[(spike.unit == unit) & (spike.move == move) & (spike.move_end_h == end)]
        if g.trip_h.notna().any():
            h = g.drop_duplicates("run_id").trip_h - g.move_start_h.iloc[0]
            add("튐 이유", f"{name} → 정지", round(h.mean() * 60, 1), round(h.min() * 60, 1), round(h.max() * 60, 1), "분", f"시드 {len(h)}개 중 {h.notna().sum()}개가 조작 시작 뒤 이 시간 만에 정지. 튐이 아니라 사고로 본다", "operator_moves.csv")
            continue
        for v, q in g.groupby("variable", sort=False):
            if (q.last_over_3sd_after_start_h > 0).all():
                last, seen = q.last_over_3sd_after_start_h.max(), META[q.run_id.iloc[0]]["job"]["hours"] - q.move_start_h.iloc[0]
                until = f"관측 끝({seen:.1f}시간 뒤)까지" if last > seen - 0.01 else f"{last:.1f}시간 뒤까지"
                add("튐 이유", f"{name} → {KO[v]}", round(q.peak_change.mean(), 2), q.low.min(), q.high.max(), UNIT_OF[v],
                    f"값은 조작이 없을 때와의 최대 차이. 시작 {q.peak_after_start_h.mean():.1f}시간 뒤 최대, {until} 정상 폭의 3배를 넘김", "operator_moves.csv")
    for lv in (0.9, 0.95, 1.0):
        g = runs[(runs.block == "A 원료 상실") & (runs.unit == unit) & (runs.a_loss_level == lv)]
        h = g.trip_h.dropna()
        add("A 원료 상실", f"세기 {lv}에서 정지한 시각", round(h.mean(), 2) if len(h) else "정지 없음", h.min() if len(h) else "", h.max() if len(h) else "", "h",
            f"{len(g)}회 중 {len(h)}회 정지. 8시간에 시작, 48시간까지 봄", "runs.csv trip_h")
        f = g.condenser_valve_full_h.dropna()
        add("A 원료 상실", f"세기 {lv}에서 응축기 냉각수 밸브가 {FULL:.0f}%에 닿은 시각", round(f.mean(), 2) if len(f) else "닿지 않음", f.min() if len(f) else "", f.max() if len(f) else "", "h",
            f"{len(g)}회 중 {len(f)}회. 밸브 최대 {g.condenser_valve_max.max():.1f}%", "runs.csv condenser_valve_full_h")
    pd.DataFrame(rows, columns=["구분", "항목", "값", "아래", "위", "단위", "설명", "출처"]).to_csv(OUT / f"unit{unit}.csv", index=False, encoding="utf-8-sig")


# ---- 원인 흔적 ---------------------------------------------------------------
# 특징 8개를 정상 흔들림의 폭으로 나눈 뒤 다른 시드의 원인별 중심과 견준다. 정상의 중심과 폭도 맞힐 실행의 시드를 뺀 나머지 시드 전부로 잡는다.
# distance: 가장 가까운 중심. 서로 다른 원인이 같은 거리면 구별 불가.
# direction: 모두 3 미만이면 정상, 아니면 움직인 방향(코사인)이 가장 비슷한 원인. 기준이 정상과 구별되지 않는(모두 3 미만) 원인은 후보에서 뺀다.
# distance 만 결과를 보기 전에 정했다. 처음 보는 세기를 모두 틀려서 크기를 무시하는 direction 을 나중에 더했다.
WINDOW = {0: (24, 48), 1: (8, 15)}  # 원인만 / A 원료 상실과 함께. 뒤의 것은 가장 이른 정지(15시간대) 앞까지만 본다
FEATURES = {"반응기 냉각수 밸브 평균": lambda d: d[RCW].mean(), "응축기 냉각수 밸브 평균": lambda d: d[CCW].mean(), "퍼지 밸브 평균": lambda d: d[PURGE].mean(),
            "반응기 온도 표준편차": lambda d: d[T].std(), "반응기 압력 표준편차": lambda d: d[P].std(), "반응기 압력 최대": lambda d: d[P].max(),
            "반응기 냉각수 밸브 표준편차": lambda d: d[RCW].std(), "퍼지 밸브 표준편차": lambda d: d[PURGE].std()}


def features(run_id, loss):
    d = cut(series(run_id), *WINDOW[loss])
    return np.array([f(d) for f in FEATURES.values()], dtype=float)


def traces():
    rows, hits = [], []
    for loss in (0, 1):
        idv = {"6": 1.0} if loss else {}
        blocks = ("A 원료 상실", "W 흔들리는 냉각 A 원료 상실") if loss else ("F 96시간 정상", "E 흔들리는 냉각 정상")
        fixed, swung = ({(META[i]["job"]["unit"], META[i]["job"]["seed"]): features(i, loss) for i in find(b, idv=idv)} for b in blocks)

        def scale(s):
            """시드 s 를 뺀 정상의 1호기 중심과, 냉각이 흔들릴 때 특징이 움직이는 폭(호기 4대)"""
            mid = {u: np.mean([v for (a, b), v in fixed.items() if a == u and b != s], axis=0) for u in UNITS}
            return mid[1], np.sqrt(np.mean([(v - mid[u]) ** 2 for (u, b), v in swung.items() if b != s], axis=0))

        runs = []
        for cooling, normal_block, block in (("냉각 고정", blocks[0], "D 원인"), ("냉각 흔들림", blocks[1], "X 흔들리는 냉각 원인")):
            runs += [(cooling, "정상", 0, META[i]["job"]["seed"], i) for i in find(normal_block, unit=1, idv=idv)]
            runs += [(cooling, META[i]["job"]["cause"], META[i]["job"]["cause_level"], META[i]["job"]["seed"], i) for i in find(block) if ("6" in META[i]["job"]["idv"]) == bool(loss)]
        X = [features(r[-1], loss) for r in runs]
        base = [(r, x) for r, x in zip(runs, X) if r[0] == "냉각 고정"]  # 기준은 늘 냉각을 고정한 실행에서 만든다
        keys = dict.fromkeys(r[1:3] for r, _ in base)
        for (cooling, cause, lv, s, i), x in zip(runs, X):
            centre, sd = scale(s)
            z, trip = (x - centre) / sd, META[i]["trip"]
            rows.append(dict(a_loss=loss, cooling=cooling, cause=cause, level=lv, seed=s, run_id=i, trip_h=round(trip[0], 3) if trip else None, **dict(zip(FEATURES, z.round(2)))))
            # 기준은 다른 시드의 실행. same_level 은 두 세기를 다 알 때, other_level 은 그 원인의 다른 세기만 알 때
            for test in ("same_level", "other_level"):
                ref = {k: (np.mean([q for r, q in base if r[1:3] == k and r[3] != s], axis=0) - centre) / sd for k in keys if cause == "정상" or test == "same_level" or k != (cause, lv)}
                far = {k: np.linalg.norm(z - v) for k, v in ref.items()}
                near = {k[0] for k in far if far[k] <= min(far.values()) + 1e-9}
                turn = {k: z @ v / np.linalg.norm(z) / np.linalg.norm(v) for k, v in ref.items() if np.abs(v).max() >= 3} if np.abs(z).max() >= 3 else {("정상", 0): 1}
                for method, answer in (("distance", near.pop() if len(near) == 1 else "구별 불가"), ("direction", max(turn, key=turn.get)[0] if turn else "구별 불가")):
                    hits.append(dict(a_loss=loss, cooling=cooling, method=method, reference=test, cause=cause, level=lv, seed=s, run_id=i, answer=answer, right=int(answer == cause)))
    return pd.DataFrame(rows), pd.DataFrame(hits)


if __name__ == "__main__":
    def save(d, name):
        d.to_csv(OUT / name, index=False, encoding="utf-8-sig")

    runs = pd.DataFrame([record(i) for i in META])
    part = runs.run_id.map(lambda i: META[i]["part"])
    assert runs.run_id.is_unique and (part == "main").sum() == 158 and runs[part == "main"].runs_48h.sum() == 166
    assert (runs.error == "").all()
    assert (runs.last_h >= runs.hours - 0.02)[runs.tripped == 0].all()  # 정지하지 않은 실행은 끝까지 갔어야 한다
    save(runs[part == "main"], "runs.csv")
    save(runs[part == "extra"], "runs_extra.csv")
    save(pd.DataFrame([dict(run_id=i, hold_start_h=t, hold_h=r["job"]["hold_h"], purge_before=v, action="여는 조작" if v < 80 else "조이는 조작") for i, r in META.items() for t, v in r["holds"]]), "purge_holds.csv")
    rates, spike = out_rates(), spikes()
    save(rates, "limit_check.csv")
    save(spike, "operator_moves.csv")
    cmap = pd.read_csv(OUT / "control_map.csv", encoding="utf-8-sig", index_col=0)
    for u in UNITS:
        sheet(u, runs, rates, spike, cmap)
    trace, match = traces()
    save(trace, "cause_traces.csv")
    save(match, "cause_match.csv")
    print(runs.groupby([part.rename("part"), "block"]).agg(n=("run_id", "size"), trips=("tripped", "sum")).to_string())
