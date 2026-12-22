"""운전 결과를 표로 모은다. py 요약.py 로 돌린다.

runs/ 에 운전 기록(JSON)이 있으면 운전별_결과.csv(운전 1회 한 줄)를 새로 만들고, 없으면 저장된 CSV 를 읽는다.
대표 사고만 있는 운전은 앞 실험(옆 폴더 테네시-카드실험/운전별_결과.csv)의 같은 호기·시드를 읽어 견준다.
만드는 표: 요약표.csv (카드와 상황마다 한 줄), 밸브_순서.csv (4호기 응축기 냉각수 밸브와 압력의 순서, runs_valve/ 의 운전 1회 한 줄)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
BEFORE = HERE.parent / "테네시-카드실험" / "운전별_결과.csv"
CARDS = ["카드 없음", "한여름", "때가 낀 설비", "원료가 바뀐 공장"]
NONE, HANDS_OFF = "사고 없음", "대표 사고, 손대지 않음"
CUT = {h: f"대표 사고, 경보 {h}시간 뒤 감산" for h in (4, 6)}
SAME = {h: f"대표 사고, 카드 없을 때의 경보 {h}시간 뒤 시각에 감산" for h in (4, 6)}
ACCIDENT = 8.0
KEY = ["호기", "시드"]
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)

rows = []
for f in sorted((HERE / "runs").glob("*_u*_s*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    row = {"카드": r["card"], "상황": r["situation"], "호기": r["unit"], "시드": r["seed"], "실패이유": r["error"] or None}
    if not r["error"]:
        stop = r["stopped"] or {}
        P = [p for p in r["points"] if p[3]]  # ready: 기록이 4시간 쌓여 예측을 낸 점
        judged = [p for p in P if p[0] <= r["end_h"] - r["horizon"]]
        spans = r["alarm_spans"]
        assert (spans[0][0] if spans else None) == (r["pressure_alarm_at"] and round(r["pressure_alarm_at"], 4)), f"{f.name}: 경보 구간과 서버의 압력 경보 시각이 다름"
        after = [a for a, _ in spans if a >= ACCIDENT]
        row |= {"결과": "정지" if stop.get("kind") == "shutdown" else ("발산" if stop else "48시간까지 안 멈춤"), "정지시각_h": stop.get("hours"), "정지사유": stop.get("message"),
                "압력경보_h": r["pressure_alarm_at"], "경보구간_수": len(spans), "사고전_경보구간_수": sum(a < ACCIDENT for a, _ in spans),
                "사고때_경보켜짐": any(a <= ACCIDENT <= b for a, b in spans), "사고뒤_새경보_h": after[0] if after else None,
                "감산시작_h": r["cut_at"], "모델첫경보_h": r["model_alarm_at"], "판정": r["verdict"],
                # about.json 의 alarm_time: 판정에 쓰는 점(끝에서 8시간 전까지) 가운데 모델 경보가 켜진 비율. 안 멈춘 운전만
                "경보켜진비율": sum(bool(p[2]) for p in judged) / len(judged) if judged and not stop else None, "판정창_점수": len(judged),
                "최고압력_kPa": r["peak"], "최고압력_h": r["peak_at"], "사고전압력평균_kPa": r["pressure_before"], "사고전압력최대_kPa": r["pressure_before_max"],
                "반응기냉각수입구_평균": r["cw_mean"][0], "응축기냉각수입구_평균": r["cw_mean"][1],
                "반응기냉각밸브_사고전": r["before"]["reactor_cooling_water_valve"], "응축기냉각밸브_사고전": r["before"]["separator_cooling_water_valve"],
                "반응기냉각밸브_최대": r["max"]["reactor_cooling_water_valve"], "응축기냉각밸브_최대": r["max"]["separator_cooling_water_valve"],
                "끝1시간압력_kPa": sum(r["pressure"][-10:]) / 10, "비교운전": r["reference_kind"], "비교운전_정지_h": (r["reference_stopped"] or {}).get("hours"), "계산초": r["sec"]}
    rows.append(row)
if rows:
    t = pd.DataFrame(rows).sort_values(["카드", "상황", *KEY])
    t.to_csv(HERE / "운전별_결과.csv", index=False, encoding="utf-8-sig", float_format="%.10g")  # 자릿수가 적으면 표에서 한 번 더 반올림될 때 끝자리가 바뀐다
else:
    print("runs/ 에 운전 기록이 없어 저장된 운전별_결과.csv 를 읽는다")
t = pd.read_csv(HERE / "운전별_결과.csv", encoding="utf-8-sig")  # 두 길이 같은 표가 되게 늘 CSV 에서 읽는다

old = pd.read_csv(BEFORE, encoding="utf-8-sig")
base = old[old["카드 선택"] == "대표 사고(손대지 않음)"].set_index(KEY)  # 대표 사고만 있고 손대지 않은 운전. 모든 비교의 기준이다
assert base.index.is_unique
PLAN = {"카드만 (카드 없음 포함)": 64, "카드 + 대표 사고, 손대지 않음": 48, "경보 4·6시간 뒤 감산 (카드 없음 포함)": 128, "원료 카드, 같은 시각 감산": 32, "때·4호기, 경보 0~3시간 뒤 감산": 16,
        "시드 16개 더": 128, "카드 없음 + 대표 사고 (확인용)": 1, "때·한여름 1~3호기, 시드 16개 더": 192}
print(f"운전 {len(t)}회 = 끝남 {t['실패이유'].isna().sum()} + 실패 {t['실패이유'].notna().sum()} | 계획 {sum(PLAN.values())}회 {PLAN}")
assert len(t) == sum(PLAN.values()) and t["실패이유"].isna().all() and (t["결과"] != "발산").all()
assert not t.duplicated(["카드", "상황", *KEY]).any()

# ---- 믿어도 되는지: 앞 실험과 같은 운전인지, 서버가 같이 돌린 비교 운전과 맞는지
print("\n== 앞 실험과 같은 운전인지 (카드 없음, 같은 호기·시드의 저장본과 같은 회수)")
for choice, situation in (("대표 사고(손대지 않음)", HANDS_OFF), ("감산 경보 4시간 뒤", CUT[4]), ("감산 경보 6시간 뒤", CUT[6])):
    x = t[(t["카드"] == "카드 없음") & (t["상황"] == situation)].set_index(KEY)
    o = old[old["카드 선택"] == choice].set_index(KEY).reindex(x.index)
    # 앞 실험의 CSV 는 유효숫자 6자리라 비율은 1e-6 안이면 같다고 본다. 예측점 하나만 달라도 1/73 이 벌어진다
    same = {c: int((((x[c] - o[c]).abs() < 1e-6 if c == "경보켜진비율" else x[c] == o[c]) | (x[c].isna() & o[c].isna())).sum()) for c in ("결과", "정지시각_h", "압력경보_h", "감산시작_h", "모델첫경보_h", "판정", "경보켜진비율")}
    print(f"{situation} {len(x)}회: {same}")
    assert set(same.values()) == {len(x)}
hands = t[t["상황"] == HANDS_OFF].set_index(["카드", *KEY])["정지시각_h"]
cuts = t[t["비교운전"] == "hands_off"].set_index(["카드", *KEY])
gap = (cuts["비교운전_정지_h"] - hands.reindex(cuts.index)).dropna()
print(f"감산 운전 옆에서 서버가 같이 돌린 '손대지 않았다면' 운전과 따로 돌린 손대지 않은 운전의 정지 시각 차이: {len(gap)}쌍, 최대 {gap.abs().max():.4f}h")
assert gap.abs().max() < 1e-6

print("\n== about.json 의 카드 숫자와 대조 (카드만 켠 운전 16회)")
for card, stops, at in (("때가 낀 설비", 0, 1.0), ("한여름", 0, 0.0)):
    x = t[(t["카드"] == card) & (t["상황"] == NONE)]
    got = x["경보켜진비율"].mean()
    print(f"{card}: about 정지 {stops}, alarm_time {at} | 다시 돌림 {len(x)}회 정지 {(x['결과'] == '정지').sum()}, 경보 켜진 비율 평균 {got:.4f} (최소 {x['경보켜진비율'].min():.4f}, 최대 {x['경보켜진비율'].max():.4f})"
          f" -> {'같음' if (x['결과'] == '정지').sum() == stops and round(got, 2) == at else '다름'}")

# ---- 표: 상황 x 카드 x 호기 묶음. 카드 없음의 손대지 않은 운전은 앞 실험 저장본을 쓴다
o = base.reset_index()
o = o[o["시드"] >= 7001]  # 앞 실험의 시드 1~4 는 여기서 쓰지 않는다
o = o.assign(**{"카드": "카드 없음", "상황": HANDS_OFF})[["카드", "상황", *KEY, "결과", "정지시각_h", "압력경보_h", "모델첫경보_h", "판정", "정지8~4h전_경보"]]
t = pd.concat([t[~((t["카드"] == "카드 없음") & (t["상황"] == HANDS_OFF))], o], ignore_index=True)
t["정지시각차_h"] = t["정지시각_h"] - base["정지시각_h"].reindex(pd.MultiIndex.from_frame(t[KEY])).to_numpy()  # 같은 호기·시드의 대표 사고만 있는 운전보다 늦으면 +
t["경보에서_정지까지_h"] = t["정지시각_h"] - t["압력경보_h"]
t["응축기밸브_다열림"] = t["응축기냉각밸브_최대"] >= 99.95


def span(x, digits=2):
    x = x.dropna()
    return "-" if x.empty else f"{x.median():.{digits}f} ({x.min():.{digits}f}~{x.max():.{digits}f})"


def line(x):
    stopped = x["결과"] == "정지"
    return {"운전": len(x), "정지": int(stopped.sum()), "정지시각_h": span(x["정지시각_h"]), "사고에서_정지까지_h": span(x["정지시각_h"] - ACCIDENT),
            "손대지않은_대표사고와_정지시각차_h": span(x["정지시각차_h"]), "압력경보_울림": x["압력경보_h"].notna().sum(), "사고전에_울림": int((x["압력경보_h"] < ACCIDENT).sum()),
            "압력경보_h": span(x["압력경보_h"]), "경보에서_정지까지_h": span(x["경보에서_정지까지_h"]), "감산시작_h": span(x["감산시작_h"]),
            "감산전에_멈춤": int((stopped & x["감산시작_h"].isna()).sum()) if "감산" in x["상황"].iloc[0] else "-", "사고뒤_새경보에서_정지까지_h": span(x["정지시각_h"] - x["사고뒤_새경보_h"]),
            "최고압력_kPa": span(x["최고압력_kPa"], 1), "안멈춘운전_최고압력_kPa": span(x.loc[~stopped, "최고압력_kPa"], 1), "안멈춘운전_끝1시간압력_kPa": span(x.loc[~stopped, "끝1시간압력_kPa"], 1), "응축기냉각밸브_최대_%": span(x["응축기냉각밸브_최대"], 1),
            "응축기밸브_다열린_운전": int(x["응축기밸브_다열림"].sum()), "모델경보_켜짐": x["모델첫경보_h"].notna().sum(), "모델첫경보_h": span(x["모델첫경보_h"], 1),
            "경보켜진비율_평균(안멈춘운전)": round(x["경보켜진비율"].mean(), 4), "판정": ", ".join(f"{k} {v}" for k, v in x["판정"].value_counts().items())}


out = []
SEED4 = t["시드"].between(7001, 7004)
SITUATIONS = [NONE, HANDS_OFF, *(f"대표 사고, 경보 {h}시간 뒤 감산" for h in (0, 1, 2, 3, 4, 6)), *SAME.values()]
assert set(t["상황"]) == set(SITUATIONS)
for situation in SITUATIONS:
    for card in CARDS:
        x = t[(t["상황"] == situation) & (t["카드"] == card)]
        for units, u in (("1~4호기", x["호기"] <= 4), ("1~3호기", x["호기"] <= 3), ("4호기", x["호기"] == 4)):
            y = x[u & SEED4[x.index]]
            if len(y) and not (units == "1~4호기" and y["호기"].nunique() < 4) and not (units == "1~3호기" and y["호기"].nunique() < 3):
                out.append({"상황": situation, "카드": card, "호기": units, "시드": "4개 (7001~7004)", **line(y)})
        for units, u in (("1호기", x["호기"] == 1), ("4호기", x["호기"] == 4), ("1~3호기", x["호기"] <= 3)):  # 시드 20개까지 돌린 조건
            if len(x[u]) == 20 * (3 if units == "1~3호기" else 1):
                out.append({"상황": situation, "카드": card, "호기": units, "시드": "20개", **line(x[u])})
s = pd.DataFrame(out)
s.to_csv(HERE / "요약표.csv", index=False, encoding="utf-8-sig")
for (seeds, situation), g in s.groupby(["시드", "상황"], sort=False):
    print(f"\n== [시드 {seeds}] {situation}")
    print(g.drop(columns=["상황", "시드"]).set_index(["카드", "호기"]).T.to_string())

print("\n== 카드만 켠 운전, 호기별 평균 (평소 = 2~8시간)")
g = t[t["상황"] == NONE].groupby(["카드", "호기"], sort=False)
print(pd.DataFrame({"운전": g.size(), "압력경보_울림": g["압력경보_h"].count(), "사고전압력평균": g["사고전압력평균_kPa"].mean().round(1), "반응기냉각수입구": g["반응기냉각수입구_평균"].mean().round(1),
                    "반응기냉각밸브_평소": g["반응기냉각밸브_사고전"].mean().round(1), "응축기냉각밸브_평소": g["응축기냉각밸브_사고전"].mean().round(1), "응축기냉각밸브_최대": g["응축기냉각밸브_최대"].max().round(1),
                    "모델경보_켜짐": g["모델첫경보_h"].count(), "경보켜진비율": g["경보켜진비율"].mean().round(4)}).to_string())

print("\n== 손대지 않음: 호기·시드마다 대표 사고만 있는 운전과 정지 시각 차이(h)")
x = t[(t["상황"] == HANDS_OFF) & (t["카드"] != "카드 없음")]
print(x.pivot_table(index=["카드", "시드"], columns="호기", values="정지시각차_h", sort=False).round(2).to_string())

print("\n== 응축기 냉각수 밸브가 100%까지 열렸나와 정지 시각 차이 (손대지 않음)")
g = x.groupby(["카드", x["호기"].map(lambda u: "4호기" if u == 4 else "1~3호기"), "응축기밸브_다열림"])["정지시각차_h"]
print(g.agg(["count", "min", "median", "max"]).round(2).to_string())

print("\n== 시드 20개: 손대지 않은 운전이 대표 사고만 있을 때보다 빨라졌나")
for card, units in (("한여름", [4]), ("때가 낀 설비", [4]), ("원료가 바뀐 공장", [1]), ("한여름", [1]), ("한여름", [2]), ("한여름", [3]), ("때가 낀 설비", [1]), ("때가 낀 설비", [2]), ("때가 낀 설비", [3])):
    d = x[(x["카드"] == card) & x["호기"].isin(units)]["정지시각차_h"]
    print(f"{card} {units[0]}호기 {len(d)}회: 0.5시간 넘게 빨라짐 {(d < -0.5).sum()}, 0.5시간 안 차이 {(d.abs() <= 0.5).sum()}, 0.5시간 넘게 늦어짐 {(d > 0.5).sum()} | 차이 {span(d)}h, 평균 {d.mean():.2f}h")

print("\n== 손대지 않음, 시드 20개, 호기 4대 80회")
for card, g in t[(t["상황"] == HANDS_OFF) & (t["카드"] != "원료가 바뀐 공장")].groupby("카드", sort=False):
    print(f"{card} {len(g)}회: 정지 시각 {span(g['정지시각_h'])}h, 경보에서 정지까지 {span(g['경보에서_정지까지_h'])}h, 놓침 {(g['판정'] == '놓침').sum()}회")
g = x[(x["카드"] == "때가 낀 설비") & (x["호기"] == 3)]["응축기냉각밸브_최대"]
print(f"때가 낀 설비 3호기 {len(g)}회: 응축기 냉각수 밸브 최댓값 {span(g, 1)}%")

print("\n== 견줄 기준: 대표 사고만 있을 때 감산 결과 (앞 실험 저장본, 시드 20개, 정지/운전)")
g = old[old["카드 선택"].str.startswith("감산 경보") & old["호기"].isin([1, 4])]
print((g["결과"] == "정지").groupby([g["카드 선택"], g["호기"]]).agg(["sum", "count"]).to_string())

print("\n== 원료가 바뀐 공장, 1호기, 시드 20개: 시드마다 정지 시각(h). 빈칸은 48시간까지 안 멈춤")
g = t[(t["카드"] == "원료가 바뀐 공장") & (t["호기"] == 1) & t["상황"].isin([HANDS_OFF, *SAME.values()])].pivot(index="시드", columns="상황", values="정지시각_h")
print(g.rename(columns={HANDS_OFF: "손대지 않음", SAME[4]: "4시간과 같은 시각 감산", SAME[6]: "6시간과 같은 시각 감산"}).to_string())

f = t[(t["카드"] == "원료가 바뀐 공장") & (t["상황"] == NONE)]
print(f"\n== 원료가 바뀐 공장, 사고 없음 {len(f)}회: 48시간 동안 압력 경보 구간 {f['경보구간_수'].min():.0f}~{f['경보구간_수'].max():.0f}번, 8시간에 경보가 켜져 있던 운전 {int(f['사고때_경보켜짐'].sum())}회, 최고 압력 {span(f['최고압력_kPa'], 1)} kPa")

f = t[(t["카드"] == "원료가 바뀐 공장") & (t["상황"] == CUT[4])]
print("\n== 원료가 바뀐 공장, 첫 압력 경보 4시간 뒤 감산 16회: 시드마다 감산이 사고(8시간)보다 먼저였나")
print(f.assign(사고보다_먼저=f["감산시작_h"] < ACCIDENT)[["시드", "호기", "압력경보_h", "감산시작_h", "사고보다_먼저", "결과", "정지시각_h"]].sort_values(["시드", "호기"]).to_string(index=False))

# ---- 4호기, 손대지 않음: 응축기 냉각수 밸브와 압력의 순서. 36초 기록은 runs_valve/ 에만 있고 운전마다 잰 값은 밸브_순서.csv 에 남긴다
traces = {}
for path in sorted((HERE / "runs_valve").glob("*.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    assert not r["error"], path.name
    traces[r["card"], r["unit"], r["seed"]] = r
saved = t[t["상황"] == HANDS_OFF].set_index(["카드", *KEY])["정지시각_h"]
rows = []
for (card, unit, seed), r in traces.items():
    x = pd.DataFrame(r["trace"])
    full = r["valve_full_at"]
    row = {"카드": card, "호기": unit, "시드": seed, "정지시각_h": r["stopped"]["hours"], "저장본_정지시각_h": saved[card, unit, seed], "압력경보_h": r["pressure_alarm_at"],
           "밸브최대_%": x.loc[x["time_h"] > 2, "valve"].max(), "밸브_30분평균의_최대_%": x["valve"].rolling(50).mean()[x["time_h"] > 2.5].max(), "밸브_처음100_h": full}
    if card != "카드 없음":  # 압력 차이 = 같은 시드의 카드 없는 운전과 같은 시각의 압력을 뺀 값
        m = x.merge(pd.DataFrame(traces["카드 없음", unit, seed]["trace"]), on="time_h", suffixes=("", "_없음"))
        h, gap = m["time_h"], m["pressure"] - m["pressure_없음"]
        row["멈출때_압력차_kPa"] = gap.iloc[-5:].mean()  # 마지막 3분
        for k in (5, 10):  # 이때부터 멈출 때까지 줄곧 k kPa 넘게 높았다
            last = np.flatnonzero(gap <= k)[-1]
            row[f"압력차{k}_시작_h"] = h[last + 1] if last + 1 < len(h) else None
        if full:
            row["밸브100때_압력차_kPa"] = gap[(h - full).abs() < 0.025].mean()  # 앞뒤 3분
            for name, part in (("전1시간", (h >= full - 1) & (h < full)), ("뒤1시간", (h >= full) & (h < full + 1))):
                for column, label in (("pressure", "카드"), ("pressure_없음", "카드없음")):
                    row[f"압력오름_{name}_{label}_kPa/h"] = np.polyfit(h[part], m.loc[part, column], 1)[0]
    rows.append(row)
if rows:
    pd.DataFrame(rows).to_csv(HERE / "밸브_순서.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
else:
    print("\nruns_valve/ 에 운전 기록이 없어 저장된 밸브_순서.csv 를 읽는다")
v = pd.read_csv(HERE / "밸브_순서.csv", encoding="utf-8-sig")
assert v.groupby("카드")["시드"].nunique().eq(20).all() and len(v) == 60
v["정지시각차_h"] = v["정지시각_h"] - v["시드"].map(v[v["카드"] == "카드 없음"].set_index("시드")["정지시각_h"])
print(f"\n== 4호기 밸브와 압력의 순서: {len(v)}회, 정지 시각이 저장본과 같은 운전 {(v['정지시각_h'] == v['저장본_정지시각_h']).sum()}회")
for card, g in v.groupby("카드", sort=False):
    never = g[g["밸브_처음100_h"].isna()]
    print(f"{card} {len(g)}회: 밸브가 100%에 닿은 운전 {len(g) - len(never)} | 닿지 않은 {len(never)}회의 최댓값 {span(never['밸브최대_%'], 1)}%, 정지 시각 차이 {span(never['정지시각차_h'])}h")
v = v[v["밸브_처음100_h"].notna()]
v["묶음"] = v["카드"] + np.where(v["정지시각차_h"] < -0.5, ", 0.5시간 넘게 빨라짐", ", 0.5시간 안 차이")
for name, g in v.groupby("묶음", sort=False):
    full, end = g["밸브_처음100_h"], g["정지시각_h"]
    print(f"\n[{name}] {len(g)}회\n  처음 100% {span(full)}h, 압력 경보 뒤 {span(full - g['압력경보_h'])}h, 정지까지 {span(end - full)}h | 30분 평균의 최대 {span(g['밸브_30분평균의_최대_%'], 1)}%"
          f"\n  카드 없는 운전과의 압력 차이: 처음 100%일 때 {span(g['밸브100때_압력차_kPa'], 1)}, 멈출 때 {span(g['멈출때_압력차_kPa'], 1)} kPa | 멈출 때 차이 가운데 100% 뒤에 벌어진 몫 {span(100 * (1 - g['밸브100때_압력차_kPa'] / g['멈출때_압력차_kPa']), 0)}%"
          f"\n  차이가 줄곧 5 kPa를 넘기 시작한 때가 100%보다 먼저 {(g['압력차5_시작_h'] < full).sum()}, 나중 {(g['압력차5_시작_h'] >= full).sum()}, 끝까지 안 넘음 {g['압력차5_시작_h'].isna().sum()}"
          f" | 10 kPa로 재면 먼저 {(g['압력차10_시작_h'] < full).sum()}, 나중 {(g['압력차10_시작_h'] >= full).sum()}, 안 넘음 {g['압력차10_시작_h'].isna().sum()}"
          f"\n  압력이 오르는 빠르기(kPa/h): 100% 앞 1시간 {span(g['압력오름_전1시간_카드_kPa/h'], 1)} (카드 없음 {span(g['압력오름_전1시간_카드없음_kPa/h'], 1)}), 뒤 1시간 {span(g['압력오름_뒤1시간_카드_kPa/h'], 1)} (카드 없음 {span(g['압력오름_뒤1시간_카드없음_kPa/h'], 1)})")
print("\n한여름 4호기에서 100%에 닿은 운전")
print(v[v["카드"] == "한여름"][["시드", "정지시각차_h", "밸브_처음100_h", "정지시각_h", "밸브100때_압력차_kPa", "멈출때_압력차_kPa", "압력차5_시작_h"]].sort_values("정지시각차_h").round(2).to_string(index=False))
