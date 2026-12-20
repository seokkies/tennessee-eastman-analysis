"""학습한 로지스틱을 live/predict.py 가 읽는 model.json 으로 내보낸다. 다시 학습하면 한 번 돌린다.
python export_model.py <train.py 출력 폴더> <학습표 폴더> <모델 폴더>
train.py 를 돌린 것과 같은 판의 scikit-learn, LightGBM, pandas 가 있어야 한다."""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from table import CONC, FAR, HOUR, LIMIT, REACTOR_T, SENSORS, STEP
from train import MERGE, Y

trained, table_dir, out = map(Path, sys.argv[1:4])

# 예측 대상이나 데이터가 바뀌면 여기를 고친다
TARGET = {"key": "stop_within_8h", "name": "8시간 안에 정지", "description": "지금부터 8시간 안에 안전 한계에 걸려 공장이 멈출 확률", "unit": "확률(0~1)"}
HORIZON, HISTORY = 8.0, 4.0
DATA = "테네시 이스트만 공정 모의 운전(stage2 기본 실행)"
# 학습 운전에서 바꿔 본 조건. 조건 화면의 변수 이름으로 적는다. 사고는 split.csv 에서 읽는다
VARIED = ["unit", "seed", "cooling_swing"]

LABELS = {
    "feed_A_flow": ("A 원료 유량", "kscmh"), "feed_D_flow": ("D 원료 유량", "kg/h"), "feed_E_flow": ("E 원료 유량", "kg/h"),
    "feed_AC_flow": ("A+C 원료 유량", "kscmh"), "a_feed_valve": ("A 원료 밸브", "%"), "reactor_feed_flow": ("반응기 공급 유량", "kscmh"),
    "recycle_flow": ("재순환 유량", "kscmh"), "reactor_pressure": ("반응기 압력", "kPa"), "reactor_level": ("반응기 액위", "%"),
    "reactor_temperature": ("반응기 온도", "℃"), "reactor_cooling_water_valve": ("반응기 냉각수 밸브", "%"),
    "reactor_cooling_water_outlet_temperature_meas": ("반응기 냉각수 출구 온도", "℃"), "separator_cooling_water_valve": ("응축기 냉각수 밸브", "%"),
    "condenser_cooling_water_outlet_temperature": ("응축기 냉각수 출구 온도", "℃"), "separator_temperature": ("분리기 온도", "℃"),
    "separator_level": ("분리기 액위", "%"), "separator_underflow": ("분리기 아래 유량", "m³/h"), "compressor_work": ("압축기 동력", "kW"),
    "purge_flow": ("퍼지 유량", "kscmh"), "purge_valve": ("퍼지 밸브", "%"), "stripper_level": ("스트리퍼 액위", "%"),
    "stripper_temperature": ("스트리퍼 온도", "℃"), "stripper_steam_flow": ("스트리퍼 스팀 유량", "kg/h"), "stripper_underflow": ("생산량", "m³/h"),
    "reactor_cooling_water_inlet_temperature": ("반응기 냉각수 입구 온도", "℃"), "condenser_cooling_water_inlet_temperature": ("응축기 냉각수 입구 온도", "℃"),
    **{f"reactor_feed_{c}_concentration": (f"반응기 공급 {c} 농도", "mol%") for c in "ABCDEF"},
    **{f"purge_{c}_concentration": (f"퍼지 {c} 농도", "mol%") for c in "ABCDEFGH"}}
# 입력 이름의 꼬리: (계산 방법, 창 길이 h, 한국어 이름)
PARTS = {"now": ("last", 0, "지금 값"), "m30": ("mean", .5, "최근 30분 평균"), "m1": ("mean", 1, "최근 1시간 평균"), "m4": ("mean", 4, "최근 4시간 평균"),
         "s1": ("slope", 1, "최근 1시간 기울기"), "s4": ("slope", 4, "최근 4시간 기울기"), "sd1": ("std", 1, "최근 1시간 흔들림(표준편차)"),
         "room": ("room", 1, "한계까지 남은 여유"), "off": ("off", 1, f"{REACTOR_T}℃ 에서 벗어난 폭"), "dev": ("minus_usual", 1, "평소 값과의 차이")}
CONC_EVERY = 10  # 농도는 6분(10표본)마다 한 번만 바뀐다


def recipe(name):
    """입력 이름을 열과 계산 방법으로 푼다."""
    if name.startswith("pressure_hours_to_3000_"):
        hours = int(name.rsplit("_s", 1)[1])
        return {"name": name, "label": f"반응기 압력: 최근 {hours}시간 기울기로 3,000 kPa 에 닿기까지", "unit": "h", "column": "reactor_pressure",
                "calc": "hours_to_limit", "hours": hours, "every": 1, "limit": LIMIT["reactor_pressure"], "cap": FAR, "mean_hours": .5}
    column, part = name.rsplit("_", 1)
    (label, unit), (calc, hours, text) = LABELS[column], PARTS[part]
    more = {"room": {"limit": LIMIT.get(column)}, "off": {"center": REACTOR_T}}.get(part, {})
    return {"name": name, "label": f"{label}: {text}", "unit": unit + ("/h" if calc == "slope" else ""), "column": column, "calc": calc, "hours": hours,
            "every": CONC_EVERY if column in CONC else 1, **more}


def learned(split):
    """학습 운전에 있던 사고의 조합과, 조합마다 사고 번호별 세기의 최소·최대"""
    train = split[split.split == "train"]
    sets = {}
    for text in train[train.cause.isna()].idv.fillna("").unique():
        levels = {n: float(x) for n, x in (part.split(":") for part in text.split())}
        for n, x in levels.items():
            low, high = sets.setdefault(tuple(sorted(levels)), {}).get(n, (x, x))
            sets[tuple(sorted(levels))][n] = (min(low, x), max(high, x))
    onset = train[train.idv.notna() | train.cause.notna()].onset_h
    return {"conditions": VARIED, "accidents": [sets[k] for k in sorted(sets)], "other_causes": sorted(train.cause.dropna().unique()),
            "accident_start_h": [round(float(onset.min()), 1), round(float(onset.max()), 1)]}


assert TARGET["key"] == Y, "train.py 의 정답과 TARGET 이 다르다"
pipe, threshold = joblib.load(trained / "models.joblib")["fits"]["기본"]["로지스틱"]
scaler, line = pipe[0], pipe[-1]
usual = pd.read_csv(table_dir / "baseline.csv", encoding="utf-8-sig").set_index("unit")[SENSORS + CONC]
split = pd.read_csv(table_dir / "split.csv", encoding="utf-8-sig")
scores = pd.read_csv(trained / "scores.csv", encoding="utf-8-sig").query("method == '로지스틱' and by in ['합계', '호기']").set_index("group")
pr_auc = pd.read_csv(trained / "row_scores.csv", encoding="utf-8-sig").query("method == '로지스틱'").set_index("unit").pr_auc

inputs = [recipe(n) | {"coef": float(c), "mean": float(a), "scale": float(s)}
          for n, c, a, s in zip(pipe.feature_names_in_, line.coef_[0], scaler.mean_, scaler.scale_, strict=True)]
assert all(max(v["hours"], v.get("mean_hours", 0)) <= HISTORY for v in inputs), "HISTORY 보다 긴 기록을 쓰는 입력이 있다"
model = {
    "kind": "logistic", "target": TARGET, "horizon_h": HORIZON, "step_h": STEP, "history_h": HISTORY, "rows_per_hour": HOUR, "time_column": "time_h",
    "alarm": {"rule": "확률이 호기 문턱 이상이면 켜지고 아래면 꺼진다. 꺼진 줄이 merge_gap_steps 개 이하면 앞 경보가 이어진 것으로 센다", "merge_gap_steps": MERGE},
    "training": {"data": DATA, "runs": {k: int(n) for k, n in split.split.value_counts().items()},
                 "trained_on": date.fromtimestamp((trained / "models.joblib").stat().st_mtime).isoformat(), "exported_on": date.today().isoformat()},
    "learned": learned(split),
    "test_scores": {g: {"stops": int(r.n_stop), "alarm_on_8_to_4h_before_stop": r.on_8_4, "runs_without_stop": int(r.n_no_stop), "false_alarms_per_week": r.false_per_week,
                        "false_alarm_time_share": r.false_time_share, "row_pr_auc": pr_auc[g[0] if r.by == "호기" else g]} for g, r in scores.iterrows()},
    "plants": {str(u): {"threshold": threshold[u], "usual": row.to_dict()} for u, row in usual.iterrows()},
    "intercept": float(line.intercept_[0]), "inputs": inputs}
out.mkdir(parents=True, exist_ok=True)
(out / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
print(f"입력 {len(inputs)}개, 열 {len({v['column'] for v in inputs})}개, 호기 {list(model['plants'])} -> {out / 'model.json'}")
