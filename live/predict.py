"""운전 기록을 받아 예측 시각마다 확률과 경보를 돌려준다. numpy 만 쓴다.
무엇을 몇 시간 앞까지 어떤 입력으로 보는지는 모두 모델 폴더의 model.json 에서 읽는다."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name("model")


@lru_cache
def load(folder):
    """모델 파일을 읽고, 계산 방법과 창 길이가 같은 입력끼리 묶어 둔다."""
    m = json.loads((Path(folder) / "model.json").read_text(encoding="utf-8"))
    if m["kind"] != "logistic":
        raise ValueError(f"이 코드는 logistic 모델만 계산한다. 모델 파일의 종류: {m['kind']}")
    inputs = m["inputs"]
    for v in inputs:  # 기록이 모자라면 앞줄 대신 끝줄을 읽게 되므로 미리 막는다
        need = v["every"] / m["rows_per_hour"] if v["calc"] == "last" else max(v["hours"], v.get("mean_hours", 0))
        if need > m["history_h"]:
            raise ValueError(f"입력 {v['name']} 은 앞 {need:g}시간 기록을 쓰는데 history_h 는 {m['history_h']:g}시간이다")
    m["columns"] = list(dict.fromkeys(v["column"] for v in inputs))
    m["coef"], m["mean"], m["scale"] = (np.array([v[k] for v in inputs]) for k in ("coef", "mean", "scale"))
    groups = {}
    for i, v in enumerate(inputs):
        groups.setdefault((v["calc"], v["hours"], v["every"], v.get("mean_hours")), []).append(i)
    m["groups"] = [(*key, i, [m["columns"].index(inputs[j]["column"]) for j in i]) for key, i in groups.items()]
    return m


def slope(w, h):
    """창 안 직선의 기울기(시간당). h 는 표본 간격(시간)."""
    k = (np.arange(w.shape[1]) - (w.shape[1] - 1) / 2) * h
    return np.einsum("tkv,k->tv", w, k) / (k @ k)


def features(m, d, ends, usual):
    """ends 의 각 줄 수까지 나온 표본만으로 만든 입력. d 의 열은 m["columns"] 순서다."""
    per_hour, inputs = m["rows_per_hour"], m["inputs"]

    def window(hours, every, cols):
        return d[:, cols][ends[:, None] + np.arange(-round(hours * per_hour), 0, every)]

    X = np.empty((len(ends), len(inputs)))
    for calc, hours, every, mean_hours, i, cols in m["groups"]:
        def given(key):
            return np.array([inputs[j][key] for j in i], dtype=float)

        if calc == "last":
            X[:, i] = d[:, cols][ends - every]
            continue
        w = window(hours, every, cols)
        if calc == "mean":
            x = w.mean(1)
        elif calc == "slope":
            x = slope(w, every / per_hour)
        elif calc == "std":
            x = w.std(1, ddof=1)
        elif calc == "room":  # 한계까지 남은 여유
            x = given("limit") - w.max(1)
        elif calc == "off":  # 기준값에서 가장 멀리 벗어난 폭
            x = np.abs(w - given("center")).max(1)
        elif calc == "minus_usual":  # 그 호기의 평소 값과의 차이
            x = w.mean(1) - np.array([usual[inputs[j]["column"]] for j in i])
        elif calc == "hours_to_limit":  # 지금 기울기로 한계에 닿기까지. 오르지 않으면 cap
            s, cap = slope(w, every / per_hour), given("cap")
            room = given("limit") - window(mean_hours, every, cols).mean(1)
            x = np.clip(np.divide(room, s, out=np.full(s.shape, cap), where=s > 0), 0, cap)
        else:
            raise ValueError(f"모르는 입력 계산 방법: {calc}")
        X[:, i] = x
    return X.astype(np.float32)  # 학습표와 같은 자릿수


def score(m, X):
    """확률과, 입력마다 확률을 올린 몫(표준화 값 x 계수)"""
    push = (X - m["mean"]) / m["scale"] * m["coef"]
    return np.exp(-np.logaddexp(0, -(push.sum(1) + m["intercept"]))), push


def predict(rows, columns, unit, folder=MODEL, top=5):
    """rows 는 일정한 간격의 기록(한 줄이 한 시각), columns 는 그 열 이름, unit 은 호기 번호.

    반환값은 target, horizon_h, step_h, history_h, unit, threshold 와 points 다. points 는 step_h 마다 하나씩이고
    time_h, ready, probability, alarm, alarm_started(꺼져 있다가 새로 켜졌는지), reasons, message 를 담는다.
    reasons 는 확률을 많이 올린 입력부터 top 개까지의 name, label, push(올린 몫, 로그 오즈)다.
    ready 가 False 면 probability 와 alarm 은 None 이고 까닭이 message 에 있다."""
    m = load(str(folder))
    columns = list(columns)
    missing = [c for c in [m["time_column"], *m["columns"]] if c not in columns]
    if missing:
        raise ValueError(f"모델이 쓰는 열이 기록에 없다: {', '.join(missing)}")
    if len(set(columns)) != len(columns):
        raise ValueError("열 이름이 겹친다")
    if str(unit) not in m["plants"]:
        raise ValueError(f"모델이 모르는 호기: {unit} (아는 호기: {', '.join(m['plants'])})")
    plant, per_hour, need = m["plants"][str(unit)], m["rows_per_hour"], m["history_h"]

    d = np.asarray(rows, dtype=np.float32)
    if d.size and (d.ndim != 2 or d.shape[1] != len(columns)):
        raise ValueError(f"기록의 모양이 (줄, 열 {len(columns)}개)가 아니다: {d.shape}")
    d = d.reshape(-1, len(columns)).astype(float)
    late = ~(np.abs(d[:, columns.index(m["time_column"])] - np.arange(1, len(d) + 1) / per_hour) <= 1e-3)  # 시각이 NaN 이어도 걸린다
    if late[:-1].any():
        raise ValueError(f"기록이 1시간 {per_hour}줄 간격이 아니다: {late.argmax() + 1}번째 줄")
    if late.any():  # 멈춘 순간에 남긴 마지막 줄은 간격이 어긋난다
        d = d[:-1]
    d = d[:, [columns.index(c) for c in m["columns"]]]

    gap = round(m["step_h"] * per_hour)
    ends = np.arange(gap, len(d) + 1, gap)
    back = round(need * per_hour)
    holes = np.r_[0, np.cumsum(~np.isfinite(d).all(1))]
    full = ends >= back
    clean = holes[ends] == holes[np.maximum(ends - back, 0)]
    ready = full & clean
    p, push = score(m, features(m, d, ends[ready], plant["usual"]))

    on = np.zeros(len(ends), bool)
    on[ready] = p >= plant["threshold"]
    result, k = [], 0
    for i, end in enumerate(ends):
        point = {"time_h": float(end / per_hour), "ready": bool(ready[i]), "probability": None, "alarm": None, "alarm_started": None, "reasons": [], "message": ""}
        if ready[i]:
            best = np.argsort(-push[k])[:top]
            point |= {"probability": float(p[k]), "alarm": bool(on[i]),
                      "alarm_started": bool(on[i] and not on[max(0, i - m["alarm"]["merge_gap_steps"] - 1):i].any()),
                      "reasons": [{"name": m["inputs"][j]["name"], "label": m["inputs"][j]["label"], "push": float(push[k, j])} for j in best if push[k, j] > 0]}
            k += 1
        else:
            point["message"] = "아직 예측 못 함: " + ("기록에 빈 값이 있다" if full[i] else f"앞 {need:g}시간 기록이 필요하다")
        result.append(point)
    return {"target": m["target"], "horizon_h": m["horizon_h"], "step_h": m["step_h"], "history_h": need, "unit": unit,
            "threshold": plant["threshold"], "points": result}
