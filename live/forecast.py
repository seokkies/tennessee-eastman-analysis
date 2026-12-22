"""도는 운전에 예측을 붙인다. 무엇을 몇 시간 앞까지 보는지, 무엇을 배웠는지는 모델 폴더에서 읽는다."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from conditions import ACCIDENTS, DEFAULTS, TIMING, VARIABLES, phrase
from predict import MODEL, load, predict


def describe_model(folder=MODEL):
    """모델 설명 단계에 보일 것. 계수처럼 화면에 쓰지 않는 값은 뺀다."""
    try:
        m = load(str(folder))
        about = json.loads((Path(folder) / "about.json").read_text(encoding="utf-8"))
        keys = ("target", "horizon_h", "step_h", "history_h", "training", "test_scores", "learned")
        return {**{k: m.get(k) for k in keys}, "thresholds": {u: p["threshold"] for u, p in m["plants"].items()}, "columns": len(m["columns"]),
                "inputs": len(m["inputs"]), "calculations": Counter(v["label"].split(": ", 1)[-1] for v in m["inputs"]).most_common(), "about": about}
    except Exception as error:  # 모델 파일이 어떻게 잘못됐든 공장 화면은 돌아야 한다
        return {"error": f"모델을 읽지 못했습니다. {type(error).__name__}: {error}"}


def outside(c, learned):
    """고른 조건 c 가운데 학습 자료에 없던 것을 이유와 함께 돌려준다. 비어 있으면 배운 범위 안이다."""
    if not learned:
        return ["모델 파일에 배운 범위가 적혀 있지 않습니다."]
    reasons = [phrase(name, c) for name, v in VARIABLES.items()
               if v["group"] != "accident" and name not in TIMING and name not in learned["conditions"] and c[name] != DEFAULTS[name]]
    reasons = [f"{text}: 학습 자료에 없던 조건입니다." for text in reasons]
    levels = {str(n): c[f"accident_{n}"] for n in ACCIDENTS if c[f"accident_{n}"]}
    if not levels:
        return reasons
    names = {n: VARIABLES[f"accident_{n}"]["label"] for n in levels}
    same = next((x for x in learned["accidents"] if x.keys() == levels.keys()), None)
    if same is None:
        reasons.append(f"{' + '.join(names.values())}: 학습 자료에 없던 사고 조합입니다." if len(levels) > 1 else f"{names[next(iter(levels))]}: 학습 자료에 없던 사고입니다.")
        return reasons
    for n, level in levels.items():
        low, high = same[n]
        if not low - 1e-9 <= level <= high + 1e-9:
            span = f"{low:g}" if low == high else f"{low:g}~{high:g}"
            reasons.append(f"{names[n]} 세기 {level:g}: 이 조합에서 배운 세기는 {span} 입니다.")
    return reasons


def judge(points, horizon, history, stopped, end, cut_at=None):
    """끝난 운전의 경보와 실제 결과를 견준다. 예고로 치는 때는 정지 horizon 시간 전부터 그 절반 전까지다."""
    near = horizon / 2
    on = [p["time_h"] for p in points if p["alarm"] and (not stopped or p["time_h"] <= stopped["hours"])]
    if stopped:
        if stopped["kind"] != "shutdown" or stopped["hours"] < history + horizon:
            return "판정 못 함"
        left = [stopped["hours"] - t for t in on]
        if any(near <= x <= horizon for x in left):
            return "미리 맞힘"
        return "늦게 알림" if any(x < near for x in left) else "놓침"
    # 끝에서 horizon 시간 안의 예측은 맞았는지 확인할 기록이 없다
    if not any(p["ready"] and p["time_h"] <= end - horizon for p in points):
        return "판정 못 함"
    on = [t for t in on if t <= end - horizon]
    if cut_at is not None and any(t > cut_at for t in on):
        return "안 멈춤, 감산 뒤 경보 남음"
    return "헛경보" if on else "정지 없음 맞힘"


class Forecast:
    """운전 하나의 예측. 예측 간격만큼 새 기록이 쌓였을 때만 다시 계산한다."""

    def __init__(self, columns, folder=MODEL):
        self.columns, self.folder = columns, str(folder)
        self.points, self.error, self.done = [], None, 0
        try:
            m = load(self.folder)
            self.step, self.horizon, self.history, self.learned = m["step_h"], m["horizon_h"], m["history_h"], m.get("learned")
        except Exception as error:
            self.fail(error)

    def fail(self, error):
        self.error = f"예측을 하지 못했습니다. {type(error).__name__}: {error}"
        print(self.error, flush=True)

    def update(self, t, rows, unit):
        if self.error or (due := int(t / self.step + 1e-6)) == self.done:
            return
        self.done = due
        try:
            self.points = predict(np.array(rows), self.columns, unit, self.folder)["points"]
        except Exception as error:
            self.fail(error)

    @property
    def alarm_at(self):
        return next((p["time_h"] for p in self.points if p["alarm"]), None)

    def outside(self, c):
        return [] if self.error else outside(c, self.learned)

    def verdict(self, stopped, end, cut_at):
        return "판정 못 함" if self.error else judge(self.points, self.horizon, self.history, stopped, end, cut_at)

    def view(self):
        last = self.points[-1] if self.points else None
        return {"error": self.error, "alarm_at": self.alarm_at, "last": last,
                "points": [[p["time_h"], p["probability"], p["alarm"]] for p in self.points if p["ready"]]}
