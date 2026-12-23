"""예측을 붙인 운전과 모델 폴더 읽기를 확인한다. 서버는 띄우지 않는다. 사용법: python test_forecast.py"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import forecast
import server
from conditions import COLUMNS, DEFAULTS, REPRESENTATIVE
from forecast import Forecast, describe_model, judge, outside
from predict import MODEL, load, predict
from server import DT, RECORD, Session

failed = []


def check(name, ok, detail=""):
    print("통과" if ok else "실패", name, detail, flush=True)
    if not ok:
        failed.append(name)


def run(values, hours=48, changes=()):
    """changes 는 (시각, 변수, 값)"""
    s = Session()
    s.apply("load", {"values": values, "cards": [], "later": "production2"})
    s.apply("restart", True)
    for k in range(round(hours / DT)):
        for at, name, value in changes:
            if k == round(at / DT):
                s.apply(name, value)
        s.step()
        if s.ended or s.judged:
            break
    s.publish()
    return s


# 같은 조건을 따로 돌려 저장한 기록으로 계산한 값: 조건, 정지 시각, 첫 모델 경보, 시각마다 확률
SAVED = [
    ("대표 사고, 1호기", {**REPRESENTATIVE, "unit": 1, "seed": 7001}, 19.8645, 19.0, {4: 0.0002137, 16: 0.0000181, 18.5: 0.0144995, 19: 0.0427791, 19.5: 0.1132232}),
    ("한여름, 3호기", {"unit": 3, "seed": 7003, "reactor_cw_rise": 3, "condenser_cw_rise": 3, "cooling_swing": True}, None, None, {4: 0.0028558, 16: 0.0021561, 30: 0.0003281, 48: 0.0006972}),
]


def check_saved():
    runs = []
    for name, values, stop, first, expected in SAVED:
        s = run(values)
        got = {t: p for t, p, _ in s.state["forecast"]["points"]}
        gap = max(abs(got.get(t, 9) - p) for t, p in expected.items())
        stopped = s.mine.stopped and s.mine.stopped["hours"]
        check(f"{name}: 저장된 운전과 예측이 같음", gap < 3e-4 and stopped == stop and s.forecast.alarm_at == first, f"차이 최대 {gap:.1e}, 정지 {stopped}, 첫 경보 {s.forecast.alarm_at}")
        runs.append(s)
    return runs


def check_record(stopping, calm):
    rows = np.array(calm.mine.rows)
    cooling = rows[:, [RECORD.index(name) for name in server.COOLING]]
    check("기록에 냉각수 입구 온도 두 열이 더해짐", len(RECORD) == len(COLUMNS) == 56 and rows.shape == (4800, 56) and np.isfinite(rows).all())
    check("3호기 3도와 한여름 3도가 두 열에 나옴", np.allclose(cooling.mean(0), [41, 46], atol=0.1), cooling.mean(0).round(2))
    check("30분 표는 48시간에 96줄", len(calm.state["rows"]) == 96 and calm.state["rows"][0][0] == 0.5 and calm.state["rows"][-1][0] == 48)
    check("멈춘 운전의 표는 멈춘 순간에 끝남", abs(stopping.state["rows"][-1][0] - 19.8645) < 1e-3)
    check("시도 한 줄이 남고 처음부터를 눌러도 남음", [x["verdict"] for x in stopping.trials] == ["늦게 알림"] and (stopping.apply("restart", True), len(stopping.trials))[1] == 1)
    check("안 멈추고 조용한 운전", calm.trials[0]["verdict"] == "정지 없음 맞힘" and calm.trials[0]["stopped"] is None)
    count, original = [], forecast.predict
    forecast.predict = lambda *a: count.append(1) or original(*a)
    run({}, 6)
    forecast.predict = original
    check("예측은 30분에 한 번만 계산", len(count) == 12, f"6시간에 {len(count)}번")


def check_words():
    def points(*alarms, until=48):
        return [{"time_h": t / 2, "ready": t >= 8, "alarm": t / 2 in alarms} for t in range(1, until * 2 + 1)]

    def stop(hours, kind="shutdown"):
        return {"kind": kind, "hours": hours}

    for word, got in [
        ("미리 맞힘", judge(points(33), 8, 4, stop(40), 40)), ("미리 맞힘", judge(points(32), 8, 4, stop(40), 40)), ("미리 맞힘", judge(points(36), 8, 4, stop(40), 40)),
        ("늦게 알림", judge(points(36.5), 8, 4, stop(40), 40)), ("놓침", judge(points(), 8, 4, stop(40), 40)), ("놓침", judge(points(20), 8, 4, stop(40), 40)),
        ("헛경보", judge(points(20), 8, 4, None, 48)), ("정지 없음 맞힘", judge(points(), 8, 4, None, 48)),
        ("정지 없음 맞힘", judge(points(44), 8, 4, None, 48)),  # 끝 8시간의 경보는 세지 않는다
        ("헛경보", judge(points(10), 8, 4, None, 48, cut_at=12)), ("안 멈춤, 감산 뒤 경보 남음", judge(points(20), 8, 4, None, 48, cut_at=12)),
        ("안 멈춤, 감산 뒤 경보 남음", judge(points(10, 20), 8, 4, None, 48, cut_at=12)), ("정지 없음 맞힘", judge(points(), 8, 4, None, 48, cut_at=12)),
        ("미리 맞힘", judge(points(33), 8, 4, stop(40), 40, cut_at=34)),  # 감산하고도 멈추면 정지 쪽 판정을 쓴다
        ("헛경보", judge(points(12), 8, 4, None, 48, cut_at=12)),  # 감산을 시작한 그 시각의 경보는 감산 전 기록으로 계산한다
        ("판정 못 함", judge(points(6, until=10), 8, 4, stop(10), 10)), ("판정 못 함", judge(points(33), 8, 4, stop(40, "error"), 40)),
        ("늦게 알림", judge(points(38.5), 4, 4, stop(40), 40)),
    ]:
        check(f"결과 낱말: {word}", got == word, got)


def check_learned():
    learned = load(str(MODEL))["learned"]
    c = {**DEFAULTS, "accident_6": 1, "accident_2": 0.25}
    for name, values, inside in [
        ("기준 조건", DEFAULTS, True), ("배운 세기의 사고", c, True), ("배운 세기, 다른 시각과 호기", {**c, "unit": 3, "seed": 9, "accident_6_at": 2, "cooling_swing": True}, True),
        ("배운 것보다 센 사고", {**c, "accident_2": 1}, False), ("배운 것보다 약한 사고", {**c, "accident_6": 0.5}, False), ("없던 조합", {**c, "accident_13": 0.25}, False),
        ("없던 사고", {**DEFAULTS, "accident_7": 1}, False), ("한여름", {**DEFAULTS, "reactor_cw_rise": 3}, False), ("감산", {**c, "production": 70}, False),
    ]:
        reasons = outside(values, learned)
        check(f"배운 범위: {name}는 {'안' if inside else '밖'}", (not reasons) == inside, " ".join(reasons))
    s = run({}, 1, [(0.5, "reactor_cw_rise", 3), (0.7, "reactor_cw_rise", 0)])
    check("도중에 범위 밖으로 나갔다 오면 밖으로 남음", len(s.outside) == 1, s.outside)


def check_folder():
    with tempfile.TemporaryDirectory() as folder:
        fake = Path(folder) / "model"
        shutil.copytree(MODEL, fake)
        m = json.loads((fake / "model.json").read_text(encoding="utf-8"))
        a = json.loads((fake / "about.json").read_text(encoding="utf-8"))
        m["target"]["name"], m["horizon_h"], m["step_h"], m["history_h"], a["model"] = "6시간 안에 정지", 6, 1, 2, "가짜 모델"
        reach = {"label": "", "unit": "h", "column": "reactor_pressure", "calc": "hours_to_limit", "hours": 1, "every": 1, "limit": 3000, "cap": 100, "coef": -1, "mean": 10, "scale": 1}
        m["inputs"] = [{"name": "짧은 평균", **reach, "mean_hours": 0.5}, {"name": "긴 평균", **reach, "mean_hours": 2},
                       {"name": "지금 값", "label": "", "unit": "", "column": "feed_A_flow", "calc": "last", "hours": 0, "every": 1, "coef": 0.25, "mean": 0, "scale": 0.5}]
        m["intercept"] = 0
        for plant in m["plants"].values():
            plant["threshold"] = 0.5
        (fake / "model.json").write_text(json.dumps(m), encoding="utf-8")
        (fake / "about.json").write_text(json.dumps(a), encoding="utf-8")
        told = describe_model(fake)
        check("모델 파일을 바꾸면 이름과 숫자가 바뀜", (told["target"]["name"], told["horizon_h"], told["inputs"], told["about"]["model"], told["thresholds"]["1"]) == ("6시간 안에 정지", 6, 3, "가짜 모델", 0.5))
        rows = np.c_[np.arange(1, 701) / 100, np.ones((700, len(RECORD) - 1))]
        rows[:, RECORD.index("reactor_pressure")] = 2700 + 20 * rows[:, 0]
        f = Forecast(RECORD, fake)
        f.update(7, rows, 1)
        # 압력이 1시간에 20 씩 오르므로 3,000 까지 남은 시간은 짧은 평균으로 15.245 - t, 긴 평균으로 15.995 - t 다. 로짓은 2t - 10.74
        got = {t: p for t, p, _ in f.view()["points"]}
        gap = max(abs(got.get(t, 9) - 1 / (1 + np.exp(10.74 - 2 * t))) for t in range(2, 8))
        check("바꾼 모델의 확률이 손으로 푼 값과 같음", f.error is None and len(got) == 6 and gap < 1e-3 and f.alarm_at == 6 and f.horizon == 6, f.error or f"차이 최대 {gap:.1e}, 첫 경보 {f.alarm_at}")

        def refused(*args):
            try:
                predict(*args, folder=fake)
            except ValueError as error:
                return str(error)

        lost = rows.copy()
        lost[300, 0] = np.nan
        check("시각이 빈 기록과 모양이 다른 기록은 거절", refused(lost, RECORD, 1) and refused(rows.ravel(), RECORD, 1) and refused(np.c_[rows, rows], RECORD, 1), refused(lost, RECORD, 1))
        check("빈 기록은 예측 없음", predict([], RECORD, 1, folder=fake)["points"] == [])
        short = Path(folder) / "short"
        shutil.copytree(fake, short)
        (short / "model.json").write_text(json.dumps(m | {"history_h": 1}), encoding="utf-8")
        check("입력이 쓰는 기록보다 history_h 가 짧으면 이유를 남김", "history_h" in (Forecast(RECORD, short).error or ""), Forecast(RECORD, short).error)
        f = Forecast(RECORD[:-2])
        f.update(7, rows[:, :-2], 1)
        check("열이 모자라면 이유를 남기고 멈추지 않음", "reactor_cooling_water_inlet_temperature" in f.error and f.view()["points"] == [] and f.verdict(None, 48, None) == "판정 못 함", f.error)
        missing = Path(folder) / "none"
        check("모델 폴더가 없으면 이유를 남김", "읽지 못했" in describe_model(missing)["error"] and Forecast(RECORD, missing).error)


if __name__ == "__main__":
    check_words()
    check_learned()
    check_folder()
    check_record(*check_saved())
    print("모두 통과" if not failed else f"실패 {len(failed)}건: {failed}")
    sys.exit(bool(failed))
