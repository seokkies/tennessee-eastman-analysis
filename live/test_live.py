"""서버를 실제로 띄워 HTTP 로 조작하며 확인한다. 사용법: python test_live.py"""
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from conditions import CARDS, COLUMNS, DEFAULTS, PRESETS, REPRESENTATIVE, VARIABLES, card_values
import server
from server import DT, EVERY, RECORD, STOPS, VALVES, Monitor, Plant, _rule_entry, compute_onset_h, load_unit_normal, shown_pressure_alarm

URL = "http://127.0.0.1:8030"
ACCIDENT = {**DEFAULTS, **REPRESENTATIVE}
failed = []


def check(name, ok, detail=""):
    print("통과" if ok else "실패", name, detail, flush=True)
    if not ok:
        failed.append(name)


def get(path="/state"):
    with urllib.request.urlopen(URL + path, timeout=10) as response:
        return json.load(response)


def get_code(**headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(URL + "/state", headers=headers), timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def post_bytes(data, **headers):
    """(HTTP 코드, 답)"""
    request = urllib.request.Request(URL + "/control", data, {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def post(name, value, **headers):
    return post_bytes(json.dumps({"name": name, "value": value}).encode(), **headers)


def send(name, value):
    code, body = post(name, value)
    assert code == 200, (name, value, body)
    return body["step"]


def wait(until=lambda s: s["status"] != "running", each=lambda s: None):
    end = time.monotonic() + 300
    while time.monotonic() < end:
        s = get()
        each(s)
        if until(s):
            return s
        time.sleep(0.1)
    raise TimeoutError(f"300초 안에 끝나지 않음: {s}")


def start(combination):
    send("load", combination)
    send("restart", True)


def replay_plant(last, purge_from=None):
    """서버 없이 같은 조작을 정해진 스텝에 넣어 다시 계산한다."""
    plant = Plant(ACCIDENT)
    for k in range(last):
        if k == purge_from:
            plant.change(k, {**ACCIDENT, "purge_valve": 80})
        plant.step(k)
    return plant


def replay(last, purge_from=None):
    return replay_plant(last, purge_from).view()


def download():
    """엑셀 파일을 받아 {시트 이름: 줄 목록}으로 읽는다."""
    with urllib.request.urlopen(URL + "/download", timeout=120) as response:
        book = zipfile.ZipFile(io.BytesIO(response.read()))
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    texts = ["".join(t.text or "" for t in si.iterfind(".//x:t", ns)) for si in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
    sheets = {}
    for i, sheet in enumerate(ElementTree.fromstring(book.read("xl/workbook.xml")).iterfind(".//x:sheet", ns), 1):
        rows = sheets[sheet.get("name")] = []
        for row in ElementTree.fromstring(book.read(f"xl/worksheets/sheet{i}.xml")).iterfind(".//x:row", ns):
            cells = [(c.get("t"), c.findtext("x:v", None, ns)) for c in row if c.find("x:v", ns) is not None]
            rows.append([texts[int(v)] if t == "s" else float(v) for t, v in cells])
    return sheets


def download_code():
    try:
        with urllib.request.urlopen(URL + "/download", timeout=120) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def same_rows(sheet, rows):
    return sheet[0] == COLUMNS and len(sheet) == len(rows) + 1 and np.array_equal(np.array(sheet[1:]), np.round(rows, 5))


def same_last(sheet, plant):
    """마지막 줄의 압력이 /state 의 끝 압력과, 밸브와 생산량이 화면 값과 같은지"""
    last = dict(zip(COLUMNS, sheet[-1]))
    return (round(last["반응기 압력 (kPa)"], 1) == (plant["stopped"] or {"pressure": plant["history"][-1]})["pressure"]
            and abs(last["생산량 (m³/h)"] - plant["values"]["stripper_underflow"]) < 0.01
            and abs(last["퍼지 밸브 (%)"] - plant["values"]["purge_valve"]) < 0.06)


def view(plant):
    return {key: plant[key] for key in ("stopped", "values", "history", "alarm_at")}


def to_accident_12h():
    start(PRESETS["대표 사고"])
    began = time.perf_counter()
    send("jump", 12)
    s = wait()
    assert s["hours"] == 12, s["hours"]
    return time.perf_counter() - began, s


def combination(**changes):
    return {"values": {}, "cards": [], "later": "production2", **changes}


def check_input():
    late = {"card": "late", "options": {"hours": 4, "cut": 30}}
    bad = [("purge_valve", "80"), ("purge_valve", True), ("purge_valve", [80]), ("production", None), ("seed", 1.5), ("unit", 5), ("unit", "1"), ("unit", True),
           ("overrides", 1), ("production_when", "later"), ("speed", 0), ("speed", float("nan")), ("jump", 49), ("jump", 0), ("run", 1), ("restart", []), ("restart", False),
           ("reset_all", 1), ("accident_4", 1), ("reactor_cw_rise_x", 1), ([], 1),
           ("card", "summer"), ("card", {**late, "on": 1}), ("card", {**late, "on": True, "more": 1}), ("card", {"card": "winter", "on": True, "options": {}}),
           ("card", {"card": ["late"], "on": True, "options": {}}), ("card", {"card": "late", "on": True, "options": {"hours": 4}}),
           ("card", {"card": "late", "on": True, "options": {"hours": 5, "cut": 30}}), ("card", {"card": "late", "on": True, "options": {"hours": 4, "cut": float("nan")}}),
           ("card", {"card": "representative", "on": True, "options": {}}),
           ("load", None), ("load", {"values": {}}), ("load", combination(values=[])), ("load", combination(later="seed")), ("load", combination(values={"nothing": 1})),
           ("load", combination(values={"seed": 0})), ("load", combination(values={"yac": float("inf")})), ("load", combination(cards=[late])),
           ("load", combination(cards=[{**late, "filled": ["seed"]}])), ("load", combination(cards=[{**late, "filled": [[]]}])),
           ("load", combination(cards=[{**late, "filled": []}] * 2))]
    for name, value in bad:
        code, _ = post(name, value)
        check(f"잘못된 값 거절 {name}={value}", code == 400, f"HTTP {code}")
    numbers = [v for v in VARIABLES.values() if v["kind"] == "number"]
    codes = {post(v["name"], x)[0] for v in numbers for x in (v["low"] - v["step"], v["high"] + v["step"], float("nan"), float("inf"), float("-inf"))}
    check(f"숫자 변수 {len(numbers)}개 모두 범위 밖과 NaN, 무한대 거절", codes == {400}, codes)
    for data in (b"{", b"[]", b"null", b'{"name": "run"}', b'{"name": "run", "value": true, "x": 1}', b"[" * 15000, b" " * 20001, b"\xff"):
        code, _ = post_bytes(data)
        check(f"깨진 본문 거절 {data[:20]}", code == 400, f"HTTP {code}")
    check("JSON 이 아닌 형식 거절", post("run", True, **{"Content-Type": "text/plain"})[0] == 415)
    check("다른 호스트 이름 거절", post("run", True, Host="example.com")[0] == 403 and get_code(Host="example.com") == 403)
    s = get()
    check("거절한 값은 상태를 바꾸지 않음", s["controls"] == DEFAULTS and s["step"] == 0 and s["status"] == "paused" and s["speed"] == 1800)
    listed = {v["name"]: v["default"] for v in get("/variables")["variables"]}
    check("화면에 보내는 변수 목록에 빠진 것이 없음", listed == DEFAULTS == s["controls"], f"{len(listed)}개")


def check_speed():
    for speed in (300, 1800, 3600):
        start(combination())
        send("speed", speed)
        send("run", True)
        time.sleep(1)
        first, began = get(), time.perf_counter()
        wait(lambda s: time.perf_counter() - began > 6)
        s, sec = get(), time.perf_counter() - began
        actual = (s["step"] - first["step"]) * DT * 3600 / sec
        check("배속을 따라감", speed * 0.98 < actual < speed * 1.02, f"요청 {speed}배, 실제 {actual:.0f}배")


def check_live_change():
    sec, s = to_accident_12h()
    print(f"참고 12시간까지 {sec:.1f}초 (두 운전, 약 {12 * 3600 / sec:.0f}배속)", flush=True)
    check("손댄 것이 없으면 1호기·기준 환경과 견줌", s["reference"]["kind"] == "base" and view(s["mine"]) == view(s["reference"]))
    send("speed", 1800)
    send("run", True)
    time.sleep(1)
    before = get()
    began = time.perf_counter()
    at = send("purge_valve", 80)
    s = get()
    while s["step"] <= at and time.perf_counter() - began < 30:
        s = get()
    delay = time.perf_counter() - began
    check("바꾼 값이 0.5초 안의 스텝에 들어감", at - before["step"] < 500, f"{at - before['step']}스텝 뒤")
    check("도는 중에 바꾼 값이 화면 값에 나타남",
          before["status"] == "running" and before["mine"]["values"]["purge_valve"] == 100
          and s["mine"]["values"]["purge_valve"] == 80 and s["reference"]["values"]["purge_valve"] == 100, f"{delay * 1000:.0f}ms 뒤")
    check("손대면 손대지 않은 운전과 견줌", s["reference"]["kind"] == "hands_off")
    step = send("seed", 2)
    s = get()
    check("도는 중에 바꾼 시드는 다음 운전으로 미룸", step is None and s["pending"] and s["seed"] == 1 and s["controls"]["seed"] == 2)
    send("seed", 1)
    time.sleep(1)
    send("run", False)
    s = get()
    check("답으로 받은 스텝부터 적용한 재계산과 완전히 같음", view(s["mine"]) == replay(s["step"], at), f"{at}번째 스텝에 적용, {s['step']}까지")
    check("한 스텝 늦게 적용한 재계산과는 다름", view(s["mine"]) != replay(s["step"], at + 1))
    check("손대지 않은 쪽은 조작에 영향 없음", view(s["reference"]) == replay(s["step"]))


def check_download():
    start(PRESETS["대표 사고"])
    check("시작 전에는 받을 기록이 없음", get()["recorded"] == 0 and download_code() == 409)
    send("jump", 12)
    s = wait()
    book = download()
    names = ["읽는 법", "그래프", "내 운전", "1호기·기준 환경이라면", "바꾼 기록"]
    check("시트 이름과 순서", list(book) == names, list(book))
    check("12시간이면 1,200줄에 시각, 센서 41, 밸브 12, 냉각수 입구 온도 2", s["recorded"] == 1200 and len(COLUMNS) == 56
          and all(len(book[n]) == 1201 and {len(row) for row in book[n]} == {56} for n in names[2:4]))
    check("마지막 줄이 화면 값과 같음", same_last(book["내 운전"], s["mine"]) and same_last(book["1호기·기준 환경이라면"], s["reference"]))
    check("압력이 화면의 압력 그래프와 같음", [round(row[COLUMNS.index("반응기 압력 (kPa)")], 1) for row in book["내 운전"][10::10]] == s["mine"]["history"][1:])
    check("바꾼 것이 없으면 없다고 적음", len(book["바꾼 기록"]) == 2 and "바꾼 값이 없다" in book["바꾼 기록"][1][0], book["바꾼 기록"])

    send("speed", 3600)
    send("run", True)
    at = send("purge_valve", 80)
    time.sleep(1)
    before, began = get(), time.perf_counter()
    book = download()
    sec, after = time.perf_counter() - began, get()
    mine, other = book["내 운전"], book["손대지 않았다면"]
    check("도는 중에 받아도 두 운전의 시각이 같고 빠진 줄이 없음", before["status"] == after["status"] == "running"
          and [row[0] for row in mine[1:]] == [row[0] for row in other[1:]] == [round((i + 1) * DT * EVERY, 5) for i in range(len(mine) - 1)]
          and before["step"] // EVERY <= len(mine) - 1 <= after["step"] // EVERY, f"{len(mine) - 1}줄, {sec:.1f}초 걸림")
    speed = (after["step"] - before["step"]) * DT * 3600 / sec
    print(f"참고 받는 동안 요청 3600배, 실제 {speed:.0f}배", flush=True)
    wait(lambda s: s["mine"]["stopped"])
    s = wait()
    book = download()
    mine, other = replay_plant(s["step"], at), replay_plant(s["step"])
    check("갈라진 두 운전의 기록이 각각 따로 다시 계산한 것과 같음", same_rows(book["내 운전"], mine.rows) and same_rows(book["손대지 않았다면"], other.rows)
          and not same_rows(book["내 운전"], other.rows), f"{len(mine.rows)}줄과 {len(other.rows)}줄")
    check("정지한 운전은 정지 시각에서 끝남", all(abs(book[n][-1][0] - s[key]["stopped"]["hours"]) < 1e-4 and same_last(book[n], s[key])
          for n, key in (("내 운전", "mine"), ("손대지 않았다면", "reference"))), f"{book['내 운전'][-1][0]}, {book['손대지 않았다면'][-1][0]}")
    check("바꾼 기록", book["바꾼 기록"][1:] == [[round(at * DT, 4), "퍼지 밸브", "80%"]], book["바꾼 기록"])
    guide = " ".join(str(x) for row in book["읽는 법"] for x in row)
    check("읽는 법에 두 운전의 결과가 있음", s["result"]["text"] in guide and re.search(r"19\.8\d", guide), s["result"]["text"])

    send("restart", True)
    check("처음부터 다시 하면 기록이 빔", get()["recorded"] == 0 and download_code() == 409)
    send("jump", 0.5)
    wait()
    book = download()
    check("다시 시작한 기록에 앞 운전이 섞이지 않음", len(book["내 운전"]) == 51 and "바꾼 값이 없다" in str(book["바꾼 기록"][1][0]))


def stopped_at(plant, hours):
    return bool(plant["stopped"]) and plant["stopped"]["kind"] == "shutdown" and round(plant["stopped"]["hours"], 2) == hours


def check_stops():
    differ = []
    to_accident_12h()
    send("jump", 48)
    s = wait(each=lambda s: differ.append(s["step"]) if view(s["mine"]) != view(s["reference"]) else None)
    check("그대로 둠: 19.87시간 정지", stopped_at(s["mine"], 19.87) and s["result"]["kind"] == "shutdown" and s["tried"], s["result"])
    check("그대로 두면 정지까지 두 운전이 완전히 같음", not differ and view(s["mine"]) == view(s["reference"]))
    check("끝난 운전은 다시 돌리지 않음", post("run", True)[0] == 409 and post("jump", 48)[0] == 409)
    step = send("purge_valve", 80)
    after = get()
    check("끝난 뒤 바꾼 값은 다음 운전으로 미룸", step is None and after["pending"] and view(after["mine"]) == view(s["mine"]))

    to_accident_12h()
    send("purge_valve", 80)
    send("speed", 3600)
    send("run", True)
    s = wait(lambda s: s["mine"]["stopped"])
    check("12시간에 퍼지 80%: 16.36시간 정지 (1초에 1시간)", stopped_at(s["mine"], 16.36), s["result"])
    check("내 운전이 정지한 뒤 바꾼 값도 다음 운전으로 미룸", send("purge_valve", 50) is None and get()["pending"])
    live = wait()
    check("내 운전이 정지해도 견줄 쪽은 19.87시간까지 감", stopped_at(live["reference"], 19.87))

    start(combination(values={**REPRESENTATIVE, "purge_valve": 80, "purge_hours": 12}))
    send("jump", 48)
    s = wait()
    check("12시간을 미리 넣은 것과 그때 바꾼 것이 완전히 같음", view(s["mine"]) == view(live["mine"]) and view(s["reference"]) == view(live["reference"]) and s["tried"])

    to_accident_12h()
    send("production", 70)
    check("도중에 바꾼 운전은 안 돌려 본 것으로 표시", get()["tried"] is False)
    send("jump", 48)
    s = wait()
    check("12시간에 생산량 70%: 48시간까지 정지 없음", s["hours"] == 48 and s["mine"]["stopped"] is None and s["result"] == {"kind": "ok", "text": "48시간까지 정지 없음"},
          f"압력 최대 {max(s['mine']['history']):.0f}, 제품 {s['mine']['values']['stripper_underflow']:.1f}")
    check("감산해도 손대지 않은 쪽은 19.87시간 정지", stopped_at(s["reference"], 19.87))


TEMP = "reactor_temperature"


def small_monitor(controls=DEFAULTS):
    """평소 119~121(폭 2)인 반응기 온도 하나와, 시작 값 50% 라 평소 45~55% 로 보는 밸브 12개"""
    rules = [_rule_entry(TEMP, "반응기 온도", "공정값", True, "℃", 120, 119, 121)]
    return Monitor(1, rules, controls, {**{v: 50.0 for v in VALVES}, TEMP: 120.0, "feed_A_flow": 1.0})


def feed(m, rows, t0, values, manual=None):
    """t0 부터 0.01h 간격의 정규 줄을 rows 개 넣고 마지막 시각을 돌려준다. values 가 숫자면 온도 값."""
    values = values if isinstance(values, dict) else {TEMP: values}
    for i in range(rows):
        t = round(t0 + i * 0.01, 4)
        m.record_row(t, values, False, manual or {})
    return t


def lit(m, col=TEMP):
    return m.col_state[col]["active"]


def check_rows():
    """Monitor 에 만든 줄을 직접 넣는다. 조건이 없으면 판정은 2h 뒤 줄부터, 25줄(15분) 이어지면 켠다."""
    m = small_monitor()
    t = feed(m, 24, 2.01, 123.0)
    before = lit(m)
    feed(m, 1, t + 0.01, 123.0)
    check("범위 밖 24줄은 아직 안 켜지고 25줄째 켜짐", not before and lit(m))

    m = small_monitor()
    feed(m, 25, 2.00, 123.0)
    before = lit(m)
    feed(m, 1, 2.25, 123.0)
    check("판정 시작 시각에 끝나는 줄은 세지 않음", not before and lit(m))

    m = small_monitor()
    feed(m, 40, 2.01, 122.0)
    edge = lit(m)
    m = small_monitor()
    feed(m, 25, 2.01, 122.02)
    check("폭의 0.5배만큼 벗어난 것은 안 켜지고 넘으면 켜짐", not edge and lit(m))

    m = small_monitor()
    feed(m, 24, 2.01, 123.0)
    feed(m, 1, 2.25, 120.0)
    feed(m, 24, 2.26, 123.0)
    check("24줄 뒤 한 줄 돌아오면 처음부터 다시 셈", not lit(m))

    m = small_monitor()
    feed(m, 25, 2.01, 117.0)
    side = m.view(DEFAULTS, [], None, 2.25)["floors"]["reactor"]["primary"]["side_text"]
    m.record_row(2.255, {TEMP: 120.0}, False, {}, regular=False)
    stop = {"kind": "shutdown", "hours": 2.255, "message": STOPS["Low Reactor Pressure"]}
    check("낮으면 낮음으로 적고, 정지 줄에서 범위 안으로 돌아오면 꺼짐",
          side == "평소보다 낮음" and not lit(m) and not m.view(DEFAULTS, [], stop, 2.255)["floors"]["reactor"]["active"], side)

    m = small_monitor()
    t = feed(m, 24, 2.01, 123.0)
    m.record_row(t, {TEMP: 123.0}, False, {}, regular=False, new_row=False)
    again = lit(m)
    m.record_row(t + 0.005, {TEMP: 123.0}, False, {}, regular=False)
    check("이미 센 줄을 정지로 다시 넣으면 안 세고, 새 정지 줄은 한 줄로 셈", not again and lit(m))

    def valve(value, manual=None):
        m = small_monitor()
        feed(m, 25, 2.01, {"d_feed_valve": value}, manual)
        return m.col_state["d_feed_valve"]["saturated"], m.view(DEFAULTS, [], None, 2.25)

    ends = [valve(x)[0] for x in (99.6, 99.4, 0.4, 0.6)]
    check("밸브 끝단은 99.5% 넘거나 0.5% 밑일 때만", ends == [True, False, True, False], ends)
    _, auto = valve(99.9)
    _, held = valve(99.9, {"d_feed_valve": "manual"})
    check("사람이 고정한 밸브는 끝단이어도 더 못 막음으로 치지 않음",
          auto["saturated_valves"] == ["d_feed_valve"] and auto["summary_level"] == "sat"
          and held["saturated_valves"] == [] and held["summary_level"] != "sat" and held["valves"][0]["by"] == "사람이 바꿈",
          (auto["summary_text"], held["summary_text"]))

    m = small_monitor()
    feed(m, 25, 2.01, {"d_feed_valve": 70, "e_feed_valve": 90, "a_feed_valve": 80, "purge_valve": 75})
    order = [x["column"] for x in m.view(DEFAULTS, [], None, 2.25)["valves"]]
    check("밸브 꼬리표는 많이 벗어난 순서로 3개", order == ["e_feed_valve", "a_feed_valve", "purge_valve"], order)

    def baseline(controls, clean_until, change_at=None):
        """clean_until 까지는 유량 1, 그 뒤는 100 을 넣었을 때 남는 기준선"""
        m = small_monitor(DEFAULTS if change_at else controls)
        for i in range(600):
            t = round(0.01 * (i + 1), 4)
            if change_at is not None and abs(t - change_at) < 1e-9:
                m.update_onset(controls, t)
            m.record_row(t, {"feed_A_flow": 1.0 if t <= clean_until + 1e-9 else 100.0}, False, {})
        return m.baselines["feed_A_flow"]

    held_valve = {**DEFAULTS, "d_feed_valve": 60.0}
    bases = [baseline(DEFAULTS, 2.0), baseline({**DEFAULTS, "accident_8": 1, "accident_8_at": 5}, 5.0),
             baseline(held_valve, 0.0), baseline(held_valve, 1.0, change_at=1.0)]
    check("흐름 점 기준선은 조건이 켜지기 전 줄만 평균(바로 켜지면 시작 값)", bases == [1.0] * 4, bases)

    other = next(v for k, v in STOPS.items() if "Pressure" not in k)
    alarms = [shown_pressure_alarm(5), shown_pressure_alarm(4), shown_pressure_alarm(0, {"message": STOPS["High Reactor Pressure"]}),
              shown_pressure_alarm(0, {"message": STOPS["Low Reactor Pressure"]}), shown_pressure_alarm(0, {"message": other}),
              shown_pressure_alarm(5, {"message": "계산 발산"})]
    check("압력 경보는 5줄 이어진 문턱 넘김이나 압력 높음 정지만", alarms == [True, False, True, False, False, True], alarms)

    saved = server.__file__
    with tempfile.TemporaryDirectory() as tmp:
        tables = Path(tmp) / "tables"
        tables.mkdir()
        (tables / "unit98.csv").write_text("항목,값\n반응기 압력,2705\n", encoding="utf-8")
        rows = "".join(f"정상 한계(냉각 흔들림),{ko},숫자 아님,1,2,%\n" for ko in server.FROM_TABLE)
        (tables / "unit99.csv").write_text("구분,항목,값,아래,위,단위\n" + rows, encoding="utf-8")
        server.__file__ = str(Path(tmp) / "server.py")
        try:
            broken = [load_unit_normal(98), load_unit_normal(99)]
        finally:
            server.__file__ = saved
            for unit in (98, 99):
                server._NORMAL_CACHE.pop(unit, None)
    check("열이 빠지거나 숫자가 깨진 평소 범위 표는 None", broken == [None, None], broken)


def recount_alarm(plant):
    """기록한 압력만으로 다시 센 3D 압력 경보 구간. 2h 뒤 2708kPa 를 넘는 줄이 5줄 이어지면 켠다."""
    col, last = RECORD.index("reactor_pressure"), len(plant.rows) - 1
    spans, run, before = [], 0, False
    for i, row in enumerate(plant.rows):
        t, pressure = round(float(row[0]), 4), float(row[col])
        if plant.stopped and i == last:
            on = run >= 5 or plant.stopped["message"] == STOPS["High Reactor Pressure"]
        else:
            run = run + 1 if t - DT >= 2 and pressure > 2708 else 0
            on = run >= 5
        if on and before:
            spans[-1][1] = t
        elif on:
            spans.append([t, t])
        before = on
    return spans


def run_plant(controls, hours=48):
    plant = Plant(controls, track_monitor=True)
    for k in range(round(hours / DT)):
        plant.step(k)
        if plant.stopped:
            break
    return plant


def check_monitor():
    """3D 꼬리표·바닥 빛 판정. 서버 없이 Plant 로 대표 사고를 정지까지 돌린다."""
    plant = run_plant(ACCIDENT)
    v = plant.monitor_view([], plant.stopped["hours"])
    first = min(s[0][0] for s in v["spans"].values() if s)
    check("판정은 사고 시각부터 15분이 지나야 켜짐", v["onset_h"] == 8 and 8.25 - 1e-9 <= first <= 9, f"처음 {first}h")
    check("대표 사고에서 반응기 바닥 빛이 가장 먼저 켜짐", v["spans"]["reactor"][0][0] == first, v["spans"])
    alarm = v["spans"]["reactor_alarm"]
    check("압력 경보 줄은 경보 시각부터, 기록한 압력으로 다시 센 것과 같음",
          bool(alarm) and alarm[0][0] == round(plant.alarm_at, 4) and alarm == recount_alarm(plant), alarm)
    check("정지하면 한 줄 상태가 정지", v["summary_level"] == "trip")
    check("손대지 않으면 사람이 바꾼 밸브가 없음", v["manual_valves"] == {} and bool(v["valves"]) and all(x["by"] is None for x in v["valves"]))

    plant = run_plant({**ACCIDENT, "purge_habit": 2}, 14)
    alarm = plant.monitor_view([], 14)["spans"]["reactor_alarm"]
    again = [s for s in alarm if plant.alarm_at < s[0] < plant.alarm_at + 2]  # 첫 경보 뒤 2시간 붙잡는 사이에 다시 켜짐
    check("퍼지를 붙잡는 동안에도 문턱 위면 압력 경보가 켜져 있음", bool(again) and alarm == recount_alarm(plant), alarm)

    wrong = card_values("wrong", {"action": "purge", "hours": 1})
    plant = Plant({**ACCIDENT, **wrong}, track_monitor=True)
    for k in range(round(12 / DT)):
        plant.step(k)
    v = plant.monitor_view([{"card": "wrong", "options": {}, "filled": list(wrong)}], 12)
    check("잘못 만진 작업자의 퍼지는 그 카드 이름으로 적음", v["manual_valves"] == {"purge_valve": f"{CARDS['wrong']['label']}가 바꿈"}, v["manual_valves"])
    v = plant.monitor_view([], 12)
    check("카드 없이 손으로 넣은 퍼지는 사람이 바꿈", v["manual_valves"] == {"purge_valve": "사람이 바꿈"}, v["manual_valves"])
    check("자리잡는 2시간은 판정하지 않음", compute_onset_h(DEFAULTS) == 2 and compute_onset_h({**DEFAULTS, "accident_8": 1, "accident_8_at": 0}) == 2)


def main():
    check_rows()
    check_monitor()
    server = subprocess.Popen([sys.executable, Path(__file__).parent / "server.py"], stdout=subprocess.PIPE)
    try:
        assert server.stdout.readline(), "서버가 뜨지 않음"
        check("/state 에 3D 판정 monitor 가 있음", isinstance(get().get("monitor"), dict))
        check_input()
        check_speed()
        check_live_change()
        check_stops()
        check_download()
    finally:
        server.kill()
    print("모두 통과" if not failed else f"실패 {len(failed)}건: {failed}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
