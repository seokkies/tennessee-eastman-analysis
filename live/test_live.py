"""서버를 실제로 띄워 HTTP 로 조작하며 확인한다. 사용법: python test_live.py"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from server import DEFAULTS, DT, Plant

URL = "http://127.0.0.1:8030"
failed = []


def check(name, ok, detail=""):
    print("통과" if ok else "실패", name, detail, flush=True)
    if not ok:
        failed.append(name)


def state():
    with urllib.request.urlopen(URL + "/state", timeout=10) as response:
        return json.load(response)


def get_code(**headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(URL + "/state", headers=headers), timeout=10) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def post(name, value, **headers):
    """(HTTP 코드, 답)"""
    request = urllib.request.Request(URL + "/control", json.dumps({"name": name, "value": value}).encode(),
                                     {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def send(name, value):
    code, body = post(name, value)
    assert code == 200, (name, value, body)
    return body["step"]


def wait(until=lambda s: s["status"] != "running", each=lambda s: None):
    end = time.monotonic() + 300
    while time.monotonic() < end:
        s = state()
        each(s)
        if until(s):
            return s
        time.sleep(0.1)
    raise TimeoutError(f"300초 안에 끝나지 않음: {s}")


def replay(last, purge_from):
    """서버 없이 같은 조작을 정해진 스텝에 넣어 다시 계산한다."""
    plant = Plant()
    for k in range(last):
        accident = k >= round(8 / DT)
        plant.step(k, {**DEFAULTS, "A_feed_loss": accident, "B_composition": accident,
                       "purge_valve": 80 if k >= purge_from else None})
    return plant.view()


def to_accident_12h():
    send("restart", "accident")
    began = time.perf_counter()
    send("jump", 12)
    s = wait()
    assert s["hours"] == 12, s["hours"]
    return time.perf_counter() - began, s


def check_input():
    for name, value in (("purge_valve", 101), ("purge_valve", -1), ("purge_valve", "80"), ("purge_valve", True),
                        ("purge_valve", float("nan")), ("production_target", 49), ("production_target", None),
                        ("speed", 0), ("jump", 49), ("run", 1), ("A_feed_loss", 1), ("restart", []), ("d_feed_valve", 50), ([], 1)):
        code, _ = post(name, value)
        check(f"잘못된 값 거절 {name}={value}", code == 400, f"HTTP {code}")
    check("JSON 이 아닌 형식 거절", post("run", True, **{"Content-Type": "text/plain"})[0] == 415)
    check("다른 호스트 이름 거절", post("run", True, Host="example.com")[0] == 403 and get_code(Host="example.com") == 403)
    s = state()
    check("거절한 값은 상태를 바꾸지 않음", s["controls"] == DEFAULTS and s["step"] == 0)


def check_speed():
    for speed in (300, 1800, 3600):
        send("restart", "normal")
        send("speed", speed)
        send("run", True)
        time.sleep(1)
        first, began = state(), time.perf_counter()
        wait(lambda s: time.perf_counter() - began > 6)
        s, sec = state(), time.perf_counter() - began
        actual = (s["step"] - first["step"]) * DT * 3600 / sec
        check("배속을 따라감", speed * 0.98 < actual < speed * 1.02, f"요청 {speed}배, 실제 {actual:.0f}배")


def check_live_change():
    sec, s = to_accident_12h()
    print(f"참고 12시간까지 {sec:.1f}초 (두 운전, 약 {12 * 3600 / sec:.0f}배속)", flush=True)
    check("손대지 않으면 12시간에 두 운전이 완전히 같음", s["mine"] == s["untouched"])
    send("speed", 1800)
    send("run", True)
    time.sleep(1)
    before = state()
    began = time.perf_counter()
    at = send("purge_valve", 80)
    s = state()
    while s["step"] <= at and time.perf_counter() - began < 30:
        s = state()
    delay = time.perf_counter() - began
    check("바꾼 값이 0.5초 안의 스텝에 들어감", at - before["step"] < 500, f"{at - before['step']}스텝 뒤")
    check("도는 중에 바꾼 값이 화면 값에 나타남",
          before["status"] == "running" and before["mine"]["values"]["purge_valve"] == 100
          and s["mine"]["values"]["purge_valve"] == 80 and s["untouched"]["values"]["purge_valve"] == 100, f"{delay * 1000:.0f}ms 뒤")
    time.sleep(1)
    send("run", False)
    s = state()
    check("답으로 받은 스텝부터 적용한 재계산과 완전히 같음", s["mine"] == replay(s["step"], at), f"{at}번째 스텝에 적용, {s['step']}까지")
    check("한 스텝 늦게 적용한 재계산과는 다름", s["mine"] != replay(s["step"], at + 1))
    check("손대지 않은 쪽은 조작에 영향 없음", s["untouched"] == replay(s["step"], s["step"]))


def stopped_at(plant, hours):
    return plant["stopped"] and plant["stopped"]["kind"] == "shutdown" and round(plant["stopped"]["hours"], 2) == hours


def check_stops():
    differ = []
    to_accident_12h()
    send("jump", 48)
    s = wait(each=lambda s: differ.append(s["step"]) if s["mine"] != s["untouched"] else None)
    check("손대지 않음: 19.86시간 정지", stopped_at(s["mine"], 19.86), s["mine"]["stopped"])
    check("손대지 않으면 정지까지 두 운전이 완전히 같음", not differ and s["mine"] == s["untouched"])
    check("정지 뒤 조작 거절", post("purge_valve", 80)[0] == 409 and post("run", True)[0] == 409)

    to_accident_12h()
    send("purge_valve", 80)
    send("speed", 3600)
    send("run", True)
    s = wait(lambda s: s["mine"]["stopped"])
    check("퍼지 80%: 16.34시간 정지 (1초에 1시간)", stopped_at(s["mine"], 16.34), s["mine"]["stopped"])
    check("내 운전만 정지해도 조작 거절", post("purge_valve", 50)[0] == 409)
    s = wait()
    check("내 운전이 정지해도 다른 쪽은 19.86시간까지 감", stopped_at(s["untouched"], 19.86))

    to_accident_12h()
    send("production_target", 70)
    send("jump", 48)
    s = wait()
    check("생산량 30% 감산: 48시간까지 정지 없음", s["hours"] == 48 and s["mine"]["stopped"] is None,
          f"압력 {s['mine']['values']['reactor_pressure']:.0f}, 제품 {s['mine']['values']['stripper_underflow']:.1f}")
    check("감산해도 손대지 않은 쪽은 19.86시간 정지", stopped_at(s["untouched"], 19.86))
    check("48시간에 끝난 뒤 조작 거절", post("purge_valve", 80)[0] == 409 and post("A_feed_loss", False)[0] == 409
          and state()["controls"] == s["controls"])


def main():
    server = subprocess.Popen([sys.executable, Path(__file__).parent / "server.py"], stdout=subprocess.PIPE)
    try:
        assert server.stdout.readline(), "서버가 뜨지 않음"
        check_input()
        check_speed()
        check_live_change()
        check_stops()
    finally:
        server.kill()
    print("모두 통과" if not failed else f"실패 {len(failed)}건: {failed}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
