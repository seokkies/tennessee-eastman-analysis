"""테네시 이스트만 공정을 돌리면서 화면의 조작을 받는 서버. 내 운전과 손대지 않은 운전을 같은 시드로 함께 계산한다."""
import argparse
import json
import threading
import time
from concurrent.futures import Future
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from tep_studio import TEP_SCHEMA
from tep_studio.control.controller import RickerMultiLoopController
from tep_studio.simulation.core import TennesseeEastmanProcess

DT = 0.0005  # 한 스텝(시간). 결과를 확인한 간격이라 바꾸면 정지 시각부터 다시 맞춰 본다
SEED = 1
LAST = round(48 / DT)
ACCIDENT_STEP = round(8 / DT)
PUBLISH_SEC = 0.05

MEASUREMENTS = [v.name for v in TEP_SCHEMA.measurements]
VALVES = [v.name for v in TEP_SCHEMA.manipulated_variables]
HAND_VALVES = ("purge_valve", "reactor_cooling_water_valve", "separator_cooling_water_valve")
ACCIDENTS = {"A_feed_loss": 5, "B_composition": 1, "reactor_cooling_water_temperature": 3}  # 외란 배열의 자리
DEFAULTS = {"production_target": 100, **dict.fromkeys(HAND_VALVES), **dict.fromkeys(ACCIDENTS, False)}


def is_number(value, low, high):
    return type(value) in (int, float) and low <= value <= high


CHECKS = {
    "run": (lambda v: type(v) is bool, "true 또는 false"),
    "speed": (lambda v: is_number(v, 1, 36000), "1~36000"),
    "jump": (lambda v: is_number(v, DT, 48), "0 초과 48 이하(시간)"),
    "restart": (lambda v: v in ("normal", "accident"), "normal 또는 accident"),
    "production_target": (lambda v: is_number(v, 50, 100), "50~100(%)"),
    **dict.fromkeys(HAND_VALVES, (lambda v: v is None or is_number(v, 0, 100), "0~100(%) 또는 null(자동)")),
    **dict.fromkeys(ACCIDENTS, (lambda v: type(v) is bool, "true 또는 false")),
}


class Plant:
    def __init__(self):
        self.sim, self.controller = TennesseeEastmanProcess(), RickerMultiLoopController()
        self.measured, _ = self.sim.reset(mode="mode1", seed=SEED)
        self.controller.reset(self.measured, time=0.0)
        self.normal_setpoints = self.controller.setpoints
        self.production = 100
        self.valves = self.sim.state[38:50].copy()
        self.stopped = None

    def step(self, k, controls):
        if self.stopped:
            return
        if controls["production_target"] != self.production:
            self.production = controls["production_target"]
            rate = self.normal_setpoints.production_rate * (self.production / 100)
            self.controller.setpoints = replace(self.normal_setpoints, production_rate=rate)
        action = self.controller.compute_action(self.measured, time=k * DT)[0]
        for name in HAND_VALVES:
            if controls[name] is not None:
                action[VALVES.index(name)] = controls[name]
        disturbances = np.zeros(28)
        for name, i in ACCIDENTS.items():
            disturbances[i] = controls[name]
        try:
            result = self.sim.advance(action, control_interval=DT, disturbances=disturbances)
        except RuntimeError as error:  # 적분 발산. 공장이 안전 한계로 멈춘 것과 구분한다
            self.stopped = {"kind": "error", "hours": round(k * DT, 4), "message": str(error)}
            return
        self.measured, self.valves = result.measurements, result.implemented_action
        if result.shutdown_status["terminated"]:
            self.stopped = {"kind": "shutdown", "hours": round(result.time, 4), "message": result.shutdown_status["message"]}

    def view(self):
        values = dict(zip(MEASUREMENTS + VALVES, [*self.measured.tolist(), *self.valves.tolist()]))
        return {"stopped": self.stopped, "values": values}


class Session:
    """공장 상태는 loop 를 도는 스레드만 바꾼다. 다른 스레드는 send 로 부탁하고 state 를 읽는다."""

    def __init__(self):
        self.commands = SimpleQueue()
        self.speed = 1800
        self.restart("normal")
        self.publish()

    def restart(self, scenario):
        self.mine, self.untouched = Plant(), Plant()
        self.controls, self.scenario = dict(DEFAULTS), scenario
        self.k, self.running, self.until = 0, False, None

    @property
    def ended(self):
        return self.k >= LAST or bool(self.mine.stopped and self.untouched.stopped)

    def set_pace(self):
        self.pace_step, self.pace_time = self.k, time.perf_counter()

    def apply(self, name, value):
        if name == "restart":
            self.restart(value)
        elif name == "speed":
            self.speed = value
            self.set_pace()
        elif name in ("run", "jump"):
            if self.ended and value is not False:
                raise ValueError("끝난 운전입니다. 처음부터 다시 시작하세요.")
            if name == "jump" and round(value / DT) <= self.k:
                raise ValueError("이미 지난 시각입니다.")
            self.until = round(value / DT) if name == "jump" else None
            self.running = bool(value)
            self.set_pace()
        elif self.ended or self.mine.stopped:
            raise ValueError("정지했거나 끝난 운전은 조작할 수 없습니다. 처음부터 다시 시작하세요.")
        else:
            self.controls[name] = value

    def step(self):
        if self.scenario == "accident" and self.k == ACCIDENT_STEP:
            self.controls.update(A_feed_loss=True, B_composition=True)
        self.mine.step(self.k, self.controls)
        # 사고는 두 운전에 똑같이 넣고, 생산량과 밸브 조작은 내 운전에만 넣는다
        self.untouched.step(self.k, {**DEFAULTS, **{name: self.controls[name] for name in ACCIDENTS}})
        self.k += 1
        if self.ended or self.k == self.until:
            self.running, self.until = False, None
            self.publish()

    def publish(self):
        self.published = time.perf_counter()
        self.state = {
            "step": self.k,
            "hours": round(self.k * DT, 4),
            "status": "ended" if self.ended else "running" if self.running else "paused",
            "speed": self.speed,
            "jump_to": self.until and round(self.until * DT, 4),
            "controls": dict(self.controls),
            "mine": self.mine.view(),
            "untouched": self.untouched.view(),
        }

    def loop(self):
        while True:
            while self.running and self.commands.empty():
                now = time.perf_counter()
                steps_per_sec = self.speed / 3600 / DT
                due = self.pace_step + (now - self.pace_time) * steps_per_sec
                if self.until is not None or self.k < due:
                    self.step()
                    if due - self.k > 0.5 * steps_per_sec:  # 많이 밀리면 따라잡느라 화면이 튀지 않게 기준을 옮긴다
                        self.set_pace()
                else:
                    time.sleep(0.001)
                if now - self.published > PUBLISH_SEC:
                    self.publish()
            name, value, reply = self.commands.get()
            try:
                self.apply(name, value)
            except ValueError as error:
                reply.set_exception(error)
            else:
                self.publish()
                reply.set_result(self.k)

    def send(self, name, value):
        """조작을 넣고, 그 값이 처음 쓰이는 스텝 번호를 돌려준다."""
        reply = Future()
        self.commands.put((name, value, reply))
        return reply.result(timeout=10)


class Handler(BaseHTTPRequestHandler):
    session = None
    timeout = 10

    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        # 다른 사이트가 도메인을 이 PC 주소로 돌려 접근하는 것을 막는다
        if self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost"):
            return True
        self.reply(403, {"error": "127.0.0.1 이나 localhost 로 접속하세요."})
        return False

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            self.reply(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html")
        elif self.path == "/state":
            self.reply(200, self.session.state)
        else:
            self.reply(404, {"error": "없는 주소입니다."})

    def do_POST(self):
        if not self.local():
            return
        if self.path != "/control":
            return self.reply(404, {"error": "없는 주소입니다."})
        # JSON 형식만 받으면 다른 사이트의 요청은 브라우저의 사전 확인에서 막힌다
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "application/json 만 받습니다."})
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= 1000:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            name, value = body["name"], body["value"]
            valid, allowed = CHECKS[name]
        except (ValueError, KeyError, TypeError, RecursionError):
            return self.reply(400, {"error": '{"name": 조작 이름, "value": 값} 형식이 아니거나 모르는 이름입니다.'})
        if not valid(value):
            return self.reply(400, {"error": f"{name} 은 {allowed} 만 됩니다."})
        try:
            self.reply(200, {"step": self.session.send(name, value)})
        except ValueError as error:
            self.reply(409, {"error": str(error)})
        except TimeoutError:
            self.reply(503, {"error": "계산이 응답하지 않습니다."})

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8030)
    args = parser.parse_args()
    Handler.session = Session()
    web = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    print(f"http://127.0.0.1:{args.port}", flush=True)
    Handler.session.loop()  # 계산이 죽으면 서버도 같이 끝나 화면에 연결 끊김으로 드러난다


if __name__ == "__main__":
    main()
