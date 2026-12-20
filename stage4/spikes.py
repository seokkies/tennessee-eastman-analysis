"""튄 값을 센서 오류, 사람 조작, 전조로 나누는 순서를 통계로만 지우는 방법과 견준다.
python spikes.py <단계> <자료 폴더> <출력 폴더>
단계는 scan(튐 찾기), learn(학습 운전으로 기준값), rehearse(검증 운전으로 예행), classify(채점),
model(처리한 자료로 다시 학습), moved(조작 360회를 모델에 넣기), collect(표) 순서다. scan, model, moved 는 끊겨도 이어 돈다.
튐 찾기, 관련 변수의 움직임, 빈자리 잇기는 뒤의 값을 쓴다. 모두 기록을 나중에 정리할 때의 방법이고 실시간 판정이 아니다."""
import hashlib
import sys
import zlib
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage3"))
from table import CONC, HOUR, INPUTS, SENSORS, features, row_times  # noqa: E402

SIGMA, CUT = 1.4826, 3.0  # MAD 를 표준편차로 바꾸는 배수, 벗어났다고 보는 배수
HALF_H = 1.0              # 앞뒤로 보는 시간(h)


def rolling_score(values, step_h, with_dev=False):
    """앞뒤 1시간 중앙값에서 벗어난 폭을 같은 창의 흩어진 폭(1.4826 x MAD)으로 나눈 값. 부호가 있다.
    기록 양 끝은 있는 값만 쓴다. MAD 가 0 인 창과 빈칸은 0 이다.
    with_dev 면 중앙값과의 차이도 같이 준다."""
    x = np.asarray(values, float)
    k = round(HALF_H / step_h)
    w = np.lib.stride_tricks.sliding_window_view(np.pad(x, k, constant_values=np.nan), 2 * k + 1)
    med, mad = np.full(len(x), np.nan), np.full(len(x), np.nan)
    full = np.convolve(np.isnan(np.pad(x, k, constant_values=np.nan)), np.ones(2 * k + 1), "valid") < .5
    if full.any():
        a = w[full]
        med[full] = np.partition(a, k, axis=1)[:, k]
        mad[full] = np.partition(np.abs(a - med[full, None]), k, axis=1)[:, k]
    part = ~full & ~np.isnan(x)
    if part.any():
        a = w[part]
        med[part] = np.nanmedian(a, axis=1)
        mad[part] = np.nanmedian(np.abs(a - med[part, None]), axis=1)
    z = np.divide(x - med, SIGMA * mad, out=np.zeros(len(x)), where=mad > 0)
    return (z, x - med) if with_dev else z


def rolling_outliers(values, step_h):
    """통계로만 고른 이상치. 앞뒤 1시간 중앙값에서 흩어진 폭의 3배 넘게 벗어난 곳이 참이다. 뒤 1시간을 쓰므로 사후 정리용이다."""
    return np.abs(rolling_score(values, step_h)) > CUT


# ---- 자료 ----

COLS = SENSORS + CONC
NS, N = len(SENSORS), len(COLS)
VALVES = ["a_feed_valve", "reactor_cooling_water_valve", "separator_cooling_water_valve", "purge_valve"]  # 제어기 지령이라 계기 고장을 넣지 않는다
METERS = [i for i, v in enumerate(SENSORS) if v not in VALVES]
CONC_STEP = 10  # 농도는 6분마다 바뀐다
TABLES = Path(__file__).resolve().parent.parent / "stage1" / "tables"
REPEATS = range(5)
CORES = 4

LABELS = ["", "사람 조작", "설비 특성", "전조 의심", "센서 오류", "모름"]
MOVE, HABIT, PRECURSOR, SENSOR, UNKNOWN = range(1, 6)
METHODS = ["안 지움", "통계로만", "순서", "순서, 모름도 지움", "정답대로"]

# 덧씌우는 센서 오류. 현장 빈도 자료가 없어 정한 가정이다
SPIKES, STUCKS, SHIFTS = 6, 2, 2      # 정상 운전 한 번에 넣는 수
ZERO_SHARE = .25                      # 한 점 튐 가운데 0 을 가리키는 비율
FALSE_CHECKS = 2                      # 멀쩡한 계기를 점검한 기록 수(운전마다)

# 처리 순서의 기준
TOL_H = 10 / 60     # 조작 기록 앞뒤로 봐주는 시간
Q = .99             # 학습 쪽 정상 운전 분포에서 '평소'로 보는 끝
STUCK_N = 10        # 같은 값이 이만큼(6분) 이어지면 멈춘 값. 정상 운전에서는 계기 값이 2번까지만 이어졌다
WIDEN = .2          # 학습 운전 전체의 범위를 폭의 20%씩 넓힌 밖은 낼 수 없는 값
CHECK_H = 1.0       # 점검 기록과 튐이 끝난 시각의 차이 허용
NEAR = round(HALF_H * HOUR)

# (조작 기록 누락, 어긋남 분, 오류 쪽 점검 기록 비율)
LOGS = [(m, s, 1.0) for m in (0, .1, .3) for s in (0, 10, 30)] + [(1.0, 0, 1.0)]
CHECKS = [(0, 0, .5), (0, 0, 0.0)]


def read_run(path):
    with np.load(path) as z:
        d, c = z["data"], list(z["cols"])
    return d[:, [c.index(v) for v in COLS]].astype(float)


def column(X, j):
    """열 하나를 실제로 값이 바뀌는 간격으로 준다: 값, 간격(시간), 원래 표본 수로 되돌리는 배수."""
    return (X[:, j], 1 / HOUR, 1) if j < NS else (X[::CONC_STEP, j], CONC_STEP / HOUR, CONC_STEP)


def groups(flag, sign):
    """이어진 같은 방향의 튐을 하나로 묶은 시작과 끝(끝은 포함하지 않는다)."""
    s = np.where(flag, sign, 0)
    e = np.flatnonzero(np.diff(np.r_[0, s, 0]))
    a, b = e[:-1], e[1:]
    keep = s[a] != 0 if len(a) else np.zeros(0, bool)
    return a[keep], b[keep]


def find(X, j):
    """열 하나에서 통계 기준으로 고른 튐. 열은 col, start, end, sign, size(앞뒤 1시간 중앙값과의 가장 큰 차이)."""
    x, h, k = column(X, j)
    z, dev = rolling_score(x, h, True)
    a, b = groups(np.abs(z) > CUT, np.sign(z))
    size = np.maximum.reduceat(np.abs(np.r_[dev, 0]), np.c_[a, b].ravel())[::2] if len(a) else np.zeros(0)
    return np.c_[np.full(len(a), j), a * k, np.minimum(b * k, len(X)), np.sign(z[a]), size]


def scan_one(job):
    """튐을 찾아 운전마다 파일로 남긴다. 다시 돌리면 없는 것만 한다."""
    src, out = job
    if not out.exists():
        X = read_run(src)
        E = np.vstack([find(X, j) for j in range(N)])
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, events=E.astype("float32"), low=X.min(0), high=X.max(0))
        tmp.replace(out)


# ---- 센서 오류와 기록 ----

def overlay(X, unit, H, g):
    """정상 운전에 센서 오류를 덧씌운다. 손댄 사본과 위치(col, start, end, 종류)를 준다."""
    Y, rows = X.copy(), []
    kinds = ["한 점 튐"] * SPIKES + ["멈춘 값"] * STUCKS + ["치우친 값"] * SHIFTS
    for j, kind in zip(g.choice(METERS, len(kinds), replace=False), kinds):
        a, sign, sd = int(g.integers(4 * HOUR, 64 * HOUR)), g.choice([-1, 1]), H["sd"][unit - 1, j]
        if kind == "한 점 튐":
            b, zero = a + 1, g.random() < ZERO_SHARE
            Y[a, j] = 0 if zero else X[a, j] + sign * g.uniform(5, 20) * sd
        elif kind == "멈춘 값":
            b = a + int(g.uniform(.5, 4) * HOUR)
            Y[a:b, j] = X[a, j]
        else:
            b = a + int(g.uniform(1, 8) * HOUR)
            Y[a:b, j] += sign * g.uniform(3, 10) * sd
        rows.append((j, a, b, kind))
    return Y, rows


def move_log(moves, missing, shift_min, g):
    """조작 기록. 누락과 어긋남을 넣는다. 같은 난수에서 누락 비율만 올리면 빠지는 줄이 늘기만 한다."""
    u, sign = g.random(len(moves)), g.choice([-1, 1], len(moves))
    return [(kind, a + s * shift_min / 60) for (kind, a), p, s in zip(moves, u, sign) if p >= missing]


def check_log(errors, keep, g):
    """계기 점검 기록: (열, 시각). 오류가 끝난 때 적은 줄과, 멀쩡한 계기를 점검한 줄이 섞인다."""
    u = g.random(len(errors))
    return [(j, b / HOUR) for (j, a, b, _), p in zip(errors, u) if p < keep] + [(int(g.choice(METERS)), g.uniform(4, 72)) for _ in range(FALSE_CHECKS)]


# ---- 정한 순서 ----

def moving(X, unit, H):
    """앞뒤 15분 평균이 그 호기의 평소 값에서 벗어난 정도."""
    k = HOUR // 4
    c = np.cumsum(np.vstack([np.zeros(N), X]), 0)
    i = np.arange(len(X))
    a, b = np.maximum(i - k, 0), np.minimum(i + k, len(X))
    return np.abs((c[b] - c[a]) / (b - a)[:, None] - H["mean"][unit - 1]) / H["sd30"][unit - 1]


def context(E, X, unit, H):
    """튐마다 앞뒤 1시간의 튄 점 수, 같은 방향으로 되풀이된 다른 튐 수, 관련 변수가 벗어난 정도."""
    M = moving(X, unit, H)
    col, a, b = E[:, 0].astype(int), E[:, 1].astype(int), E[:, 2].astype(int)
    near, same = np.zeros(len(E)), np.zeros(len(E))
    for j in np.unique(col):
        i = np.flatnonzero(col == j)
        at = np.zeros((3, len(X) + 1))
        np.add.at(at[0], a[i], (b - a)[i])
        np.add.at(at[1], a[i][E[i, 3] > 0], 1)
        np.add.at(at[2], a[i][E[i, 3] < 0], 1)
        c = np.hstack([np.zeros((3, 1)), np.cumsum(at, 1)])
        lo, hi = np.maximum(a[i] - NEAR, 0), np.minimum(a[i] + NEAR + 1, len(X))
        near[i] = c[0, hi] - c[0, lo]
        s = np.where(E[i, 3] > 0, 1, 2)
        same[i] = c[s, hi] - c[s, lo] - 1
    return near, same, np.where(H["related"][col], M[a], 0).max(1) if len(E) else np.zeros(0)


def in_order(X, unit, E, H, moves, checks):
    """튐마다 조작 기록, 설비 특성, 함께 움직인 값, 계기 문제 순서로 확인해 표본 x 열의 표시를 준다.
    moves 는 (조작, 시작 시각), checks 는 (열, 시각) 기록이다. 정지 여부나 덧씌운 위치는 받지 않는다."""
    stuck = []
    for j in METERS:
        e = np.flatnonzero(np.r_[True, np.diff(X[:, j]) != 0, True])
        stuck += [(j, a, b, 0, np.inf) for a, b in zip(e[:-1], e[1:]) if b - a >= STUCK_N]
    E = np.vstack([E, np.array(stuck).reshape(-1, 5)])
    col, a, b = E[:, 0].astype(int), E[:, 1].astype(int), E[:, 2].astype(int)
    is_stuck, u = E[:, 3] == 0, unit - 1
    near, same, around = context(E, X, unit, H)

    by_move = np.zeros(len(E), bool)
    for kind, t in moves:
        last = t + H["last"][kind][u, col]
        by_move |= (a / HOUR >= t - TOL_H) & (b / HOUR <= last + TOL_H)
    habit = ~is_stuck & (E[:, 4] <= H["size"][u, col]) & (near <= H["near"][u, col])
    together = (~is_stuck & (same > H["same"][col])) | (around > H["around"][col])
    width = np.where(col < NS, 1, CONC_STEP)
    checked = np.zeros(len(E), bool)
    for j, t in checks:
        checked |= (col == j) & (np.abs(b / HOUR - t) <= CHECK_H)
    meter = checked & (is_stuck | (b - a <= width))
    label = np.select([by_move, habit, together, meter], [MOVE, HABIT, PRECURSOR, SENSOR], UNKNOWN)

    L = np.zeros(X.shape, "int8")
    for i in np.argsort(is_stuck, kind="stable"):
        L[a[i]:b[i], col[i]] = label[i]
    L[(X < H["low"]) | (X > H["high"])] = SENSOR
    return L


def by_stats(E, shape):
    G = np.zeros(shape, bool)
    for j, a, b in E[:, :3].astype(int):
        G[a:b, j] = True
    return G


def erase(X, G):
    """지운 자리는 앞뒤에 남은 값을 직선으로 잇는다."""
    Y = X.copy()
    for j in np.flatnonzero(G.any(0)):
        x, _, k = column(X, j)
        g = G[::k, j]
        if g.all():
            continue
        i = np.arange(len(x))
        Y[:, j] = np.repeat(np.interp(i, i[~g], x[~g]), k)[:len(X)]
    return Y


# ---- 기준값 정하기: 학습 쪽 운전만 ----

def load_info(folder):
    return pd.read_csv(folder / "학습표" / "split.csv", encoding="utf-8-sig", keep_default_na=False,
                       na_values={c: [""] for c in ("stop_h", "fault_factor", "off_spec_h")}).set_index("run_id")


def event_file(out, run_id):
    return out / "events" / f"{run_id}.npz"


def events_of(out, run_id):
    with np.load(event_file(out, run_id)) as z:
        return z["events"].astype(float)


def usual_one(run_id, src):
    X = read_run(src / f"{run_id}.npz")[4 * HOUR:]
    k = HOUR // 2
    return X.mean(0), X.var(0), X[:len(X) // k * k].reshape(-1, k, N).mean(1)


def context_one(run_id, src, out, unit, H):
    E = events_of(out, run_id)
    return np.c_[np.full(len(E), unit[run_id]), E[:, [0, 4]], np.c_[context(E, read_run(src / f"{run_id}.npz"), unit[run_id], H)]]


def learn(folder, out, pool):
    info = load_info(folder)
    train = info[info.split == "train"]
    normal, src = train.index[train.block == "정상"], folder / "본데이터" / "runs"
    U = dict(zip(normal, pool.map(partial(usual_one, src=src), normal)))
    H = {k: np.zeros((4, N)) for k in ("mean", "sd", "sd30", "size", "near")}
    for u in (1, 2, 3, 4):
        m, v, half = zip(*(U[r] for r in normal if train.unit[r] == u))
        H["mean"][u - 1] = np.mean(m, 0)
        H["sd"][u - 1] = np.sqrt(np.mean(v, 0) + np.var(m, 0))
        H["sd30"][u - 1] = np.vstack(half).std(0, ddof=1)
    lows, highs = zip(*((z["low"], z["high"]) for z in (np.load(event_file(out, r)) for r in train.index)))
    lo, hi = np.min(lows, 0), np.max(highs, 0)
    H["low"], H["high"] = lo - WIDEN * (hi - lo), hi + WIDEN * (hi - lo)

    # 관련 변수: 제어 관계표에서 움직이는 밸브와, 정지 전 8시간에 같이 움직인 상위 3개
    T = pd.read_parquet(folder / "학습표" / "train_table.parquet", columns=[f"{v}_dev" for v in COLS],
                        filters=[("split", "==", "train"), ("stop_within_8h", "==", 1)])
    r = T.rank().corr().abs().to_numpy(copy=True)
    np.fill_diagonal(r, 0)
    H["related"] = r >= np.sort(r, 1)[:, [-3]]
    C = pd.read_csv(TABLES / "control_map.csv", encoding="utf-8-sig", index_col=0)
    for v in set(COLS) & set(C.index):
        for w in set(VALVES) & set(C.columns):
            if v != w and C.loc[v, w] != 0:
                H["related"][COLS.index(v), COLS.index(w)] = H["related"][COLS.index(w), COLS.index(v)] = True

    # 조작 영향이 이어지는 시간. 표에 없는 변수는 그 조작에서 가장 긴 시간을 쓴다
    V = pd.read_csv(TABLES / "operator_moves.csv", encoding="utf-8-sig")
    V = V[V.trip_h.isna()]
    H["last"] = {}
    for kind, g in V.groupby("move"):
        p = g.pivot_table(index="unit", columns="variable", values="last_over_3sd_after_start_h", aggfunc="max")
        H["last"][kind] = np.column_stack([p[v].fillna(0) if v in p else p.max(axis=1) for v in COLS])
        H["last"][kind] = np.maximum(H["last"][kind], MOVE_H[kind])

    R = np.vstack(pool.map(partial(context_one, src=src, out=out, unit=train.unit.to_dict(), H=H), normal))
    R = pd.DataFrame(R, columns=["unit", "col", "size", "near", "same", "around"])
    q = R.groupby(["unit", "col"])[["size", "near"]].quantile(Q)
    full = pd.MultiIndex.from_product([(1, 2, 3, 4), range(N)])
    for k in ("size", "near"):
        H[k] = q[k].reindex(full).fillna(0).to_numpy().reshape(4, N)
    q = R.groupby("col")[["same", "around"]].quantile(Q).reindex(range(N))
    H["same"], H["around"] = q["same"].fillna(0).to_numpy(), q["around"].fillna(np.inf).to_numpy()

    rows = [{"unit": u, "variable": v, "usual_mean": H["mean"][u - 1, j], "usual_sd": H["sd"][u - 1, j], "usual_spike_size_q99": H["size"][u - 1, j],
             "usual_spike_points_2h_q99": H["near"][u - 1, j], "same_direction_q99": H["same"][j], "related_move_q99": H["around"][j],
             "possible_low": H["low"][j], "possible_high": H["high"][j], "related": " ".join(COLS[i] for i in np.flatnonzero(H["related"][j])),
             **{f"{k}_effect_h": x[u - 1, j] for k, x in H["last"].items()}} for u in (1, 2, 3, 4) for j, v in enumerate(COLS)]
    pd.DataFrame(rows).to_csv(out / "criteria.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle(H, out / "criteria.pkl")
    return H


MOVE_H = {"production": 6.0, "purge": 1.0, "react_cw": .1}  # stage2/more.py 의 조작 길이


def scan(folder, out, pool):
    (out / "events").mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(folder / "추가데이터" / "summary.csv", encoding="utf-8-sig", keep_default_na=False)
    jobs = [(folder / "본데이터" / "runs" / f"{r}.npz", event_file(out, r)) for r in load_info(folder).index]
    jobs += [(folder / "추가데이터" / "runs" / f"{r}.npz", event_file(out, r)) for r in S.run_id[S.block == "튄 값"]]
    todo = [j for j in jobs if not j[1].exists()]
    for i, _ in enumerate(pool.imap_unordered(scan_one, todo, chunksize=4), 1):
        if i % 200 == 0:
            print("튐 찾기", i, "/", len(todo), flush=True)


# ---- 한 운전을 여러 방법으로 처리하기 ----

def rng(run_id, repeat, what):
    return np.random.default_rng([20261220, zlib.crc32(run_id.encode()), repeat, what])


class Run:
    """처리할 운전 하나. 정상 운전이면 센서 오류를 덧씌우고 그 열의 튐을 다시 찾는다."""

    def __init__(self, src, out, run_id, unit, H, repeat, errors=False, moves=()):
        self.run_id, self.unit, self.H, self.repeat, self.moves = run_id, unit, H, repeat, list(moves)
        self.X, self.E, self.errors, self.clean = read_run(src / f"{run_id}.npz"), events_of(out, run_id), [], None
        if errors:
            self.clean = self.X
            self.X, self.errors = overlay(self.X, unit, H, rng(run_id, repeat, 0))
            hit = [j for j, *_ in self.errors]
            self.E = np.vstack([self.E[~np.isin(self.E[:, 0], hit)], *(find(self.X, j) for j in hit)])

    def labels(self, missing=0, shift_min=0, checks=1.0):
        return in_order(self.X, self.unit, self.E, self.H, move_log(self.moves, missing, shift_min, rng(self.run_id, self.repeat, 1)),
                        check_log(self.errors, checks, rng(self.run_id, self.repeat, 2)))

    def truth(self):
        G = np.zeros(self.X.shape, bool)
        for j, a, b, _ in self.errors:
            G[a:b, j] = True
        return G

    def mask(self, method, *log):
        if method == "안 지움":
            return np.zeros(self.X.shape, bool)
        if method == "통계로만":
            return by_stats(self.E, self.X.shape)
        if method == "정답대로":
            return self.truth()
        L = self.labels(*log)
        return L == SENSOR if method == "순서" else L >= SENSOR


def move_runs(folder):
    """사람 조작 360회. 조작 시각은 summary.csv 에서 온다."""
    S = pd.read_csv(folder / "추가데이터" / "summary.csv", encoding="utf-8-sig", keep_default_na=False, na_values={"stop_h": [""]})
    S = S[S.block == "튄 값"].set_index("run_id")
    S["kind"] = S.action.map({"생산 목표": "production", "퍼지 밸브": "purge", "냉각수 밸브": "react_cw"})
    assert len(S) == 360 and S.kind.notna().all()
    return S.assign(move_start_h=S.move_start_h.astype(float), onset_h=S.onset_h.astype(float), with_fault=S.idv != "")


# ---- 채점: 정답은 덧씌운 위치와 조작 시각, 정지 시각에서만 온다 ----

def truths(r, group, onset, stop):
    """이름별 정답 칸."""
    X, u = r.X, r.unit - 1
    off = np.abs(X - r.H["mean"][u]) > 3 * r.H["sd"][u]
    t = (np.arange(len(X)) + 1)[:, None] / HOUR
    if group == "정상+센서 오류":
        bad = r.truth()
        kinds = {}
        for j, a, b, k in r.errors:
            kinds.setdefault(k, np.zeros(X.shape, bool))[a:b, j] = True
        return {**kinds, "멀쩡한 값": ~bad}
    if group == "조작만":
        (kind, start), = r.moves
        m = off & (t > start) & (t <= start + r.H["last"][kind][u])
        return {"사람 조작": m, "멀쩡한 값": ~m}
    if np.isnan(stop):
        return {"안 멈춘 운전의 값": np.ones(X.shape, bool)}
    pre = off & (t > onset) & (t >= stop - 8)
    p = X[:, COLS.index("reactor_pressure")]
    top = np.zeros(X.shape, bool)
    top[:, COLS.index("reactor_pressure")] = p >= np.quantile(p, .99)
    out = {"전조": pre, "그 밖": ~pre, "압력 상위 1%": top}
    if r.moves:
        i = round(r.moves[0][1] * HOUR)
        already = off[max(i - HOUR // 2, 0):i].mean(0) >= .5  # 조작 앞 30분의 절반 넘게 이미 벗어나 있던 열
        out["조작 전부터 벗어난 전조"] = pre & already
        out["조작 뒤 전조"] = pre & (t > r.moves[0][1])
    return out


def classify_one(job, src, out, H):
    run_id, group, unit, onset, stop, moves = job
    rows = []
    for rep in REPEATS:
        r = Run(src[run_id[0]], out, run_id, unit, H, rep, group == "정상+센서 오류", moves)
        T = truths(r, group, onset, stop)
        logs = (LOGS if moves else LOGS[:1]) + (CHECKS if r.errors else [])
        done = [("통계로만", 0, 0, 1.0, np.where(r.mask("통계로만"), SENSOR, 0))] + [("순서", *g, r.labels(*g)) for g in logs]
        for method, missing, shift, checks, L in done:
            for name, g in T.items():
                n = np.bincount(L[g], minlength=6)
                hit = [(L[a:b, j] == SENSOR).mean() >= .5 for j, a, b, k in r.errors if k == name]
                hit_u = [(L[a:b, j] >= SENSOR).mean() >= .5 for j, a, b, k in r.errors if k == name]
                rows.append((run_id, group, unit, method, missing, shift, checks, rep, name, g.sum(), *n[1:], len(hit), sum(hit), sum(hit_u)))
    return rows


RAW = ["run_id", "group", "unit", "condition", "level", "shift_min", "check_rate", "repeat", "truth", "n",
       "label_move", "label_habit", "label_precursor", "label_sensor", "label_unknown", "errors", "errors_removed", "errors_removed_with_unknown"]


def classify(folder, out, pool, split="test"):
    H, info, M = pd.read_pickle(out / "criteria.pkl"), load_info(folder), move_runs(folder)
    part = info[info.split == split]
    jobs = [(i, "정상+센서 오류" if r.block == "정상" else "정지 운전" if r.stop_h == r.stop_h else "안 멈춘 사고 운전", r.unit, r.onset_h, r.stop_h, ())
            for i, r in part.iterrows()]
    if split == "test":  # 조작 360회는 순서를 다 정한 뒤에만 연다
        jobs += [(i, "조작+사고" if r.with_fault else "조작만", r.unit, r.onset_h, r.stop_h, ((r.kind, r.move_start_h),)) for i, r in M.iterrows()]
    src = {"b": folder / "본데이터" / "runs", "s": folder / "추가데이터" / "runs"}
    rows = [x for y in pool.imap(partial(classify_one, src=src, out=out, H=H), jobs, chunksize=4) for x in y]
    R = pd.DataFrame(rows, columns=RAW)
    R.to_parquet(out / f"labels_{split}.parquet", index=False)
    summarize(R, out, split)


def spread(D, col, B=2000):
    """운전마다 낸 비율의 평균. 구간은 호기 안에서 운전을 다시 뽑고, 폭은 난수 반복 사이의 최소와 최대다."""
    from train import boot
    per = D.groupby("run_id").agg(x=(col, "mean"), unit=("unit", "first"))
    m, lo, hi = boot(per.x, np.zeros(len(per)), per.unit, B)
    rep = D.groupby("repeat")[col].mean()
    return {"runs": len(per), "value": m, "low": lo, "high": hi, "repeat_min": rep.min(), "repeat_max": rep.max()}


def summarize(R, out, split):
    """순서에서 모름까지 지운 것은 같은 표시에서 나온다."""
    U = R[R.condition == "순서"].assign(condition="순서, 모름도 지움")
    U["label_sensor"] += U.label_unknown
    U["errors_removed"] = U.errors_removed_with_unknown
    A = pd.concat([R, U], ignore_index=True)
    A = A[A.n > 0]
    A["erased"] = A.label_sensor / A.n
    A["error_left"] = 1 - A.errors_removed / A.errors.where(A.errors > 0)
    key = ["condition", "level", "shift_min", "check_rate", "group", "truth"]
    rows = []
    for k, g in A.groupby(key, sort=False):
        for u, h in [(0, g), *g.groupby("unit")]:
            for c in ("erased", "error_left"):
                if h[c].notna().any():
                    rows.append({**dict(zip(key, k)), "unit": u, "metric": c, **spread(h, c), "points": h.n.sum() / h.repeat.nunique()})
    pd.DataFrame(rows).to_csv(out / f"erased_{split}.csv", index=False, encoding="utf-8-sig")

    # 표시의 몫: 튄 점(표시가 붙은 점) 가운데 각 표시의 비율
    names = RAW[10:15]
    W = R[R.condition == "순서"].groupby(key[1:4] + ["group", "truth", "repeat"], sort=False)[["n"] + names].sum().reset_index()
    W["flagged"] = W[names].sum(axis=1)
    for c in names:
        W[c] /= W.flagged
    W.groupby(key[1:4] + ["group", "truth"], sort=False).mean().drop(columns="repeat").reset_index().to_csv(out / f"label_share_{split}.csv", index=False, encoding="utf-8-sig")

    # 같은 운전에서 순서와 통계로만의 차이
    from train import boot
    rows = []
    ref = A[A.condition == "통계로만"].set_index(["run_id", "repeat", "truth"])
    for k, g in A[A.condition != "통계로만"].groupby(key, sort=False):
        g = g.set_index(["run_id", "repeat", "truth"])
        for c in ("erased", "error_left"):
            d = (g[c] - ref[c].reindex(g.index)).dropna()
            if len(d):
                per = d.groupby("run_id").mean()
                m, lo, hi = boot(per, np.zeros(len(per)), g.unit.groupby("run_id").first()[per.index])
                rows.append({**dict(zip(key, k)), "minus": "통계로만", "unit": 0, "metric": c, "runs": len(per), "value": m, "low": lo, "high": hi})
    pd.DataFrame(rows).to_csv(out / f"differences_{split}.csv", index=False, encoding="utf-8-sig")

    # 조작이라며 넘긴 값이 전조였던 비율
    C = R[(R.group == "조작+사고") & (R.condition == "순서")]
    if len(C):
        g = C.pivot_table(index=["level", "shift_min", "repeat", "run_id"], columns="truth", values="label_move", aggfunc="sum")
        x = g.groupby(["level", "shift_min", "repeat"]).sum()
        x = pd.DataFrame({"passed_points": x["전조"] + x["그 밖"], "precursor_share": x["전조"] / (x["전조"] + x["그 밖"]),
                          "already_off_share": x["조작 전부터 벗어난 전조"] / (x["전조"] + x["그 밖"])})
        x.groupby(["level", "shift_min"]).agg(["mean", "min", "max"]).pipe(lambda d: d.set_axis(["_".join(c) for c in d.columns], axis=1)).reset_index().to_csv(
            out / "passed_as_move.csv", index=False, encoding="utf-8-sig")


# ---- 정지 예측 모델 ----

def treated(job, src, out, H, base):
    """처리한 자료로 만든 모델 입력. 여러 처리에서 지운 곳이 같으면 한 번만 계산한다."""
    run_id, unit, stop, normal, moves, repeat, wants = job
    r = Run(src, out, run_id, unit, H, repeat, normal, moves)
    t = row_times(stop if stop == stop else None, 72.0)
    memo, res = {}, []
    for method, log in wants:
        G = r.mask(method, *log)
        k = hashlib.md5(np.packbits(G).tobytes()).digest()
        if k not in memo:
            F = features(erase(r.X, G).astype("float32"), COLS, t).astype("float32")
            D = F[[f"{v}_m1" for v in COLS]].to_numpy(float) - base[unit - 1]
            F[[f"{v}_dev" for v in COLS]] = D.astype("float32")
            memo[k] = F[INPUTS].to_numpy("float32")
        res.append(memo[k])
    return run_id, t, res


def usual_table(folder):
    return pd.read_csv(folder / "학습표" / "baseline.csv", encoding="utf-8-sig", index_col=0).loc[[1, 2, 3, 4], COLS].to_numpy()


def model(folder, out, pool, split="test", repeats=REPEATS):
    """처리한 학습·검증 자료로 다시 학습하고 원본으로 채점한다. 조건마다 파일로 남기고 있는 것은 건너뛴다."""
    import joblib
    from threadpoolctl import threadpool_limits
    from train import SETS, fit, judge, load, prob, tally, thresholds
    (out / "model").mkdir(parents=True, exist_ok=True)
    H, base = pd.read_pickle(out / "criteria.pkl"), usual_table(folder)
    plans = joblib.load(folder / "정지예측" / "models.joblib")["plans"]
    T, info = load(folder / "학습표", ["train", "valid"])
    tr, va = (T[T.split == s].reset_index(drop=True) for s in ("train", "valid"))
    del T
    ev = load(folder / "학습표", [split])[0].reset_index(drop=True)
    place = {r: (D, i) for D in (tr, va) for r, i in D.groupby("run_id").indices.items()}
    kept = {id(D): D[INPUTS].to_numpy("float32") for D in (tr, va)}
    plan = [("손 안 댐", 0, n) for n in (3, 1, 2, 4)] + [(m, r, 3) for r in repeats for m in METHODS]
    for method, rep, threads in plan:
        file = out / "model" / f"{method.replace(', ', '_').replace(' ', '')}_{rep}_{threads}_{split}.csv"
        if file.exists():
            continue
        new = {k: v.copy() for k, v in kept.items()}
        if method != "손 안 댐":
            # 조작이 없는 자료라 조작 기록은 비어 있다. 안 지움과 정답대로는 센서 오류가 들어간 정상 운전만 달라진다
            ids = [r for r in place if info.block[r] == "정상" or method not in ("안 지움", "정답대로")]
            jobs = [(r, int(info.unit[r]), info.stop_h[r], info.block[r] == "정상", (), rep, [(method, ())]) for r in ids]
            for r, t, (F,) in pool.imap_unordered(partial(treated, src=folder / "본데이터" / "runs", out=out, H=H, base=base), jobs, chunksize=4):
                D, i = place[r]
                assert np.array_equal(D.time_h.to_numpy()[i], t), r
                new[id(D)][i] = F
        a, b = (pd.concat([D.drop(columns=INPUTS), pd.DataFrame(new[id(D)], columns=INPUTS)], axis=1) for D in (tr, va))
        del new
        rows = []
        for k, (_, s, how, p) in plans.items():
            with threadpool_limits(threads):
                m = fit(k, a, b, SETS[s], how, p)
            thr = thresholds(b, prob(m, b, SETS[s]), info)
            J = judge(ev, prob(m, ev, SETS[s]), thr, info)
            rows.append(J.reset_index().assign(method=k, condition=method, repeat=rep, threads=threads, threshold=J.unit.map(thr).to_numpy()))
        R = pd.concat(rows)
        R.to_csv(file, index=False, encoding="utf-8-sig")
        x = {k: tally(g) for k, g in R.groupby("method")}
        print(file.stem, {k: [round(float(v[c]), 4) for c in ("on_8_4", "new_8_4", "false_per_week")] for k, v in x.items()}, flush=True)


def moved(folder, out, pool):
    """이미 학습한 모델에 사람 조작 360회를 처리해 넣는다. 튐을 고르는 데 뒤 1시간을 쓰므로 실시간 성적이 아니다."""
    import joblib
    from train import SETS, judge, prob
    H, base, M = pd.read_pickle(out / "criteria.pkl"), usual_table(folder), move_runs(folder)
    C = joblib.load(folder / "정지예측" / "models.joblib")
    wants = [("안 지움", ()), ("통계로만", ())] + [(m, g) for g in LOGS for m in METHODS[2:4]]
    M["cause"], M["fault_factor"], M["stop_reason"] = "", np.nan, ""
    (out / "model").mkdir(parents=True, exist_ok=True)
    src, files = folder / "추가데이터" / "runs", [out / "model" / f"moved_{r}.parquet" for r in REPEATS]
    for rep, file in zip(REPEATS, files):
        if file.exists():
            continue
        rows = []
        jobs = [(i, int(r.unit), r.stop_h, False, ((r.kind, r.move_start_h),), rep, wants) for i, r in M.iterrows()]
        res = list(pool.imap(partial(treated, src=src, out=out, H=H, base=base), jobs, chunksize=4))
        for w, (method, log) in enumerate(wants):
            T = pd.concat([pd.DataFrame(F[w], columns=INPUTS).assign(run_id=r, time_h=t) for r, t, F in res], ignore_index=True)
            for k, (m, thr) in C["fits"]["기본"].items():
                J = judge(T, prob(m, T, SETS[C["plans"][k][1]]), thr, M)
                lv = log or (0, 0, 1.0)
                rows.append(J.reset_index().assign(method=k, condition=method, level=lv[0], shift_min=lv[1], repeat=rep))
        pd.concat(rows).to_parquet(file, index=False)
        print("조작 360회", rep, flush=True)
    pd.concat([pd.read_parquet(f) for f in files]).to_parquet(out / "moved_runs.parquet", index=False)


def collect(folder, out, pool):
    """모델 성적을 표로 묶는다. 차이는 같은 운전에서 난수 반복을 평균한 뒤 운전을 다시 뽑아 구간을 낸다."""
    from train import WEEK, boot, tally
    R = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted((out / "model").glob("*_test.csv"))])
    R["level"], R["shift_min"] = 0.0, 0
    M = pd.read_parquet(out / "moved_runs.parquet").assign(threads=3)
    for name, D in (("model", R), ("moved", M)):
        key = ["method", "condition", "level", "shift_min", "threads"]
        rows = [{**dict(zip(key + ["repeat"], k)), "unit": u, **tally(h)} for k, g in D.groupby(key + ["repeat"], sort=False) for u, h in [(0, g), *g.groupby("unit")]]
        pd.DataFrame(rows).to_csv(out / f"{name}_scores.csv", index=False, encoding="utf-8-sig")
        D = D[D.threads == 3]
        rows = []
        for m, g in D.groupby("method"):
            per = {k: h.groupby("run_id").agg({"unit": "first", "stopped": "first", "on_8_4": "mean", "new_8_4": "mean", "false_alarms": "mean", "watch_h": "first"})
                   for k, h in g.groupby(key[1:4], sort=False)}
            pairs = [(a, b) for a in per for b in per if b[0] in ("안 지움", "통계로만") and a != b and a[0] != "손 안 댐"]
            for a, b in pairs:
                A, B = per[a], per[b]
                s, w = A.stopped.astype(bool), WEEK / A.watch_h[~A.stopped.astype(bool)].mean()
                for c in ("on_8_4", "new_8_4"):
                    rows.append((m, *a, b[0], 0, c, s.sum(), *boot(A.loc[s, c], B.loc[s, c], A.unit[s])))
                rows.append((m, *a, b[0], 0, "false_per_week", (~s).sum(), *(x * w for x in boot(A.loc[~s, "false_alarms"], B.loc[~s, "false_alarms"], A.unit[~s]))))
        pd.DataFrame(rows, columns=key[:4] + ["minus", "unit", "metric", "runs", "value", "low", "high"]).to_csv(out / f"{name}_differences.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    step, folder, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    with Pool(CORES) as pool:
        {"scan": scan, "learn": learn, "classify": classify, "model": model, "moved": moved, "collect": collect,
         "rehearse": lambda *a: (classify(*a, split="valid"), model(*a, split="valid", repeats=[0]))}[step](folder, out, pool)
