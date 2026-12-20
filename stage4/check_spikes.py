"""spikes.py 시험. python check_spikes.py <자료 폴더> <출력 폴더>
작은 입력 시험은 자료 없이 돌고, 나머지는 spikes.py 를 끝까지 돌린 뒤에 돈다."""
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import spikes as K
from table import features


class Serial:
    def map(self, f, jobs):
        return [f(j) for j in jobs]


def small():
    g = np.random.default_rng(0)
    for step in (1 / 100, 1 / 20, 1 / 4):
        x = g.normal(0, 1, round(20 / step))
        i = len(x) // 2
        x[i] += 20
        out = K.rolling_outliers(x, step)
        assert out[i] and len(out) == len(x) and not K.rolling_outliers(np.ones(len(x)), step).any()
        y = x.copy()
        y[i + 1:] = 50 * g.normal(0, 1, len(y) - i - 1)
        assert not np.array_equal(K.rolling_outliers(y, step)[:i + 1], out[:i + 1])  # 뒤 1시간을 쓴다: 사후 정리
        k = round(1 / step)
        assert np.array_equal(K.rolling_outliers(y, step)[:i - k], out[:i - k])      # 1시간보다 뒤는 쓰지 않는다

    # 다섯 표시가 하나씩 나오는 손으로 만든 운전
    X = g.normal(0, 1, (7200, K.N))
    X[:, K.NS:] = np.repeat(X[::K.CONC_STEP, K.NS:], K.CONC_STEP, 0)
    H = {"mean": np.zeros((4, K.N)), "sd": np.ones((4, K.N)), "sd30": np.ones((4, K.N)), "size": np.full((4, K.N), 6.0), "near": np.full((4, K.N), 99.0),
         "low": np.full(K.N, -1000.0), "high": np.full(K.N, 1000.0), "same": np.full(K.N, 9.0), "around": np.full(K.N, 3.0),
         "related": np.zeros((K.N, K.N), bool), "last": {"purge": np.full((4, K.N), 2.0)}}
    m = K.METERS
    H["related"][m[2], m[3]] = True
    X[1000, m[0]] = 30                              # 조작 기록이 있는 시각
    X[3000, m[1]], X[3000, m[4]] = 30, 30           # 같은 튐, 점검 기록은 한쪽만
    X[5000, m[2]], X[4900:5100, m[3]] = 30, 20      # 관련 변수가 같이 움직임
    X[6000, m[5]] = 5000                            # 낼 수 없는 값
    X[2000:2050, m[6]] = X[2000, m[6]]              # 멈춘 값
    E = np.vstack([K.find(X, j) for j in range(K.N)])
    L = K.in_order(X, 1, E, H, [("purge", 9.5)], [(m[1], 30.0), (m[6], 20.5)])
    assert L[1000, m[0]] == K.MOVE and L[3000, m[1]] == K.SENSOR and L[3000, m[4]] == K.UNKNOWN
    assert L[5000, m[2]] == K.PRECURSOR and L[6000, m[5]] == K.SENSOR and (L[2000:2050, m[6]] == K.SENSOR).all()
    assert (L[K.by_stats(E, X.shape) & (np.abs(X) < 4)] == K.HABIT).mean() > .9
    assert K.in_order(X, 1, E, H, [], [])[1000, m[0]] == K.UNKNOWN  # 기록이 없으면 모름

    G = np.zeros(X.shape, bool)
    G[1000, m[0]] = G[5000:5010, K.NS] = True
    Y = K.erase(X, G)
    assert np.isclose(Y[1000, m[0]], X[[999, 1001], m[0]].mean()) and np.array_equal(Y[~G], X[~G])

    Z, errors = K.overlay(X, 1, H, np.random.default_rng(1))
    T = np.zeros(X.shape, bool)
    for j, a, b, _ in errors:
        T[a:b, j] = True
    assert len(errors) == 10 and len({j for j, *_ in errors}) == 10 and np.array_equal(Z[~T], X[~T])
    base = [("purge", t) for t in range(1000)]
    a, b = (K.move_log(base, p, 10, np.random.default_rng(2)) for p in (.1, .3))
    assert set(b) < set(a) and 860 < len(a) < 940 and 660 < len(b) < 740
    print("작은 입력 통과")


def full(folder, out):
    H, info, src = pd.read_pickle(out / "criteria.pkl"), K.load_info(folder), folder / "본데이터" / "runs"

    # 처리 순서는 정답을 받지 않는다
    assert list(inspect.signature(K.in_order).parameters) == ["X", "unit", "E", "H", "moves", "checks"]
    assert not {"errors", "stop_h", "onset_h", "truth", "info", "idv"} & set(K.in_order.__code__.co_names + K.in_order.__code__.co_varnames
                                                                           + K.context.__code__.co_names + K.moving.__code__.co_names)
    # 기준값은 학습 운전만 열어 다시 만들어도 같다
    train, read, events = set(info.index[info.split == "train"]), K.read_run, K.events_of

    def only_train(f, name):
        def g(*a):
            assert name(*a) in train
            return f(*a)
        return g
    K.read_run, K.events_of = only_train(read, lambda p: Path(p).stem), only_train(events, lambda o, r: r)
    save, frame = pd.to_pickle, pd.DataFrame.to_csv
    pd.to_pickle, pd.DataFrame.to_csv = (lambda *a, **k: None), (lambda *a, **k: None)
    try:
        G = K.learn(folder, out, Serial())
    finally:
        K.read_run, K.events_of, pd.to_pickle, pd.DataFrame.to_csv = read, events, save, frame
    for k in H:
        assert all(np.array_equal(H[k][m], G[k][m]) for m in H[k]) if k == "last" else np.array_equal(H[k], G[k]), k

    # 모델 입력은 그 시각까지만 본다. 뒤를 쓰는 곳은 튐 찾기와 지우기뿐이다
    r = info.index[(info.split == "test") & (info.block == "정상")][0]
    X = K.read_run(src / f"{r}.npz")
    Y = X.copy()
    Y[2001:] += 100
    a, b = (features(v.astype("float32"), K.COLS, np.array([19.0, 20.0])) for v in (X, Y))
    assert np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)

    # 덧씌운 수와 채점한 수
    R = pd.read_parquet(out / "labels_test.parquet")
    N = R[R.group == "정상+센서 오류"]
    runs = info.index[(info.split == "test") & (info.block == "정상")]
    want = len(runs) * len(K.REPEATS) * np.array([K.SPIKES, K.STUCKS, K.SHIFTS])
    for k, g in N.groupby(["condition", "check_rate"]):
        got = g.groupby("truth").errors.sum()[["한 점 튐", "멈춘 값", "치우친 값"]].to_numpy()
        assert np.array_equal(got, want), (k, got, want)
    for r in runs[:3]:
        x = K.Run(src, out, r, int(info.unit[r]), H, 2, True)
        g = N[(N.run_id == r) & (N.repeat == 2) & (N.condition == "통계로만") & (N.truth != "멀쩡한 값")]
        assert x.truth().sum() == g.n.sum() and np.array_equal(x.X[~x.truth()], x.clean[~x.truth()])
        assert np.array_equal(x.clean, K.read_run(src / f"{r}.npz"))
    assert R.run_id.nunique() == (info.split == "test").sum() + 360

    # 통계로만의 지운 곳은 공용 함수와 같다
    x = K.Run(src, out, runs[0], int(info.unit[runs[0]]), H, 0, True)
    G = x.mask("통계로만")
    for j in range(K.N):
        v, h, k = K.column(x.X, j)
        assert np.array_equal(np.repeat(K.rolling_outliers(v, h), k)[:len(G)], G[:, j]), K.COLS[j]

    # 손 안 댄 자료는 앞 단계의 시험 성적과 같다
    M = pd.read_csv(out / "model_scores.csv", encoding="utf-8-sig")
    M = M[(M.condition == "손 안 댐") & (M.threads == 3) & (M.unit == 0)].set_index("method")
    C = pd.read_csv(folder / "정지예측" / "scores.csv", encoding="utf-8-sig")
    C = C[(C.by == "합계") & (C.group == "4대")].set_index("method")
    for m in M.index:
        for c in ("n_stop", "on_8_4", "new_8_4", "false_per_week"):
            assert np.isclose(M.loc[m, c], C.loc[m, c], atol=1e-9), (m, c)
    V = pd.read_csv(out / "moved_scores.csv", encoding="utf-8-sig")
    assert (V[V.unit == 0].n_stop == 120).all()
    print("자료 시험 통과")


if __name__ == "__main__":
    small()
    if len(sys.argv) > 2:
        full(Path(sys.argv[1]), Path(sys.argv[2]))
