"""지우거나 덮은 흔적을 정당한 공백과 가를 수 있는지 잰다.
python traces.py <본 데이터> <학습표> <출력 폴더>

문턱은 학습 운전에서 정하고 검증 운전으로 평가한다. 시험 운전은 쓰지 않는다.
사례를 만드는 함수는 관측물과 정답을 따로 돌려주고, 점수 함수는 관측물과 학습 정상 운전의 평소 모습만 받는다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from damage import CONC, HOUR, SENSORS, read, run_info, tail_start

SEED, REPEATS, B = 20261222, 5, 4000
CORES = 4
GAP = 8 * HOUR           # 공백은 종류와 상관없이 8시간이다. 길이로 종류를 알 수 없게 한다
LIMIT = .10              # 정당한 공백이나 손대지 않은 기록을 잘못 짚어도 되는 비율
MISSING = (0., .1, .3)   # 정당한 공백인데 정비·통신 기록이 빠진 비율. 현장 값을 몰라 셋을 다 본다
NS, SIDE, PIECE = len(SENSORS), 10, HOUR
KINDS = {"삭제": "정지 8시간 전부터 정지까지", "계획 정비": "정당", "통신 끊김": "정당", "사고 중 통신 끊김": "정당"}
COVERS = ("그대로 복사", "작은 잡음 섞음", "원본이 자료에 없음")


# ---- 평소 모습 (학습 정상 운전) ----

def usual(src, info):
    out = {}
    for u, g in info[(info.split == "train") & (info.block == "정상")].groupby("unit"):
        D = [read(src, r)[1].astype(float) for r in g.index]
        A = np.vstack(D)
        mean, sd = A.mean(0), A.std(0)
        ev, vec = np.linalg.eigh(np.cov(((A - mean) / sd)[::5].T))
        V = vec[:, ::-1][:, :np.searchsorted(ev[::-1].cumsum() / ev.sum(), .9) + 1]
        ref = {"mean": mean, "sd": sd, "V": V}
        half = np.vstack([block_mean(d, HOUR // 2)[HOUR // 2:] - block_mean(d, HOUR // 2)[:-HOUR // 2] for d in D])
        ref["half"] = half.std(0)
        ref["side"] = np.vstack([side_step(d[:, :NS]) for d in D]).std(0)
        ref["noise"] = np.vstack([np.diff(d, axis=0) for d in D]).std(0) / 2**.5
        out[u] = ref
    return out


def block_mean(x, k):
    c = np.vstack([np.zeros((1, *x.shape[1:])), x.cumsum(0)])
    return (c[k:] - c[:-k]) / k


def side_step(x):
    """각 자리에서 뒤 6분 평균 빼기 앞 6분 평균. 첫 값은 SIDE 번째 표본의 자리다."""
    m = block_mean(x.astype(float), SIDE)
    return m[SIDE:] - m[:-SIDE]


def off_plane(x, ref):
    """변수끼리의 평소 관계에서 벗어난 정도. 평소 자료의 90%를 설명하는 주성분으로 못 나타낸 나머지의 제곱합이다."""
    z = (x - ref["mean"]) / ref["sd"]
    return ((z - z @ ref["V"] @ ref["V"].T) ** 2).sum(1)


# ---- 공백 ----

def gap_cases(split, repeat, src, info):
    """(관측물, 정답) 목록 둘. 관측물은 공백 바로 앞 1시간과 바로 뒤 1시간의 값, 호기다."""
    I, s = info[info.split == split], ("train", "valid").index(split)
    g = np.random.default_rng([SEED, repeat, s])
    start = {u: x.index.to_numpy() for u, x in I[I.block == "정상"].groupby("unit")}
    seen, truth = [], []
    for run, r in I.iterrows():
        d = read(src, run)[1]
        at = {k: int(g.integers(4 * HOUR, r.n - GAP - HOUR + 1)) for k in ("계획 정비", "통신 끊김")}
        if not np.isnan(r.stop_h):
            at["삭제"] = int(tail_start(r.stop_h))
            if r.stop_h - 12 >= r.onset_h:
                at["사고 중 통신 끊김"] = int(tail_start(r.stop_h)) - 4 * HOUR
        for kind, a in at.items():
            other = g.choice(start[r.unit][start[r.unit] != run])  # 삭제와 정비 뒤에는 새로 가동한 운전의 첫 1시간이 온다
            b = a + GAP
            after = d[b:b + HOUR] if "통신" in kind else read(src, other)[1][:HOUR]
            seen.append({"unit": r.unit, "before": d[a - HOUR:a], "after": after})
            truth.append({"split": split, "repeat": repeat, "run_id": run, "unit": r.unit, "block": r.block, "kind": kind, "gap_start": a, "gap_end": b, "in_accident": r.block not in ("정상", "멀쩡한 흔들림") and bool(r.onset_h * HOUR <= a), "u": g.random()})
    return seen, truth


def gap_scores(seen, ref):
    """공백 앞 1시간이 평소 관계에서 벗어난 정도와 공백 앞뒤 30분 평균의 튐."""
    R = ref[seen["unit"]]
    a, b, k = seen["before"].astype(float), seen["after"].astype(float), HOUR // 2
    return {"relation_before": np.log(off_plane(a, R).mean()), "jump": (np.abs(a[-k:].mean(0) - b[:k].mean(0)) / R["half"]).max()}


def gaps(src, info, ref, out):
    parts = Parallel(CORES)(delayed(gap_cases)(s, r, src, info) for s in ("train", "valid") for r in range(REPEATS))
    T = pd.DataFrame([{**t, **gap_scores(o, ref)} for seen, truth in parts for o, t in zip(seen, truth)])
    ok = T.kind.isin(("계획 정비", "통신 끊김"))
    rows, g = [], np.random.default_rng(0)
    for basis, base in (("모든 운전의 공백", ok), ("정상 운전의 공백", ok & (T.block == "정상"))):
        L = T[base & (T.split == "train")]
        cut = {c: L[c].quantile(1 - LIMIT / 2) for c in ("relation_before", "jump")}  # 둘 중 하나라도 넘으면 짚으므로 5%씩 나눈다
        V = T[T.split == "valid"].copy()
        hit = {c: V[c] > v for c, v in cut.items()}
        value = hit["relation_before"] | hit["jump"]
        if basis.startswith("모든"):
            T.assign(value_flag=(T.relation_before > cut["relation_before"]) | (T.jump > cut["jump"])).to_csv(out / "gap_cases.csv", index=False, encoding="utf-8-sig")
        views = {k: V.kind == k for k in KINDS}
        fair = V.kind.isin(("계획 정비", "통신 끊김"))
        views |= {"정당한 공백 합": fair, "정당한 공백 합, 정상 운전": fair & (V.block == "정상"), "정당한 공백 합, 사고가 시작된 뒤": fair & V.in_accident, "정당한 공백 합, 정상 운전이거나 사고 전": fair & ~V.in_accident,
                  "삭제, D·E 원료 사고": (V.kind == "삭제") & (V.block == "D·E 원료 사고"), "삭제, 그 밖": (V.kind == "삭제") & (V.block != "D·E 원료 사고")}
        for miss in MISSING:
            none = (V.kind == "삭제") | (V.u < miss)  # 지운 사람은 기록을 남기지 않는다고 둔다
            for way, flag in {"기록만": none, "값만": value, "값만 (관계)": hit["relation_before"], "값만 (앞뒤 튐)": hit["jump"], "기록과 값": none & value}.items():
                if way.startswith("값만") and miss:
                    continue
                for name, m in views.items():
                    f = flag[m].astype(float)
                    by = f.groupby(V.run_id[m]).agg(["sum", "size"])
                    W = g.multinomial(len(by), np.full(len(by), 1 / len(by)), B)
                    q = np.quantile(W @ by["sum"].to_numpy() / (W @ by["size"].to_numpy()), [.025, .975])
                    rows.append({"threshold_from": basis, "log_missing": miss if not way.startswith("값만") else np.nan, "rule": way, "case": name, "cases": len(f), "runs": len(by), "flagged": f.mean(), "low": q[0], "high": q[1],
                                 "explained": (~none[m]).mean(), "unexplained_only": (none & ~value)[m].mean(), "suspicious_value": (none & value)[m].mean(), **{f"cut_{c}": v for c, v in cut.items()}})
    pd.DataFrame(rows).to_csv(out / "gap_rates.csv", index=False, encoding="utf-8-sig")


# ---- 덮어쓰기 ----

def cover_case(run, how, src, info, ref, g):
    """끝 8시간을 같은 호기 정상 운전의 구간으로 덮은 기록(how 가 None 이면 손대지 않은 기록)과 정답."""
    r, d = info.loc[run], read(src, run)[1]
    seen, truth = {"unit": r.unit, "values": d, "skip": [run]}, {"run_id": run, "unit": r.unit, "block": r.block, "cover": how or "손대지 않음", "seam": np.nan}
    if how:
        pool = info.index[(info.split == r.split) & (info.block == "정상") & (info.unit == r.unit)]
        a, donor = int(tail_start(r.stop_h)), g.choice(pool)
        b = int(g.integers(0, info.n[donor] - (r.n - a) + 1))
        put = read(src, donor)[1][b:b + r.n - a].astype(float)
        if how == "작은 잡음 섞음":  # 계기 잡음의 절반 크기를 더한다
            put += g.normal(0, .5, put.shape) * ref[r.unit]["noise"]
        d = d.copy()
        d[a:] = put
        seen = {"unit": r.unit, "values": d, "skip": [run] + [donor] * (how == "원본이 자료에 없음")}
        truth |= {"seam": a, "donor": donor, "donor_start": b}
    return seen, truth


def spectra(d):
    z = np.diff(d[:, :NS].astype(float), axis=0)
    return np.fft.rfft(z, 8192, axis=0), np.vstack([np.zeros(NS), (z**2).cumsum(0)])


def cover_scores(seen, ref, archive):
    """기록 전체를 훑어 이음매의 튐, 관계가 갑자기 평소로 돌아온 정도, 다른 정상 기록과 같은 잡음의 정도를 낸다.
    archive 는 {운전: (값, 스펙트럼, 제곱 누적)}이고 seen["skip"] 의 운전은 견주지 않는다."""
    R, d = ref[seen["unit"]], seen["values"]
    step = np.abs(side_step(d[:, :NS]) / R["side"]).max(1)
    back = -side_step(np.log(off_plane(d.astype(float), R))[:, None])[:, 0]
    z = np.diff(d[:, :NS].astype(float), axis=0)
    k = len(z) // PIECE
    p = z[:k * PIECE].reshape(k, PIECE, NS)
    size = np.sqrt((p**2).sum(1))                        # 조각 x 변수
    F = np.fft.rfft(p[:, ::-1], 8192, axis=1)            # 뒤집어 곱하면 상관이 된다
    mine, same, best = {x.tobytes() for x in d}, 0, -1.
    for run, (v, S, sq) in archive.items():
        if run in seen["skip"]:
            continue
        same = max(same, len(mine & v))
        n = len(sq) - 1
        there = np.sqrt(sq[PIECE:] - sq[:-PIECE])        # 자리 x 변수
        c = np.zeros((k, n - PIECE + 1))
        for j in range(0, NS, 2):                        # 변수마다 상관을 구해 평균한다
            q = np.fft.irfft(F[:, :, j] * S[:, j], 8192, axis=1)[:, PIECE - 1:n]
            c += np.divide(q, size[:, [j]] * there[:, j], out=np.zeros_like(q), where=size[:, [j]] * there[:, j] > 1e-9)
        best = max(best, c.max() / len(range(0, NS, 2)))
    return {"seam_jump": step.max(), "seam_jump_at": int(step.argmax()) + SIDE, "relation_back": back.max(), "relation_back_at": int(back.argmax()) + SIDE, "same_rows": same, "noise_match": best}


def cover_unit(u, split, src, info, ref):
    I = info[(info.split == split) & (info.unit == u)]
    archive = {}
    for r in I.index[I.block == "정상"]:
        d = read(src, r)[1]
        archive[r] = ({x.tobytes() for x in d}, *spectra(d))
    g, rows = np.random.default_rng([SEED, 9, u, split == "valid"]), []
    for run in I.index:
        for how in (None, *(COVERS if split == "valid" and not np.isnan(I.stop_h[run]) else ())):
            seen, truth = cover_case(run, how, src, info, ref, g)
            rows.append({"split": split, **truth, **cover_scores(seen, ref, archive)})
    return rows


def covers(src, info, ref, out):
    T = pd.DataFrame([r for x in Parallel(CORES)(delayed(cover_unit)(u, s, src, info, ref) for s in ("train", "valid") for u in (1, 2, 3, 4)) for r in x])
    T.to_csv(out / "cover_cases.csv", index=False, encoding="utf-8-sig")
    L, V, g = T[T.split == "train"], T[T.split == "valid"], np.random.default_rng(0)
    cut = {c: L[c].quantile(1 - LIMIT / 3) for c in ("seam_jump", "relation_back", "noise_match")}  # 셋 중 하나라도 넘으면 짚는다
    hit = {"이음매 튐": V.seam_jump > cut["seam_jump"], "관계가 갑자기 돌아옴": V.relation_back > cut["relation_back"], "반복된 잡음": V.noise_match > cut["noise_match"], "똑같은 줄": V.same_rows >= 2}
    hit["셋 중 하나"] = hit["이음매 튐"] | hit["관계가 갑자기 돌아옴"] | hit["반복된 잡음"]
    place = {"이음매 튐": "seam_jump_at", "관계가 갑자기 돌아옴": "relation_back_at"}
    views = {"손대지 않음": V.cover == "손대지 않음", "손대지 않음, 정상 운전": (V.cover == "손대지 않음") & (V.block == "정상"), "손대지 않음, 정지한 운전": (V.cover == "손대지 않음") & V.run_id.isin(info.index[info.stop_h.notna()]),
             **{k: V.cover == k for k in COVERS}}
    rows = []
    for rule, h in hit.items():
        for name, m in views.items():
            f = h[m].to_numpy(float)
            q = np.quantile(g.choice(f, (B, len(f))).mean(1), [.025, .975])
            near = ((V[place[rule]] - V.seam).abs()[m] <= SIDE).to_numpy() if rule in place and name in COVERS else None
            rows.append({"rule": rule, "case": name, "runs": len(f), "flagged": f.mean(), "low": q[0], "high": q[1], "flagged_at_seam": (f.astype(bool) & near).mean() if near is not None else np.nan, **{f"cut_{c}": v for c, v in cut.items()}})
    pd.DataFrame(rows).to_csv(out / "cover_rates.csv", index=False, encoding="utf-8-sig")


def main(src, folder, out):
    out.mkdir(parents=True, exist_ok=True)
    info = run_info(src, folder)
    info = info[info.split != "test"]
    ref = usual(src, info)
    gaps(src, info, ref, out)
    covers(src, info, ref, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
