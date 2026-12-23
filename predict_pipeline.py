# -*- coding: utf-8 -*-
"""
한우 사육밀도 6개월 조기경보 예측 엔진 (predict_pipeline.py)

흐름
  월별 9칸 두수 + 면적 CSV
    → clean_data            : 결측·0값·면적 입력 오류 정리, 이상 농가 제외
    → classify_farm_type    : 관리 대상 농가 선정 (대상이 아닌 농가는 이후 단계에서 다루지 않음)
    → forecast_c9           : 출생 · 나이 이동 · 출하 · 도태 규칙으로 9칸 두수를 6개월 앞까지 예측
    → exceed_prob_and_alert : 110% 초과확률과 경보 단계(경고 / 주의 / 정상)
    → export_portal_json    : 포털 HTML이 읽는 portal-data JSON 생성 (원하면 HTML에 바로 삽입)

실행 예
  python predict_pipeline.py --input sample_input.csv --params rule_params.json \
         --json portal_data.json --html portal.html

입력 CSV 열
  기준일(YYYYMMDD 또는 YYYY-MM-DD), 농장통합번호, 허가번호, 시설(방사/계류), 사육면적, 9칸 두수(CATEGORIES 순서의 열 이름)
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

# 9칸 두수 열 이름 (입력 CSV 열 이름과 같아야 함)
CATEGORIES = [
    "한우_번식우 암(14개월 이상 경산)",
    "한우_비육우 암(14개월 이상 미경산)",
    "한우_비육우 수(14개월 이상)",
    "한우_육성우 암(6~13개월 미경산)",
    "한우_육성우 수(6~13개월)",
    "한우_송아지 암(4~5개월)",
    "한우_송아지 수(4~5개월)",
    "한우_송아지 암(1~3개월)",
    "한우_송아지 수(1~3개월)",
]
# 칸 번호 (위 CATEGORIES 순서)
COW, HEIFER14, BULL14, GROW_F, GROW_M, CALF45_F, CALF45_M, CALF13_F, CALF13_M = range(9)

# 1두당 필요 면적(㎡)
AREA_COEF = {
    "방사": [10.0, 7.0, 7.0, 3.5, 3.5, 2.5, 2.5, 0.0, 0.0],
    "계류": [5.0, 5.0, 5.0, 2.5, 2.5, 2.5, 2.5, 0.0, 0.0],
}
PORTAL_FACILITY = "방사"        

# 정제 기준
MAX_GAP_MONTHS = 2              

# 경보 기준
EXCEED_LINE = 110.0             # 법정 기준 사육밀도(%)
HORIZON = 6                     # 예측 개월 수
PROB_ALERT = 50.0               
PROB_CAUTION = 10.0             

AREA_TIERS = [                  
    ("small", "소형 (< 300㎡)", 0.0, 300.0, 14.2),
    ("mid", "중형 (300 ~ 700㎡)", 300.0, 700.0, 9.3),
    ("large", "대형 (≥ 700㎡)", 700.0, float("inf"), 7.5),
]
PRED_BIAS = -0.6               


TARGET_WINDOW = 12
TARGET_MIN_HEAD = 15            
TARGET_MIN_COW_SHARE = 0.5      
TARGET_MIN_OVER_MONTHS = 6      


TYPE_NAMES = ["번식형", "일관형", "비육형"]
FATTEN_MAX_COW_SHARE = 0.15     
BREED_MIN_COW_SHARE = 0.30      
BREED_MAX_FAT_SHARE = 0.30      


AGE_STEP = {"calf13": 1 / 3, "calf45": 1 / 2, "grow": 1 / 8}
MIN_STOCK_FOR_RATE = 300        
MIN_ROWS_FOR_FIT = 200          

def clean_data(df: pd.DataFrame) -> dict:
    need = ["기준일", "농장통합번호", "허가번호", "시설", "사육면적"] + CATEGORIES
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"입력 CSV에 열이 없습니다: {miss}")

    d = df[need].copy()
    d["농장통합번호"] = d["농장통합번호"].astype(str)
    d["허가번호"] = d["허가번호"].astype(str)
    d["월"] = pd.to_datetime(d["기준일"].astype(str).str.replace("-", ""), format="%Y%m%d").dt.to_period("M")
    d = d.drop_duplicates(["농장통합번호", "월"], keep="last")

    months = pd.period_range(d["월"].min(), d["월"].max(), freq="M")
    farms = sorted(d["농장통합번호"].unique())
    piv = lambda c: d.pivot(index="농장통합번호", columns="월", values=c).reindex(index=farms, columns=months)

    X = np.stack([piv(c).to_numpy(float) for c in CATEGORIES], -1)         
    AREA = piv("사육면적").to_numpy(float).copy()
    FAC = piv("시설").to_numpy(object).copy()
    PERM = d.groupby("농장통합번호")["허가번호"].last().reindex(farms).to_numpy(object)

    bad = np.isnan(AREA) | (AREA <= 0) | np.isnan(X).any(-1) | (np.nansum(X, -1) <= 0)
    X[bad] = np.nan
    AREA[bad] = np.nan

    reasons = {}
    for i in range(len(farms)):
        b = bad[i]
        run = longest = 0
        for v in b:
            run = run + 1 if v else 0
            longest = max(longest, run)
        if b[-1]:
            reasons[i] = "마지막 달 결측·0값"
        elif longest > MAX_GAP_MONTHS:
            reasons[i] = f"결측·0값 {longest}개월 연속"
        else:
            a = AREA[i]
            blip = (a[1:-1] != a[:-2]) & (a[2:] == a[:-2]) & ~np.isnan(a[1:-1]) & ~np.isnan(a[:-2])
            if blip.any():
                reasons[i] = "면적이 1개월만 바뀌었다가 복귀 (입력 오류)"

    t = np.arange(len(months))
    for i in range(len(farms)):
        if i in reasons or not bad[i].any():
            continue
        ok = ~bad[i]
        AREA[i] = np.interp(t, t[ok], AREA[i][ok])
        for c in range(9):
            X[i, :, c] = np.round(np.interp(t, t[ok], X[i, ok, c]))
        fac_ok = pd.Series(FAC[i]).ffill().bfill().to_numpy(object)
        FAC[i] = fac_ok

    keep = np.array([i not in reasons for i in range(len(farms))])
    excluded = pd.DataFrame({"농장통합번호": [farms[i] for i in reasons], "제외 사유": list(reasons.values())})
    return {
        "farms": np.array(farms, object)[keep], "perm": PERM[keep], "months": months,
        "X": X[keep], "AREA": AREA[keep], "FAC": FAC[keep], "excluded": excluded,
    }


def density(X: np.ndarray, area: np.ndarray, fac: np.ndarray) -> np.ndarray:
    coef = np.stack([np.array(AREA_COEF.get(f, AREA_COEF["방사"])) for f in np.ravel(fac)]).reshape(*np.shape(fac), 9)
    return (X * coef).sum(-1) / area * 100


def production_type(X: np.ndarray) -> np.ndarray:
    comp = np.nanmean(X, 1)
    tot = np.maximum(comp.sum(1), 1e-9)
    cow = comp[:, COW] / tot
    fat = (comp[:, HEIFER14] + comp[:, BULL14]) / tot
    return np.where(cow < FATTEN_MAX_COW_SHARE, 2,
                    np.where((cow >= BREED_MIN_COW_SHARE) & (fat < BREED_MAX_FAT_SHARE), 0, 1))


def classify_farm_type(panel: dict, t: int | None = None) -> np.ndarray:
    X, A, F = panel["X"], panel["AREA"], panel["FAC"]
    t = X.shape[1] - 1 if t is None else t
    if t + 1 < TARGET_WINDOW:
        return np.zeros(len(X), bool)
    w = slice(t - TARGET_WINDOW + 1, t + 1)
    Xw, Rw = X[:, w], density(X[:, w], A[:, w], F[:, w])
    full = ~np.isnan(Xw).any((1, 2)) & ~np.isnan(Rw).any(1)
    tot = Xw.sum(-1)
    head12 = tot.mean(1)
    cow12 = np.where(tot > 0, Xw[..., COW] / np.maximum(tot, 1e-9), 0).mean(1)
    over12 = (Rw > EXCEED_LINE).sum(1)
    bang = F[:, t] == PORTAL_FACILITY
    cond1 = (head12 >= TARGET_MIN_HEAD) & (cow12 >= TARGET_MIN_COW_SHARE)
    cond2 = over12 >= TARGET_MIN_OVER_MONTHS
    return full & bang & (cond1 | cond2)


def select_farms(panel: dict, keep: np.ndarray) -> dict:
    out = {k: (v[keep] if k in ("farms", "perm", "X", "AREA", "FAC") else v) for k, v in panel.items()}
    return out


def _age_one_month(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    for src, dst, r in ((CALF13_F, CALF45_F, AGE_STEP["calf13"]), (CALF13_M, CALF45_M, AGE_STEP["calf13"]),
                        (CALF45_F, GROW_F, AGE_STEP["calf45"]), (CALF45_M, GROW_M, AGE_STEP["calf45"]),
                        (GROW_F, HEIFER14, AGE_STEP["grow"]), (GROW_M, BULL14, AGE_STEP["grow"])):
        move = x[..., src] * r
        y[..., src] -= move
        y[..., dst] += move
    return y


def _simulate_age_birth(x0: np.ndarray, start_month: np.ndarray, birth: np.ndarray, ty: np.ndarray, horizon: int) -> np.ndarray:
    x = np.nan_to_num(x0).astype(float)
    m = start_month.copy()
    out = []
    for _ in range(horizon):
        m = m % 12 + 1
        nxt = _age_one_month(x)
        nxt[..., CALF13_F] += x[..., COW] * birth[ty, m, 0]
        nxt[..., CALF13_M] += x[..., COW] * birth[ty, m, 1]
        x = nxt
        out.append(x.copy())
    return np.stack(out, -2)                                               


def fit_rule_params(panel: dict, horizon: int = HORIZON) -> dict:
    X = panel["X"]
    ty = production_type(X)
    mon = np.array([m.month for m in panel["months"]])
    x0, x1 = X[:, :-1], X[:, 1:]
    born = np.stack([np.maximum(0, x1[..., c] - x0[..., c] * (1 - AGE_STEP["calf13"])) for c in (CALF13_F, CALF13_M)], -1)
    ok1 = ~np.isnan(x0).any(-1) & ~np.isnan(x1).any(-1)
    m1 = mon[1:]                                                            

    birth = np.zeros((3, 13, 2))
    for m in range(1, 13):
        sel_m = ok1 & (m1 == m)[None, :]
        pool = born[sel_m].sum(0) / max(x0[..., COW][sel_m].sum(), 1e-9)
        for k in range(3):
            sel = sel_m & (ty == k)[:, None]
            cow = x0[..., COW][sel].sum()
            birth[k, m] = born[sel].sum(0) / cow if cow >= MIN_STOCK_FOR_RATE else pool

    T = X.shape[1]
    base = X[:, :T - horizon]                                               
    tyb = np.repeat(ty[:, None], base.shape[1], 1)
    m0 = np.repeat(mon[None, :T - horizon], len(X), 0)
    sim = _simulate_age_birth(base, m0, birth, tyb, horizon)               
    fut = np.stack([X[:, h + 1:T - horizon + h + 1] for h in range(horizon)], 2)
    ext = fut - sim
    ok = ~np.isnan(base).any(-1)[..., None] & ~np.isnan(fut).any(-1)

    coef = np.zeros((3, 13, horizon, 9, 9))
    for m in range(1, 13):
        for h in range(horizon):
            sel_m = ok[..., h] & (m0 == m)
            pool = np.linalg.lstsq(base[sel_m], ext[..., h, :][sel_m], rcond=None)[0]
            for k in range(3):
                sel = sel_m & (tyb == k)
                coef[k, m, h] = (np.linalg.lstsq(base[sel], ext[..., h, :][sel], rcond=None)[0]
                                 if sel.sum() >= MIN_ROWS_FOR_FIT else pool)
    return {"birth": birth.tolist(), "ext_coef": coef.tolist(), "type_names": TYPE_NAMES, "horizon": horizon,
            "note": "birth[유형][월][암,수] = 경산우 1두당 월 출생, "
                    "ext_coef[유형][기준월][h-1][기준월 칸][대상 칸] = h개월 누적 외부 흐름(출하·도태 음수, 매입·편입 양수)의 선형 계수"}


def forecast_c9(panel: dict, params: dict, horizon: int = HORIZON) -> np.ndarray:
    birth = np.asarray(params["birth"])
    coef = np.asarray(params["ext_coef"])
    ty = production_type(panel["X"])
    x0 = panel["X"][:, -1].astype(float)
    m0 = np.full(len(x0), panel["months"][-1].month)
    sim = _simulate_age_birth(x0, m0, birth, ty, horizon)                 
    ext = np.einsum("fc,fhcd->fhd", x0, coef[ty, m0[0], :horizon])
    return np.maximum(sim + ext, 0)


def _tier_of(area: float) -> tuple:
    for tid, name, lo, hi, sig in AREA_TIERS:
        if lo <= area < hi:
            return tid, sig
    return AREA_TIERS[-1][0], AREA_TIERS[-1][4]


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def exceed_prob_and_alert(panel: dict, fc9: np.ndarray) -> list[dict]:
    X, A, F = panel["X"], panel["AREA"], panel["FAC"]
    area0, fac0 = A[:, -1], F[:, -1]
    rates_hist = density(X, A, F)
    f_rate = density(fc9, np.repeat(area0[:, None], fc9.shape[1], 1), np.repeat(fac0[:, None], fc9.shape[1], 1))
    res = []
    for i in range(len(X)):
        tid, sig6 = _tier_of(area0[i])
        probs = [100 * _norm_sf((EXCEED_LINE - f_rate[i, h] - PRED_BIAS) / (sig6 * math.sqrt((h + 1) / HORIZON)))
                 for h in range(fc9.shape[1])]
        pk = int(np.argmax(np.round(probs, 1) * 1000 + f_rate[i]))
        p = probs[pk]
        status = "경고" if p >= PROB_ALERT else ("주의" if p >= PROB_CAUTION else "정상")
        res.append({"tier": tid, "hist": rates_hist[i], "fRates": f_rate[i], "fProbs": np.array(probs),
                    "peakIdx": pk, "prob": p, "status": status,
                    "over12m": int((rates_hist[i, -12:] > EXCEED_LINE).sum())})
    return res

def export_portal_json(panel: dict, fc9: np.ndarray, alerts: list[dict],
                       json_path: str | None = None, html_path: str | None = None, html_out: str | None = None) -> dict:
    months = [str(m) for m in panel["months"]]
    last = panel["months"][-1]
    targets = [str(last + h) for h in range(1, fc9.shape[1] + 1)]
    r1 = lambda v: float(round(float(v), 1))

    farms = []
    for i, a in enumerate(alerts):
        pk = a["peakIdx"]
        cur = panel["X"][i, -1]
        cur_rate = a["hist"][-1]
        farms.append({
            "id": str(panel["farms"][i]), "perm": str(panel["perm"][i]),
            "tier": a["tier"], "area": r1(panel["AREA"][i, -1]),
            "curTot": int(np.nansum(cur)), "curRate": r1(cur_rate),
            "peakIdx": pk, "peakMonth": targets[pk], "predRate": r1(a["fRates"][pk]),
            "predTot": r1(fc9[i, pk].sum()), "delta": r1(a["fRates"][pk] - cur_rate),
            "prob": r1(a["prob"]), "status": a["status"], "over12m": a["over12m"],
            "hist": [r1(v) for v in a["hist"]], "fRates": [r1(v) for v in a["fRates"]],
            "fProbs": [r1(v) for v in a["fProbs"]], "fTots": [r1(v) for v in fc9[i].sum(-1)],
            "curC9": [int(v) for v in cur], "fC9s": [[r1(v) for v in row] for row in fc9[i]],
        })
    farms.sort(key=lambda f: (-f["prob"], -f["predRate"]))

    z_c = 1.2815516                                                       # 정규분포 상위 10% 지점
    tiers = [{"id": tid, "title": name, "cutC": r1(EXCEED_LINE - PRED_BIAS - z_c * sig), "cutA": r1(EXCEED_LINE - PRED_BIAS)}
             for tid, name, lo, hi, sig in AREA_TIERS]
    cnt = lambda s: sum(f["status"] == s for f in farms)
    data = {
        "meta": {
            "dates": months + targets, "originIdx": len(months) - 1, "targetMonths": targets,
            "categories": CATEGORIES, "weights": AREA_COEF[PORTAL_FACILITY],
            "liveCount": len(farms), "alertCount": cnt("경고"), "cautionCount": cnt("주의"), "normalCount": cnt("정상"),
        },
        "tiers": tiers,
        "farms": farms,
    }
    if json_path:
        Path(json_path).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    if html_path:
        html = Path(html_path).read_text(encoding="utf-8")
        block = re.compile(r'(<script id="portal-data" type="application/json">)(.*?)(</script>)', re.S)
        if not block.search(html):
            raise ValueError("HTML에 portal-data 블록이 없습니다")
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        html = block.sub(lambda m: m.group(1) + payload + m.group(3), html, count=1)
        Path(html_out or html_path).write_text(html, encoding="utf-8")
    return data


def main():
    ap = argparse.ArgumentParser(description="한우 사육밀도 6개월 조기경보 예측 엔진")
    ap.add_argument("--input", required=True, help="월별 9칸 두수 + 면적 CSV")
    ap.add_argument("--params", help="규칙 계수 JSON (없으면 입력 자료로 새로 구함)")
    ap.add_argument("--save-params", help="입력 자료로 구한 규칙 계수를 저장할 경로")
    ap.add_argument("--json", default="portal_data.json", help="출력 JSON 경로")
    ap.add_argument("--html", help="portal-data를 바꿔 넣을 HTML 경로")
    ap.add_argument("--html-out", help="HTML 저장 경로 (기본: --html 덮어쓰기)")
    args = ap.parse_args()

    raw = pd.read_csv(args.input, dtype={"농장통합번호": str, "허가번호": str}, encoding="utf-8-sig")
    panel = clean_data(raw)
    print(f"[정제] 농가 {len(panel['farms'])}곳 · {panel['months'][0]} ~ {panel['months'][-1]} · 제외 {len(panel['excluded'])}곳")

    if args.params and Path(args.params).exists():
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))
        print(f"[계수] {args.params} 사용")
    else:
        params = fit_rule_params(panel)
        print("[계수] 입력 자료로 새로 구함")
        if args.save_params:
            Path(args.save_params).write_text(json.dumps(params, ensure_ascii=False), encoding="utf-8")

    target = classify_farm_type(panel)
    panel = select_farms(panel, target)
    print(f"[대상] 관리 대상 농가 {int(target.sum())}곳 (나머지 {int((~target).sum())}곳은 다루지 않음)")
    fc9 = forecast_c9(panel, params)
    alerts = exceed_prob_and_alert(panel, fc9)
    data = export_portal_json(panel, fc9, alerts, args.json, args.html, args.html_out)
    m = data["meta"]
    print(f"[결과] 포털 농가 {m['liveCount']}곳 · 경고 {m['alertCount']} · 주의 {m['cautionCount']} · 정상 {m['normalCount']}"
          f" · 예측 {m['targetMonths'][0]} ~ {m['targetMonths'][-1]}")


if __name__ == "__main__":
    main()
