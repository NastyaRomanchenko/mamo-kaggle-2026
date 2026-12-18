import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']
col_set = set(month_cols)

def get_rows(cutoff):
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout_cols = [c for c in month_cols if c > cutoff][:3]
    last_month = hist_cols[-1]
    rows = []
    for _, r in train.iterrows():
        sku = r['sku']
        for h, m in enumerate(holdout_cols, 1):
            y, mm = int(m[:4]), m[5:]
            p_last = r[last_month]
            p_last = 0.0 if pd.isna(p_last) else float(p_last)
            c1 = f"{y-1}-{mm}"
            c2 = f"{y-2}-{mm}"
            s1 = float(r[c1]) if c1 in col_set and not pd.isna(r[c1]) else None
            s2 = float(r[c2]) if c2 in col_set and not pd.isna(r[c2]) else None
            rows.append((h, float(r[m]), s1, s2, p_last))
    return pd.DataFrame(rows, columns=['h', 'y', 's1', 's2', 'last'])

def wape(y, p):
    return np.abs(y - p).sum() / np.abs(y).sum()

def seasonal_blend(s1, s2, alpha=0.7):
    # если s2 нет — используем только s1; если нет s1 — s2; если нет обоих — 0
    if s1 is not None and s2 is not None:
        return alpha * s1 + (1 - alpha) * s2
    if s1 is not None:
        return s1
    if s2 is not None:
        return s2
    return 0.0

def eval_preds(df, pred_fn, label):
    preds = []
    for _, r in df.iterrows():
        preds.append(max(0.0, pred_fn(r)))
    score = wape(df['y'].values, np.array(preds))
    print(f"  {label:45s} WAPE={score:.4f}")
    return score

H_WEIGHTS = {1: 0.45, 2: 0.65, 3: 0.70}  # усреднённые по 4 cutoff

for cutoff in ['2020-11', '2020-12', '2021-08']:
    df = get_rows(cutoff)
    print(f"\n=== cutoff={cutoff} ===")
    eval_preds(df, lambda r: 0.8 * (r.s1 or 0.0) + 0.2 * r.last, "baseline: 0.8*s1 + 0.2*last")
    eval_preds(df, lambda r: 0.60 * (r.s1 or 0.0) + 0.40 * r.last, "0.60*s1 + 0.40*last")
    eval_preds(df, lambda r: 0.65 * (r.s1 or 0.0) + 0.35 * r.last, "0.65*s1 + 0.35*last")
    eval_preds(df, lambda r: H_WEIGHTS[r.h] * (r.s1 or 0.0) + (1 - H_WEIGHTS[r.h]) * r.last,
               "per-horizon s1+last (0.45/0.65/0.70)")
    eval_preds(df, lambda r: 0.60 * seasonal_blend(r.s1, r.s2, 0.7) + 0.40 * r.last,
               "0.60*(0.7*s1+0.3*s2) + 0.40*last")
    eval_preds(df, lambda r: 0.65 * seasonal_blend(r.s1, r.s2, 0.7) + 0.35 * r.last,
               "0.65*(0.7*s1+0.3*s2) + 0.35*last")
    eval_preds(df, lambda r: H_WEIGHTS[r.h] * seasonal_blend(r.s1, r.s2, 0.7) + (1 - H_WEIGHTS[r.h]) * r.last,
               "per-horizon (0.7*s1+0.3*s2)+last")
    eval_preds(df, lambda r: H_WEIGHTS[r.h] * seasonal_blend(r.s1, r.s2, 0.8) + (1 - H_WEIGHTS[r.h]) * r.last,
               "per-horizon (0.8*s1+0.2*s2)+last")
