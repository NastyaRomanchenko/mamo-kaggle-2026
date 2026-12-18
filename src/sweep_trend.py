import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

H_WEIGHTS = {1: 0.50, 2: 0.65, 3: 0.70}

def wape(y, p):
    return np.abs(y - p).sum() / np.abs(y).sum()

def prep(cutoff):
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout = [c for c in month_cols if c > cutoff][:3]
    return hist_cols, holdout

def level_features(row, hist_cols, h):
    # последние месяцы истории
    vals3 = [row[c] for c in hist_cols[-3:] if not pd.isna(row[c])]
    vals6 = [row[c] for c in hist_cols[-6:] if not pd.isna(row[c])]
    vals12 = [row[c] for c in hist_cols[-12:] if not pd.isna(row[c])]
    mean3 = float(np.mean(vals3)) if vals3 else 0.0
    mean6 = float(np.mean(vals6)) if vals6 else 0.0
    med3 = float(np.median(vals3)) if vals3 else 0.0
    mean12 = float(np.mean(vals12)) if vals12 else 0.0
    prev12 = hist_cols[-24:-12] if len(hist_cols) >= 24 else []
    vals_prev12 = [row[c] for c in prev12 if c in row and not pd.isna(row[c])]
    mean_prev12 = float(np.mean(vals_prev12)) if vals_prev12 else mean12
    return dict(last=float(row[hist_cols[-1]]) if not pd.isna(row[hist_cols[-1]]) else 0.0,
                mean3=mean3, mean6=mean6, med3=med3,
                mean12=mean12, mean_prev12=mean_prev12)

def eval_recipe(df, name, pred_fn):
    preds = np.array([max(0.0, pred_fn(r)) for _, r in df.iterrows()])
    sc = wape(df['y'].values, preds)
    print(f"  {name:52s} WAPE={sc:.4f}")
    return sc

for cutoff in ['2020-11', '2020-12', '2021-08']:
    hist_cols, holdout = prep(cutoff)
    rows = []
    for _, row in train.iterrows():
        feats = level_features(row, hist_cols, 0)
        for h, m in enumerate(holdout, 1):
            y, mm = int(m[:4]), m[5:]
            p_seas = row.get(f"{y-1}-{mm}", 0.0)
            p_seas = 0.0 if pd.isna(p_seas) else float(p_seas)
            y_val = float(row[m])
            rows.append(dict(
                h=h, y=y_val, seas=p_seas,
                last=feats['last'], mean3=feats['mean3'], mean6=feats['mean6'], med3=feats['med3'],
                mean12=feats['mean12'], mean_prev12=feats['mean_prev12'],
            ))
    df = pd.DataFrame(rows)
    df['trend_r'] = np.where(df['mean_prev12'] > 0, df['mean12'] / df['mean_prev12'], 1.0)
    df['trend_r'] = df['trend_r'].clip(0.5, 2.0)

    print(f"\n=== cutoff={cutoff} ===")
    # базовая v2 с last
    eval_recipe(df, "v2: per-h w*seas + (1-w)*last",
                lambda r: H_WEIGHTS[r.h]*r.seas + (1-H_WEIGHTS[r.h])*r.last)
    # замена last на сглаженные уровни
    for lev in ['mean3', 'mean6', 'med3']:
        eval_recipe(df, f"v2 level={lev}",
                    lambda r, lev=lev: H_WEIGHTS[r.h]*r.seas + (1-H_WEIGHTS[r.h])*r[lev])
    # тренд-поправка сезонности
    for gamma in [0.25, 0.5, 1.0]:
        eval_recipe(df, f"v2 + seas*trend^{gamma} (level=last)",
                    lambda r, g=gamma: H_WEIGHTS[r.h]*(r.seas*(r.trend_r**g)) + (1-H_WEIGHTS[r.h])*r.last)
    # комбо: тренд-поправка + сглаженный уровень
    for lev in ['mean3', 'mean6']:
        for gamma in [0.25, 0.5]:
            eval_recipe(df, f"v2 seas*trend^{gamma} + level={lev}",
                        lambda r, lev=lev, g=gamma: H_WEIGHTS[r.h]*(r.seas*(r.trend_r**g)) + (1-H_WEIGHTS[r.h])*r[lev])
