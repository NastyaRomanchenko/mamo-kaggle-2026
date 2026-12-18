import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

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
            p1 = r.get(f"{y-1}-{mm}", 0.0)
            p1 = 0.0 if pd.isna(p1) else float(p1)
            p2 = r.get(f"{y-2}-{mm}", 0.0)
            p2 = 0.0 if pd.isna(p2) else float(p2)
            rows.append((h, float(r[m]), p1, p2, p_last))
    return pd.DataFrame(rows, columns=['h', 'y', 's1', 's2', 'last'])

def wape(y, p):
    return np.abs(y - p).sum() / np.abs(y).sum()

weights = np.round(np.arange(0.40, 0.76, 0.05), 2)

for cutoff in ['2020-10', '2020-11', '2020-12', '2021-08']:
    df = get_rows(cutoff)
    print(f"\n=== cutoff={cutoff} ===")
    # общий вес
    best_w, best_score = None, 1e9
    for w in weights:
        p = w * df['s1'].values + (1 - w) * df['last'].values
        sc = wape(df['y'].values, np.maximum(0, p))
        if sc < best_score:
            best_score, best_w = sc, w
    print(f"  best common w={best_w:.2f} -> WAPE={best_score:.4f}")
    # по горизонтам
    for h in [1, 2, 3]:
        sub = df[df['h'] == h]
        bw, bs = None, 1e9
        for w in weights:
            p = w * sub['s1'].values + (1 - w) * sub['last'].values
            sc = wape(sub['y'].values, np.maximum(0, p))
            if sc < bs:
                bs, bw = sc, w
        print(f"  h={h}: best w={bw:.2f} -> WAPE={bs:.4f}")
    # для сравнения: seasonal_w (0.7*s1+0.3*s2) и смесь с last
    for w in [0.5, 0.6, 0.7]:
        sw = 0.7 * df['s1'].values + 0.3 * df['s2'].values
        p = w * sw + (1 - w) * df['last'].values
        print(f"  seasonal_w + last (w={w:.1f}): WAPE={wape(df['y'].values, np.maximum(0, p)):.4f}")
