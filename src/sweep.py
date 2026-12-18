import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

def eval_wape_for_cutoff(cutoff, clip_neg=False, weights=None):
    df = train.copy()
    if clip_neg:
        for c in month_cols:
            df[c] = df[c].clip(lower=0)

    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout_cols = [c for c in month_cols if c > cutoff][:3]
    last_month = hist_cols[-1]

    # факт
    actuals = []
    for _, row in df.iterrows():
        sku = row['sku']
        for m in holdout_cols:
            actuals.append((f"{sku}_{m}", float(row[m])))
    actual_df = pd.DataFrame(actuals, columns=['id', 'actual']).set_index('id')['actual']

    preds = {w: [] for w in weights}
    ids = []

    for _, row in df.iterrows():
        sku = row['sku']
        for m in holdout_cols:
            year, mm = int(m[:4]), m[5:]
            p_last = row[last_month]
            p_last = 0.0 if pd.isna(p_last) else float(p_last)
            p1 = row.get(f"{year-1}-{mm}", 0.0)
            p1 = 0.0 if pd.isna(p1) else float(p1)
            ids.append(f"{sku}_{m}")
            for w in weights:
                preds[w].append(max(0.0, w * p1 + (1 - w) * p_last))

    y = actual_df.loc[ids].to_numpy()
    print(f"\ncutoff={cutoff} clip_neg={clip_neg}")
    for w in weights:
        p = np.array(preds[w])
        wape = np.abs(y - p).sum() / np.abs(y).sum()
        print(f"  w={w:.2f}: WAPE={wape:.4f}")

weights = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
for cutoff in ['2020-11', '2021-08']:
    eval_wape_for_cutoff(cutoff, clip_neg=False, weights=weights)
    eval_wape_for_cutoff(cutoff, clip_neg=True, weights=weights)
