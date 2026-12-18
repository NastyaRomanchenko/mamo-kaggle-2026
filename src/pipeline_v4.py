import os
import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
month_cols = [c for c in train.columns if c[:2] == '20']
last_month = month_cols[-1]

def safe_val(v):
    return 0.0 if pd.isna(v) else max(0.0, float(v))

def compute_R(row, hist_cols, k, lo=0.25, hi=4.0):
    recent = [safe_val(row[c]) for c in hist_cols[-k:]]
    prev = [safe_val(row[c]) for c in hist_cols[-12-k:-12]]
    sr, sp = sum(recent), sum(prev)
    if sp == 0:
        return hi if sr > 0 else 1.0
    return float(np.clip(sr / sp, lo, hi))

# === 1. Проверка на зимних cutoff'ах (окт-дек) ===
CUTOFFS = [c for i, c in enumerate(month_cols)
           if i + 1 >= 15 and len(month_cols) - i - 1 >= 3]
winter_cutoffs = [c for c in CUTOFFS if int(c[5:]) in (10, 11, 12)]

def eval_winter(use_r6=False, alpha=0.30, weights=None):
    w_map = weights or {1: 0.45, 2: 0.65, 3: 0.70}
    err_sum, abs_sum = 0.0, 0.0
    for cutoff in winter_cutoffs:
        hist_cols = [c for c in month_cols if c <= cutoff]
        holdout = [c for c in month_cols if c > cutoff][:3]
        lm = hist_cols[-1]
        for _, r in train.iterrows():
            R3 = compute_R(r, hist_cols, 3)
            R6 = compute_R(r, hist_cols, 6)
            R = R6 if use_r6 else R3
            for h, m in enumerate(holdout, 1):
                yr, mm = int(m[:4]), m[5:]
                seas = r.get(f"{yr-1}-{mm}", 0.0)
                seas = 0.0 if pd.isna(seas) else float(seas)
                last = safe_val(r[lm])
                p = w_map[h] * (seas * (R ** alpha)) + (1 - w_map[h]) * last
                p = max(0.0, p)
                actual = float(r[m])
                err_sum += abs(actual - p)
                abs_sum += abs(actual)
    return err_sum / abs_sum

print("=== Зимние cutoff'ы (окт-дек) ===")
print(f"R3 alpha=0.25, 0.50/0.65/0.70: {eval_winter(False, 0.25, {1:0.50,2:0.65,3:0.70}):.4f}")
print(f"R3 alpha=0.25, 0.45/0.65/0.70: {eval_winter(False, 0.25, {1:0.45,2:0.65,3:0.70}):.4f}")
print(f"R6 alpha=0.30, 0.45/0.65/0.70: {eval_winter(True, 0.30, {1:0.45,2:0.65,3:0.70}):.4f}")
print(f"R6 alpha=0.35, 0.45/0.65/0.70: {eval_winter(True, 0.35, {1:0.45,2:0.65,3:0.70}):.4f}")

# === 2. Генерируем submission_v4 (R6^0.30 + 0.45/0.65/0.70) ===
test_months = sorted(test['month'].unique())
h_map = {m: i + 1 for i, m in enumerate(test_months)}
H_WEIGHTS = {1: 0.45, 2: 0.65, 3: 0.70}
R_ALPHA = 0.30

train_by_sku = train.set_index('sku')
results = []
for _, r in test.iterrows():
    sku = r['sku']
    month = r['month']
    h = h_map[month]
    row = train_by_sku.loc[sku]
    yr, mm = int(month[:4]), month[5:]
    seas = safe_val(row.get(f"{yr-1}-{mm}", 0.0))
    last = safe_val(row[last_month])
    R6 = compute_R(row, month_cols, 6)
    pred = H_WEIGHTS[h] * (seas * (R6 ** R_ALPHA)) + (1 - H_WEIGHTS[h]) * last
    results.append({'id': r['id'], 'prediction': max(0.0, pred)})

sub = pd.DataFrame(results)
assert sub.shape[0] == 4968 and not sub['prediction'].isna().any()
print(f"\nsubmission_v4: строк={len(sub)}, мин={sub['prediction'].min():.2f}, макс={sub['prediction'].max():.2f}, среднее={sub['prediction'].mean():.2f}")
os.makedirs('results', exist_ok=True)
sub.to_csv('results/submission_v4.csv', index=False)
print("Сохранено: results/submission_v4.csv")
