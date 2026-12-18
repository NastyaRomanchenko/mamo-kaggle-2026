import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

H_WEIGHTS = {1: 0.50, 2: 0.65, 3: 0.70}
CUTOFFS = ['2020-11', '2020-12', '2021-05', '2021-06', '2021-07', '2021-08']

def safe_val(v):
    return 0.0 if pd.isna(v) else max(0.0, float(v))

def compute_R(row, hist_cols, k):
    if len(hist_cols) < 12 + k:
        return 1.0
    recent = [safe_val(row[c]) for c in hist_cols[-k:]]
    prev = [safe_val(row[c]) for c in hist_cols[-12-k:-12]]
    sr, sp = sum(recent), sum(prev)
    if sr == 0 and sp == 0:
        return 1.0
    if sp == 0:
        return 4.0  # новый спрос, обрезаем
    r = sr / sp
    return float(np.clip(r, 0.25, 4.0))

def build_all_rows():
    rows = []
    for cutoff in CUTOFFS:
        hist_cols = [c for c in month_cols if c <= cutoff]
        holdout = [c for c in month_cols if c > cutoff][:3]
        last_month = hist_cols[-1]
        for _, r in train.iterrows():
            R3 = compute_R(r, hist_cols, 3)
            R6 = compute_R(r, hist_cols, 6)
            for h, m in enumerate(holdout, 1):
                yr, mm = int(m[:4]), m[5:]
                seas = r.get(f"{yr-1}-{mm}", 0.0)
                seas = 0.0 if pd.isna(seas) else float(seas)
                last = safe_val(r[last_month])
                actual = float(r[m])
                rows.append((cutoff, h, actual, seas, last, R3, R6))
    return pd.DataFrame(rows, columns=['cutoff', 'h', 'actual', 'seas', 'last', 'R3', 'R6'])

df = build_all_rows()
print(f"Всего строк: {len(df)} (6 cutoff * 1656 SKU * 3 мес)\n")

def wape(p):
    return np.abs(df['actual'].values - np.maximum(0, p)).sum() / np.abs(df['actual'].values).sum()

def w_for_h(hs):
    return np.array([H_WEIGHTS[h] for h in hs])

w_vec = w_for_h(df['h'].values)
y = df['actual'].values
seas = df['seas'].values
last = df['last'].values

print("=== Общий WAPE по всем 6 cutoff'ам ===")
print(f"{'v2 (baseline, last)':45s} {wape(w_vec*seas + (1-w_vec)*last):.4f}")

for name, R in [('R3', df['R3'].values), ('R6', df['R6'].values)]:
    for alpha in [0.25, 0.5, 0.75, 1.0]:
        seas_adj = seas * (R ** alpha)
        p = w_vec * seas_adj + (1 - w_vec) * last
        print(f"v2 + seas*{name}^{alpha:<4} + last            {wape(p):.4f}")

# чистый сезонный с поправкой и разными весами (исследуем сетку w для проверки)
for alpha in [0.5, 1.0]:
    for w_const in [0.6, 0.7, 0.8]:
        seas_adj = seas * (df['R3'].values ** alpha)
        p = w_const * seas_adj + (1 - w_const) * last
        print(f"w={w_const} seas*R3^{alpha} + last                  {wape(p):.4f}")

# вариант: R^alpha применяем к обеим частям (и к seas, и к last? нет смысла, last уже актуальный)
# вариант: last * (seas / seas_last_year_same_month)? проверим shape-ratio
