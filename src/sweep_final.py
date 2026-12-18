import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

# Все допустимые cutoff: min 15 месяцев истории, максимум 3 после
CUTOFFS = []
for i, c in enumerate(month_cols):
    if i + 1 >= 15 and len(month_cols) - i - 1 >= 3:
        CUTOFFS.append(c)
print(f"Cutoff'ов: {len(CUTOFFS)} ({CUTOFFS[0]} .. {CUTOFFS[-1]})")

def safe_val(v):
    return 0.0 if pd.isna(v) else max(0.0, float(v))

def compute_R(row, hist_cols, k=3, lo=0.25, hi=4.0):
    recent = [safe_val(row[c]) for c in hist_cols[-k:]]
    prev = [safe_val(row[c]) for c in hist_cols[-12-k:-12]]
    sr, sp = sum(recent), sum(prev)
    if sp == 0:
        return hi if sr > 0 else 1.0
    return float(np.clip(sr / sp, lo, hi))

# Собираем все строки один раз
rows = []
for cutoff in CUTOFFS:
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout = [c for c in month_cols if c > cutoff][:3]
    last_month = hist_cols[-1]
    for _, r in train.iterrows():
        R3 = compute_R(r, hist_cols, k=3)
        R6 = compute_R(r, hist_cols, k=6)
        for h, m in enumerate(holdout, 1):
            yr, mm = int(m[:4]), m[5:]
            seas = r.get(f"{yr-1}-{mm}", 0.0)
            seas = 0.0 if pd.isna(seas) else float(seas)
            rows.append((
                h, float(r[m]), seas, safe_val(r[last_month]),
                R3, R6,
            ))

df = pd.DataFrame(rows, columns=['h', 'actual', 'seas', 'last', 'R3', 'R6'])
print(f"Всего строк: {len(df):,}")
y = df['actual'].values
seas = df['seas'].values
last = df['last'].values
R3 = df['R3'].values
R6 = df['R6'].values
h_arr = df['h'].values

def wape(p):
    return np.abs(y - np.maximum(0, p)).sum() / np.abs(y).sum()

# 1) Сетка alpha для R3 и R6 при базовых весах (0.5, 0.65, 0.7)
print("\n=== alpha sweep (per-h weights 0.5/0.65/0.7) ===")
w_base = np.array([{1: 0.50, 2: 0.65, 3: 0.70}[h] for h in h_arr])
for src, R in [('R3', R3), ('R6', R6)]:
    for alpha in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        p = w_base * (seas * (R ** alpha)) + (1 - w_base) * last
        print(f"  {src} alpha={alpha:.2f}: WAPE={wape(p):.4f}")

# 2) Веса при alpha=0.25 (R3) и alpha=0.20 (R3)
print("\n=== per-h weight variants при alpha=0.25 (R3) ===")
seas_adj = seas * (R3 ** 0.25)
weight_variants = [
    ("0.50/0.65/0.70", {1: 0.50, 2: 0.65, 3: 0.70}),
    ("0.45/0.65/0.70", {1: 0.45, 2: 0.65, 3: 0.70}),
    ("0.50/0.60/0.70", {1: 0.50, 2: 0.60, 3: 0.70}),
    ("0.55/0.65/0.70", {1: 0.55, 2: 0.65, 3: 0.70}),
    ("0.50/0.65/0.75", {1: 0.50, 2: 0.65, 3: 0.75}),
    ("0.55/0.70/0.75", {1: 0.55, 2: 0.70, 3: 0.75}),
    ("0.60/0.70/0.75", {1: 0.60, 2: 0.70, 3: 0.75}),
    ("const 0.60",     {1: 0.60, 2: 0.60, 3: 0.60}),
    ("const 0.65",     {1: 0.65, 2: 0.65, 3: 0.65}),
]
for name, wmap in weight_variants:
    w_vec = np.array([wmap[h] for h in h_arr])
    p = w_vec * seas_adj + (1 - w_vec) * last
    print(f"  {name:20s} WAPE={wape(p):.4f}")

# 3) Лучшая связка — проверим ещё раз на «зимних» cutoff'ах отдельно
print("\n=== Топ-конфигурация на зимних и остальных cutoff'ах ===")
w_vec_best = np.array([{1: 0.50, 2: 0.65, 3: 0.70}[h] for h in h_arr])
best_p = w_vec_best * seas_adj + (1 - w_vec_best) * last
df['pred_best'] = best_p
winter_mask = df['h'].isin([1, 2, 3])  # placeholder

# Отдельно проверим по группам cutoff: зима = cutoff окт-янв, остальные
# Восстановим cutoff в df (он был утерян). Пересоберём с cutoff-меткой:
rows2 = []
for cutoff in CUTOFFS:
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout = [c for c in month_cols if c > cutoff][:3]
    last_month = hist_cols[-1]
    for _, r in train.iterrows():
        R3_ = compute_R(r, hist_cols, k=3)
        for h, m in enumerate(holdout, 1):
            yr, mm = int(m[:4]), m[5:]
            seas_ = r.get(f"{yr-1}-{mm}", 0.0)
            seas_ = 0.0 if pd.isna(seas_) else float(seas_)
            rows2.append((cutoff, h, float(r[m]), seas_, safe_val(r[last_month]), R3_))
df2 = pd.DataFrame(rows2, columns=['cutoff', 'h', 'actual', 'seas', 'last', 'R3'])
w_vec_all = np.array([{1: 0.50, 2: 0.65, 3: 0.70}[h] for h in df2['h'].values])
df2['pred'] = w_vec_all * (df2['seas'].values * (df2['R3'].values ** 0.25)) + (1 - w_vec_all) * df2['last'].values
df2['pred_no'] = w_vec_all * df2['seas'].values + (1 - w_vec_all) * df2['last'].values

def wape_sub(sub, col):
    if len(sub) == 0:
        return float('nan')
    return np.abs(sub['actual'].values - np.maximum(0, sub[col].values)).sum() / np.abs(sub['actual'].values).sum()

# месяцы holdout: возьмём зима = holdout включает декабрь/январь/февраль
# проще: посмотрим по cutoff-месяцам. cutoff=окт->ноя-янв (включает январь), cutoff=ноя->дек-фев (зима), cutoff=дек->янв-мар (зима)
winter_cutoffs = [c for c in CUTOFFS if int(c[5:]) in (10, 11, 12)]
print(f"Зимних cutoff'ов: {len(winter_cutoffs)}: {winter_cutoffs}")
sub_w = df2[df2['cutoff'].isin(winter_cutoffs)]
print(f"  Зима:  no R3 = {wape_sub(sub_w, 'pred_no'):.4f},  with R3 = {wape_sub(sub_w, 'pred'):.4f}")
sub_o = df2[~df2['cutoff'].isin(winter_cutoffs)]
print(f"  Не-зима: no R3 = {wape_sub(sub_o, 'pred_no'):.4f},  with R3 = {wape_sub(sub_o, 'pred'):.4f}")
