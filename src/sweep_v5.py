import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

CUTOFFS = [c for i, c in enumerate(month_cols)
           if i + 1 >= 15 and len(month_cols) - i - 1 >= 3]
winter = [c for c in CUTOFFS if int(c[5:]) in (10, 11, 12)]

def safe_val(v):
    return 0.0 if pd.isna(v) else max(0.0, float(v))

def compute_R(row, hist_cols, k, lo=0.25, hi=4.0):
    recent = [safe_val(row[c]) for c in hist_cols[-k:]]
    prev = [safe_val(row[c]) for c in hist_cols[-12-k:-12]]
    sr, sp = sum(recent), sum(prev)
    if sp == 0:
        return hi if sr > 0 else 1.0
    return float(np.clip(sr / sp, lo, hi))

rows = []
for cutoff in CUTOFFS:
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout = [c for c in month_cols if c > cutoff][:3]
    lm = hist_cols[-1]
    for _, r in train.iterrows():
        R3 = compute_R(r, hist_cols, 3)
        R6 = compute_R(r, hist_cols, 6)
        for h, m in enumerate(holdout, 1):
            yr, mm = int(m[:4]), m[5:]
            seas = r.get(f"{yr-1}-{mm}", 0.0)
            seas = 0.0 if pd.isna(seas) else float(seas)
            rows.append((cutoff, h, float(r[m]), seas, safe_val(r[lm]), R3, R6))
df = pd.DataFrame(rows, columns=['cutoff', 'h', 'actual', 'seas', 'last', 'R3', 'R6'])
print(f"Всего строк: {len(df):,}  (cutoffs={len(CUTOFFS)})")

W = {1: 0.45, 2: 0.65, 3: 0.70}
w = df['h'].map(W).values
y = df['actual'].values
seas = df['seas'].values
last = df['last'].values
R3 = df['R3'].values
R6 = df['R6'].values

def wape(p, mask=None):
    if mask is None:
        return np.abs(y - np.maximum(0, p)).sum() / np.abs(y).sum()
    return np.abs(y[mask] - np.maximum(0, p[mask])).sum() / np.abs(y[mask]).sum()

wmask = df['cutoff'].isin(winter).values

# Базовый v4
p_v4 = w * (seas * (R6 ** 0.30)) + (1 - w) * last
print(f"\nv4 (R6^0.30, 0.45/0.65/0.70): all={wape(p_v4):.4f}, winter={wape(p_v4, wmask):.4f}")

# Mix: R_mix = sqrt(R3*R6)
R_mix = np.sqrt(R3 * R6)
for alpha in [0.20, 0.25, 0.30, 0.35]:
    p = w * (seas * (R_mix ** alpha)) + (1 - w) * last
    print(f"R_mix=sqrt(R3*R6)^({alpha}): all={wape(p):.4f}, winter={wape(p, wmask):.4f}")

# Адаптивный alpha по корзинам R3
def pick_alpha(r3):
    if r3 < 1.0: return 0.20
    if r3 < 1.3: return 0.30
    if r3 < 2.0: return 0.50
    return 0.70

alphas = np.array([pick_alpha(r) for r in R3])
p_adapt = w * (seas * (R6 ** alphas)) + (1 - w) * last
print(f"\nAdaptive alpha(R3) на R6: all={wape(p_adapt):.4f}, winter={wape(p_adapt, wmask):.4f}")

# Сетка alpha для R6 на полном 18-cutoff
print("\nR6 alpha sweep:")
for alpha in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
    p = w * (seas * (R6 ** alpha)) + (1 - w) * last
    print(f"  alpha={alpha:.2f}: all={wape(p):.4f}, winter={wape(p, wmask):.4f}")
