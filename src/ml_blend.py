import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']
T = len(month_cols)
M_raw = train[month_cols].to_numpy(dtype=float)
M = np.maximum(M_raw, 0.0)
N = len(train)

le = LabelEncoder()
unit_code = le.fit_transform(train['unit'].astype(str).values)
unit_freq = pd.Series(unit_code).map(pd.Series(unit_code).value_counts()).to_numpy()

CUTOFFS = [c for i, c in enumerate(month_cols) if i + 1 >= 15 and T - i - 1 >= 3]
CUTOFF_IDX = {c: i for i, c in enumerate(month_cols)}
H_W = {1: 0.45, 2: 0.65, 3: 0.70}

def safe_ratio(num, den, lo=0.25, hi=4.0):
    ratio = np.ones_like(num, dtype=float)
    nz = den > 0
    ratio[nz] = num[nz] / den[nz]
    ratio[~nz] = np.where(num[~nz] > 0, hi, 1.0)
    return np.clip(ratio, lo, hi)

def make_base_features(pos):
    last = M[:, pos]
    def lag(k):
        idx = pos - k
        return M[:, idx] if idx >= 0 else np.zeros(N)
    def win_stats(k):
        start = max(0, pos - k + 1)
        w = M[:, start:pos + 1]
        return (w.mean(1), w.std(1), w.min(1), w.max(1), np.median(w, 1))
    mean3, std3, min3, max3, med3 = win_stats(3)
    mean6, std6, min6, max6, med6 = win_stats(6)
    mean12, std12, min12, max12, med12 = win_stats(12)
    mean24, std24, min24, max24, med24 = win_stats(24)
    R3 = np.ones(N)
    if pos >= 14:
        R3 = safe_ratio(M[:, pos-2:pos+1].sum(1), M[:, pos-14:pos-11].sum(1))
    R6 = np.ones(N)
    if pos >= 17:
        R6 = safe_ratio(M[:, pos-5:pos+1].sum(1), M[:, pos-17:pos-11].sum(1))
    hist = M[:, :pos + 1]
    mean_all = hist.mean(1); std_all = hist.std(1); med_all = np.median(hist, 1)
    zero_all = (hist == 0).mean(1)
    start12 = max(0, pos - 11)
    zero12 = (M[:, start12:pos + 1] == 0).mean(1)
    eps = 1.0
    return {
        'last': last, 'lag2': lag(2), 'lag3': lag(3), 'lag6': lag(6),
        'lag12': lag(12), 'lag13': lag(13), 'lag24': lag(24),
        'mean3': mean3, 'std3': std3, 'min3': min3, 'max3': max3, 'med3': med3,
        'mean6': mean6, 'std6': std6, 'min6': min6, 'max6': max6, 'med6': med6,
        'mean12': mean12, 'std12': std12, 'min12': min12, 'max12': max12, 'med12': med12,
        'mean24': mean24, 'std24': std24, 'min24': min24, 'max24': max24, 'med24': med24,
        'mean_all': mean_all, 'std_all': std_all, 'med_all': med_all,
        'zero_all': zero_all, 'zero12': zero12,
        'R3': R3, 'R6': R6,
        'last_over_mean12': last / (mean12 + eps),
        'last_over_med12': last / (med12 + eps),
        'mean3_over_mean12': mean3 / (mean12 + eps),
        'mean6_over_mean12': mean6 / (mean12 + eps),
        'last_over_lag12': last / (lag(12) + eps),
        'unit_code': unit_code.astype(float),
        'unit_freq': unit_freq.astype(float),
    }

def make_rows_for_pos(pos):
    base = make_base_features(pos)
    rows = []
    for h in (1, 2, 3):
        tidx = pos + h
        if tidx >= T: continue
        target_month = month_cols[tidx]
        tmonth_num = int(target_month[5:])
        s1 = M[:, tidx - 12] if tidx - 12 >= 0 else np.zeros(N)
        s2 = M[:, tidx - 24] if tidx - 24 >= 0 else np.zeros(N)
        last = base['last']; mean12 = base['mean12']; R6 = base['R6']
        w = H_W[h]
        v4 = np.maximum(0.0, w * (s1 * (R6 ** 0.30)) + (1 - w) * last)
        data = dict(base)
        data['h'] = np.full(N, h, dtype=float)
        data['target_month_num'] = np.full(N, tmonth_num, dtype=float)
        data['seasonal_1y'] = s1
        data['seasonal_2y'] = s2
        data['seasonal_over_last'] = s1 / (last + 1.0)
        data['seasonal_over_mean12'] = s1 / (mean12 + 1.0)
        data['v4_pred'] = v4
        data['actual_raw'] = M_raw[:, tidx]
        data['actual_clip'] = M[:, tidx]
        df_h = pd.DataFrame(data)
        df_h['sku'] = train['sku'].values
        df_h['month'] = target_month
        df_h['cutoff'] = month_cols[pos]
        rows.append(df_h)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

print("Собираем признаки...", flush=True)
t0 = time.time()
data = pd.concat([make_rows_for_pos(CUTOFF_IDX[c]) for c in CUTOFFS], ignore_index=True)
meta_cols = ['sku', 'month', 'cutoff', 'actual_raw', 'actual_clip']
feature_cols = [c for c in data.columns if c not in meta_cols]
print(f"Готово за {time.time()-t0:.1f} сек. Dataset: {data.shape}", flush=True)

def wape_vec(y_true, y_pred):
    return np.abs(y_true - np.maximum(0, y_pred)).sum() / np.abs(y_true).sum()

blend_weights = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
results = {}

for recent_n in [6, 12, 99]:
    preds_by_bw = {bw: [] for bw in blend_weights}
    ys_all, v4_all = [], []
    cutoffs_eval = []
    for i in range(6, len(CUTOFFS)):  # стартуем с 6-го cutoff, где уже >= 20k train строк
        val_c = CUTOFFS[i]
        train_cs = CUTOFFS[max(0, i - 2 - recent_n):i - 2]
        tr = data[data['cutoff'].isin(train_cs)]
        va = data[data['cutoff'] == val_c]
        if len(tr) == 0: continue

        X_tr = tr[feature_cols].to_numpy(dtype=float)
        y_res = tr['actual_clip'].values - tr['v4_pred'].values
        X_va = va[feature_cols].to_numpy(dtype=float)

        model = HistGradientBoostingRegressor(
            loss='absolute_error', max_iter=60, learning_rate=0.05,
            max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0,
            early_stopping=True, n_iter_no_change=8, random_state=42)
        model.fit(X_tr, y_res)
        corr = model.predict(X_va)
        v4 = va['v4_pred'].values
        ml = np.maximum(0.0, v4 + corr)
        for bw in blend_weights:
            preds_by_bw[bw].append(bw * ml + (1 - bw) * v4)
        ys_all.append(va['actual_raw'].values)
        v4_all.append(v4)
        cutoffs_eval.append(val_c)
        print(f"  recent={recent_n:2d}  cutoff={val_c}  n_train={len(tr):5d}  готово", flush=True)

    y_all = np.concatenate(ys_all)
    v4_all_cat = np.concatenate(v4_all)
    cutoffs_arr = np.concatenate([np.full(len(y), c) for y, c in zip(ys_all, cutoffs_eval)])
    for bw in blend_weights:
        p_all = np.concatenate(preds_by_bw[bw])
        results[(recent_n, bw)] = (wape_vec(y_all, p_all), y_all, p_all, cutoffs_arr)

    # печатаем для этого recent_n
    print(f"--> recent={recent_n}: v4={wape_vec(y_all, v4_all_cat):.4f}", flush=True)
    for bw in blend_weights:
        sc, y_, p_, _ = results[(recent_n, bw)]
        print(f"    bw={bw:.1f}: {sc:.4f}", flush=True)

print("\n=== Лучшие комбинации (overall WAPE, cutoff'ы 2020-09..2021-08) ===", flush=True)
for (rn, bw), (sc, y_, p_, cs_) in sorted(results.items(), key=lambda kv: kv[1][0])[:10]:
    winter = np.array([c[5:] in ('10','11','12') for c in cs_])
    w_sc = wape_vec(y_[winter], p_[winter])
    print(f"  recent={rn:2d}, bw={bw:.1f}: all={sc:.4f}, winter={w_sc:.4f}", flush=True)
