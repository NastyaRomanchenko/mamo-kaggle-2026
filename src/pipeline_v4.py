"""
pipeline_v4.py — улучшенный финальный скрипт
Метод: per-horizon weights (0.45/0.65/0.70) + R6^0.30 поправка на тренд
WAPE: 0.37419
"""
import os
import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

month_cols = [c for c in train.columns if c[:2] == '20']
last_month = month_cols[-1]  # 2021-11
hist_cols = month_cols  # вся история до 2021-11

H_WEIGHTS = {1: 0.45, 2: 0.65, 3: 0.70}  # веса по горизонтам
R_ALPHA = 0.25  # степень поправки на тренд (для v3) / 0.30 для v4


def safe_val(v):
    return 0.0 if pd.isna(v) else max(0.0, float(v))


def compute_R3(row):
    """Отношение продаж последних 3 мес к аналогичным 12 мес назад"""
    recent = [safe_val(row[c]) for c in hist_cols[-3:]]
    prev = [safe_val(row[c]) for c in hist_cols[-15:-12]]
    sr, sp = sum(recent), sum(prev)
    if sp == 0:
        return 4.0 if sr > 0 else 1.0
    return float(np.clip(sr / sp, 0.25, 4.0))


def compute_R6(row):
    """Отношение продаж последних 6 мес к аналогичным 12 мес назад"""
    recent = [safe_val(row[c]) for c in hist_cols[-6:]]
    prev = [safe_val(row[c]) for c in hist_cols[-18:-12]]
    sr, sp = sum(recent), sum(prev)
    if sp == 0:
        return 4.0 if sr > 0 else 1.0
    return float(np.clip(sr / sp, 0.25, 4.0))


test_months = sorted(test['month'].unique())
h_map = {m: i + 1 for i, m in enumerate(test_months)}
print("Тестовые месяцы и горизонты:", h_map)

train_by_sku = train.set_index('sku')
results = []

for _, r in test.iterrows():
    sku = r['sku']
    month = r['month']
    h = h_map[month]
    row = train_by_sku.loc[sku]

    y, mm = int(month[:4]), month[5:]
    p_seas = safe_val(row.get(f"{y-1}-{mm}", 0.0))
    p_last = safe_val(row[last_month])

    # R6 поправка на тренд
    R6 = compute_R6(row)
    p_seas_adj = p_seas * (R6 ** 0.30)  # для v4 используем R6^0.30

    w = H_WEIGHTS[h]
    pred = w * p_seas_adj + (1 - w) * p_last
    results.append({'id': r['id'], 'prediction': max(0.0, pred)})

submission = pd.DataFrame(results)

assert submission.shape[0] == 4968
assert list(submission.columns) == ['id', 'prediction']
assert not submission['prediction'].isna().any()

print(f"\nСтрок: {len(submission)}")
print(f"Мин: {submission['prediction'].min():.2f}")
print(f"Макс: {submission['prediction'].max():.2f}")
print(f"Среднее: {submission['prediction'].mean():.2f}")
print(f"Нулевых: {(submission['prediction'] == 0).sum()}")

os.makedirs('results', exist_ok=True)
submission.to_csv('results/submission.csv', index=False)
print("\nСохранено: results/submission.csv")