"""
pipeline.py — базовый финальный скрипт
Метод: ансамбль 80% seasonal + 20% last
WAPE: ~0.375
"""
import os
import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

month_cols = [c for c in train.columns if c[:2] == '20']
last_month = month_cols[-1]  # 2021-11

H_WEIGHTS = {1: 0.50, 2: 0.65, 3: 0.70}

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
    prev_1y = f"{y-1}-{mm}"

    p_last = row[last_month]
    p_last = 0.0 if pd.isna(p_last) else float(p_last)

    p_seasonal = row.get(prev_1y, 0.0)
    p_seasonal = 0.0 if pd.isna(p_seasonal) else float(p_seasonal)

    w = H_WEIGHTS[h]
    pred = w * p_seasonal + (1 - w) * p_last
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