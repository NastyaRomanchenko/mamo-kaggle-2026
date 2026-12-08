"""
advanced_baselines.py — улучшенные базовые модели
"""
import pandas as pd
import numpy as np

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

results = []

for _, test_row in test.iterrows():
    sku = test_row['sku']
    month = test_row['month']  # '2021-12', '2022-01', '2022-02'
    
    train_row = train[train['sku'] == sku].iloc[0]
    
    # 1. Одногодичная сезонность (наш текущий чемпион)
    year = int(month[:4]) - 1
    prev_month_1y = f"{year}-{month[5:]}"
    pred_1y = train_row.get(prev_month_1y, 0)
    
    # 2. Двухгодичная сезонность (новинка!)
    year_2 = int(month[:4]) - 2
    prev_month_2y = f"{year_2}-{month[5:]}"
    pred_2y = train_row.get(prev_month_2y, 0)
    pred_seasonal_avg = (pred_1y + pred_2y) / 2
    
    # 3. Последний месяц
    pred_last = train_row['2021-11']
    
    # Сохраняем все варианты для одного SKU
    results.append({
        'id': test_row['id'],
        'pred_seasonal': pred_1y,
        'pred_seasonal_avg': pred_seasonal_avg,
        'pred_ensemble': 0.8 * pred_1y + 0.2 * pred_last  # Ансамбль 80/20
    })

sub = pd.DataFrame(results)

# Сохраняем три разных файла
sub[['id', 'pred_seasonal_avg']].rename(columns={'pred_seasonal_avg': 'prediction'}).to_csv('results/submission_seasonal_avg.csv', index=False)
sub[['id', 'pred_ensemble']].rename(columns={'pred_ensemble': 'prediction'}).to_csv('results/submission_ensemble_80_20.csv', index=False)

print("✅ Файлы созданы:")
print("1. results/submission_seasonal_avg.csv (усреднение за 2 года)")
print("2. results/submission_ensemble_80_20.csv (80% seasonal + 20% last)")