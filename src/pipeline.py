"""
pipeline.py — финальный скрипт для создания submission.csv
Запуск: python src/pipeline.py
Метод: ансамбль 80% seasonal + 20% last (WAPE ~0.375)
"""
import pandas as pd
import numpy as np
import os

# Загрузка данных
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print(f"Train: {train.shape}")
print(f"Test: {test.shape}")

# Функция создания сабмита
def create_submission(train_df, test_df, method='ensemble_80_20'):
    """
    Методы:
    - 'last': как последний месяц (2021-11)
    - 'seasonal': как 12 месяцев назад
    - 'mean12': среднее за последние 12 месяцев
    - 'median12': медиана за последние 12 месяцев
    - 'seasonal_avg': усреднение за 2 года
    - 'ensemble_80_20': 80% seasonal + 20% last (ЛУЧШИЙ)
    """
    months_12 = ['2020-12', '2021-01', '2021-02', '2021-03', '2021-04', '2021-05',
                 '2021-06', '2021-07', '2021-08', '2021-09', '2021-10', '2021-11']
    
    results = []
    
    for _, test_row in test_df.iterrows():
        sku = test_row['sku']
        month = test_row['month']  # '2021-12', '2022-01', '2022-02'
        train_row = train_df[train_df['sku'] == sku].iloc[0]
        
        # Базовые прогнозы
        # 1. Last month
        pred_last = train_row['2021-11']
        
        # 2. Seasonal (1 год назад)
        year = int(month[:4]) - 1
        prev_month_1y = f"{year}-{month[5:]}"
        pred_seasonal = train_row.get(prev_month_1y, 0)
        
        # 3. Seasonal avg (2 года назад)
        year_2 = int(month[:4]) - 2
        prev_month_2y = f"{year_2}-{month[5:]}"
        pred_2y = train_row.get(prev_month_2y, 0)
        pred_seasonal_avg = (pred_seasonal + pred_2y) / 2
        
        # 4. Mean 12
        vals = [train_row[m] for m in months_12 if m in train_df.columns]
        pred_mean = np.mean(vals) if vals else 0
        
        # 5. Median 12
        pred_median = np.median(vals) if vals else 0
        
        # Выбор метода
        if method == 'last':
            pred = pred_last
        elif method == 'seasonal':
            pred = pred_seasonal
        elif method == 'mean12':
            pred = pred_mean
        elif method == 'median12':
            pred = pred_median
        elif method == 'seasonal_avg':
            pred = pred_seasonal_avg
        elif method == 'ensemble_80_20':
            pred = 0.8 * pred_seasonal + 0.2 * pred_last
        else:
            pred = pred_seasonal
        
        results.append({
            'id': test_row['id'],
            'prediction': max(0, pred)
        })
    
    return pd.DataFrame(results)

# === ГЛАВНЫЙ МЕТОД ===
METHOD = 'ensemble_80_20'

print(f"\n🚀 Метод: {METHOD}")
submission = create_submission(train, test, method=METHOD)

# Проверки
assert submission.shape[0] == 4968, f"❌ Строк: {submission.shape[0]} (нужно 4968)"
assert list(submission.columns) == ['id', 'prediction'], "❌ Неверные столбцы"
assert not submission['prediction'].isna().any(), "❌ Есть NaN"

print(f"✅ Строк: {submission.shape[0]}")
print(f"✅ Мин: {submission['prediction'].min():.2f}")
print(f"✅ Макс: {submission['prediction'].max():.2f}")
print(f"✅ Среднее: {submission['prediction'].mean():.2f}")
print(f"✅ Нулевых: {(submission['prediction'] == 0).sum()}")

# Сохранение
os.makedirs('results', exist_ok=True)
submission.to_csv('results/submission.csv', index=False)
print(f"\n✅ Сохранено в results/submission.csv")
print(f"📊 Ожидаемый Public WAPE: ~0.375")