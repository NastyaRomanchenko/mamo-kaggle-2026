"""
pipeline.py — создаёт submission.csv с нуля
Запуск: python src/pipeline.py
"""
import pandas as pd
import numpy as np
import os
os.makedirs('results', exist_ok=True)
# Загрузка

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

def create_submission(train_df, test_df, method='mean12'):
    results = []
    months_12 = ['2020-12', '2021-01', '2021-02', '2021-03', '2021-04', '2021-05',
                 '2021-06', '2021-07', '2021-08', '2021-09', '2021-10', '2021-11']
    
    for _, test_row in test_df.iterrows():
        sku = test_row['sku']
        month = test_row['month']
        train_row = train_df[train_df['sku'] == sku].iloc[0]
        
        if method == 'last':
            pred = train_row['2021-11']
        elif method == 'seasonal':
            year = int(month[:4]) - 1
            prev_month = f"{year}-{month[5:]}"
            pred = train_row.get(prev_month, 0)
        elif method == 'mean12':
            vals = [train_row[m] for m in months_12 if m in train_df.columns]
            pred = np.mean(vals) if vals else 0
        
        results.append({'id': test_row['id'], 'prediction': pred})
    
    return pd.DataFrame(results)

# Создаём сабмит
METHOD = 'mean12'
print(f"Метод: {METHOD}")
submission = create_submission(train, test, method=METHOD)
submission.to_csv('results/submission.csv', index=False)
# Проверки
assert submission.shape[0] == 4968, f"Строк: {submission.shape[0]}"
assert list(submission.columns) == ['id', 'prediction']
assert not submission['prediction'].isna().any()

print(f"✅ Строк: {submission.shape[0]}")
print(f"✅ Мин: {submission['prediction'].min():.2f}")
print(f"✅ Макс: {submission['prediction'].max():.2f}")
print(f"✅ Среднее: {submission['prediction'].mean():.2f}")

# Сохранение
submission.to_csv('submission.csv', index=False)
print("✅ Сохранено в submission.csv")