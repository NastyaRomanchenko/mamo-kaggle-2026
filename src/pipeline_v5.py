"""
pipeline_v5.py — сезонный blend + тренд-поправка
Улучшения:
1. Усреднение сезонности за 2 года (защита от аномалий)
2. Поправка на тренд через R3 (последние 3 мес / аналогичные год назад)
3. Разные веса для горизонтов 1, 2, 3
"""
import os
import numpy as np
import pandas as pd


def safe_val(v):
    """Безопасное преобразование: NaN -> 0, отрицательные -> 0"""
    return 0.0 if pd.isna(v) else max(0.0, float(v))


def compute_R3(row, hist_cols):
    """
    Коэффициент тренда: последние 3 месяца / аналогичные 3 месяца год назад.
    R3 > 1 — спрос растёт, R3 < 1 — падает.
    Обрезаем в диапазон [0.25, 4.0], чтобы не было экстремальных значений.
    """
    if len(hist_cols) < 15:
        return 1.0
    recent = [safe_val(row[c]) for c in hist_cols[-3:]]
    prev = [safe_val(row[c]) for c in hist_cols[-15:-12]]
    sr, sp = sum(recent), sum(prev)
    if sp == 0:
        return 4.0 if sr > 0 else 1.0
    return float(np.clip(sr / sp, 0.25, 4.0))


def create_submission(train_df, test_df, weights, alpha):
    """
    Создаёт submission.csv
    
    Формула для каждого SKU и месяца:
    pred = w * (seasonal_blend * R3^alpha) + (1 - w) * last
    
    где:
    - seasonal_blend = (продажи 1 год назад + продажи 2 года назад) / 2
    - R3 = тренд-коэффициент
    - w = вес по горизонту (1, 2, 3)
    - alpha = степень поправки на тренд
    """
    month_cols = [c for c in train_df.columns if c[:2] == '20']
    last_month = month_cols[-1]
    hist_cols = month_cols
    
    test_months = sorted(test_df['month'].unique())
    h_map = {m: i + 1 for i, m in enumerate(test_months)}
    
    train_by_sku = train_df.set_index('sku')
    results = []
    
    for _, r in test_df.iterrows():
        sku = r['sku']
        month = r['month']
        h = h_map[month]
        row = train_by_sku.loc[sku]
        
        yr, mm = int(month[:4]), month[5:]
        
        # 1. Сезонность за 1 год назад
        p_seas_1y = safe_val(row.get(f"{yr-1}-{mm}", 0.0))
        
        # 2. Сезонность за 2 года назад
        p_seas_2y = safe_val(row.get(f"{yr-2}-{mm}", 0.0))
        
        # 3. Blend: усредняем два года (защита от аномалий)
        p_seas_blend = (p_seas_1y + p_seas_2y) / 2
        
        # 4. Последний месяц истории
        p_last = safe_val(row[last_month])
        
        # 5. Тренд-поправка
        R3 = compute_R3(row, hist_cols)
        p_seas_adj = p_seas_blend * (R3 ** alpha)
        
        # 6. Финальный прогноз: взвешенная смесь
        w = weights[h]
        pred = w * p_seas_adj + (1 - w) * p_last
        
        results.append({'id': r['id'], 'prediction': max(0.0, pred)})
    
    return pd.DataFrame(results)


def eval_on_cutoff(train_df, cutoff, weights, alpha):
    """Считает WAPE на заданном cutoff для проверки качества"""
    month_cols = [c for c in train_df.columns if c[:2] == '20']
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout_cols = [c for c in month_cols if c > cutoff][:3]
    last_month = hist_cols[-1]
    
    total_err = 0.0
    total_abs = 0.0
    
    for _, row in train_df.iterrows():
        R3 = compute_R3(row, hist_cols)
        
        for h, m in enumerate(holdout_cols, 1):
            yr, mm = int(m[:4]), m[5:]
            p_seas_1y = safe_val(row.get(f"{yr-1}-{mm}", 0.0))
            p_seas_2y = safe_val(row.get(f"{yr-2}-{mm}", 0.0))
            p_seas_blend = (p_seas_1y + p_seas_2y) / 2
            p_last = safe_val(row[last_month])
            actual = safe_val(row[m])
            
            p_seas_adj = p_seas_blend * (R3 ** alpha)
            w = weights[h]
            pred = w * p_seas_adj + (1 - w) * p_last
            pred = max(0.0, pred)
            
            total_err += abs(actual - pred)
            total_abs += abs(actual)
    
    return total_err / total_abs if total_abs > 0 else 1.0


# === ГЛАВНЫЙ ПРОЦЕСС ===
print("=" * 60)
print("🚀 PIPELINE V5 — SEASONAL BLEND + TREND")
print("=" * 60)

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print(f"\n📊 Данные:")
print(f"   Train: {train.shape[0]} SKU × {len([c for c in train.columns if c[:2] == '20'])} месяцев")
print(f"   Test:  {test.shape[0]} строк")

# === Конфигурация ===
# Веса по горизонтам: чем дальше прогноз, тем больше доверяем сезонности
WEIGHTS = {1: 0.45, 2: 0.65, 3: 0.70}

# Степень тренд-поправки: попробуем несколько значений
ALPHAS_TO_TRY = [0.25, 0.30, 0.40, 0.50, 0.60]

# === Шаг 1: Подбор alpha на валидации ===
print("\n🔍 Подбор оптимального alpha на cutoff 2021-08...")
best_alpha = 0.30
best_wape = float('inf')

for alpha in ALPHAS_TO_TRY:
    wape = eval_on_cutoff(train, '2021-08', WEIGHTS, alpha)
    print(f"   alpha={alpha:.2f}: WAPE={wape:.4f}")
    if wape < best_wape:
        best_wape = wape
        best_alpha = alpha

print(f"\n✅ Лучший alpha={best_alpha:.2f} (WAPE={best_wape:.4f})")

# === Шаг 2: Проверка на других cutoff ===
print("\n📋 Проверка на разных cutoff:")
for cutoff in ['2020-11', '2021-05', '2021-08']:
    wape = eval_on_cutoff(train, cutoff, WEIGHTS, best_alpha)
    print(f"   cutoff={cutoff}: WAPE={wape:.4f}")

# === Шаг 3: Создание финального submission ===
print(f"\n🎯 Создаём финальный submission (alpha={best_alpha:.2f})...")
submission = create_submission(train, test, WEIGHTS, best_alpha)

# === Шаг 4: Проверки ===
assert submission.shape[0] == 4968, f"❌ Строк: {submission.shape[0]} (нужно 4968)"
assert list(submission.columns) == ['id', 'prediction'], "❌ Неверные столбцы"
assert not submission['prediction'].isna().any(), "❌ Есть NaN"

print(f"\n✅ Проверки пройдены:")
print(f"   Строк: {len(submission)}")
print(f"   Мин: {submission['prediction'].min():.2f}")
print(f"   Макс: {submission['prediction'].max():.2f}")
print(f"   Среднее: {submission['prediction'].mean():.2f}")
print(f"   Нулевых: {(submission['prediction'] == 0).sum()}")

# === Шаг 5: Сохранение ===
os.makedirs('results', exist_ok=True)
submission.to_csv('results/submission.csv', index=False)
print(f"\n💾 Сохранено: results/submission.csv")
print("=" * 60)