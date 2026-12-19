"""
create_val_submission.py — создание validation файлов для проверки на cutoff
Использование: python src/create_val_submission.py --cutoff 2021-08
"""
import argparse
import os
import numpy as np
import pandas as pd


def get_month_cols(df):
    return [c for c in df.columns if c[:2] == '20']


def create_val_submission(train_df, cutoff, method):
    month_cols = get_month_cols(train_df)
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout_cols = [c for c in month_cols if c > cutoff][:3]

    last_month = hist_cols[-1]
    months_12 = hist_cols[-12:]

    results = []

    for _, row in train_df.iterrows():
        sku = row['sku']

        for month in holdout_cols:
            year = int(month[:4])
            mm = month[5:]

            pred_last = row[last_month]
            pred_last = 0.0 if pd.isna(pred_last) else float(pred_last)

            prev_1y = f"{year - 1}-{mm}"
            pred_seasonal = row.get(prev_1y, 0.0)
            pred_seasonal = 0.0 if pd.isna(pred_seasonal) else float(pred_seasonal)

            prev_2y = f"{year - 2}-{mm}"
            pred_2y = row.get(prev_2y, 0.0)
            pred_2y = 0.0 if pd.isna(pred_2y) else float(pred_2y)

            vals = [row[m] for m in months_12 if m in train_df.columns and not pd.isna(row[m])]
            pred_mean = float(np.mean(vals)) if vals else 0.0

            if method == 'last':
                pred = pred_last
            elif method == 'seasonal':
                pred = pred_seasonal
            elif method == 'mean12':
                pred = pred_mean
            elif method == 'seasonal_avg':
                pred = (pred_seasonal + pred_2y) / 2
            elif method == 'ensemble_80_20':
                pred = 0.8 * pred_seasonal + 0.2 * pred_last
            else:
                raise ValueError(f"Unknown method: {method}")

            results.append({
                'id': f"{sku}_{month}",
                'prediction': max(0.0, pred),
            })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cutoff', required=True, help='YYYY-MM')
    args = parser.parse_args()

    train = pd.read_csv('data/train.csv')
    os.makedirs('results/val', exist_ok=True)

    methods = ['last', 'seasonal', 'mean12', 'seasonal_avg', 'ensemble_80_20']

    for method in methods:
        sub = create_val_submission(train, args.cutoff, method)
        path = f'results/val/val_{method}.csv'
        sub.to_csv(path, index=False)
        print(f"Сохранено: {path} ({len(sub)} строк)")


if __name__ == '__main__':
    main()