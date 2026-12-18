import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

top_skus = [568, 1619, 982, 576, 304, 1401, 281, 841, 1013, 171, 222, 1587]

for sku in top_skus:
    row = train[train['sku'] == sku].iloc[0]
    print(f"\n=== SKU {sku} (unit={row['unit']}) ===")
    # компактно: 2019, 2020, 2021 по месяцам
    for yr in [2019, 2020, 2021]:
        vals = []
        for m in range(1, 13):
            c = f"{yr}-{m:02d}"
            if c in train.columns:
                v = row[c]
                vals.append(f"{int(v):>7d}" if not pd.isna(v) else "    NaN")
        print(f"  {yr}: " + " ".join(vals))
    # итоги по годам и последние 3 мес vs год назад
    y2021 = [row[c] for c in month_cols if c.startswith('2021-')]
    y2020 = [row[c] for c in month_cols if c.startswith('2020-')]
    print(f"  sum2020={np.nansum(y2020):,.0f}  sum2021(Jan-Nov)={np.nansum(y2021):,.0f}  ratio={np.nansum(y2021)/max(np.nansum(y2020),1):.2f}")
    last3_2021 = [row[f"2021-{m:02d}"] for m in [9,10,11]]
    last3_2020 = [row[f"2020-{m:02d}"] for m in [9,10,11]]
    print(f"  2021-09..11={np.nansum(last3_2021):,.0f} vs 2020-09..11={np.nansum(last3_2020):,.0f}  ratio={np.nansum(last3_2021)/max(np.nansum(last3_2020),1):.2f}")
