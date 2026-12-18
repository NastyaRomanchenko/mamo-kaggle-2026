import numpy as np
import pandas as pd

train = pd.read_csv('data/train.csv')
month_cols = [c for c in train.columns if c[:2] == '20']

H_WEIGHTS = {1: 0.50, 2: 0.65, 3: 0.70}

def diagnose(cutoff, top_n=15):
    hist_cols = [c for c in month_cols if c <= cutoff]
    holdout = [c for c in month_cols if c > cutoff][:3]
    last_month = hist_cols[-1]

    rows = []
    for _, r in train.iterrows():
        sku = r['sku']
        for h, m in enumerate(holdout, 1):
            y_mm = m[5:]
            yr = int(m[:4])
            p_last = r[last_month]
            p_last = 0.0 if pd.isna(p_last) else float(p_last)
            p_seas = r.get(f"{yr-1}-{y_mm}", 0.0)
            p_seas = 0.0 if pd.isna(p_seas) else float(p_seas)
            w = H_WEIGHTS[h]
            p_v2 = w * p_seas + (1 - w) * p_last
            actual = float(r[m])
            rows.append((sku, h, actual, p_seas, p_last, p_v2))

    df = pd.DataFrame(rows, columns=['sku', 'h', 'actual', 'p_seas', 'p_last', 'p_v2'])
    df['err_seas'] = (df['actual'] - df['p_seas']).abs()
    df['err_last'] = (df['actual'] - df['p_last']).abs()
    df['err_v2']   = (df['actual'] - df['p_v2']).abs()

    g = df.groupby('sku').agg(
        sum_actual=('actual', 'sum'),
        err_seas=('err_seas', 'sum'),
        err_last=('err_last', 'sum'),
        err_v2=('err_v2', 'sum'),
    )
    g['share_of_total_err'] = g['err_v2'] / g['err_v2'].sum()
    g = g.sort_values('err_v2', ascending=False)

    total_err = g['err_v2'].sum()
    top = g.head(top_n).copy()
    top['cum_share'] = top['share_of_total_err'].cumsum()

    print(f"\n=== cutoff={cutoff} ===  total_err_v2={total_err:,.0f}")
    print(f"Топ-{top_n} SKU дают {top['cum_share'].iloc[-1]*100:.1f}% всей ошибки\n")
    print(top[['sum_actual', 'err_seas', 'err_last', 'err_v2', 'share_of_total_err', 'cum_share']]
          .to_string(float_format=lambda x: f"{x:,.4f}"))

    # Для топ-50: сколько SKU предпочитает seasonal, а сколько last?
    top50 = g.head(50)
    prefer_seas = (top50['err_seas'] < top50['err_last']).sum()
    print(f"\nИз топ-50 SKU: seasonal лучше last у {prefer_seas}, last лучше у {50-prefer_seas}")

    # Проверим: если бы для топ-50 мы выбрали лучший из двух (оракул)
    oracle_err = np.minimum(top50['err_seas'], top50['err_last']).sum()
    v2_err = top50['err_v2'].sum()
    print(f"Ошибка топ-50: v2={v2_err:,.0f}, oracle(seas/last)={oracle_err:,.0f}, "
          f"потенциал={100*(v2_err-oracle_err)/total_err:.1f}% от общей ошибки")

for c in ['2020-11', '2021-08']:
    diagnose(c)
