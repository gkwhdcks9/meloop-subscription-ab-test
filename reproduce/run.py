"""셀 22, 27~28. 원본 검정과 추가한 집계 재계산을 분리한다."""
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.proportion import proportions_ztest


def test_revenue(userJpay_df):
    # 전체 배정자에 결제를 왼쪽 결합한 표가 필요하다.
    userJpay_df = userJpay_df.copy()
    userJpay_df['revenue'] = (
        userJpay_df['amount']
        .where(userJpay_df['payment_status'].eq('성공'), 0)
        .fillna(0)
    )
    user_revenue_df = (
        userJpay_df
        .groupby(["user_id", "group"], as_index=False)
        .agg(
            user_revenue=("revenue", "sum")
        )
    )
    # A/B 그룹별 사용자 매출
    A_amount = user_revenue_df.loc[
        user_revenue_df["group"].eq("A"),
        "user_revenue"
    ]

    B_amount = user_revenue_df.loc[
        user_revenue_df["group"].eq("B"),
        "user_revenue"
    ]

    t_stat, p_value_arpu = ttest_ind(A_amount, B_amount, equal_var = False)

    print('t-statistic:', round(t_stat, 4))
    print('p-value:', p_value_arpu)
    print('A mean ARPU:', round(A_amount.mean(), 2))
    print('B mean ARPU:', round(B_amount.mean(), 2))
    print('Difference (B - A):', round(B_amount.mean() - A_amount.mean(), 2))
    return p_value_arpu


def count_cancels(subscribed_info_df, user_info_df):
    subJuser_df = pd.merge(subscribed_info_df, user_info_df, on='user_id', how='left')

    A_sub_df = subJuser_df.loc[subJuser_df['group'].eq('A')]
    B_sub_df = subJuser_df.loc[subJuser_df['group'].eq('B')]

    A_sub_out_df = A_sub_df.loc[A_sub_df['unsubscribed_date'].notna()]
    B_sub_out_df = B_sub_df.loc[B_sub_df['unsubscribed_date'].notna()]

    A_cancel_count = A_sub_out_df.shape[0]
    B_cancel_count = B_sub_out_df.shape[0]

    A_total_count = A_sub_df.shape[0]
    B_total_count = B_sub_df.shape[0]

    return A_cancel_count, B_cancel_count, A_total_count, B_total_count

# 구독 기록 기준이다. 전체 배정자 수를 분모에 넣지 않는다.
A_cancel_count, B_cancel_count, A_total_count, B_total_count = 74, 78, 460, 453
z_stat, p_value = proportions_ztest(
    count=np.array([A_cancel_count, B_cancel_count]),
    nobs=np.array([A_total_count, B_total_count]),
    alternative='two-sided'
)

print('A 구독 취소율:', round(A_cancel_count / A_total_count, 4))
print('B 구독 취소율:', round(B_cancel_count / B_total_count, 4))
print('취소율 차이(B - A):',
      round(B_cancel_count / B_total_count
            - A_cancel_count / A_total_count, 4))
print('z-statistic:', round(z_stat, 4))
print('p-value:', p_value)
assert round(p_value, 4) == 0.6463
# 보고서의 반올림된 취소 증가 건수와 단가를 적용한다.
gap = 108577 - 72562
adjusted = gap - 27.02 * 239.68
assert round(adjusted, 2) == 29538.85
print(f"배정자당 매출 A {72562/1277:.2f} / B {108577/1223:.2f}")
title = "가상 실험 · 총매출 차이 (B − A)"
rows = [("관측 차이", gap), ("취소 증가 가정", adjusted)]

# 이 실행에서 계산한 두 값만 같은 축에 표시한다.
from pathlib import Path

out = Path(__file__).parent
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="190" viewBox="0 0 760 190">',
       '<rect width="760" height="190" fill="#F1F6FB"/>',
       f'<g font-family="sans-serif" font-size="18" fill="#163454"><text x="24" y="36">{title}</text>']
for i, (label, value) in enumerate(rows):
    y = 62 + 56 * i
    width = 370 * value / max(v for _, v in rows)
    print(f"{label}: {value:,.2f}")
    svg.append(f'<text x="24" y="{y+22}">{label}</text>'
               f'<rect x="194" y="{y}" width="{width:.2f}" height="30" rx="4" fill="{["#567092", "#007A71"][i]}"/>'
               f'<text x="{210+width:.2f}" y="{y+22}">{value:,.2f}</text>')
(out / "comparison.svg").write_text("\n".join(svg + ["</g></svg>"]), encoding="utf-8")
