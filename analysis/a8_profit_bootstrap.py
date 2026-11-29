"""추가 분석 - 기대이익의 통계적 불확실성 (부트스트랩)

python analysis/a8_profit_bootstrap.py
먼저 python src/train.py 가 필요 (test 예측 확률)

a5 의 기대이익(£6,969)은 시험 고객 1,484명 한 번의 결과.
같은 방법으로 고객을 다시 뽑으면 얼마나 달라지는지 구할 것.
시험 고객을 5,000번 복원추출(부트스트랩)해 임계값별 기대이익을 다시 계산함.
정렬했을 때 2.5% 와 97.5% 위치의 값을 95% 범위로 쓸 것.
가정(반응률, 마진, 쿠폰 원가)과 모델은 그대로 두고 '시험 고객이 달라지면 생기는 흔들림'만 보려고 함.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import PRED, SEED  # noqa: E402

# 같은 폴더의 a5 에 있는 가정, 임계값 목록, 유지 고객 매출 측정, 쿠폰 1장의 이익 계산을 다시 사용함
from a5_profit import THRESHOLDS, measure_r_retained, values  # noqa: E402

# 고객을 다시 뽑는 횟수
N_BOOT = 5000


def customer_profits(
    y: np.ndarray, prob: np.ndarray, value_tp: float, value_fp: float
) -> np.ndarray:
    # 고객 한 명이 임계값마다 만드는 이익
    # 모양: (고객 수, 임계값 수)

    # 확률이 임계값 이상이면 쿠폰을 보냄
    # 보낸 고객이 이탈자면 value_tp, 유지 고객이면 value_fp, 보내지 않으면 0
    sent = prob[:, None] >= THRESHOLDS[None, :]
    gain = np.where(y == 1, value_tp, value_fp)
    return sent * gain[:, None]


def bootstrap_profit(per_customer: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    # 고객을 복원추출로 다시 뽑아 임계값별 기대이익을 구함
    # 모양: (다시 뽑은 횟수, 임계값 수)
    n = per_customer.shape[0]
    rng = np.random.default_rng(seed)

    # 한 번 다시 뽑는 것 = 고객마다 몇 번 뽑혔는지(합이 n) 세는 것
    counts = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)

    # (다시 뽑은 횟수, 고객 수) * (고객 수, 임계값 수) = (다시 뽑은 횟수, 임계값 수)
    return counts @ per_customer


def main() -> int:
    if not PRED.exists():
        raise SystemExit(f"{PRED} 가 없습니다. 먼저 python src/train.py 를 실행하세요.")
    t = pd.read_parquet(PRED)
    y, prob = t["y"].to_numpy(), t["p_logit"].to_numpy()

    r_med, _, _ = measure_r_retained()
    value_tp, value_fp = values(r_med)

    per_customer = customer_profits(y, prob, value_tp, value_fp)

    # 실제 시험 고객으로 구한 임계값별 이익
    point = per_customer.sum(axis=0)
    boot = bootstrap_profit(per_customer, N_BOOT, SEED)

    best_index = int(point.argmax())
    half_index = int(np.flatnonzero(THRESHOLDS == 0.50)[0])
    best_thr = float(THRESHOLDS[best_index])

    # 1. 이익의 95% 범위
    # 최적 임계값, 기본값 0.50, 둘의 차이
    diff_point = point[best_index] - point[half_index]
    diff_boot = boot[:, best_index] - boot[:, half_index]
    items = [
        (
            f"최적 임계값 {best_thr:.2f} 의 기대이익",
            point[best_index],
            boot[:, best_index],
        ),
        ("기본값 0.50 의 기대이익", point[half_index], boot[:, half_index]),
        (f"차이 (최적 {best_thr:.2f} - 기본값 0.50)", diff_point, diff_boot),
    ]
    rows = []
    print(f"[부트스트랩] 시험 고객 {len(y):,}명을 {N_BOOT:,}번 다시 뽑음\n")
    for name, estimate, sample in items:
        low, high = np.percentile(sample, [2.5, 97.5])
        print(f"  {name}: £{estimate:,.0f}  95% 범위 £{low:,.0f} ~ £{high:,.0f}")
        rows.append(
            {"항목": name, "추정값": estimate, "95% 하한": low, "95% 상한": high}
        )

    share = float((diff_boot > 0).mean())
    print(
        f"  최적 {best_thr:.2f} 이 기본값 0.50 보다 이익이 큰 경우: 다시 뽑은 {share:.1%}"
    )

    # 2. 최적 임계값 자체가 얼마나 흔들리는가
    # 다시 뽑을 때마다 이익이 가장 큰 임계값을 구해 어느 임계값이 몇 번 최적이었는지 셈
    best_each = THRESHOLDS[boot.argmax(axis=1)]
    stability = (
        pd.Series(best_each)
        .value_counts(normalize=True)
        .sort_index()
        .rename_axis("임계값")
        .reset_index(name="최적이었던 비율")
    )
    print("\n  다시 뽑을 때 이익이 가장 큰 임계값:")
    for _, row in (
        stability.sort_values("최적이었던 비율", ascending=False).head(5).iterrows()
    ):
        print(f"    {row['임계값']:.2f}: {row['최적이었던 비율']:.1%}")

    (ROOT / "reports").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(
        ROOT / "reports" / "a8_profit_bootstrap.csv", index=False, encoding="utf-8"
    )
    stability.to_csv(
        ROOT / "reports" / "a8_threshold_stability.csv", index=False, encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ====================================================================================================
# [설계 메모]
# ====================================================================================================
# 1. 부트스트랩을 선정한 이유
#    a5 의 £6,969 는 시험 고객 1,484명 한 번의 결과라 고객이 달라지면 값도 달라질 수 있음
#    기대이익은 고객 한 명 한 명의 이익을 더한 값이므로 고객을 복원추출로 다시 뽑아 합을 다시 구하면 흔들림을 알 수 있음
#    새로운 가정이나 수식 없이 데이터만으로 범위를 구할 수 있다는 장점이 있음
#    다시 뽑는 일을 반복문 대신 행렬 곱(뽑힌 횟수 * 고객별 이익)으로 한 번에 계산함
#
# 2. 이 범위로 파악할 수 있는 것
#    파악할 수 있는 것: 시험 고객이 달라지면 생기는 흔들림 (표본 크기에서 오는 불확실성)
#    그러나 반응률, 마진, 쿠폰 원가 같은 가정의 불확실성(a5 의 민감도 분석이 다룸)은 알 수 없음
#    학습 고객이 달라지면 모델이 달라지는 점 또한 알 수 없음
#    최적 임계값을 시험 고객에서 고른 뒤 같은 고객으로 범위를 구했다는 선택 편향 파악 불가
#    따라서 이 범위는 실제 불확실성의 일부이고 실제보다 좁을 수 있다고 결론 내림
#
# 3. 결과 해석
#    최적 0.30 과 기본값 0.50 의 차이는 £734 (95% 범위 £438 ~ £1,073)이고 5,000번 모두 0.30 이 더 컸음
#    따라서 "0.30 이 0.50 보다 낫다" 는 결론은 시험 고객 표본 때문에 뒤집히지 않음
#    그러나 최적 임계값 자체는 0.30 이 70.4%, 0.20 이 17.1%, 0.25 가 8.5% 로 흔들림
#    곡선이 0.20 ~ 0.30 구간에서 평평해서 "정확히 0.30" 이 아니라 "0.20 ~ 0.30 근처" 가 정확한 표현임
# ====================================================================================================


# ====================================================================================================
# [실행 결과]  python analysis/a8_profit_bootstrap.py
# ====================================================================================================
# [부트스트랩] 시험 고객 1,484명을 5,000번 다시 뽑음
#
#   최적 임계값 0.30 의 기대이익: £6,969  95% 범위 £6,340 ~ £7,595
#   기본값 0.50 의 기대이익: £6,236  95% 범위 £5,667 ~ £6,798
#   차이 (최적 0.30 - 기본값 0.50): £734  95% 범위 £438 ~ £1,073
#   최적 0.30 이 기본값 0.50 보다 이익이 큰 경우: 다시 뽑은 100.0%
#
#   다시 뽑을 때 이익이 가장 큰 임계값:
#     0.30: 70.4%
#     0.20: 17.1%
#     0.25: 8.5%
#     0.15: 2.6%
#     0.40: 0.6%
# ====================================================================================================
