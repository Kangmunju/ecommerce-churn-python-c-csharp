"""추가 분석 - 트리 계열 모델과 비교

python analysis/a7_tree_models.py

"로지스틱과 MLP를 제외한 트리 모델을 사용하지 않은 이유" 에 대한 답을 실측으로 남김.
같은 분할(train.split)과 같은 5-fold 로 랜덤 포레스트와 Gradient Boosting 을 로지스틱과 비교.
하이퍼 파라미터는 튜닝하지 않음.
Gradient Boosting 은 기본값과 규제를 강하게 한 설정을 모두 기록함."""

import sys
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import SEED, load_xy, make_logit, split  # noqa: E402

# 같은 폴더의 a6 에 있는 AUC 표준오차 함수를 다시 사용
from a6_mlp_pitfalls import auc_std_error  # noqa: E402


def display_width(text: str) -> int:
    """화면에서 차지하는 칸 수. 한글처럼 넓은 글자는 2칸, 숫자와 영문은 1칸으로 셈."""
    width = 0
    for ch in text:
        # east_asian_width: 글자가 화면에서 넓은지(W, F) 좁은지 알려 주는 표준 분류
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            width += 2
        else:
            width += 1
    return width


def pad_right(text: str, width: int) -> str:
    """글자 오른쪽에 공백을 붙여 화면 칸 수를 width 로 맞춤 (왼쪽 정렬)."""
    return text + " " * (width - display_width(text))


def pad_left(text: str, width: int) -> str:
    """글자 왼쪽에 공백을 붙여 화면 칸 수를 width 로 맞춤 (오른쪽 정렬)."""
    return " " * (width - display_width(text)) + text


def print_table(table: pd.DataFrame) -> None:
    """한글이 섞여도 열이 맞도록 칸 수를 직접 계산해서 표를 찍음.

    pandas 의 to_string 은 한글 한 글자를 1칸으로 세어서 열이 어긋남.
    """
    columns = ["시험 AUC", "5-fold 평균", "5-fold 표준편차", "로지스틱과의 차이"]
    name_width = max(display_width(name) for name in table["모델"]) + 3
    widths = [display_width(col) + 3 for col in columns]

    header = pad_right("모델", name_width)
    for col, width in zip(columns, widths):
        header += pad_left(col, width)
    print(header)
    print("-" * display_width(header))

    for index, row in table.iterrows():
        line = pad_right(row["모델"], name_width)
        values = [f"{row[col]:.4f}" for col in columns[:3]]
        # 기준 모델(첫 줄)은 자기 자신과의 차이가 없으므로 - 로 표시함
        if index == 0:
            values.append("-")
        else:
            values.append(f"{row['로지스틱과의 차이']:+.4f}")
        for value, width in zip(values, widths):
            line += pad_left(value, width)
        print(line)


def make_models() -> dict:
    # 비교할 모델들
    # 첫 번째가 기준(로지스틱)이고 나머지는 트리 계열
    return {
        "로지스틱(기준)": make_logit(),
        "랜덤 포레스트": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=1
        ),
        "Gradient Boosting(기본값)": HistGradientBoostingClassifier(random_state=SEED),
        "Gradient Boosting(규제 강함)": HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=200,
            l2_regularization=1.0,
            random_state=SEED,
        ),
    }


def main() -> int:
    X, y = load_xy()
    Xtr, Xte, ytr, yte = split(X, y)

    # train.py 와 같은 5-fold (같은 시드, 같은 섞기)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    rows = []
    for name, model in make_models().items():
        # 시험 AUC: 학습셋으로 학습한 뒤 시험셋에서 잰 값
        test_auc = roc_auc_score(yte, model.fit(Xtr, ytr).predict_proba(Xte)[:, 1])

        # 5-fold: 전체 데이터를 5조각으로 나눠 조각마다 AUC 를 잰 뒤 평균과 표준편차를 구함
        fold_auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        rows.append(
            {
                "모델": name,
                "시험 AUC": test_auc,
                "5-fold 평균": fold_auc.mean(),
                "5-fold 표준편차": fold_auc.std(),
            }
        )

    table = pd.DataFrame(rows)
    base = float(table.loc[0, "시험 AUC"])
    table["로지스틱과의 차이"] = table["시험 AUC"] - base

    print("[트리 계열 vs 로지스틱]")
    print_table(table)

    # 시험 고객 수로 정해지는 AUC 의 표집 오차와 비교함
    se = auc_std_error(base, int(yte.sum()), int(len(yte) - yte.sum()))
    best_gap = float(table.iloc[1:]["로지스틱과의 차이"].max())
    print(f"\n  시험 {len(yte):,}명으로 잰 AUC 의 표집 오차(표준오차)는 약 {se:.4f}")
    print(f"  트리 계열 중 가장 큰 차이: {best_gap:+.4f}")
    if best_gap < se:
        print(
            "  → 모든 트리 모델의 차이가 표집 오차보다 작음 → 트리 계열이 더 낫다고 말할 수 없다."
        )
    else:
        print("  → 표집 오차를 넘는 트리 모델이 있음 → 모델 선택을 다시 검토해야 한다.")

    (ROOT / "reports").mkdir(exist_ok=True)
    table.to_csv(ROOT / "reports" / "a7_tree_models.csv", index=False, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# ====================================================================================================
# [설계 메모]
# ====================================================================================================
# 1. 이 모델들로 선택한 이유
#    표 데이터에서 가장 많이 쓰는 트리 계열 두 가지를 선택했음 (랜덤 포레스트, Gradient Boosting)
#    HistGradientBoostingClassifier 는 scikit-learn 에 들어 있어 새 라이브러리를 설치할 필요가 없음
#    트리 모델은 피처를 표준화할 필요가 없어 로지스틱과 달리 Pipeline 에 표준화를 넣지 않음
#
# 2. 튜닝하지 않고 설정을 모두 기록한 이유
#    Gradient Boosting 은 기본값과 규제를 강하게 한 설정(깊이 3, 학습률 0.05, L2 규제 1.0)을 적어둠
#    좋은 값만 골라서 적으면 트리 모델이 실제보다 좋아 보이거나 나빠 보일 수 있음
#    기본값은 시험 AUC 가 로지스틱보다 낮고 규제를 강하게 하면 높아지므로 설정에 따라 순서가 바뀌게 됨
#
# 3. 결과 해석과 한계
#    트리 계열과 로지스틱의 시험 AUC 차이는 -0.0081 ~ +0.0117 이고 표집 오차(약 0.0120)와 비슷하거나 작음
#    규제를 강하게 한 Gradient Boosting 은 차이(+0.0117)가 표집 오차 안에 겨우 들어오는 수준임을 확인함
#    트리 모델이 더 낫다고 단정할 수 없고 똑같다고 단정하기도 어려움 (트리 쪽이 조금 높은 경향이 있음)
#    5-fold 평균 차이(최대 +0.0070)는 5-fold 표준편차(약 0.008)보다 작은 것을 확인함
#    한 번의 분할과 5-fold 만 사용했고 하이퍼파라미터를 탐색하지 않았으므로 튜닝하면 달라질 가능성이 있음
#    로지스틱은 계수로 해석할 수 있다는 점(개요 탭의 계수 해석)이 비슷한 성능에서의 이점임
# ====================================================================================================


# ====================================================================================================
# [실행 결과]  python analysis/a7_tree_models.py
# ====================================================================================================
# [트리 계열 vs 로지스틱]
# 모델                              시험 AUC   5-fold 평균   5-fold 표준편차   로지스틱과의 차이
# ----------------------------------------------------------------------------------------------
# 로지스틱(기준)                      0.7818        0.8044            0.0080                   -
# 랜덤 포레스트                       0.7827        0.8053            0.0091             +0.0009
# Gradient Boosting(기본값)           0.7738        0.7979            0.0095             -0.0081
# Gradient Boosting(규제 강함)        0.7935        0.8114            0.0077             +0.0117
#
#   시험 1,484명으로 잰 AUC 의 표집 오차(표준오차)는 약 0.0120
#   트리 계열 중 가장 큰 차이: +0.0117
#   → 모든 트리 모델의 차이가 표집 오차보다 작음 → 트리 계열이 더 낫다고 말할 수 없다.
# ====================================================================================================
