"""AUC 계산 공통 유틸 — 방향 오류 재발 방지.

모든 AUC 계산은 이 파일을 import 해서 사용. 
"""

import bisect


def auc(pos, neg):
    """ROC-AUC. pos=양성 점수, neg=음성 점수. pos가 크면 1.0.

    정의: P(양성 점수 > 음성 점수) + 0.5*P(동점)
    구현: 각 양성 p에 대해 neg 중 p보다 작은 개수(lo) + 0.5*동점(hi-lo).
    주의: (len(neg)-hi)를 더하면 방향이 반대가 된다(1-AUC).
    """
    neg_s = sorted(neg)
    s = 0.0
    for p in pos:
        lo = bisect.bisect_left(neg_s, p)
        hi = bisect.bisect_right(neg_s, p)
        s += lo + 0.5 * (hi - lo)
    return s / (len(pos) * len(neg))


def selftest():
    """함수 자체 검증 — 호출 전에 반드시 통과해야 한다."""
    cases = [
        ([3, 4, 5], [1, 2], 1.0),
        ([1, 2], [3, 4, 5], 0.0),
        ([2], [1, 2, 3], 0.5),
        ([5], [1, 2, 3, 4], 1.0),
    ]
    for pos, neg, exp in cases:
        got = auc(pos, neg)
        assert abs(got - exp) < 1e-9, f"AUC 자체검증 실패: {pos} vs {neg} 기대 {exp} 실제 {got}"
    return True


if __name__ == "__main__":
    selftest()
    print("AUC 유틸 자체검증 통과 (4/4)")
