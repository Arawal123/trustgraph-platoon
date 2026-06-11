from trust.chi_square import chi_square_reliability


def test_clean_match_high_reliability():
    assert chi_square_reliability(10.0, 1.0, 10.01, 1.01, 0.2, 0.1) > 0.99


def test_large_mismatch_low_reliability():
    assert chi_square_reliability(20.0, 5.0, 10.0, 1.0, 0.2, 0.1) < 1e-6
