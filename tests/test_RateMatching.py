"""Tests for RateMatching.py (block B04). Run: python -m pytest -q test_RateMatching.py"""
import numpy as np
import pytest
from Segmentation import Segmentation
from RateMatching import RateMatching


def _spec_bit_selection_loop(d: np.ndarray, E: int, k0: int, N_cb: int,
                             f_start: int, f_end: int) -> np.ndarray:
    """Literal while-loop from TS 38.212 clause 5.4.2.1 for bit-true verification."""
    e = np.empty(E, dtype=np.uint8)
    k, j = 0, 0
    while k < E:
        idx = (k0 + j) % N_cb
        if not (f_start <= idx < f_end):
            e[k] = d[idx]
            k += 1
        j += 1
    return e


def test_rv_k0_table():
    # Full buffer (N_cb == N): k0 = coeff * Zc
    rm1 = RateMatching(bg=1, Zc=384, Kp=8448, K=8448)
    assert [rm1.k0(rv) for rv in range(4)] == [0, 17 * 384, 33 * 384, 56 * 384]
    rm2 = RateMatching(bg=2, Zc=104, Kp=1000, K=1040)
    assert [rm2.k0(rv) for rv in range(4)] == [0, 13 * 104, 25 * 104, 43 * 104]
    # LBRM limited buffer (N_cb < N): k0 stays multiple of Zc
    rm_lbrm = RateMatching(bg=1, Zc=384, Kp=8448, K=8448, N_ref=12000)
    assert rm_lbrm.N_cb == 12000
    for rv in range(4):
        assert rm_lbrm.k0(rv) % 384 == 0 and 0 <= rm_lbrm.k0(rv) < 12000


@pytest.mark.parametrize("bg,Zc,Kp,K,N_ref,E", [
    (1, 16, 300, 352, None, 200),     # puncturing + filler skipped
    (1, 16, 300, 352, None, 2500),    # repetition wrap-around > N_cb
    (1, 208, 4264, 4576, 8000, 6000), # LBRM active + filler skipped
    (2, 7, 40, 70, None, 120),        # BG2 small CB with 30 filler bits
    (2, 384, 3840, 3840, None, 5000), # BG2 zero filler
])
@pytest.mark.parametrize("rv", [0, 1, 2, 3])
def test_matches_spec_while_loop_all_rvs(bg, Zc, Kp, K, N_ref, E, rv):
    rng = np.random.default_rng(bg * 100 + Zc + rv)
    rm = RateMatching(bg, Zc, Kp, K, N_ref=N_ref)
    d = rng.integers(0, 2, rm.N, dtype=np.uint8)
    # Mark filler with sentinel 99 in raw check to prove filler indices are never selected
    sel = rm.selection_indices(E, rv)
    assert not np.any((sel >= rm.filler_start) & (sel < rm.filler_end))

    expected = _spec_bit_selection_loop(d, E, rm.k0(rv), rm.N_cb, rm.filler_start, rm.filler_end)
    actual = rm.match(d, E, rv)
    assert actual.dtype == np.uint8 and np.array_equal(actual, expected)


def test_cb_output_lengths_allocation():
    # TS 38.212 5.4.2.1 formula check: C=3, Qm=4 (16QAM), Nl=2 -> unit=8
    # G = 100 -> floor(100/8)=12 symbols -> 12 % 3 == 0 -> [32, 32, 32] (sum 96 <= 100)
    es = RateMatching.cb_output_lengths(G=100, C=3, Qm=4, Nl=2)
    assert es == [32, 32, 32] and all(e % 8 == 0 for e in es)
    # G = 112 -> 14 symbols -> gamma = 14 % 3 = 2 -> C-gamma-1 = 0 -> [32, 40, 40] (sum 112)
    es2 = RateMatching.cb_output_lengths(G=112, C=3, Qm=4, Nl=2)
    assert es2 == [32, 40, 40] and sum(es2) == 112


def test_soft_llr_recovery_repetition_and_filler():
    info = Segmentation(1).params(8456 + 24)  # C=2, Zc=208, Kp=4264, K=4576, F=312
    rm = RateMatching.from_seg(info)
    rng = np.random.default_rng(11)
    d = rng.integers(0, 2, rm.N, dtype=np.uint8)
    d[rm.filler_start:rm.filler_end] = 0

    # High E forces wrap-around repetition -> repeated LLRs must sum (chase combining)
    E = rm.N * 2 + 100
    e_bits = rm.match(d, E, rv=2)
    e_llr = (1.0 - 2.0 * e_bits.astype(np.float64)) * 2.5  # +2.5 for 0, -2.5 for 1
    d_llr = rm.recover(e_llr, rv=2)

    assert d_llr.shape == (rm.N,) and d_llr.dtype == np.float64
    # Filler region is +inf
    assert np.all(np.isposinf(d_llr[rm.filler_start:rm.filler_end]))
    # Every non-filler bit visited >= 2 times -> hard decision matches d and magnitude >= 5.0
    non_filler = np.r_[0:rm.filler_start, rm.filler_end:rm.N]
    hard = (d_llr[non_filler] < 0).astype(np.uint8)
    assert np.array_equal(hard, d[non_filler])
    assert np.all(np.abs(d_llr[non_filler]) >= 5.0 - 1e-12)

    # Prepend punctured 2*Zc zeros -> full 68*Zc length
    full_llr = rm.prepend_punctured(d_llr)
    assert full_llr.shape == (68 * info.Zc,)
    assert not full_llr[:2 * info.Zc].any()


def test_unvisited_positions_get_zero_llr():
    rm = RateMatching(bg=2, Zc=16, Kp=120, K=160)
    e_llr = np.ones(50, dtype=np.float64) * 3.0
    d_llr = rm.recover(e_llr, rv=0)
    visited = np.unique(rm.selection_indices(50, rv=0))
    filler = np.arange(rm.filler_start, rm.filler_end)
    unvisited = np.setdiff1d(np.arange(rm.N), np.union1d(visited, filler))
    assert unvisited.size > 0
    assert not d_llr[unvisited].any()


def test_validation_errors():
    with pytest.raises(ValueError):
        RateMatching(3, 16, 100, 160)
    rm = RateMatching(1, 16, 300, 352)
    with pytest.raises(ValueError):
        rm.k0(4)
    with pytest.raises(ValueError):
        rm.match(np.zeros(rm.N - 1, dtype=np.uint8), 100)
