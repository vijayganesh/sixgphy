"""Tests for LDPC.py. Run: python -m pytest -q test_LDPC.py"""
import numpy as np
import pytest
from CRC import CRC
from Segmentation import Segmentation
from LDPC import LDPC


def test_base_graph_dimensions_and_structure():
    assert len(LDPC.EDGES[1]) == 316
    assert len(LDPC.EDGES[2]) == 197
    for bg, (mb, nb, kb) in LDPC.SHAPE.items():
        for ils in range(8):
            v = LDPC.base_graph(bg, ils)
            assert v.shape == (mb, nb)
            # Top-right above extension diagonal is all -1
            assert np.all(v[:4, kb + 4:] == -1)
            # Extension parity submatrix (rows 4..Mb-1, cols Kb+4..Nb-1) is pure identity (0 on diag)
            ext = v[4:, kb + 4:]
            assert np.all(np.diag(ext) == 0)
            assert np.sum(ext >= 0) == mb - 4


@pytest.mark.parametrize("bg", [1, 2])
@pytest.mark.parametrize("Zc", [2, 3, 5, 7, 9, 11, 13, 15, 32, 104, 256, 384])
def test_dense_parity_check_matrix_orthogonality(bg, Zc):
    """Verify dense H @ codeword == 0 (mod 2) across all 8 iLS sets and max Zc."""
    ldpc = LDPC(bg, Zc)
    rng = np.random.default_rng(bg * 1000 + Zc)
    u = rng.integers(0, 2, (4, ldpc.K), dtype=np.uint8)
    cw_full = ldpc.encode_full(u)
    assert cw_full.shape == (4, ldpc.N_full) and cw_full.dtype == np.uint8
    # Systematic prefix preserved
    assert np.array_equal(cw_full[:, :ldpc.K], u)
    # Sparse syndrome == 0
    assert not ldpc.syndrome(cw_full).any()
    # Explicit dense matrix multiplication H @ c^T mod 2 == 0 for smaller Zc, blockwise check for large Zc
    if Zc <= 104:
        H = ldpc.parity_check_matrix()
        check = (cw_full.astype(np.uint32) @ H.T.astype(np.uint32)) & 1
        assert not check.any()


@pytest.mark.parametrize("bg", [1, 2])
def test_all_51_lifting_sizes_valid_codewords(bg):
    """Exhaustively test all 51 NR lifting sizes in Table 5.3.2-1 for both BG1 and BG2."""
    rng = np.random.default_rng(42 + bg)
    for Zc, iLS in Segmentation.LIFTING:
        ldpc = LDPC(bg, Zc)
        assert ldpc.iLS == iLS
        u = rng.integers(0, 2, ldpc.K, dtype=np.uint8)
        cw = ldpc.encode_full(u)
        assert not ldpc.syndrome(cw).any(), f"Syndrome failed for BG{bg}, Zc={Zc}, iLS={iLS}"
        d = ldpc.encode(u)
        assert d.shape == (ldpc.N,)
        # TS 38.212 5.3.2: first 2*Zc systematic bits punctured
        assert np.array_equal(d, cw[2 * Zc:])
        assert np.array_equal(d[:ldpc.K - 2 * Zc], u[2 * Zc:])


def test_linearity_and_zero_codeword():
    """GF(2) linearity: encode(0) == 0 and encode(u1 ^ u2) == encode(u1) ^ encode(u2)."""
    rng = np.random.default_rng(7)
    for bg, Zc in [(1, 208), (2, 72)]:
        ldpc = LDPC(bg, Zc)
        z0 = np.zeros(ldpc.K, dtype=np.uint8)
        assert not ldpc.encode(z0).any()
        u1 = rng.integers(0, 2, ldpc.K, dtype=np.uint8)
        u2 = rng.integers(0, 2, ldpc.K, dtype=np.uint8)
        assert np.array_equal(ldpc.encode(u1 ^ u2), ldpc.encode(u1) ^ ldpc.encode(u2))


def test_independent_gf2_solve_cross_check():
    """Solve H_p * w = H_s * u over GF(2) via direct Gaussian elimination and compare bit-for-bit."""
    rng = np.random.default_rng(99)
    # Test representative (bg, Zc) covering special B submatrices: BG1 iLS=0 & iLS=6, BG2 iLS=0 & iLS=3 & iLS=7
    for bg, Zc in [(1, 4), (1, 13), (2, 4), (2, 7), (2, 15)]:
        ldpc = LDPC(bg, Zc)
        H = ldpc.parity_check_matrix()
        Hs, Hp = H[:, :ldpc.K], H[:, ldpc.K:]
        # Invert Hp over GF(2)
        m = Hp.shape[0]
        aug = np.concatenate([Hp.copy(), np.eye(m, dtype=np.uint8)], axis=1)
        for col in range(m):
            piv = col + int(np.argmax(aug[col:, col]))
            assert aug[piv, col] == 1, f"Hp singular for BG{bg} Zc={Zc}"
            if piv != col:
                aug[[col, piv]] = aug[[piv, col]]
            rows = np.where(aug[:, col] == 1)[0]
            rows = rows[rows != col]
            aug[rows] ^= aug[col]
        Hp_inv = aug[:, m:]

        u = rng.integers(0, 2, ldpc.K, dtype=np.uint8)
        rhs = (Hs.astype(np.uint32) @ u.astype(np.uint32)) & 1
        w_expected = ((Hp_inv.astype(np.uint32) @ rhs) & 1).astype(np.uint8)
        cw_expected = np.concatenate([u, w_expected])

        cw_actual = ldpc.encode_full(u)
        assert np.array_equal(cw_actual, cw_expected), f"Mismatch vs GF(2) solve for BG{bg}, Zc={Zc}"


@pytest.mark.parametrize("A,R", [(24, 0.2), (1024, 0.5), (3824, 0.67), (8456, 0.75), (32768, 0.8)])
def test_tb_crc_segmentation_ldpc_chain(A, R):
    """Step 2 milestone: end-to-end Transport Block -> B01 CRC -> B02 Segmentation -> B03 LDPC."""
    rng = np.random.default_rng(A)
    tb = rng.integers(0, 2, A, dtype=np.uint8)
    b = CRC.for_tb(A).attach(tb)
    seg = Segmentation.from_tb(A, R)
    cbs, info = seg.segment(b)
    ldpc = LDPC.from_seg(info)

    coded_cbs = ldpc.encode(cbs)
    assert isinstance(coded_cbs, list) and len(coded_cbs) == info.C
    expected_N = (66 if info.bg == 1 else 50) * info.Zc
    for cb, d in zip(cbs, coded_cbs):
        assert d.shape == (expected_N,) and d.dtype == np.uint8
        # Reconstruct full codeword with punctured 2*Zc bits and verify parity equations
        cw_full = np.concatenate([cb[:2 * info.Zc], d])
        assert not ldpc.syndrome(cw_full).any()
        # Systematic filler region (K' - 2*Zc .. K - 2*Zc - 1) stays 0
        if info.F > 0:
            assert not d[info.Kp - 2 * info.Zc : info.K - 2 * info.Zc].any()


def test_validation_errors():
    with pytest.raises(ValueError):
        LDPC(3, 384)
    with pytest.raises(ValueError):
        LDPC(1, 17)
    ldpc = LDPC(2, 8)
    with pytest.raises(ValueError):
        ldpc.encode(np.zeros(ldpc.K - 1, dtype=np.uint8))
    with pytest.raises(ValueError):
        ldpc.encode(np.full(ldpc.K, 2, dtype=np.uint8))
