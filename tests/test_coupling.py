"""Fast CPU/tensor tests for Q_S exactness, wire codec, deferred weighting, and cost law."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from saki_rl import (
    CDF53_TOTAL,
    active_group_mask,
    block_waste,
    cdf53_counts,
    conditional_proposal,
    correct_exact,
    equal_gpu_delta,
    expected_grid_penalty,
    optimal_width,
    select_active_rows,
    variance_floor_ratio,
)
from saki_rl.audit import tokenizer_counts, tv_summary
from saki_rl.wire import decode_1rtt_bytes, encode_1rtt_bytes


def test_exhaustive_small_laws_exactness():
    """Exhaustive check over all 3-token laws with total=8 and k in {1,2,4,8}."""
    n = 8
    laws = [np.array(x, dtype=np.int64) for x in itertools.product(range(n + 1), repeat=3) if sum(x) == n]
    checked = 0
    for q in laws:
        for k in (1, 2, 4, 8):
            d = n // k
            cells = np.zeros((d, 3), dtype=np.int64)
            for t in range(n):
                x, idx, w = conditional_proposal(q, t, k=k)
                cells[t % d, x] += 1
                assert int(w.sum()) == k
            assert np.array_equal(cells.sum(axis=0), q)
            for p in laws:
                common = np.minimum(p, cells * d)
                rem = np.maximum(p - cells * d, 0)
                assert np.all(common + rem == p)
                extra = (int(rem.sum()) / d - int(np.maximum(p - q, 0).sum())) / n
                gap, bound, nnz = expected_grid_penalty(p, q, k=k, total=n)
                assert extra == pytest.approx(gap, abs=1e-12)
                assert 0.0 <= gap <= bound + 1e-12
                assert nnz == pytest.approx(np.count_nonzero(cells) / d, abs=1e-12)
                checked += 1
    assert checked == 8100


def test_cdf53_wire_roundtrip_and_correction():
    rng = random.Random(42)
    p = cdf53_counts(np.array([2.1, 1.4, -0.3, -1.2, 0.0]))
    q = cdf53_counts(np.array([1.7, 1.8, -0.2, -1.1, 0.2]))
    assert int(p.sum()) == CDF53_TOTAL and int(q.sum()) == CDF53_TOTAL
    for _ in range(25):
        u = rng.randrange(CDF53_TOTAL)
        cand, ids, w = conditional_proposal(q, u, k=4096)
        pkt = encode_1rtt_bytes(cand, ids, w, k=4096)
        c2, m2, ids2, scaled = decode_1rtt_bytes(pkt, k=4096)
        assert c2 == cand and np.array_equal(ids2, ids) and int(scaled.sum()) == CDF53_TOTAL
        assert m2 == int(scaled[ids2 == cand][0])
        emitted, _ = correct_exact(p, cand, ids, w, rng)
        assert 0 <= emitted < p.size


def test_padded_output_head():
    support = np.array([True, False, True])
    row = np.array([0., 200., 0., 400.])
    assert tokenizer_counts(row, support).tolist() == [CDF53_TOTAL // 2, 0, CDF53_TOTAL // 2]
    with pytest.raises(ValueError):
        tokenizer_counts(row[:2], support)


def test_unsigned_grid_boundary():
    torch = pytest.importorskip("torch")
    from saki_rl.wire import pack_grid_packets, unpack_grid_packets

    q = torch.tensor([[CDF53_TOTAL, 0]])
    tickets = candidates = torch.tensor([0])
    packet = pack_grid_packets(q, tickets, candidates, k=32768)
    assert bytes(packet.tolist()) == encode_1rtt_bytes(0, [0], [32768], k=32768)
    _, _, masses, (_, _, weights) = unpack_grid_packets(packet, 1)
    assert masses.item() == CDF53_TOTAL and weights.item() == 32768
    with pytest.raises(ValueError):
        pack_grid_packets(q, tickets, candidates, k=65536)
    with pytest.raises(ValueError):
        encode_1rtt_bytes(0, [0], [65536], k=65536)


def test_torch_wire_parity_and_sparse_residual():
    torch = pytest.importorskip("torch")
    from saki_rl.wire import pack_grid_packets, torch_sparse_residual, unpack_grid_packets

    rng_np = np.random.default_rng(7)
    rows = 8
    vocab = 32
    p_np = np.stack([cdf53_counts(rng_np.normal(size=vocab)) for _ in range(rows)])
    q_np = np.stack([cdf53_counts(rng_np.normal(size=vocab)) for _ in range(rows)])
    rng = random.Random(123)
    tickets = [rng.randrange(CDF53_TOTAL) for _ in range(rows)]
    ref = [conditional_proposal(q_np[i], tickets[i], k=4096) for i in range(rows)]
    cands = torch.tensor([r[0] for r in ref], dtype=torch.long)
    buf = pack_grid_packets(torch.tensor(q_np), torch.tensor(tickets, dtype=torch.long), cands, k=4096)
    xx, sizes, masses, enc = unpack_grid_packets(buf, rows)
    assert xx.tolist() == [r[0] for r in ref]
    assert sizes.tolist() == [len(r[1]) for r in ref]
    r_idx, ids, w = enc
    for i, (c, r_ids, r_w) in enumerate(ref):
        m = r_idx == i
        assert ids[m].tolist() == r_ids.tolist() and w[m].tolist() == r_w.tolist()
    picks, res_masses, _, ys = torch_sparse_residual(torch.tensor(p_np), enc, [0, 3], rng, k=4096)
    assert picks.tolist() == [0, 3] and all(m > 0 for m in res_masses) and all(0 <= y < vocab for y in ys)


def test_deferred_weighting_cost_law_and_audit():
    rewards = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1], dtype=np.float64)
    gids = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    mask, stats = select_active_rows(rewards, gids, [10] * 9)
    assert np.array_equal(mask, np.array([False, False, False, True, True, True, False, False, False]))
    assert stats["elided_tokens"] == 60 and np.array_equal(mask, active_group_mask(rewards, gids))
    assert block_waste(0.0, 16) == pytest.approx(0.0)
    verify_ms = {8: 0.37, 16: 0.29, 32: 0.26}
    assert optimal_width(0.025, g_q=0.35, verify_ms=verify_ms)[0] == 16
    assert optimal_width(0.035, g_q=0.35, verify_ms=verify_ms)[0] == 8
    assert equal_gpu_delta(0.0, 16, 0.30, 0.25, 0.40, 0.30) < 0.0
    assert variance_floor_ratio(0.25, relative_bias=0.0) == pytest.approx(3.0)
    assert variance_floor_ratio(0.25, relative_bias=0.5) == pytest.approx(0.75)
    assert variance_floor_ratio(0.25, relative_bias=2.0) == pytest.approx(3.0)
    p = np.stack([cdf53_counts(np.array([2.0, 0.5, -1.0]))])
    assert tv_summary(p, p)["mean_tv"] == 0.0
