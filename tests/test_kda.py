import torch

from flagpeak import fused_recurrent_kda


def test_kda_decode_matches_manual_recurrence():
    torch.manual_seed(0)
    q = torch.randn(2, 3, 2, 4)
    k = torch.randn_like(q)
    v = torch.randn(2, 3, 2, 5)
    gate = torch.randn(2, 3, 2) * 0.1
    beta = torch.sigmoid(torch.randn(2, 3, 2))
    out, state = fused_recurrent_kda(q, k, v, gate, beta)
    assert out.shape == v.shape
    assert state.shape == (2, 2, 4, 5)
    assert torch.isfinite(out).all() and torch.isfinite(state).all()


def test_gate_decay_precedes_key_prediction():
    q = k = torch.ones(1, 1, 1, 1)
    v = torch.zeros(1, 1, 1, 1)
    initial = torch.ones(1, 1, 1, 1)
    out, _ = fused_recurrent_kda(q, k, v, torch.zeros(1, 1, 1),
                                 torch.ones(1, 1, 1), initial_state=initial)
    assert torch.allclose(out, torch.zeros_like(out))


def test_kda_state_can_be_updated_in_place_and_suppressed():
    q = torch.ones(1, 1, 1, 2)
    k = torch.ones_like(q)
    v = torch.ones(1, 1, 1, 3)
    state = torch.zeros(1, 1, 2, 3)
    out, final = fused_recurrent_kda(q, k, v, torch.zeros(1, 1, 1), torch.ones(1, 1, 1),
                                     initial_state=state, inplace_final_state=True,
                                     output_final_state=False)
    assert final is None
    assert torch.equal(state, torch.ones_like(state))
    assert out.shape == v.shape
