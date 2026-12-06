import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from robot_dynamics.square_policy import MODELS, SquarePolicy, action_frame  # noqa: E402


def test_local_action_rotation_keeps_gripper_and_round_trips():
    action = torch.randn(3, 8, 7)
    frame, _ = torch.linalg.qr(torch.randn(3, 3, 3))
    local = action_frame(action, frame)
    assert torch.equal(local[..., 6], action[..., 6])
    torch.testing.assert_close(action_frame(local, frame.transpose(-1, -2)), action)


@pytest.mark.parametrize("name", MODELS)
def test_policy_paths_have_gradients_and_reproducible_action_sampling(name):
    state = torch.randn(3, 4, 42)
    ctx = torch.zeros(3, 121)
    actions = torch.randn(3, 8, 7)
    policy = SquarePolicy(name, 8)
    loss = policy.loss(state, ctx, actions, torch.Generator().manual_seed(2))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters()
    )
    a = policy.sample(state, ctx, 4, torch.Generator().manual_seed(3))
    b = policy.sample(state, ctx, 4, torch.Generator().manual_seed(3))
    assert a.shape == actions.shape and torch.equal(a, b) and torch.isfinite(a).all()
