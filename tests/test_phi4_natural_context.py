"""Independent natural-context gates using CPU-only fake causal attention."""
import pytest
import torch
from crypto_predictor.phi4_model import Phi4ForecastModel
from test_phi4_model import FakeCausalBackbone


@pytest.fixture
def case():
    torch.manual_seed(813)
    backbone = FakeCausalBackbone()
    model = Phi4ForecastModel(backbone)
    values = torch.randn(2, 2, 3, 10)
    return model, backbone, values, torch.zeros_like(values, dtype=torch.bool)


def test_natural_asset_major_sequence_and_identity_linked_readouts(case):
    model, backbone, values, missing = case
    ids = torch.tensor([[1, 0], [0, 1]])
    outputs = model(values, missing, context_tokens=None, asset_ids=ids)
    embeddings, kwargs = backbone.calls[-1]
    assert embeddings.shape == (2, 8, 32)
    for batch in range(2):
        for asset in range(2):
            for scale in range(3):
                numeric = torch.cat((values[batch, asset, scale], torch.zeros(10)))
                expected = (model.encoder(numeric) + model.asset_embedding(ids[batch, asset])
                            + model.scale_embedding(torch.tensor(scale)))
                torch.testing.assert_close(embeddings[batch, asset * 3 + scale], expected)
            torch.testing.assert_close(embeddings[batch, 6 + asset], model.readout_queries(ids[batch, asset]))
    assert torch.equal(kwargs['attention_mask'], torch.ones(2, 8, dtype=torch.long))
    assert kwargs['use_cache'] is False and kwargs['return_dict'] is True
    assert backbone.config.use_cache is False
    median, lower, upper = outputs
    assert median.shape == lower.shape == upper.shape == (2, 2, 3)
    assert torch.all(lower <= median) and torch.all(median <= upper)


def test_queries_and_outputs_follow_subset_input_identity(case):
    model, backbone, values, missing = case
    # A single ETH row retains identity 1; row position cannot turn it into BTC.
    model(values[:, 1:], missing[:, 1:], context_tokens=None, asset_ids=[1])
    embeddings, _ = backbone.calls[-1]
    assert embeddings.shape == (2, 4, 32)
    torch.testing.assert_close(embeddings[:, -1], model.readout_queries.weight[1].expand(2, -1))
    # Select the actual returned hidden rows: output order must match query order.
    model(values, missing, context_tokens=None, asset_ids=[1, 0])
    embeddings, _ = backbone.calls[-1]
    hidden = backbone(inputs_embeds=embeddings).last_hidden_state
    expected = model.head(hidden[:, -2:])
    actual = model(values, missing, context_tokens=None, asset_ids=[1, 0])
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize('budget', [16, 32, 64])
def test_explicit_probes_repeat_all_cells_and_default_stays_16(case, budget):
    model, backbone, values, missing = case
    model(values, missing, context_tokens=None)
    natural = backbone.calls[-1][0][:, :6].detach().clone()
    model(values, missing, context_tokens=budget)
    probe = backbone.calls[-1][0]
    assert probe.shape[1] == budget + 2
    for position in range(budget):
        torch.testing.assert_close(probe[:, position], natural[:, position % 6], rtol=0, atol=0)
    model(values, missing)
    assert backbone.calls[-1][0].shape[1] == 18


@pytest.mark.parametrize('assets,scales,valid', [(1, 1, True), (2, 32, True), (2, 33, False), (1, 65, False), (0, 3, False), (2, 0, False)])
def test_natural_bounds_count_context_excluding_queries(assets, scales, valid):
    backbone = FakeCausalBackbone()
    model = Phi4ForecastModel(backbone)
    values = torch.randn(1, assets, scales, 10)
    mask = torch.zeros_like(values, dtype=torch.bool)
    if valid:
        model(values, mask, context_tokens=None)
        assert backbone.calls[-1][0].shape[1] == assets * scales + assets
    else:
        with pytest.raises(ValueError):
            model(values, mask, context_tokens=None)
        assert not backbone.calls


def test_fully_missing_cell_is_retained_with_explicit_flags(case):
    model, backbone, values, missing = case
    missing[:, 1, 2] = True
    poisoned = values.clone()
    poisoned[:, 1, 2] = float('nan')
    outputs = model(poisoned, missing, context_tokens=None)
    embeddings, _ = backbone.calls[-1]
    expected = (model.encoder(torch.cat((torch.zeros(10), torch.ones(10))))
                + model.asset_embedding.weight[1] + model.scale_embedding.weight[2])
    torch.testing.assert_close(embeddings[:, 5], expected.expand(2, -1))
    for a, b in zip(outputs, model(values, missing, context_tokens=None)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError, match='finite'):
        model(poisoned, torch.zeros_like(missing), context_tokens=None)


def test_natural_gradients_reach_each_context_and_frozen_weights_survive_step(case):
    model, backbone, values, missing = case
    # Exercise a differentiable dtype conversion through the frozen backbone.
    backbone.double()
    before = {n: p.detach().clone() for n, p in backbone.named_parameters()}
    values.requires_grad_(True)
    for query in range(2):
        outputs = model(values, missing, context_tokens=None)
        gradient = torch.autograd.grad(outputs[0][:, query].sum(), values)[0]
        assert torch.isfinite(gradient).all()
        assert torch.all(gradient.abs().sum(-1) > 0)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.01)
    outputs = model(values, missing, context_tokens=None)
    loss = sum(output.square().mean() for output in outputs)
    assert torch.isfinite(loss)
    loss.backward()
    for name in ('encoder', 'asset_embedding', 'scale_embedding', 'readout_queries', 'head'):
        grads = [p.grad for p in getattr(model, name).parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0
    encoder_before = model.encoder.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(encoder_before, model.encoder.weight)
    for name, parameter in backbone.named_parameters():
        assert not parameter.requires_grad and parameter.grad is None
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
