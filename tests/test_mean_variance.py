"""Objective/head correctness checks; synthetic data never measures market skill."""
from types import SimpleNamespace
import copy
import pytest
import torch
from torch import nn
from crypto_predictor.mean_variance import MeanVarianceHead, mean_variance_loss, variance_from_rho
from crypto_predictor.phi4_model import Phi4ForecastModel


def test_point_formula_and_analytic_uncertainty():
    mu = torch.tensor([1.,3.],requires_grad=True); y = torch.tensor([3.,7.]); rho = torch.tensor([0.,2.],requires_grad=True)
    loss = mean_variance_loss(mu,rho,y,torch.ones(2,dtype=torch.bool))
    assert loss['point'].item() == 5.
    v = variance_from_rho(rho)
    torch.testing.assert_close(loss['uncertainty'], .5*(v.log()+(y-mu).detach().square()/v).mean())
    torch.testing.assert_close(loss['total'], loss['point']+loss['uncertainty'])


def test_total_mean_gradient_equals_point_and_variance_cannot_shrink_mean_gradient():
    for raw in (-10.,0.,100000.):
        mu = torch.tensor([1.,-1.],requires_grad=True); rho = torch.full((2,),raw,requires_grad=True)
        losses = mean_variance_loss(mu,rho,torch.tensor([3.,2.]),torch.ones(2,dtype=torch.bool))
        a = torch.autograd.grad(losses['total'],mu,retain_graph=True)[0]
        b = torch.autograd.grad(losses['point'],mu,retain_graph=True)[0]
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        assert torch.autograd.grad(losses['uncertainty'],mu,allow_unused=True)[0] is None
        assert a.norm()>0


def test_variance_detaches_features_and_heads_have_disjoint_parameters():
    head = MeanVarianceHead(4); hidden = torch.randn(5,4,requires_grad=True)
    mu,rho = head(hidden)
    losses = mean_variance_loss(mu,rho,torch.randn_like(mu),torch.ones_like(mu,dtype=torch.bool))
    losses['uncertainty'].backward()
    assert hidden.grad is None
    assert all(p.grad is None for p in head.mean_head.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.variance_head.parameters())
    assert set(map(id,head.mean_head.parameters())).isdisjoint(map(id,head.variance_head.parameters()))


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_mask_selects_before_arithmetic_and_float32(dtype):
    mu = torch.tensor([1.,float('nan'),float('inf')],dtype=dtype,requires_grad=True)
    rho = torch.tensor([0.,float('nan'),float('-inf')],dtype=dtype,requires_grad=True)
    y = torch.tensor([3.,float('inf'),float('nan')],dtype=dtype)
    loss = mean_variance_loss(mu,rho,y,torch.tensor([True,False,False]))
    assert all(v.dtype==torch.float32 and torch.isfinite(v) for v in loss.values())
    loss['total'].backward()
    assert torch.isfinite(mu.grad).all() and torch.isfinite(rho.grad).all()
    assert torch.equal(mu.grad[1:],torch.zeros_like(mu.grad[1:]))
    assert torch.equal(rho.grad[1:],torch.zeros_like(rho.grad[1:]))


def test_empty_and_valid_nonfinite_rejected():
    x = torch.zeros(3)
    with pytest.raises(ValueError,match='valid target'): mean_variance_loss(x,x,x,torch.zeros(3,dtype=torch.bool))
    for index in range(3):
        inputs = [x.clone() for _ in range(3)]; inputs[index][0]=float('nan')
        with pytest.raises(ValueError,match='finite'): mean_variance_loss(*inputs,torch.ones(3,dtype=torch.bool))


def test_initial_empirical_variance_and_positive_floor_extremes():
    head = MeanVarianceHead(4,initial_variance=[.2,1.,100.])
    _,rho = head(torch.randn(6,4))
    torch.testing.assert_close(variance_from_rho(rho),torch.tensor([.2,1.,100.]).expand(6,-1))
    assert variance_from_rho(torch.tensor([-1e6])).item() == pytest.approx(1e-4)
    assert torch.isfinite(variance_from_rho(torch.tensor([1e6]))).all()


def test_heteroscedastic_synthetic_variance_learns_separate_levels():
    torch.manual_seed(7); torch.set_num_threads(1)
    hidden = torch.cat((torch.zeros(2000,1),torch.ones(2000,1)))
    target = torch.randn(4000,1)*torch.where(hidden==0,.2,2.)
    head = MeanVarianceHead(1,n_horizons=1)
    with torch.no_grad(): head.mean_head.weight.zero_(); head.mean_head.bias.zero_()
    optimizer = torch.optim.Adam(head.variance_head.parameters(),lr=.08)
    for _ in range(300):
        optimizer.zero_grad(); loss=mean_variance_loss(*head(hidden),target,torch.ones_like(target,dtype=torch.bool))
        loss['uncertainty'].backward(); optimizer.step()
    v = variance_from_rho(head(torch.tensor([[0.],[1.]]))[1]).detach().flatten()
    assert v[0]<.1 and v[1]>3 and v[1]/v[0]>50
    assert head.mean_head.weight.item()==0


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.config=SimpleNamespace(hidden_size=8,use_cache=True); self.mix=nn.Linear(8,8).to(torch.bfloat16)
    def forward(self,inputs_embeds,**kwargs):
        assert kwargs['use_cache'] is False
        return SimpleNamespace(last_hidden_state=torch.tanh(self.mix(inputs_embeds.cumsum(1))))


def test_fake_frozen_phi4_gradients_fingerprint_and_reload_parity():
    torch.manual_seed(7); backbone=FakeBackbone(); model=Phi4ForecastModel(backbone,n_assets=1,n_features=2,output_mode='mean_variance')
    before=copy.deepcopy(backbone.state_dict()); x=torch.randn(2,1,3,2); missing=torch.zeros_like(x,dtype=torch.bool)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.01)
    mu,rho=model(x,missing,context_tokens=None)
    loss=mean_variance_loss(mu,rho,torch.ones_like(mu),torch.ones_like(mu,dtype=torch.bool))
    loss['total'].backward()
    assert model.encoder.weight.grad.norm()>0
    assert all(p.grad is None and not p.requires_grad for p in backbone.parameters())
    assert model.head.variance_head.bias.grad.norm()>0
    optimizer.step()
    assert all(torch.equal(v,before[n]) for n,v in backbone.state_dict().items())
    saved=copy.deepcopy(model.state_dict()); clone=Phi4ForecastModel(FakeBackbone(),n_assets=1,n_features=2,output_mode='mean_variance'); clone.load_state_dict(saved)
    for a,b in zip(model(x,missing,context_tokens=None),clone(x,missing,context_tokens=None)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
