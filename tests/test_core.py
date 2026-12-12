import pytest
import torch
from industrial_qa.core import clips, synthetic_frames, gradients, finite, device_for, write_json

def test_clip_shape_reproducible():
    x=synthetic_frames()
    a=clips(x,4,8,2,torch.Generator().manual_seed(1))
    b=clips(x,4,8,2,torch.Generator().manual_seed(1))
    assert a.shape==(4,8,128,160,3) and a.dtype==torch.uint8
    assert torch.equal(a,b) and not torch.equal(a[:,0],a[:,1])

def test_clip_short():
    with pytest.raises(RuntimeError): clips(synthetic_frames(5),2,8,2,torch.Generator())

def test_gradient_gate():
    p=torch.nn.Parameter(torch.ones(2)); p.square().sum().backward(); assert gradients([p])>0
    p.grad[0]=float('nan')
    with pytest.raises(RuntimeError): gradients([p])

def test_finite_and_json(tmp_path):
    assert not finite(torch.tensor([float('inf')]))
    with pytest.raises(ValueError): write_json(tmp_path/'a.json',{'x':float('nan')})

def test_cpu(): assert device_for('cpu').type=='cpu'
