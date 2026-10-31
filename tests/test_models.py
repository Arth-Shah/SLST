import torch
from models import Rawformer_S, GradientReversal, Frontend_S, PositionalAggregator1D
from utils import PreEmphasis

DEV = "cpu"


def test_preemphasis_shape():
    x = torch.randn(2, 16000)
    assert PreEmphasis(0.97)(x).shape == x.shape


def test_frontend_output_is_4d_with_64_channels():
    out = Frontend_S(device=DEV)(torch.randn(2, 16000 * 2))
    assert out.ndim == 4 and out.shape[1] == 64


def test_positional_encoding_flattens_to_B_ft_C():
    hfm = torch.randn(2, 64, 5, 7)
    out = PositionalAggregator1D(max_C=64, max_ft=23 * 16, device=DEV)(hfm)
    assert out.shape == (2, 35, 64)


def test_positional_encoding_grows_for_long_inputs():
    hfm = torch.randn(1, 64, 30, 30)          # ft = 900 > 368
    out = PositionalAggregator1D(max_C=64, max_ft=23 * 16, device=DEV)(hfm)
    assert out.shape == (1, 900, 64)


def test_grl_forward_identity_backward_negated():
    x = torch.ones(3, requires_grad=True)
    GradientReversal(lambda_=0.5)(x).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))


def test_rawformer_forward_shapes():
    m = Rawformer_S(DEV, transformer_hidden=32, num_model_classes=5, num_language_classes=3)
    ml, ll = m(torch.randn(2, 16000 * 2))
    assert ml.shape == (2, 5) and ll.shape == (2, 3)


def test_rawformer_return_embedding():
    m = Rawformer_S(DEV, transformer_hidden=32, num_model_classes=5, num_language_classes=3)
    me, ml, le, ll = m(torch.randn(2, 16000 * 2), return_embedding=True)
    assert me.shape == (2, 64) and le.shape == (2, 64)


def test_grl_reverses_language_gradient_in_frontend():
    """Language loss alone must push the shared front-end with REVERSED sign."""
    torch.manual_seed(0)
    x = torch.randn(2, 16000)
    grads = {}
    for lam in (1.0, -1.0):                      # lam=-1 undoes the reversal
        m = Rawformer_S(DEV, transformer_hidden=32, num_model_classes=4, num_language_classes=3,
                        grl_lambda=lam)
        torch.manual_seed(1)
        for p in m.parameters():                 # identical weights in both runs
            p.data.normal_(0, 0.05)
        m.eval()
        _, ll = m(x)
        ll.sum().backward()
        grads[lam] = m.front_end.conv_blocks[0].layers[0].weight.grad.clone()
    assert torch.allclose(grads[1.0], -grads[-1.0], atol=1e-5)
