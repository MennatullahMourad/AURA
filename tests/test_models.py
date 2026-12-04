import torch

from aura_core.models import EyeTrackingModel, ImageModel


def test_eye_tracking_model_output():
    m = EyeTrackingModel().eval()
    with torch.no_grad():
        out = m(torch.rand(3, 50, 11))
    assert out.shape == (3, 1) and ((out >= 0) & (out <= 1)).all()


def test_image_model_output():
    m = ImageModel().eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, 224, 224))
    assert out.shape == (2, 4)
