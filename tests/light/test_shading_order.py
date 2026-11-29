"""Shading order per Gaussian (Light.shader.type colocated_per_gaussian,
docs/DECISIONS.md D151): the colour of a Gaussian is the per-pixel shading of
a pixel whose surface point, normal and albedo are the Gaussian's."""
import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from light_models import build_shader  # noqa: E402
from light_models.normals import quaternion_from_z  # noqa: E402

H, W = 3, 4


def _v(value):
    return {"source": "value", "value": value, "learnable": False}


def _config(shader_type, cosine, angular=None):
    return {
        "Training": {"spherical_harmonics": False},
        "Light": {
            "enabled": True,
            "params_file": None,
            "shader": {"type": shader_type},
            "intensity": _v(2.0),
            "pose": {"t_CL": _v([0.0, -0.05, 0.0]), "R_CL": _v([[1, 0, 0], [0, 1, 0], [0, 0, 1]])},
            "falloff": {"type": "inverse_square"},
            "angular": angular or {"type": "blender_spot", "half_angle_deg": _v(20.0), "blend": _v(0.3)},
            "cosine": cosine,
            "ambient": {"type": "multiplicative_const", "c": _v(0.1)},
            "gbuffer": {"opacity_thr": 0.5},
        },
    }


LAMBERT = {
    "type": "lambert",
    "warmup_keyframes": 0,
    "normal_source": {"type": "shortest_axis", "min_agreement": 0.5, "init_flatness": 0.1,
                      "init": {"type": "depth_fd", "stencil_px": 1}, "supervision": None,
                      "tracking_refresh_every": None, "raster_gradient": "all"},
}


class _Map:
    def __init__(self, xyz, rotation, scaling, albedo):
        self.get_xyz, self.get_rotation, self.get_scaling, self.get_albedo = xyz, rotation, scaling, albedo


def _camera():
    return SimpleNamespace(R=torch.eye(3), T=torch.zeros(3), fx=3.0, fy=3.0, cx=1.5, cy=1.0,
                           frame_cache=None)


def _scene(seed=0):
    """One Gaussian per pixel, at the pixel's surface point (pixel offset 0)."""
    g = torch.Generator().manual_seed(seed)
    cam = _camera()
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32),
                          indexing="ij")
    rays = torch.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, torch.ones_like(u)])
    z = 1.0 + torch.rand(H, W, generator=g)
    points = rays * z[None]                                   # (3,H,W)
    n = torch.randn(H * W, 3, generator=g)
    n = n / n.norm(dim=1, keepdim=True)
    xyz = points.flatten(1).T.contiguous()
    n = torch.where(((n * xyz).sum(1) > 0)[:, None], -n, n)   # facing the camera
    q = quaternion_from_z(n).float()
    scaling = torch.tensor([[0.1, 0.1, 0.001]]).expand(H * W, 3)
    albedo = torch.rand(H * W, 3, generator=g)
    gbuffer = {"albedo": albedo.T.reshape(3, H, W), "depth": z[None], "opacity": torch.ones(1, H, W),
               "pixel_offset": 0.0, "gaussian_normal": n.T.reshape(3, H, W)}
    return _Map(xyz, q, scaling, albedo), cam, gbuffer


@pytest.mark.parametrize("cosine", [{"type": "none"}, LAMBERT], ids=["nocos", "lambert"])
def test_gaussian_colour_is_the_pixel_shading_at_the_gaussian(cosine):
    pixel = build_shader(_config("colocated", cosine))
    per_g = build_shader(_config("colocated_per_gaussian", cosine))
    for s in (pixel, per_g):
        s.set_keyframe_count(1)
    gmap, cam, gbuffer = _scene()
    expect = pixel(gbuffer, cam)["radiance_linear"]            # (3,H,W)
    got = per_g.gaussian_radiance(gmap, cam)                   # (N,3)
    torch.testing.assert_close(got.T.reshape(3, H, W), expect, atol=1e-5, rtol=1e-5)


def test_lambert_uses_the_gaussians_shortest_axis():
    per_g = build_shader(_config("colocated_per_gaussian", LAMBERT, angular={"type": "uniform"}))
    per_g.set_keyframe_count(1)
    # One disc on the light axis facing it, one turned 60 deg away.
    xyz = torch.tensor([[0.0, -0.05, 1.0], [0.0, -0.05, 1.0]])
    n = torch.tensor([[0.0, 0.0, -1.0], [math.sin(math.radians(60)), 0.0, -math.cos(math.radians(60))]])
    gmap = _Map(xyz, quaternion_from_z(n).float(), torch.tensor([[0.1, 0.1, 0.001]] * 2), torch.ones(2, 3))
    got = per_g.gaussian_radiance(gmap, _camera())[:, 0]
    # albedo 1 * (K / d^2 * cos + c), d = 1 from the lamp.
    torch.testing.assert_close(got, torch.tensor([2.0 + 0.1, 2.0 * 0.5 + 0.1]), atol=1e-5, rtol=0)


def test_per_gaussian_refuses_the_cuda_graphs():
    cfg = _config("colocated_per_gaussian", {"type": "none"})
    cfg["Training"]["cuda_graph_iteration"] = {"enabled": True}
    with pytest.raises(ValueError, match="CUDA graphs off"):
        build_shader(cfg)
    cfg["Training"]["cuda_graph_iteration"] = {"enabled": False}
    cfg["Results"] = {"color_refinement_graph": {"enabled": True}}
    with pytest.raises(ValueError, match="CUDA graphs off"):
        build_shader(cfg)


def test_per_gaussian_needs_a_normal_per_gaussian():
    cosine = {"type": "lambert", "warmup_keyframes": 0, "normal_source": {"type": "depth_fd", "stencil_px": 1}}
    with pytest.raises(ValueError, match="normal per Gaussian"):
        build_shader(_config("colocated_per_gaussian", cosine))
