"""Shading order: per Gaussian (then blend) vs per pixel (blend, then shade).

The light model of a recorded run is evaluated in two orders on the SAME
map, light parameters and poses:

  gaussian  every Gaussian evaluates the light model at its centre (Phi of
            its angle off the light axis, falloff of its distance to the
            lamp, n . l with its own normal = its shortest axis facing the
            camera, ambient field E at its centre), giving one linear colour
            per Gaussian; the rasterizer then blends the colours (as DarkGS /
            NFL-BA do);
  pixel     the run's own path: the rasterizer blends albedo, depth, opacity
            and the normals into a G-buffer, and the shader evaluates the
            light model once per pixel (gaussian_renderer.render with the
            run's shader, the frame's normals rendered once as in tracking).

The light components are the run's own (built from its config, learned
ambient loaded from light_learned.csv): only the order changes. Reported:

  accuracy  sRGB L1 / PSNR against the observed 8-bit image over the
            evaluation frames (every --interval frames, keyframes skipped),
            on all usable pixels and split by the calibrated profile at the
            sensor-depth surface: cone core (Phi at its maximum), cone edge
            (0 < Phi < max), outside the cone (Phi = 0). The map was
            optimized with the per-pixel order, so the albedo is also
            re-fitted for each order (--refit_iters Adam steps on the
            keyframes, learning rate Training.opt_params.feature_lr, geometry
            and light fixed) and both are reported before and after;
  timing    one forward render and one forward + backward to the pose, per
            tracking iteration (normals rendered once per frame beforehand,
            as tracking does), median of --timing_reps;
  gradient  the pose gradient the rasterizer returns against central finite
            differences of the same loss (--grad_step on each of the 6 twist
            components, applied as update_pose does). In the per-Gaussian
            order the colours depend on the pose through the Gaussians'
            camera-frame positions, a path the rasterizer's pose gradient
            does not include.

Usable pixel: rendered opacity >= Light.gbuffer.opacity_thr, sensor depth >
0, not saturated (LightTracking.saturation_mask.threshold_8bit on the 8-bit
image). Reads only SLAM inputs (8-bit image, sensor depth), the run's
calibration file and its record; no ground-truth pass. Needs CUDA and the
built rasterizer (WSL MonoGS env).

    python tools/verify/shading_order.py --run <results/<exp>/<time>> \\
        --dataset /mnt/d/CodeForYou/Replica/04_datasets/monogs/office0/lit \\
        --interval 50 --refit_iters 1000 --timing_reps 30 --grad_frames 4 \\
        --grad_step 1e-4 --out results/shading_order/office0_lit
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (REPO, os.path.join(REPO, "tools", "viz"), os.path.join(REPO, "tools", "verify")):
    if p not in sys.path:
        sys.path.insert(0, p)

ORDERS = ("gaussian", "pixel")
REGIONS = ("all", "core", "edge", "outside")


def psnr_from_mse(mse):
    return float("inf") if mse <= 0 else 10.0 * math.log10(1.0 / mse)


class Orders:
    """Renders the map of a run in both shading orders."""

    def __init__(self, snap, shader, config, intr):
        import torch

        from eval_map import MapRenderer
        from gaussian_splatting.utils.sh_utils import RGB2SH
        from light_models.gbuffer import pixel_rays
        from utils.color_space import linear2sRGB

        self.torch, self.RGB2SH = torch, RGB2SH
        self.linear2sRGB, self.pixel_rays = linear2sRGB, pixel_rays
        self.shader, self.config, self.intr = shader, config, intr
        # The light model's own geometry: black background, as the run.
        self.base = MapRenderer(snap, shader, [0.0, 0.0, 0.0], intr)
        self.model = self.base.model
        # The albedo being rendered / re-fitted (linear, per Gaussian).
        self.albedo0 = torch.tensor(np.asarray(snap["color"], np.float32), device="cuda")
        self.thr = shader.opacity_thr
        lt = config["LightTracking"]["saturation_mask"]
        self.sat = lt["threshold_8bit"] / 255.0

    # ---- cameras ----

    def camera(self, c2w, depth, frozen):
        """A camera at c2w; frozen = the tracking state (frame cache, normals
        rendered once for the frame and kept)."""
        cam = self.base._camera(c2w, depth)  # sensor depth as eval_map passes it
        if frozen:
            cam.frame_cache = {}
            cam.map_frozen = True
        return cam

    def _set_albedo(self, albedo):
        self.model._features_dc = self.RGB2SH(albedo)[:, None, :]

    # ---- the two orders ----

    def per_gaussian_light(self, cam, normals=None):
        """(N,1) linear light factor of every Gaussian, direct + ambient, at
        its centre, from the run's components; normals (N,3) camera frame, or
        rendered from the map's shortest axes at cam."""
        torch, sh = self.torch, self.shader
        xyz = self.model.get_xyz
        R = cam.R.to(xyz.device, xyz.dtype)
        T = cam.T.to(xyz.device, xyz.dtype)
        x_c = xyz @ R.T + T                                        # (N,3)
        if normals is None:
            normals = sh.frame_rasters(self.model, cam)["gaussian_normal"]()
        t = sh.t_CL.to(xyz.device, xyz.dtype)
        axis = sh._light_axis(xyz.device, xyz.dtype)
        v = x_c - t
        dist = v.norm(dim=1)
        to_light = -v / dist[:, None]
        cos_theta = (v * axis).sum(1) / dist
        phi = sh.angular(cos_theta)
        fall = sh.falloff(dist)
        cos_nl = (normals * to_light).sum(1).clamp_min(0.0)
        k = sh.intensity.to(xyz.device, xyz.dtype)
        if k.dim() != 0:
            raise SystemExit("per-Gaussian order: scalar Light.intensity only")
        direct = k * phi * fall * cos_nl                            # (N,)
        world = xyz.T.reshape(3, -1, 1)                             # (3,N,1)
        r = sh.ambient.field(world)[:, :, 0].T                      # (N,channels)
        c = sh.ambient.c.to(xyz.device, xyz.dtype)
        return direct[:, None] + (c + r).clamp_min(0.0)             # (N,channels)

    def render(self, order, cam, albedo, light=None):
        """sRGB (3,H,W) render and the rendered opacity (H,W) in one order.
        light: the per-Gaussian factor (gaussian order), computed if None."""
        torch = self.torch
        from gaussian_splatting.gaussian_renderer import render

        if order == "pixel":
            self._set_albedo(albedo)
            pkg = render(cam, self.model, self.base.pipe, self.base.bg, shader=self.shader)
            return pkg["render"], pkg["opacity"][0]
        if light is None:
            light = self.per_gaussian_light(cam)
        self._set_albedo(albedo * light)     # linear radiance per Gaussian
        pkg = render(cam, self.model, self.base.pipe, self.base.bg, shader=None)
        return self.linear2sRGB(pkg["render"]), pkg["opacity"][0]

    # ---- masks ----

    def regions(self, cam, depth, obs):
        """{region: (H,W) bool} from the sensor depth and the calibrated
        profile, with the usable-pixel conditions except the opacity."""
        torch, sh = self.torch, self.shader
        z = torch.tensor(depth, dtype=torch.float32, device="cuda")
        h, w = z.shape
        rays = self.pixel_rays(cam, h, w, z.device, z.dtype, 0.0)  # data convention
        pts = rays * z[None]
        v = pts - sh.t_CL.to(z.device, z.dtype).view(3, 1, 1)
        dist = v.norm(dim=0)
        axis = sh._light_axis(z.device, z.dtype).view(3, 1, 1)
        cos_theta = (v * axis).sum(0) / torch.where(dist > 0, dist, torch.ones_like(dist))
        phi = sh.angular(cos_theta)
        phi_max = sh.angular(torch.ones((), device=z.device, dtype=z.dtype))
        obs_t = torch.tensor(obs, dtype=torch.float32, device="cuda")
        ok = (z > 0) & ~(obs_t >= self.sat).any(-1)
        return {
            "all": ok,
            "core": ok & (phi >= phi_max),
            "edge": ok & (phi > 0) & (phi < phi_max),
            "outside": ok & (phi <= 0),
        }


def run(args):
    import torch
    from PIL import Image

    from eval_map import eval_frames, learned_state, read_final
    from light_models import build_shader
    from utils.config_utils import load_config
    from utils.pose_utils import SE3_exp

    rec = os.path.join(args.run, "record")
    with open(os.path.join(rec, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    intr = meta["intrinsics"]
    config = load_config(os.path.join(args.run, "config_resolved.yml"))
    config["Dataset"]["dataset_path"] = args.dataset
    depth_scale = config["Dataset"]["Calibration"]["depth_scale"]
    shader = build_shader(config)
    if shader is None:
        raise SystemExit("the run has no light model")
    shader.load_learnable_state(learned_state(os.path.join(args.run, "light_learned.csv")))
    shader.set_learning(False)
    with np.load(os.path.join(rec, "maps", args.map + ".npz")) as z:
        snap = {k: z[k] for k in z.files}
    poses, kfs = read_final(rec)
    frames = eval_frames(len(poses), kfs, args.interval)
    orders = Orders(snap, shader, config, intr)
    os.makedirs(args.out, exist_ok=True)

    def load(i):
        obs = np.asarray(Image.open(os.path.join(args.dataset, "results", f"frame{i:06d}.jpg")).convert("RGB"),
                         np.float32) / 255.0
        depth = np.asarray(Image.open(os.path.join(args.dataset, "results", f"depth{i:06d}.png")),
                           np.float32) / depth_scale
        return obs, depth

    def masked_l1(img, obs_t, mask):
        m = mask.to(img.dtype)
        return ((img - obs_t).abs().mean(0) * m).sum() / m.sum().clamp_min(1.0)

    # ---------------------------------------------------------- accuracy
    def evaluate(albedos, tag):
        sums = {o: {r: [0.0, 0.0, 0] for r in REGIONS} for o in ORDERS}  # l1 sum, se sum, n
        with torch.no_grad():
            for i in frames:
                obs, depth = load(i)
                cam = orders.camera(poses[i], depth, frozen=True)
                obs_t = torch.tensor(obs, device="cuda").permute(2, 0, 1)
                reg = orders.regions(cam, depth, obs)
                for o in ORDERS:
                    img, opac = orders.render(o, cam, albedos[o])
                    img = img.clamp(0, 1)
                    cover = opac >= orders.thr
                    err = (img - obs_t)
                    for r in REGIONS:
                        m = (reg[r] & cover).to(img.dtype)
                        n = int(m.sum().item())
                        sums[o][r][0] += float((err.abs().mean(0) * m).sum().item())
                        sums[o][r][1] += float(((err ** 2).mean(0) * m).sum().item())
                        sums[o][r][2] += n
                if i == args.figure_frame:
                    save_figure(args.out, tag, i, obs, orders, cam, albedos)
        out = {}
        for o in ORDERS:
            out[o] = {}
            for r in REGIONS:
                l1, se, n = sums[o][r]
                out[o][r] = {"l1_srgb": l1 / max(n, 1), "psnr": psnr_from_mse(se / max(n, 1)), "pixels": n}
        return out

    results = {"run": args.run, "map": args.map, "frames": frames, "n_gaussians": int(len(snap["xyz"])),
               "image": [int(intr["width"]), int(intr["height"])]}
    albedos = {o: orders.albedo0.clone() for o in ORDERS}
    results["accuracy_before_refit"] = evaluate(albedos, "before")
    print_table("before refit", results["accuracy_before_refit"])

    # ---------------------------------------------------------- refit
    if args.refit_iters > 0:
        lr = config["opt_params"]["feature_lr"]
        rng = random.Random(args.seed)
        cache = {}
        for o in ORDERS:
            alb = orders.albedo0.clone().requires_grad_(True)
            opt = torch.optim.Adam([alb], lr=lr)
            for it in range(args.refit_iters):
                k = rng.choice(kfs)
                if k not in cache:
                    obs, depth = load(k)
                    cam = orders.camera(poses[k], depth, frozen=True)
                    reg = orders.regions(cam, depth, obs)["all"]
                    light = None
                    if o == "gaussian":
                        with torch.no_grad():
                            light = orders.per_gaussian_light(cam)
                    cache[k] = (cam, torch.tensor(obs, device="cuda").permute(2, 0, 1), reg, {o: light})
                cam, obs_t, reg, lights = cache[k]
                if o not in lights:
                    with torch.no_grad():
                        lights[o] = orders.per_gaussian_light(cam) if o == "gaussian" else None
                img, opac = orders.render(o, cam, alb, light=lights[o])
                loss = masked_l1(img, obs_t, reg & (opac.detach() >= orders.thr))
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    alb.clamp_(min=0.0)
            albedos[o] = alb.detach()
            print(f"refit {o}: {args.refit_iters} steps, last loss {loss.item():.5f}")
        results["refit"] = {"iters": args.refit_iters, "lr": lr, "frames": "keyframes", "seed": args.seed}
        results["accuracy_after_refit"] = evaluate(albedos, "after")
        print_table("after refit", results["accuracy_after_refit"])

    # ---------------------------------------------------------- timing
    tf = frames[: args.timing_frames]
    timing = {o: {"forward_ms": [], "forward_backward_ms": []} for o in ORDERS}
    visible = []
    for i in tf:
        obs, depth = load(i)
        cam = orders.camera(poses[i], depth, frozen=True)
        obs_t = torch.tensor(obs, device="cuda").permute(2, 0, 1)
        reg = orders.regions(cam, depth, obs)["all"]
        # Per frame, as tracking: the normals (both orders) once, untimed.
        with torch.no_grad():
            img, _ = orders.render("pixel", cam, albedos["pixel"])
            normals = shader.frame_rasters(orders.model, cam)["gaussian_normal"]()
        for o in ORDERS:
            alb = albedos[o]
            for mode in ("forward_ms", "forward_backward_ms"):
                ts = []
                for rep in range(args.timing_reps + 2):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    if mode == "forward_ms":
                        with torch.no_grad():
                            light = orders.per_gaussian_light(cam, normals) if o == "gaussian" else None
                            orders.render(o, cam, alb, light=light)
                    else:
                        light = orders.per_gaussian_light(cam, normals) if o == "gaussian" else None
                        img, opac = orders.render(o, cam, alb, light=light)
                        masked_l1(img, obs_t, reg & (opac.detach() >= orders.thr)).backward()
                        cam.cam_rot_delta.grad = None
                        cam.cam_trans_delta.grad = None
                    torch.cuda.synchronize()
                    if rep >= 2:  # warm-up
                        ts.append((time.perf_counter() - t0) * 1000.0)
                timing[o][mode].append(float(np.median(ts)))
        with torch.no_grad():
            from gaussian_splatting.gaussian_renderer import render

            orders._set_albedo(albedos["pixel"])
            pkg = render(cam, orders.model, orders.base.pipe, orders.base.bg, shader=None)
            visible.append(int((pkg["radii"] > 0).sum().item()))
    results["timing"] = {o: {m: float(np.median(v)) for m, v in d.items()} for o, d in timing.items()}
    results["timing_frames"] = tf
    results["visible_gaussians_median"] = int(np.median(visible))
    results["gpu"] = torch.cuda.get_device_name(0)
    print("timing (ms, median):", json.dumps(results["timing"]), "visible Gaussians", results["visible_gaussians_median"])

    # ---------------------------------------------------------- gradient
    gf = frames[: args.grad_frames]
    grads = {o: [] for o in ORDERS}
    for i in gf:
        obs, depth = load(i)
        obs_t = torch.tensor(obs, device="cuda").permute(2, 0, 1)
        for o in ORDERS:
            alb = albedos[o]
            cam = orders.camera(poses[i], depth, frozen=True)
            reg = orders.regions(cam, depth, obs)["all"]
            with torch.no_grad():
                # The normals of the frame (both orders), kept fixed: tracking's objective.
                orders.render("pixel", cam, albedos["pixel"])
                normals = shader.frame_rasters(orders.model, cam)["gaussian_normal"]()
                _, opac0 = orders.render("pixel", cam, albedos["pixel"])
            mask = reg & (opac0 >= orders.thr)

            def loss_at():
                light = orders.per_gaussian_light(cam, normals) if o == "gaussian" else None
                img, _ = orders.render(o, cam, alb, light=light)
                return masked_l1(img, obs_t, mask)

            cam.cam_rot_delta.grad = None
            cam.cam_trans_delta.grad = None
            loss_at().backward()
            analytic = torch.cat([cam.cam_trans_delta.grad, cam.cam_rot_delta.grad]).detach().cpu().numpy()
            R0, T0 = cam.R.clone(), cam.T.clone()
            w2c0 = torch.eye(4, device=R0.device)
            w2c0[:3, :3], w2c0[:3, 3] = R0, T0
            fd = np.zeros(6)
            with torch.no_grad():
                for j in range(6):
                    vals = []
                    for s in (1.0, -1.0):
                        tau = torch.zeros(6, device=R0.device)
                        tau[j] = s * args.grad_step
                        w2c = SE3_exp(tau) @ w2c0
                        cam.update_RT(w2c[:3, :3], w2c[:3, 3])
                        vals.append(float(loss_at().item()))
                    fd[j] = (vals[0] - vals[1]) / (2 * args.grad_step)
                cam.update_RT(R0, T0)
            cosine = float(analytic @ fd / (np.linalg.norm(analytic) * np.linalg.norm(fd)))
            grads[o].append({"frame": i, "analytic": analytic.tolist(), "finite_difference": fd.tolist(),
                             "cosine": cosine,
                             "norm_ratio": float(np.linalg.norm(analytic) / np.linalg.norm(fd))})
    results["gradient"] = {"step": args.grad_step, "frames": gf, "orders": grads}
    for o in ORDERS:
        cs = [g["cosine"] for g in grads[o]]
        rs = [g["norm_ratio"] for g in grads[o]]
        print(f"gradient {o}: cosine(analytic, fd) median {np.median(cs):.3f}, |analytic|/|fd| median {np.median(rs):.3f}")

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("wrote", os.path.join(args.out, "metrics.json"))


def print_table(title, acc):
    print(f"-- {title}: PSNR (dB) / L1 sRGB")
    for r in REGIONS:
        cells = "  ".join(f"{o}: {acc[o][r]['psnr']:6.2f} / {acc[o][r]['l1_srgb']:.4f}" for o in ORDERS)
        print(f"   {r:8s} ({acc['pixel'][r]['pixels']} px)  {cells}")


def save_figure(out, tag, frame, obs, orders, cam, albedos):
    """Observed, both orders and their absolute errors (x5) at one frame."""
    from PIL import Image

    torch = orders.torch
    tiles = [obs]
    errs = []
    for o in ORDERS:
        img, _ = orders.render(o, cam, albedos[o])
        im = img.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        tiles.append(im)
        errs.append(np.repeat(np.clip(np.abs(im - obs).mean(-1) * 5, 0, 1)[..., None], 3, -1))
    row1 = np.concatenate(tiles, 1)
    row2 = np.concatenate([np.zeros_like(obs)] + errs, 1)
    grid = (np.concatenate([row1, row2], 0) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(grid).save(os.path.join(out, f"frame{frame:06d}_{tag}.png"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder (config_resolved.yml, light_learned.csv, record/)")
    ap.add_argument("--dataset", required=True, help="dataset folder of the run's sequence (results/, calib/)")
    ap.add_argument("--map", default="final", choices=["final", "final_refined"])
    ap.add_argument("--interval", type=int, required=True)
    ap.add_argument("--refit_iters", type=int, required=True, help="0 = no albedo re-fit")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timing_frames", type=int, required=True)
    ap.add_argument("--timing_reps", type=int, required=True)
    ap.add_argument("--grad_frames", type=int, required=True)
    ap.add_argument("--grad_step", type=float, required=True)
    ap.add_argument("--figure_frame", type=int, required=True)
    ap.add_argument("--out", required=True)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
