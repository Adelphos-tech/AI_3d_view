#!/usr/bin/env python3
"""Stage 3: 8K upscale + seam blend + DepthAnything depth map."""
import argparse
import sys
from pathlib import Path

import torchvision.transforms.functional as _tvf
sys.modules.setdefault("torchvision.transforms.functional_tensor", _tvf)

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).parent.resolve()
REALESRGAN_MODEL = str(REPO_ROOT / "models" / "RealESRGAN_x2plus.pth")


def equirect_mirror_pad(img: Image.Image, pad_px: int) -> Image.Image:
    """Mirror-pad left/right edges so enhancement does not treat 0/360 wrap as a hard boundary."""
    arr = np.asarray(img.convert("RGB"))
    h, w, c = arr.shape
    pad = min(pad_px, w // 4)
    left = arr[:, :pad, :]
    right = arr[:, -pad:, :]
    padded = np.concatenate([right[:, ::-1, :], arr, left[:, ::-1, :]], axis=1)
    return Image.fromarray(padded)


def equirect_crop_pad(img: Image.Image, pad_px: int) -> Image.Image:
    """Crop the padding added by equirect_mirror_pad back to the original width."""
    arr = np.asarray(img.convert("RGB"))
    h, w, c = arr.shape
    pad = min(pad_px, w // 4)
    return Image.fromarray(arr[:, pad:w - pad, :])


def seam_blend_equirect(img: Image.Image, blend_px: int = 128) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w, _ = arr.shape
    b = min(blend_px, w // 8)
    if b < 2:
        return img
    left = arr[:, :b, :].copy()
    right = arr[:, -b:, :].copy()
    ramp = np.linspace(0.5, 0.0, b, dtype=np.float32)[None, :, None]
    arr[:, :b, :] = left * (1.0 - ramp) + right[:, ::-1, :] * ramp
    arr[:, -b:, :] = right * (1.0 - ramp[:, ::-1, :]) + left[:, ::-1, :] * ramp[:, ::-1, :]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def upscale_to_8k(image: Image.Image, target_w: int = 8192, target_h: int = 4096, wrap_pad: int = 128) -> Image.Image:
    from realesrgan import RealESRGANer
    from basicsr.archs.rrdbnet_arch import RRDBNet

    print(f"[upscale] Real-ESRGAN x2 -> {target_w}x{target_h}")
    if wrap_pad > 0:
        image = equirect_mirror_pad(image, wrap_pad)
        print(f"[upscale] wrap-padded width by {wrap_pad} px")

    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
    upsampler = RealESRGANer(
        scale=2,
        model_path=REALESRGAN_MODEL,
        dni_weight=None,
        model=model,
        tile=400,
        tile_pad=10,
        pre_pad=0,
        half=True,
        gpu_id=0,
    )
    img_array = np.array(image.convert("RGB"))
    upscaled, _ = upsampler.enhance(img_array, outscale=2)
    out = Image.fromarray(upscaled)
    if wrap_pad > 0:
        # Padding was applied BEFORE the 2x upscale, so the padding in the
        # upscaled image is wrap_pad * 2. Crop that exact amount, otherwise
        # leftover mirrored content shifts the image and creates a seam band.
        out = equirect_crop_pad(out, wrap_pad * 2)
        print(f"[upscale] cropped wrap padding back to {out.size}")
    return out.resize((target_w, target_h), Image.LANCZOS)


def generate_depth(image: Image.Image, model_path: str) -> Image.Image:
    sys.path.insert(0, str(REPO_ROOT.parent / "Depth-Anything-V2"))
    # The installed xformers wheel is not built with CUDA support, so
    # Depth-Anything-V2's memory_efficient_attention fails on float32
    # inputs. Force the model to fall back to standard PyTorch attention.
    import sys as _sys
    if "xformers" not in _sys.modules:
        _sys.modules["xformers"] = None
    from depth_anything_v2.dpt import DepthAnythingV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = "vitl"
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    }
    cfg = model_configs[encoder]
    model = DepthAnythingV2(**cfg)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model = model.to(device).eval()

    img_array = np.array(image.convert("RGB"))
    depth = model.infer_image(img_array, input_size=518)
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    depth_uint8 = (depth_norm * 255).astype(np.uint8)
    return Image.fromarray(depth_uint8).convert("L")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="SUPIR-enhanced color panorama")
    ap.add_argument("--output", required=True, help="8K color output")
    ap.add_argument("--depth-output", required=True, help="depth output")
    ap.add_argument("--depth-model", default=str(REPO_ROOT.parent / "Depth-Anything-V2" / "checkpoints" / "depth_anything_v2_vitl.pth"))
    ap.add_argument("--seam-blend", type=int, default=0)
    ap.add_argument("--wrap-pad", type=int, default=128, help="mirror-pad equirect left/right edges before Real-ESRGAN to avoid 0/360 seam")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("[error] CUDA not available")
        sys.exit(1)

    free, total = torch.cuda.mem_get_info()
    print(f"[gpu] free {free/1e9:.1f} GB / total {total/1e9:.1f} GB")

    image = Image.open(args.input).convert("RGB")
    image = upscale_to_8k(image, wrap_pad=args.wrap_pad)
    image = seam_blend_equirect(image, args.seam_blend)
    image.save(args.output)
    print(f"[done] saved 8K color {args.output} ({image.size[0]}x{image.size[1]})")

    depth = generate_depth(image, args.depth_model)
    depth.save(args.depth_output)
    print(f"[done] saved depth {args.depth_output} ({depth.size[0]}x{depth.size[1]})")


if __name__ == "__main__":
    main()
