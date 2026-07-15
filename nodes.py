"""
VideoSeal ComfyUI Custom Nodes
===============================
Watermark embed/detect for images & video using Meta's VideoSeal models.

Nodes:
  - VideoSealModelLoader  : load one of the pretrained VideoSeal/PixelSeal/ChunkySeal models
  - VideoSealEmbed        : embed a binary watermark into images or video
  - VideoSealDetect       : detect / extract a watermark from images or video
  - VideoSealMessage      : generate a custom binary message (string of 0/1)

ComfyUI tensor conventions:
  IMAGE = torch.float32, shape [B, H, W, C], range [0, 1]
  Video = same IMAGE type where B = frames
"""

import os
import pickle
import threading
from pathlib import Path
from typing import Any, Optional

import torch
import folder_paths

# ---------------------------------------------------------------------------
# Model cache — keyed by (model_name, device) to avoid cross-device reuse
# ---------------------------------------------------------------------------
_MODEL_CACHE: dict[tuple[str, str], torch.nn.Module] = {}

# ---------------------------------------------------------------------------
# Known model definitions (URLs and bit capacities)
# ---------------------------------------------------------------------------
MODEL_CARDS: dict[str, dict] = {
    "videoseal": {
        "checkpoint_url": "https://dl.fbaipublicfiles.com/videoseal/y_256b_img.pth",
        "subdir": "",
        "nbits": 256,
    },
    "pixelseal": {
        "checkpoint_url": "https://dl.fbaipublicfiles.com/videoseal/pixelseal/checkpoint.pth",
        "subdir": "pixelseal",
        "nbits": 256,
    },
    "chunkyseal": {
        "checkpoint_url": "https://dl.fbaipublicfiles.com/videoseal/chunkyseal/checkpoint.pth",
        "subdir": "chunkyseal",
        "nbits": 1024,
    },
}

# ---------------------------------------------------------------------------
# Config YAML files bundled with this node
# (the pip-distributed videoseal package is missing configs/ and has broken
#  relative paths — we supply our own copies at runtime.)
# ---------------------------------------------------------------------------
_BUNDLED_CONFIGS: dict[str, str] = {
    # Mirrors facebookresearch/videoseal/configs/attenuation.yaml
    "attenuation.yaml": """jnd_1_1:
  in_channels: 1
  out_channels: 1

jnd_3_3:
  in_channels: 3
  out_channels: 3

jnd_1_3:
  in_channels: 1
  out_channels: 3

jnd_3_1:
  in_channels: 3
  out_channels: 1
""",
    "embedder.yaml": """model: unet_small2_yuv_quant
unet_small2_yuv_quant:
  msg_processor:
    nbits: 16
    hidden_size: 32
    msg_processor_type: binary+concat
  unet:
    in_channels: 1
    out_channels: 1
    z_channels: 16
    num_blocks: 8
    activation: relu
    normalization: batch
    z_channels_mults: [1, 2, 4, 8]
    last_tanh: True
unet_base_yuv_quant:
  msg_processor:
    nbits: 16
    hidden_size: 32
    msg_processor_type: binary+concat
  unet:
    in_channels: 1
    out_channels: 1
    z_channels: 16
    num_blocks: 8
    activation: relu
    normalization: batch
    z_channels_mults: [2, 4, 8, 16]
    last_tanh: True
unet_chunky:
  msg_processor:
    msg_processor_type: binary+concat
  unet:
    in_channels: 3
    out_channels: 3
    z_channels: 16
    num_blocks: 8
    activation: relu
    normalization: batch
    z_channels_mults: [4, 8, 16, 32]
    last_tanh: true
""",
    "extractor.yaml": """model: convnext_tiny
convnext_tiny:
  encoder:
    depths: [3, 3, 9, 3]
    dims: [96, 192, 384, 768]
  pixel_decoder:
    pixelwise: False
    upscale_stages: [1]
    embed_dim: 768
    nbits: 16
    sigmoid_output: False
convnext_chunky:
  proportional_dim: true
  encoder:
    stem_stride: 2
    depths: [3, 3, 27, 3]
    dims: [128, 256, 512, 1024]
  pixel_decoder:
    pixelwise: false
    upscale_stages: [1]
    sigmoid_output: false
""",
}

# ---------------------------------------------------------------------------
# Small numerical epsilon for safe division
# ---------------------------------------------------------------------------
_EPS: float = 1e-8

# ---------------------------------------------------------------------------
# Thread lock for model cache (defensive; ComfyUI is single-threaded today)
# ---------------------------------------------------------------------------
_MODEL_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _hex_to_bits(hex_str: str) -> list[int]:
    """Expand each hex digit to 4 bits (MSB first). Whitespace/prefixed '0x' already stripped."""
    bits: list[int] = []
    for ch in hex_str:
        v = int(ch, 16)
        for shift in (3, 2, 1, 0):
            bits.append((v >> shift) & 1)
    return bits


def _patch_videoseal_package():
    """Write missing configs into the videoseal site-package.

    The pip-distributed videoseal wheel (1.0 / 1.0.1) ships without
    ``configs/``.  This function populates them so
    ``get_config_from_checkpoint`` works.

    Failures are caught and logged — a permissions issue won't crash the
    node; it merely means the user must install videoseal from source.
    """
    try:
        import videoseal.utils.cfg as cfg_mod
    except ImportError:
        return

    pkg_root = Path(cfg_mod.__file__).parent.parent
    cfg_dir = pkg_root / "configs"
    try:
        cfg_dir.mkdir(exist_ok=True)
        for name, content in _BUNDLED_CONFIGS.items():
            target = cfg_dir.joinpath(name)
            if target.exists():
                continue
            target.write_text(content, encoding="utf-8")
    except (PermissionError, OSError) as exc:
        print(f"[VideoSeal] WARNING: cannot write configs to {cfg_dir}: {exc}")
        print("[VideoSeal] The node may not load. Install videoseal from source to fix.")


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------
def _model_dir() -> str:
    d = os.path.join(folder_paths.models_dir, "videoseal")
    os.makedirs(d, exist_ok=True)
    return d


def _ensure_checkpoint(model_name: str) -> str:
    """Download checkpoint if not already cached. Returns local path."""
    info = MODEL_CARDS[model_name]
    url = info["checkpoint_url"]
    subdir = info.get("subdir", "")
    base_dir = os.path.join(_model_dir(), subdir) if subdir else _model_dir()
    os.makedirs(base_dir, exist_ok=True)
    dst = os.path.join(base_dir, os.path.basename(url))

    # If the file exists and looks plausible (>10 MB), verify with a quick torch.load
    # Using weights_only=True is safe for VideoSeal's official checkpoints (pure state_dict).
    if os.path.isfile(dst) and os.path.getsize(dst) > 10_000_000:
        try:
            torch.load(dst, map_location="cpu", weights_only=True)
            print(f"[VideoSeal] Checkpoint cached & verified: {dst}")
            return dst
        except (pickle.UnpicklingError, RuntimeError, EOFError, TypeError, KeyError) as exc:
            # Corrupt or incompatible file → rename (keep evidence), re-download
            corrupt = dst + ".corrupt"
            print(f"[VideoSeal] WARNING: cached file corrupt ({exc}), "
                  f"renaming to {corrupt} and re-downloading")
            try:
                os.replace(dst, corrupt)
            except OSError:
                os.remove(dst)  # fallback if rename fails

    # Download with progress (stdlib only — no requests dependency needed)
    print(f"[VideoSeal] Downloading {model_name} from {url} ...")
    import urllib.request
    try:
        resp = urllib.request.urlopen(url, timeout=300)
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"[VideoSeal] Download failed for {model_name}: {exc}") from exc

    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    try:
        with open(dst, "wb") as f:
            while True:
                chunk = resp.read(2 ** 20)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(f"\r  {downloaded/total*100:.0f}%", end="", flush=True)
        print(f"\n[VideoSeal] Saved to {dst}")
    except OSError as exc:
        raise RuntimeError(f"[VideoSeal] Cannot write checkpoint to {dst}: {exc}") from exc

    return dst


def _load_model(model_name: str, device: str = "auto") -> torch.nn.Module:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    with _MODEL_LOCK:
        key = (model_name, device)
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            # Ensure the cached model is on the right device
            if next(cached.parameters()).device.type != device:
                cached = cached.to(device)
                _MODEL_CACHE[key] = cached
            return cached

    # Patch missing package files FIRST
    _patch_videoseal_package()

    # Download checkpoint if needed
    ckpt_path = _ensure_checkpoint(model_name)

    # Load via videoseal internals — we bypass the broken ``videoseal.load()``
    # and go straight to the lower-level API after patching the package.
    from videoseal.utils.cfg import get_config_from_checkpoint, setup_model

    config = get_config_from_checkpoint(ckpt_path)
    model = setup_model(config, ckpt_path)
    model.eval()
    model.to(device)

    with _MODEL_LOCK:
        _MODEL_CACHE[key] = model
    return model


# ===================================================================
# Node classes
# ===================================================================

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


def _reg(identifier: str, display_name: str):
    def deco(cls):
        NODE_CLASS_MAPPINGS[identifier] = cls
        NODE_DISPLAY_NAME_MAPPINGS[identifier] = display_name
        return cls
    return deco


# -------------------------------------------------------------------
# 1. Model Loader
# -------------------------------------------------------------------
@_reg("VideoSealModelLoader", "VideoSeal Model Loader")
class VideoSealModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (list(MODEL_CARDS.keys()), {"default": "videoseal"}),
                "device": (("auto", "cuda", "cpu"), {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("VIDEOSEAL_MODEL", "INT")
    RETURN_NAMES = ("model", "nbits")
    FUNCTION = "load_model"
    CATEGORY = "VideoSeal"

    def load_model(self, model_name: str, device: str):
        model = _load_model(model_name, device)
        nbits = MODEL_CARDS[model_name]["nbits"]
        return (model, nbits)


# -------------------------------------------------------------------
# 2. Watermark Embed
# -------------------------------------------------------------------
@_reg("VideoSealEmbed", "VideoSeal Embed Watermark")
class VideoSealEmbed:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("VIDEOSEAL_MODEL",),
                "images": ("IMAGE",),
                "is_video": (("true", "false"), {"default": "true"}),
            },
            "optional": {
                "message": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "placeholder": "Binary (0101…) or hex (0xAB12…) — whitespace ignored",
                    },
                ),
                "scaling_w": (
                    "FLOAT",
                    {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.01},
                ),
                "lowres_attenuation": (("true", "false"), {"default": "true"}),
                "batch_size": (
                    "INT",
                    {"default": 32, "min": 1, "max": 256, "step": 1},
                ),
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO")
    RETURN_NAMES = ("watermarked", "message", "audio")
    FUNCTION = "embed"
    CATEGORY = "VideoSeal"

    @staticmethod
    def _message_to_bits(text: str, nbits: int) -> tuple[list[int], str]:
        """Convert arbitrary text to a binary bit list of exactly *nbits* length.

        Three conversion modes, tried in order:

        1. **Binary** — if text contains only ``0`` / ``1`` characters (plus optional
           whitespace/commas), parse directly as raw bits.
        2. **Hex** — if text starts with ``0x`` / ``0X`` or contains only hex digits,
           expand each hex digit to 4 bits.
        3. **UTF-8** — otherwise, encode as UTF-8 bytes and expand each byte to 8 bits
           (most-significant-bit first).

        In all modes the result is truncated or zero-padded to *nbits*.  The returned
        string is the original text so the caller can display what was embedded.
        """
        raw = text.strip()
        if not raw:
            return [], ""

        # Strip separators for format detection
        cleaned = raw.replace(" ", "").replace("\n", "").replace("\r", "").replace(",", "")

        # --- try hex ---
        is_hex = cleaned.startswith("0x") or cleaned.startswith("0X")
        if not is_hex:
            only_hex = all(c in "0123456789abcdefABCDEF" for c in cleaned)
            only_bin = all(c in "01" for c in cleaned)
            if only_hex and not only_bin:
                is_hex = True

        if is_hex:
            hex_str = cleaned.replace("0x", "").replace("0X", "")
            bits = _hex_to_bits(hex_str)
        else:
            # --- try binary (only 0/1 chars) ---
            if cleaned and all(c in "01" for c in cleaned):
                bits = [int(c) for c in cleaned]
            else:
                # --- fallback: UTF-8 encoding ---
                try:
                    raw_bytes = raw.encode("utf-8")
                except UnicodeEncodeError as exc:
                    print(f"[VideoSeal] WARNING: cannot encode message as UTF-8: {exc}")
                    return [], ""
                bits = []
                for b in raw_bytes:
                    for shift in range(7, -1, -1):
                        bits.append((b >> shift) & 1)
                if bits:
                    print(f"[VideoSeal] Encoded {len(raw)}-char UTF-8 text as {len(bits)} bits "
                          f"(truncating/padding to {nbits})")

        if not bits:
            return [], ""

        # Truncate or pad to nbits
        if len(bits) > nbits:
            bits = bits[:nbits]
        elif len(bits) < nbits:
            bits = bits + [0] * (nbits - len(bits))

        return bits, raw

    def embed(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        is_video: str,
        message: str = "",
        scaling_w: float = 0.2,
        lowres_attenuation: str = "true",
        batch_size: int = 64,
        audio: Optional[Any] = None,
    ):
        is_vid = is_video == "true"
        lowres = lowres_attenuation == "true"

        # --- RGBA → RGB (ComfyUI IMAGE can be 4-channel) ---
        if images.shape[-1] == 4:
            images = images[..., :3]

        B, H, W, C = images.shape
        if B == 0:
            return (images, "", audio)

        # Keep on CPU; move batch by batch to avoid OOM on long/high-res videos
        imgs_cpu = images.permute(0, 3, 1, 2).contiguous().float()  # [B, C, H, W]

        # --- Parse message (binary / hex / UTF-8) ---
        nbits = model.embedder.msg_processor.nbits  # total message length
        bits, user_msg_str = self._message_to_bits(message, nbits)
        msg_tensor = None
        if bits:
            msg_tensor = torch.tensor(bits, dtype=torch.float32).unsqueeze(0).to(model.device)

        # --- Save/restore scaling_w (avoids expensive deepcopy of the blender Module) ---
        old_scaling_w = model.blender.scaling_w
        model.blender.scaling_w = scaling_w

        out_chunks = []
        msg_str = ""

        try:
            for start in range(0, B, batch_size):
                end = min(start + batch_size, B)
                batch = imgs_cpu[start:end].to(model.device)

                with torch.no_grad():
                    out = model.embed(
                        batch,
                        msgs=msg_tensor,            # already on correct device
                        is_video=is_vid,
                        lowres_attenuation=lowres,
                    )

                # Move result back to CPU immediately
                chunk_w = out["imgs_w"]                 # [n, C, H, W]
                chunk_out = chunk_w.permute(0, 2, 3, 1).contiguous().float().cpu()  # [n, H, W, C]
                out_chunks.append(chunk_out)

                # Save message from first batch
                if not msg_str and "msgs" in out:
                    binary = "".join(str(b) for b in (out["msgs"][0] > 0).int().tolist())
                    if user_msg_str:
                        msg_str = f"{user_msg_str} | {binary}"
                    else:
                        msg_str = binary

                del batch, out, chunk_w, chunk_out

        finally:
            model.blender.scaling_w = old_scaling_w

        # Fallback: if user provided a message but model didn't return msgs, show raw text
        if not msg_str and user_msg_str:
            msg_str = user_msg_str

        out_imgs = torch.cat(out_chunks, dim=0)

        # Sanitise NaN/Inf — silent (fast path) because any NaN/Inf would
        # corrupt the downstream video encoder and produce unplayable files.
        out_imgs = torch.nan_to_num(out_imgs, nan=0.0, posinf=1.0, neginf=0.0)
        out_imgs = out_imgs.clamp(0.0, 1.0)

        del imgs_cpu, out_chunks
        torch.cuda.empty_cache()

        return (out_imgs, msg_str, audio)


# -------------------------------------------------------------------
# 3. Watermark Detect
# -------------------------------------------------------------------
@_reg("VideoSealDetect", "VideoSeal Detect Watermark")
class VideoSealDetect:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("VIDEOSEAL_MODEL",),
                "images": ("IMAGE",),
                "is_video": (("true", "false"), {"default": "true"}),
            },
            "optional": {
                "aggregation": (
                    ("avg", "squared_avg", "l1norm_avg", "l2norm_avg"),
                    {"default": "avg"},
                ),
                "batch_size": (
                    "INT",
                    {"default": 32, "min": 1, "max": 256, "step": 1},
                ),
            },
        }

    RETURN_TYPES = ("STRING", "FLOAT", "IMAGE")
    RETURN_NAMES = ("message", "confidence", "detection_map")
    FUNCTION = "detect"
    CATEGORY = "VideoSeal"

    @staticmethod
    def _aggregate_bit_preds(bit_preds: torch.Tensor, method: str) -> torch.Tensor:
        """Aggregate per-frame/per-location logits into a single [nbits] vector."""
        if method == "avg":
            return bit_preds.mean(dim=0)
        if method == "squared_avg":
            return (bit_preds * bit_preds.abs()).mean(dim=0)
        if method == "l1norm_avg":
            w = torch.norm(bit_preds, p=1, dim=1, keepdim=True)
            return (bit_preds * w).mean(dim=0)
        if method == "l2norm_avg":
            w = torch.norm(bit_preds, p=2, dim=1, keepdim=True)
            return (bit_preds * w).mean(dim=0)
        raise ValueError(f"Unknown aggregation method: {method!r}")

    @staticmethod
    def _format_detected_message(bits: list[int]) -> str:
        """Format detected bits as ``text | binary`` (UTF-8 recovery attempt).

        1. Strip trailing zeros.
        2. If remaining length is a multiple of 8, decode as UTF-8.
        3. On success → ``text | binary``; on failure → ``(text unrecoverable) | binary``.
        """
        binary = "".join(str(b) for b in bits)

        # Strip trailing zeros
        stripped = binary.rstrip("0")
        if not stripped:
            return binary  # all-zero → just show the raw bits

        # Try UTF-8 decoding if byte-aligned
        if len(stripped) % 8 == 0:
            raw_bytes = bytearray()
            for i in range(0, len(stripped), 8):
                byte_val = int(stripped[i:i+8], 2)
                raw_bytes.append(byte_val)
            try:
                text = raw_bytes.decode("utf-8")
                # Reject if decoded string contains control chars (except common ones)
                if all(c >= " " or c in "\n\r\t" for c in text):
                    return f"{text} | {binary}"
            except (UnicodeDecodeError, UnicodeError):
                pass

        return f"(text unrecoverable) | {binary}"

    def detect(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        is_video: str,
        aggregation: str = "avg",
        batch_size: int = 64,
    ):
        # --- RGBA → RGB ---
        if images.shape[-1] == 4:
            images = images[..., :3]

        B, H, W, C = images.shape
        if B == 0:
            return ("", 0.0, torch.zeros(0, 32, 256, 3))

        imgs_cpu = images.permute(0, 3, 1, 2).contiguous().float()  # [B, C, H, W]
        is_vid = is_video == "true"

        all_preds = []

        with torch.no_grad():
            for start in range(0, B, batch_size):
                end = min(start + batch_size, B)
                batch = imgs_cpu[start:end].to(model.device)

                if is_vid:
                    outputs = model.detect(batch, is_video=True)
                    # preds shape: [n, 1+nbits]  (pixelwise=False → per-frame global)
                else:
                    outputs = model.detect(batch)
                    # preds shape: [n, 1+nbits]  (pixelwise=False → global preds, no spatial dims)
                preds_b = outputs["preds"]
                all_preds.append(preds_b.cpu())

                del batch, outputs

        preds_all = torch.cat(all_preds, dim=0)  # full tensor on CPU

        if is_vid:
            # --- Video mode: preds_all shape [F, 1+nbits] ---
            bit_preds = preds_all[:, 1:]                         # [F, nbits]
            decoded = self._aggregate_bit_preds(bit_preds, aggregation)  # [nbits]
            msg = (decoded > 0).unsqueeze(0).float()              # [1, nbits]
            confidence = decoded.abs().mean().item()
        else:
            # --- Image mode ---
            # Extractor with pixelwise=False returns [B, 1+nbits] (global, no spatial dims).
            # With pixelwise=True it would be [B, 1+nbits, H, W].
            bit_preds = preds_all[:, 1:]                          # [B, nbits] or [B, nbits, H, W]
            if preds_all.dim() == 4:
                decoded = bit_preds.mean(dim=(0, 2, 3))           # [nbits]
            else:
                decoded = bit_preds.mean(dim=0)                    # [nbits]
            msg = (decoded > 0).unsqueeze(0).float()              # [1, nbits]
            confidence = decoded.abs().mean().item()

        msg_str = self._format_detected_message(
            (msg[0] > 0).int().tolist()
        )

        # --- Detection map ---
        Bf = preds_all.shape[0]
        if preds_all.dim() == 4:                # [B, 1+nbits, H, W]  pixelwise
            dbit = preds_all[:, 0:1]
            dmin = dbit.amin(dim=(1, 2, 3), keepdim=True)
            dmax = dbit.amax(dim=(1, 2, 3), keepdim=True)
            dnorm = (dbit - dmin) / (dmax - dmin + _EPS)
            dnorm_rgb = dnorm.expand(-1, 3, -1, -1)
            dmap_up = torch.nn.functional.interpolate(
                dnorm_rgb, size=(H, W), mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1)
        else:                                   # [B, 1+nbits]  global
            bar_h, bar_w = 32, 256
            det_logit = preds_all[:, 0]
            dmin = det_logit.amin()
            dmax = det_logit.amax()
            dnorm = (det_logit - dmin) / (dmax - dmin + _EPS)
            bar_1d = dnorm.view(Bf, 1, 1).expand(-1, 1, bar_w)
            bar_3d = bar_1d.unsqueeze(-1).expand(-1, -1, -1, 3)
            dmap_up = torch.nn.functional.interpolate(
                bar_3d.permute(0, 3, 1, 2), size=(bar_h, bar_w), mode="bilinear"
            ).permute(0, 2, 3, 1)

        out_map = dmap_up.contiguous()

        out_map = torch.nan_to_num(out_map, nan=0.0, posinf=1.0, neginf=0.0)

        del imgs_cpu, all_preds, preds_all, msg
        torch.cuda.empty_cache()

        return (msg_str, confidence, out_map)


# -------------------------------------------------------------------
# 4. Message Generator
# -------------------------------------------------------------------
@_reg("VideoSealMessage", "VideoSeal Message (Binary)")
class VideoSealMessage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "nbits": ("INT", {"default": 256, "min": 16, "max": 4096, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1}),
            },
            "optional": {
                "hex_string": (
                    "STRING",
                    {"default": "", "multiline": False, "placeholder": "e.g. a1b2c3"},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("message",)
    FUNCTION = "generate"
    CATEGORY = "VideoSeal"

    def generate(self, nbits: int, seed: int, hex_string: str = ""):
        if hex_string.strip():
            hex_str = hex_string.strip().replace(" ", "").replace("0x", "")
            bits = _hex_to_bits(hex_str)
            bits = bits[:nbits]
            while len(bits) < nbits:
                bits.append(0)
        else:
            rng = torch.Generator().manual_seed(seed)
            bits = torch.randint(0, 2, (nbits,), generator=rng).tolist()

        return ("".join(str(b) for b in bits),)
