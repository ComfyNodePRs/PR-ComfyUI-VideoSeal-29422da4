# ComfyUI-VideoSeal

<p align="center">
  <a href="README.md">🇨🇳 中文</a> •
  <a href="README_EN.md"><b>🇬🇧 English</b></a>
</p>

---

Add video/image watermark embedding and detection to ComfyUI, powered by Meta AI's **VideoSeal** model family.

## How It Works

### Watermark Embedding Pipeline

```
Input Image/Video  ──┐
                     ├──→ [Encoder UNet] ──→ Perturbation Map (watermark pattern)
Random Binary Msg ──┘                            │
                                                  ↓
               Original + Perturbation × scaling_w ──→ [JND Attenuation] ──→ Watermarked Image
                                                                             │
                                                                             ↓
                                                                      Output Image/Video
```

**Core Components:**

| Component | Role |
|-----------|------|
| **Encoder (UNet)** | Encodes a binary message into a content-adaptive perturbation map, ensuring adaptive strength across different frames |
| **Blender** | `scaling_w` controls watermark strength, trading off between visibility and robustness |
| **JND Attenuation** | Leverages a visual perception model — embeds stronger watermarks in textured regions and weaker ones in smooth areas, keeping it visually lossless |

### Watermark Detection Pipeline

```
Watermarked Image ──→ [ConvNeXt Encoder] ──→ [Pixel Decoder] ──→ Per-Pixel Message Probability Map
                                                                   │
                                                                   ↓
                                                            Spatial Aggregation → 256/1024 bit Message
```

The detector outputs per-bit probabilities independently for each frame; for video, it automatically aggregates across frames for higher accuracy.

### Model Family

| Model | Message Length | Highlights |
|-------|---------------|------------|
| **VideoSeal v1.0** | 256 bit | Balanced & stable, recommended default |
| **PixelSeal** | 256 bit | State-of-the-art robustness/imperceptibility trade-off |
| **ChunkySeal** | 1024 bit | High capacity (4×), suitable for embedding more information |

---

## Installation

### Method 1: ComfyUI Manager (Recommended)

Search for "VideoSeal" in ComfyUI Manager and install. Dependencies are handled automatically.

### Method 2: Manual Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/your-username/ComfyUI-VideoSeal
cd ComfyUI-VideoSeal

# Activate ComfyUI's Python environment, then install dependencies
pip install -r requirements.txt
```

### Prerequisites

- **Python**: >= 3.10
- **PyTorch**: >= 2.3 (included with ComfyUI)
- **CUDA**: 12.1+ recommended (CPU works but is extremely slow)

### Model Downloads

Models are downloaded automatically on first use of the **VideoSeal Model Loader** node — no manual action needed.

| Model | Download URL | Local Path | Size |
|-------|-------------|-----------|------|
| `videoseal` | `https://dl.fbaipublicfiles.com/videoseal/y_256b_img.pth` | `ComfyUI/models/videoseal/y_256b_img.pth` | ~500 MB |
| `pixelseal` | `https://dl.fbaipublicfiles.com/videoseal/pixelseal/checkpoint.pth` | `ComfyUI/models/videoseal/pixelseal/checkpoint.pth` | ~1.2 GB |
| `chunkyseal` | `https://dl.fbaipublicfiles.com/videoseal/chunkyseal/checkpoint.pth` | `ComfyUI/models/videoseal/chunkyseal/checkpoint.pth` | ~2 GB |

The storage directory `ComfyUI/models/videoseal/` is determined by ComfyUI's `folder_paths.models_dir`, typically located at `<ComfyUI_root>/models/videoseal/`.

> **Note**: The PyPI-distributed `videoseal` pip package (v1.0.1) has a packaging defect — it is missing the configuration files and model cards required at runtime. This node **automatically detects and patches** the missing files on first load. If model loading fails, please ensure your network can reach `dl.fbaipublicfiles.com`.

---

## Node Reference

### 1. VideoSeal Model Loader

Load a pretrained model.

| Input | Type | Description |
|-------|------|-------------|
| `model_name` | dropdown | `videoseal` / `pixelseal` / `chunkyseal` |
| `device` | dropdown | `auto` (default) / `cuda` / `cpu` |

| Output | Type | Description |
|--------|------|-------------|
| `model` | `VIDEOSEAL_MODEL` | Pass to embed/detect nodes |
| `nbits` | `INT` | Message bit length for this model |

### 2. VideoSeal Embed Watermark

Embed a watermark into images or video.

| Input | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | `VIDEOSEAL_MODEL` | - | Output from Model Loader |
| `images` | `IMAGE` | - | Image tensor `[B, H, W, C]`; RGBA is automatically trimmed to RGB |
| `is_video` | bool | `true` | Video mode enables per-frame spatiotemporal propagation |
| `message` | `STRING` | `""` | Message: binary `0101`, hex `0xAB`, or any UTF‑8 text |
| `scaling_w` | `FLOAT` | `0.2` | Watermark strength, range `[0, 1]` |
| `lowres_attenuation` | bool | `true` | Compute JND attenuation at low resolution (saves VRAM) |
| `batch_size` | `INT` | `64` | Frames per batch; lower this to reduce VRAM usage |
| `audio` | `AUDIO` | - | Optional audio passthrough (preserves video audio track) |

| Output | Type | Description |
|--------|------|-------------|
| `watermarked` | `IMAGE` | Watermarked image/video |
| `message` | `STRING` | Format: `original text | binary...`; random messages show binary only |
| `audio` | `AUDIO` | Passed-through input audio (if provided) |

### 3. VideoSeal Detect Watermark

Detect / extract a watermark from images or video.

| Input | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | `VIDEOSEAL_MODEL` | - | Output from Model Loader |
| `images` | `IMAGE` | - | Image/video to detect; RGBA is automatically trimmed to RGB |
| `is_video` | bool | `true` | Video mode aggregates results across frames |
| `aggregation` | dropdown | `avg` | Frame aggregation method: `avg` / `squared_avg` / `l1norm_avg` / `l2norm_avg` |
| `batch_size` | `INT` | `32` | Frames per batch; lower this to reduce VRAM usage |

| Output | Type | Description |
|--------|------|-------------|
| `message` | `STRING` | Format: `recovered text | binary...`; shows placeholder if text cannot be recovered |
| `confidence` | `FLOAT` | Confidence score (mean distance to decision boundary) |
| `detection_map` | `IMAGE` | Detection bit visualization heatmap |

### 4. VideoSeal Message (Binary)

Generate a binary message string of a specified length.

| Input | Type | Default | Description |
|-------|------|---------|-------------|
| `nbits` | `INT` | `256` | Message bit length |
| `seed` | `INT` | `0` | Random seed (same seed produces the same message) |
| `hex_string` | `STRING` | `""` | Optional hex string (e.g. `a1b2c3`) → converted to binary |

| Output | Type | Description |
|--------|------|-------------|
| `message` | `STRING` | Binary message string |

---

## Usage Guide

### Quick Start: Image Watermarking

Simplest workflow: load image → embed watermark → save result.

```
[LoadImage] ──→ [VideoSealEmbed] ──→ [SaveImage]
                     ↑
[VideoSealModelLoader]
```

1. Add a **VideoSeal Model Loader** (select `videoseal`)
2. Add a **VideoSeal Embed Watermark**, connect model and image
3. Add a **SaveImage**, connect the watermarked output
4. Optionally add a **VideoSeal Detect Watermark** to verify correct extraction

### Video Watermarking

Requires [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) to load and composite video.

```
[VHS_LoadVideo] ──→ [VideoSealEmbed] ──→ [VHS_VideoCombine]
                      │        ↑              ↑
                      │  [VideoSealModelLoader] │
                      └─── audio ───────────────┘ (passthrough preserves audio track)
```

### Using Custom Messages

Three message formats are supported, auto-detected:

| Format | Example | Description |
|--------|---------|-------------|
| **Binary** | `01011100...` | Raw 0/1 characters only |
| **Hex** | `0xAB12` or `AB12` | Auto-detected when prefixed with `0x` or when all characters are hex digits |
| **UTF‑8 Text** | `HelloWorld` | Fallback — encoded as UTF‑8 bytes when neither binary nor hex |

**Embed output** format: `original text | binary...` (random messages show binary only)

**Detect output** format: attempts to decode detected bits back to UTF-8 text; on success shows `text | binary`, on failure shows `(text unrecoverable) | binary`

### Parameter Tuning

- **scaling_w**: `0.1` = more隐蔽 but lower robustness; `0.4` = more robust but may be visible
- **is_video**: set to `false` for single images, `true` for video
- **lowres_attenuation**: recommended to enable for high-resolution video to save VRAM
- **batch_size**: default 64 (embed) / 64 (detect); lower if VRAM is limited

---

## Workflow Files

The `workflows/` directory contains two sample workflows that can be directly dragged into ComfyUI:

| File | Content |
|------|---------|
| `videoseal_image_watermark.json` | Image watermark embed + detect + save |
| `videoseal_video_watermark.json` | Video watermark embed + detect + composite |

---

## Important Notes

1. **First load** requires downloading ~500 MB of model files — ensure a stable internet connection
2. **High-resolution video**: enable `lowres_attenuation` to avoid OOM errors
3. **Detection accuracy** is affected by video compression; accuracy drops under H.264 compression (90% → 60–80%)
4. **Message bit length**: `videoseal` and `pixelseal` use 256 bits, `chunkyseal` uses 1024 bits
5. The node automatically patches missing configuration files in the pip-distributed `videoseal` package — no manual intervention needed

---

## References

- [VideoSeal: Open and Efficient Video Watermarking](https://arxiv.org/abs/2412.09492) (arXiv)
- [PixelSeal: Adversarial-Only Training](https://arxiv.org/abs/2512.16874) (arXiv)
- [ChunkySeal: We Can Hide More Bits](https://arxiv.org/abs/2510.12812) (arXiv)
- [Meta AI Demo](https://aidemos.meta.com/videoseal)
- [GitHub: facebookresearch/videoseal](https://github.com/facebookresearch/videoseal)

## License

MIT
