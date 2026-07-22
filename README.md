# AI 3D View Pro

Text-to-panorama generation pipeline using **Qwen-Image-2512** with a **360° LoRA adapter**. Upload floor plans, select materials and styles from a catalogue, and generate photorealistic 360° equirectangular panoramas.

## Architecture

```
User (Web UI) → FastAPI Backend → SSH/tmux → GPU Server → Qwen Pipeline
     ↑                                    ↓
     └── SCP download ← panoramas ← 8K upscale + depth
```

### Pipeline Stages

1. **Floor Plan Upload** — User uploads DXF/JSON floor plans via web UI
2. **Catalogue Selection** — User picks flooring, wall finish, kitchen style, furniture, lighting, view
3. **Dynamic Prompt Generation** — `qwen_pipeline.py` builds a detailed text prompt from floor plan geometry + user selections
4. **Qwen-Image-2512 Diffusion** — Text-to-panorama using Qwen model + 360° LoRA (25 steps, 2048×1024)
5. **8K Upscale + Depth** — Real-ESRGAN 2× upscale to 8192×4096 + Depth-Anything-V2 depth map
6. **SCP Download** — Panoramas downloaded to local projects folder
7. **Three.js Viewer** — Interactive 360° equirectangular panorama viewer in browser

### Key Components

| Component | File | Description |
|-----------|------|-------------|
| Web UI | `frontend/index.html` | Three.js 360° viewer, catalogue, project management |
| Backend API | `server/api.py` | FastAPI server — projects, rooms, generation triggering, progress polling |
| Qwen Pipeline | `server/qwen_pipeline.py` | Core pipeline — dynamic prompt generation, Qwen diffusion, 8K upscale |
| Stage 3 Post | `server/stage3_post.py` | Real-ESRGAN 8K upscale + Depth-Anything-V2 depth map |
| Pipeline Code | `server/image_to_360panorama_image_pipeline.py` | SD-T2I-360PanoImage pipeline (used by stage3) |
| Catalogue | `catalogue.json` | Flooring, wall finishes, ceilings, kitchen styles, furniture, lighting, views |

## GPU Server Setup

The pipeline runs on a remote GPU server via SSH. Required components:

```
/home/shivang/apil-360/
├── venv/                          # Python venv (diffusion dependencies)
├── SD-T2I-360PanoImage/
│   ├── stage3_post.py             # 8K upscale + depth
│   └── img2panoimg/               # Pipeline code
├── Depth-Anything-V2/
│   └── checkpoints/
│       └── depth_anything_v2_vitl.pth
└── ComfyUI/models/
    ├── unet/
    │   ├── qwen-image-2512         # Qwen base model
    │   └── qwen-image-2512-4bit    # 4-bit quantized version
    └── loRas/
        └── qwen-360-diffusion-2512-int8-bf16-v2.safetensors  # 360° LoRA

/tmp/qwen_pipeline.py               # Main pipeline script (deployed at runtime)
```

### Server Configuration

- **IP**: 87.200.15.174
- **User**: shivang
- **Python**: `/home/shivang/apil-360/venv/bin/python`
- **CUDA**: 12.9
- **GPU**: Required (tested on NVIDIA with sufficient VRAM for 4-bit Qwen model)

## Dynamic Prompt Generation

The pipeline reads user catalogue selections from the floor plan JSON and injects them into the diffusion prompt:

### User-Selectable Fields

| Field | Example | Effect on Prompt |
|-------|---------|-----------------|
| `flooring` | "Italian Carrara White Marble" | Describes floor material and finish |
| `wall_finish` | "Warm Beige Textured Paint" | Describes wall color and texture |
| `ceiling` | "Coffered White Ceiling" | Describes ceiling style |
| `kitchen_style` | "Italian Modern with Gold Accents" | Kitchen-specific styling |
| `furniture_style` | "Contemporary Luxury" | Overall furniture aesthetic |
| `lighting_style` | "Warm Pendant with Under-Cabinet LED" | Lighting mood and fixtures |
| `view_option` | "Golden Hour Sunset View" | Window view and time of day |
| `custom_prompt` | Free text | Additional prompt instructions |
| `custom_negative` | Free text | Additional negative prompt exclusions |

### Example Generated Prompt

```
a modern luxury kitchen measuring 4.0m wide by 3.5m deep, 3.0m ceiling,
featuring Italian Carrara White Marble flooring with polished reflective surface,
Warm Beige Textured Paint walls, Coffered White Ceiling,
Italian Modern with Gold Accents kitchen style with brass hardware and marble countertops,
Contemporary Luxury furniture, Warm Pendant with Under-Cabinet LED lighting,
Golden Hour Sunset View through windows,
seamless 360 panorama, equirectangular projection, photorealistic
```

## Local Development

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the server

```bash
cd server
python api.py
```

Server starts on `http://localhost:8090`

### Access the UI

Open `http://localhost:8090` in your browser.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/catalogue` | Get catalogue options |
| POST | `/api/projects` | Create a new project |
| GET | `/api/projects` | List all projects |
| GET | `/api/projects/{id}` | Get project details |
| POST | `/api/projects/{id}/generate` | Trigger generation |
| GET | `/api/projects/{id}/status` | Get generation progress (pct, stage, step) |
| GET | `/api/projects/{id}/rooms/{dir}/panorama` | Get panorama image |
| GET | `/api/projects/{id}/rooms/{dir}/prompt` | Get generated prompt text |

## Generation Flow

1. User creates project with rooms and catalogue selections
2. Backend builds floor plan JSON with user selections
3. Backend SCP uploads floor plans to GPU server
4. Backend triggers `qwen_pipeline.py` via SSH in a tmux session
5. Pipeline generates panoramas (25 diffusion steps + 8K upscale)
6. Backend polls gen.log for real-time progress (step X/25, percentage)
7. On completion, backend SCP downloads panoramas to local
8. Frontend displays panoramas in Three.js 360° viewer

## Tech Stack

- **Model**: Qwen-Image-2512 (4-bit quantized) + 360° LoRA adapter
- **Backend**: FastAPI, Python 3.10+
- **Frontend**: Vanilla JS, Three.js (r128)
- **Upscale**: Real-ESRGAN
- **Depth**: Depth-Anything-V2 (ViT-L)
- **Remote**: SSH/tmux for GPU job execution, SCP for file transfer
- **Progress**: Real-time diffusion step tracking via log parsing
