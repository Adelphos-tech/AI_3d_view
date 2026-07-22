#!/usr/bin/env python3
"""FastAPI backend for APIL 3D View Pro."""

import os
import json
import uuid
import shutil
import subprocess
import time
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="APIL 3D View Pro API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR = Path(__file__).parent.parent
PROJECTS_DIR = BASE_DIR / "projects"
PROJECTS_DIR.mkdir(exist_ok=True)
CATALOGUE_PATH = BASE_DIR / "catalogue.json"

SSH_PASS_FILE = str(Path.home() / "Desktop/Ai 3d view/.ssh_pass.txt")
SSH_HOST = "87.200.15.174"
SSH_USER = "shivang"
SSH_OPTS = "-o StrictHostKeyChecking=no -o PubkeyAuthentication=no -o NumberOfPasswordPrompts=1 -o ConnectTimeout=15"
SCP_OPTS = "-o StrictHostKeyChecking=no -o PubkeyAuthentication=no -o NumberOfPasswordPrompts=1"

with open(SSH_PASS_FILE) as _f:
    SSH_PASS = _f.read().strip()


class RoomConfig(BaseModel):
    room_type: str
    name: str = ""
    width: float = 4.0
    depth: float = 4.0
    height: float = 3.0
    wall_thickness: float = 0.15
    flooring: Optional[str] = None
    wall_finish: Optional[str] = None
    ceiling: Optional[str] = None
    kitchen_style: Optional[str] = None
    furniture_style: Optional[str] = None
    lighting_style: Optional[str] = None
    view_option: Optional[str] = None
    custom_prompt: str = ""
    custom_negative: str = ""
    furniture: list = []
    walls: list = []
    doors: list = []
    windows: list = []


class ProjectCreate(BaseModel):
    project_name: str
    description: str = ""
    rooms: list[RoomConfig] = []


def load_catalogue():
    with open(CATALOGUE_PATH) as f:
        return json.load(f)


def get_material_desc(cat, category, material_id):
    if not material_id:
        return None
    for item in cat.get("materials", {}).get(category, []):
        if item["id"] == material_id:
            return item.get("prompt_desc", "")
    return None


def get_style_desc(cat, style_key, style_id):
    if not style_id:
        return None
    for item in cat.get(style_key, []):
        if item["id"] == style_id:
            return item.get("prompt_desc", "")
    return None


def build_prompt_for_room(cat, room):
    room_type_map = {r["id"]: r["name"] for r in cat["room_types"]}
    parts = []
    room_name = room.name or room_type_map.get(room.room_type, room.room_type)
    parts.append(f"a {room_name} measuring {room.width}m wide by {room.depth}m deep, {room.height}m ceiling")

    for cat_key, field in [("flooring", "flooring"), ("walls", "wall_finish"), ("ceiling", "ceiling")]:
        desc = get_material_desc(cat, cat_key, getattr(room, field))
        if desc:
            parts.append(desc)

    for style_key, field in [("kitchen_styles", "kitchen_style"), ("furniture_styles", "furniture_style"),
                             ("lighting_styles", "lighting_style"), ("view_options", "view_option")]:
        desc = get_style_desc(cat, style_key, getattr(room, field))
        if desc:
            parts.append(desc)

    if room.furniture:
        furn_list = [f.get("type", "furniture").replace("_", " ") for f in room.furniture]
        if furn_list:
            parts.append(f"featuring {' '.join(furn_list[:8])}")

    if room.custom_prompt:
        parts.append(room.custom_prompt)

    positive = f"a photorealistic interior panorama of {', '.join(parts)}, ultra detailed, 8K quality, professional architectural photography"
    negative = "blurry, low quality, distorted, cartoon, anime, sketch, watermark, text, signature, deformed, disfigured, seam, mirror artifacts"
    if room.custom_negative:
        negative += f", {room.custom_negative}"
    return {"positive": positive, "negative": negative}


def default_furniture(room_type):
    """Return default furniture items based on room type keywords."""
    rt = room_type.lower()
    items = []
    if "kitchen" in rt or "cook" in rt:
        items = [
            {"type": "countertop", "x": 0, "y": 1.8, "z": 0.9, "w": 3.0, "d": 0.6, "h": 0.9, "rotation": 0},
            {"type": "cooktop", "x": -0.8, "y": 1.8, "z": 0.9, "w": 0.6, "d": 0.6, "h": 0.9, "rotation": 0},
            {"type": "sink", "x": 0.5, "y": 1.8, "z": 0.9, "w": 0.6, "d": 0.6, "h": 0.9, "rotation": 0},
            {"type": "fridge", "x": 1.8, "y": 1.8, "z": 0, "w": 0.7, "d": 0.7, "h": 1.9, "rotation": 0},
            {"type": "cabinet", "x": -1.8, "y": 1.8, "z": 1.2, "w": 3.0, "d": 0.4, "h": 0.8, "rotation": 0},
            {"type": "island", "x": 0, "y": -0.5, "z": 0.9, "w": 1.5, "d": 0.8, "h": 0.9, "rotation": 0},
            {"type": "stool", "x": -0.4, "y": -1.2, "z": 0.6, "w": 0.4, "d": 0.4, "h": 0.8, "rotation": 0},
            {"type": "stool", "x": 0.4, "y": -1.2, "z": 0.6, "w": 0.4, "d": 0.4, "h": 0.8, "rotation": 0},
        ]
    elif "living" in rt or "dining" in rt or "lounge" in rt:
        items = [
            {"type": "sofa", "x": -1.4, "y": 0.5, "z": 0, "w": 0.9, "d": 2.0, "h": 0.75, "rotation": 0},
            {"type": "coffee_table", "x": 0, "y": 0.5, "z": 0, "w": 1.0, "d": 0.6, "h": 0.4, "rotation": 0},
            {"type": "tv", "x": 2.0, "y": 0, "z": 1.2, "w": 1.2, "d": 0.1, "h": 0.7, "rotation": 0},
            {"type": "tv_stand", "x": 2.0, "y": 0, "z": 0.4, "w": 1.5, "d": 0.4, "h": 0.5, "rotation": 0},
            {"type": "dining_table", "x": 0, "y": -1.5, "z": 0, "w": 1.5, "d": 0.9, "h": 0.75, "rotation": 0},
            {"type": "chair", "x": -0.6, "y": -2.2, "z": 0.45, "w": 0.5, "d": 0.5, "h": 0.9, "rotation": 0},
            {"type": "chair", "x": 0.6, "y": -2.2, "z": 0.45, "w": 0.5, "d": 0.5, "h": 0.9, "rotation": 0},
            {"type": "rug", "x": 0, "y": 0.3, "z": 0, "w": 2.5, "d": 2.0, "h": 0.01, "rotation": 0},
            {"type": "plant", "x": -2.0, "y": -2.0, "z": 0, "w": 0.5, "d": 0.5, "h": 1.5, "rotation": 0},
        ]
    elif "bed" in rt or "master" in rt or "sleep" in rt:
        items = [
            {"type": "bed", "x": 0, "y": 0.5, "z": 0.3, "w": 1.6, "d": 2.0, "h": 0.5, "rotation": 0},
            {"type": "nightstand", "x": -1.2, "y": 0.5, "z": 0.3, "w": 0.5, "d": 0.5, "h": 0.5, "rotation": 0},
            {"type": "nightstand", "x": 1.2, "y": 0.5, "z": 0.3, "w": 0.5, "d": 0.5, "h": 0.5, "rotation": 0},
            {"type": "wardrobe", "x": 0, "y": -1.8, "z": 1.0, "w": 2.0, "d": 0.6, "h": 2.0, "rotation": 0},
            {"type": "rug", "x": 0, "y": 0.5, "z": 0, "w": 2.0, "d": 1.5, "h": 0.01, "rotation": 0},
        ]
    elif "bath" in rt or "ensuite" in rt:
        items = [
            {"type": "toilet", "x": -1.0, "y": 0.8, "z": 0.4, "w": 0.5, "d": 0.7, "h": 0.8, "rotation": 0},
            {"type": "basin", "x": 1.0, "y": 0.8, "z": 0.45, "w": 0.6, "d": 0.5, "h": 0.85, "rotation": 0},
            {"type": "shower", "x": 0, "y": -0.8, "z": 1.0, "w": 0.9, "d": 0.9, "h": 2.0, "rotation": 0},
            {"type": "mirror", "x": 1.0, "y": 1.0, "z": 1.5, "w": 0.6, "d": 0.05, "h": 0.8, "rotation": 0},
        ]
    elif "wc" in rt or "powder" in rt:
        items = [
            {"type": "toilet", "x": 0, "y": 0.5, "z": 0.4, "w": 0.5, "d": 0.7, "h": 0.8, "rotation": 0},
            {"type": "basin", "x": 0, "y": -0.5, "z": 0.45, "w": 0.5, "d": 0.4, "h": 0.85, "rotation": 0},
            {"type": "mirror", "x": 0, "y": -0.7, "z": 1.5, "w": 0.5, "d": 0.05, "h": 0.6, "rotation": 0},
        ]
    elif "laundry" in rt or "utility" in rt:
        items = [
            {"type": "washing_machine", "x": -0.5, "y": 0.5, "z": 0.5, "w": 0.6, "d": 0.6, "h": 0.85, "rotation": 0},
            {"type": "dryer", "x": 0.5, "y": 0.5, "z": 0.5, "w": 0.6, "d": 0.6, "h": 0.85, "rotation": 0},
            {"type": "storage_shelf", "x": 0, "y": -0.8, "z": 1.0, "w": 1.5, "d": 0.4, "h": 1.8, "rotation": 0},
        ]
    elif "study" in rt or "office" in rt:
        items = [
            {"type": "desk", "x": 0, "y": 1.0, "z": 0.75, "w": 1.5, "d": 0.7, "h": 0.75, "rotation": 0},
            {"type": "chair_desk", "x": 0, "y": 0.3, "z": 0.45, "w": 0.6, "d": 0.6, "h": 0.9, "rotation": 0},
            {"type": "bookshelf", "x": -1.8, "y": 0, "z": 1.0, "w": 0.4, "d": 1.5, "h": 2.0, "rotation": 0},
            {"type": "plant", "x": 1.8, "y": -1.0, "z": 0, "w": 0.5, "d": 0.5, "h": 1.5, "rotation": 0},
        ]
    elif "balcon" in rt or "terrace" in rt or "patio" in rt:
        items = [
            {"type": "sofa", "x": -1.0, "y": 0.3, "z": 0, "w": 0.8, "d": 1.5, "h": 0.7, "rotation": 0},
            {"type": "side_table", "x": 0.3, "y": 0.3, "z": 0, "w": 0.5, "d": 0.5, "h": 0.5, "rotation": 0},
            {"type": "plant", "x": 1.5, "y": 0.3, "z": 0, "w": 0.5, "d": 0.5, "h": 1.5, "rotation": 0},
            {"type": "plant", "x": -1.5, "y": -0.8, "z": 0, "w": 0.5, "d": 0.5, "h": 1.2, "rotation": 0},
            {"type": "rug", "x": 0, "y": 0, "z": 0, "w": 1.5, "d": 1.0, "h": 0.01, "rotation": 0},
        ]
    elif "hall" in rt or "corridor" in rt or "foyer" in rt or "entry" in rt:
        items = [
            {"type": "mirror", "x": -1.5, "y": 0, "z": 1.5, "w": 0.6, "d": 0.05, "h": 1.0, "rotation": 0},
            {"type": "plant", "x": 1.0, "y": 0, "z": 0, "w": 0.5, "d": 0.5, "h": 1.5, "rotation": 0},
        ]
    elif "closet" in rt or "wardrobe" in rt:
        items = [
            {"type": "wardrobe", "x": 0, "y": 0.8, "z": 1.0, "w": 2.0, "d": 0.6, "h": 2.2, "rotation": 0},
            {"type": "wardrobe_shoe", "x": 0, "y": -0.8, "z": 0.2, "w": 1.5, "d": 0.4, "h": 0.4, "rotation": 0},
        ]
    elif "theater" in rt or "cinema" in rt:
        items = [
            {"type": "sofa", "x": 0, "y": -1.0, "z": 0, "w": 2.0, "d": 0.9, "h": 0.7, "rotation": 0},
            {"type": "tv", "x": 0, "y": 1.8, "z": 1.5, "w": 2.0, "d": 0.1, "h": 1.1, "rotation": 0},
            {"type": "rug", "x": 0, "y": 0, "z": 0, "w": 2.5, "d": 2.0, "h": 0.01, "rotation": 0},
        ]
    elif "gym" in rt or "fitness" in rt:
        items = [
            {"type": "treadmill", "x": -1.0, "y": 0, "z": 0.6, "w": 0.8, "d": 1.5, "h": 1.3, "rotation": 0},
            {"type": "rug", "x": 1.0, "y": 0, "z": 0, "w": 1.5, "d": 1.5, "h": 0.01, "rotation": 0},
        ]
    elif "wine" in rt or "cellar" in rt:
        items = [
            {"type": "storage_shelf", "x": -1.5, "y": 0, "z": 1.0, "w": 0.4, "d": 2.0, "h": 2.0, "rotation": 0},
            {"type": "storage_shelf", "x": 1.5, "y": 0, "z": 1.0, "w": 0.4, "d": 2.0, "h": 2.0, "rotation": 0},
        ]
    elif "pooja" in rt or "prayer" in rt:
        items = [
            {"type": "cabinet", "x": 0, "y": 1.5, "z": 0.8, "w": 1.5, "d": 0.4, "h": 1.0, "rotation": 0},
            {"type": "rug", "x": 0, "y": 0, "z": 0, "w": 1.5, "d": 1.0, "h": 0.01, "rotation": 0},
        ]
    return items


def default_windows(room_type, width, depth):
    """Add default windows based on room type."""
    rt = room_type.lower()
    if "bath" in rt or "wc" in rt or "laundry" in rt or "closet" in rt:
        return []
    return [{"wall_id": "e", "width": min(1.5, width * 0.4), "height": 1.2}]


def default_doors(room_type, width, depth):
    """Add a default door."""
    return [{"wall_id": "s", "width": 0.9, "height": 2.1, "type": "door"}]


def build_floorplan_json(room):
    w, d = room.width / 2, room.depth / 2
    t = room.wall_thickness
    # Walls form a proper closed loop: N -> E -> S -> W -> N
    walls = room.walls if room.walls else [
        {"id": "n", "p1": [-w, d], "p2": [w, d], "thickness": t},
        {"id": "e", "p1": [w, d], "p2": [w, -d], "thickness": t},
        {"id": "s", "p1": [w, -d], "p2": [-w, -d], "thickness": t},
        {"id": "w", "p1": [-w, -d], "p2": [-w, d], "thickness": t},
    ]
    furniture = room.furniture if room.furniture else default_furniture(room.room_type)
    doors = room.doors if room.doors else default_doors(room.room_type, room.width, room.depth)
    windows = room.windows if room.windows else default_windows(room.room_type, room.width, room.depth)
    fp = {
        "room_type": room.room_type,
        "dimensions": {"width": room.width, "depth": room.depth, "height": room.height},
        "walls": walls,
        "doors": doors,
        "windows": windows,
        "furniture": furniture,
        "camera": {"x": 0.0, "y": 0.0, "z": 1.6},
    }
    # Pass user catalogue selections to the pipeline
    if room.flooring:
        fp["flooring"] = room.flooring
    if room.wall_finish:
        fp["wall_finish"] = room.wall_finish
    if room.ceiling:
        fp["ceiling"] = room.ceiling
    if room.kitchen_style:
        fp["kitchen_style"] = room.kitchen_style
    if room.furniture_style:
        fp["furniture_style"] = room.furniture_style
    if room.lighting_style:
        fp["lighting_style"] = room.lighting_style
    if room.view_option:
        fp["view_option"] = room.view_option
    if room.custom_prompt:
        fp["custom_prompt"] = room.custom_prompt
    if room.custom_negative:
        fp["custom_negative"] = room.custom_negative
    return fp


def ssh_run(cmd, timeout=30):
    full = f"sshpass -p '{SSH_PASS}' ssh {SSH_OPTS} {SSH_USER}@{SSH_HOST} '{cmd}'"
    return subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)


def scp_upload(local_path, remote_path, timeout=30):
    full = f"sshpass -p '{SSH_PASS}' scp {SCP_OPTS} '{local_path}' {SSH_USER}@{SSH_HOST}:{remote_path}"
    return subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)


def scp_download(remote_path, local_path, timeout=60):
    full = f"sshpass -p '{SSH_PASS}' scp {SCP_OPTS} {SSH_USER}@{SSH_HOST}:{remote_path} '{local_path}'"
    return subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)


@app.get("/api/catalogue")
async def get_catalogue():
    return load_catalogue()


@app.get("/api/catalogue/{category}")
async def get_catalogue_category(category: str):
    cat = load_catalogue()
    if category in cat:
        return {category: cat[category]}
    raise HTTPException(status_code=404, detail=f"Category '{category}' not found")


@app.post("/api/projects")
async def create_project(project: ProjectCreate):
    project_id = f"proj_{uuid.uuid4().hex[:12]}"
    project_dir = PROJECTS_DIR / project_id
    project_dir.mkdir(parents=True)
    cat = load_catalogue()

    project_meta = {
        "id": project_id, "name": project.project_name, "description": project.description,
        "created_at": datetime.utcnow().isoformat(), "status": "created", "rooms": [],
    }
    rooms_manifest = []
    unified_rooms = {}
    offsets = {}

    for i, room in enumerate(project.rooms):
        room_slug = room.room_type.replace(" ", "_")
        room_dir_name = f"{i:02d}_{room_slug}"
        room_dir = project_dir / room_dir_name
        room_dir.mkdir()

        fp_json = build_floorplan_json(room)
        fp_json["id"] = room_dir_name
        with open(room_dir / "floor_plan.json", "w") as f:
            json.dump(fp_json, f, indent=2)

        prompts = build_prompt_for_room(cat, room)
        with open(room_dir / "prompt.txt", "w") as f:
            f.write(f"PROMPT: {prompts['positive']}\nNEGATIVE: {prompts['negative']}\n")

        room_config = room.model_dump()
        room_config["room_dir"] = room_dir_name
        with open(room_dir / "config.json", "w") as f:
            json.dump(room_config, f, indent=2)

        rooms_manifest.append({
            "room_index": i, "room_type": room.room_type, "name": room.name or room_slug,
            "dir": room_dir_name, "prompt": prompts["positive"], "negative": prompts["negative"],
        })
        unified_rooms[room_dir_name] = fp_json
        if i == 0:
            offsets[room_dir_name] = [0, 0]
        else:
            offsets[room_dir_name] = [0, 0]
        project_meta["rooms"].append({"index": i, "type": room.room_type, "name": room.name or room_slug, "dir": room_dir_name})

    # Build unified apartment JSON for the pipeline
    anchor = project.rooms[0].room_type.replace(" ", "_") if project.rooms else "living_dining"
    unified = {
        "id": project_id,
        "anchor_room": list(unified_rooms.keys())[0] if unified_rooms else anchor,
        "offsets": offsets,
        "rooms": unified_rooms,
    }
    with open(project_dir / "apartment_unified.json", "w") as f:
        json.dump(unified, f, indent=2)

    with open(project_dir / "project.json", "w") as f:
        json.dump(project_meta, f, indent=2)
    with open(project_dir / "rooms.json", "w") as f:
        json.dump(rooms_manifest, f, indent=2)

    return {"project_id": project_id, "name": project.project_name, "rooms": len(project.rooms), "status": "created"}


@app.get("/api/projects")
async def list_projects():
    projects = []
    for pdir in sorted(PROJECTS_DIR.iterdir()):
        if not pdir.is_dir():
            continue
        meta_path = pdir / "project.json"
        if meta_path.exists():
            with open(meta_path) as f:
                projects.append(json.load(f))
    return {"projects": projects}


@app.get("/api/projects/{project_id}")
async def get_project(project_id: str):
    pdir = PROJECTS_DIR / project_id
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    with open(pdir / "project.json") as f:
        return json.load(f)


@app.delete("/api/projects/{project_id}")
async def delete_project(project_id: str):
    pdir = PROJECTS_DIR / project_id
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    shutil.rmtree(pdir)
    return {"status": "deleted", "project_id": project_id}


@app.post("/api/projects/{project_id}/upload-floorplan")
async def upload_floorplan(project_id: str, file: UploadFile = File(...)):
    pdir = PROJECTS_DIR / project_id
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    upload_dir = pdir / "uploads"
    upload_dir.mkdir(exist_ok=True)
    filepath = upload_dir / file.filename
    with open(filepath, "wb") as f:
        content = await file.read()
        f.write(content)
    return {"status": "uploaded", "filename": file.filename}


@app.post("/api/projects/{project_id}/generate")
async def trigger_generation(project_id: str, background_tasks: BackgroundTasks):
    pdir = PROJECTS_DIR / project_id
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")

    meta_path = pdir / "project.json"
    with open(meta_path) as f:
        meta = json.load(f)
    meta["status"] = "generating"
    meta["generation_started"] = datetime.utcnow().isoformat()
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    total = len(meta.get("rooms", []))
    with open(pdir / "progress.json", "w") as f:
        json.dump({"total": total, "completed": 0, "status": "starting", "updated": time.time()}, f)

    background_tasks.add_task(run_generation_task, project_id)
    return {"project_id": project_id, "status": "generating", "message": "Generation started on GPU server."}


def run_generation_task(project_id):
    pdir = PROJECTS_DIR / project_id
    meta_path = pdir / "project.json"
    with open(meta_path) as f:
        meta = json.load(f)

    rooms = meta.get("rooms", [])
    total = len(rooms)
    remote_dir = f"/tmp/apil_projects/{project_id}"

    def update_progress(completed, status):
        with open(pdir / "progress.json", "w") as f:
            json.dump({"total": total, "completed": completed, "status": status, "updated": time.time()}, f)

    try:
        ssh_run(f"mkdir -p {remote_dir}/floor_plans", timeout=15)
        update_progress(0, "uploading floor plans")

        for room in rooms:
            fp_path = pdir / room["dir"] / "floor_plan.json"
            if fp_path.exists():
                scp_upload(str(fp_path), f"{remote_dir}/floor_plans/{room['dir']}.json", timeout=30)

        update_progress(0, "triggering Qwen-Image pipeline")

        # Use Qwen-Image-2512 pipeline (text-to-panorama, no img2img)
        script = "#!/bin/bash\n"
        script += f"/home/shivang/apil-360/venv/bin/python /tmp/qwen_pipeline.py --floorplans-dir {remote_dir}/floor_plans --out-dir {remote_dir}/output --seed 42 --steps 25 2>&1 | tee {remote_dir}/gen.log\n"
        script += f"echo DONE >> {remote_dir}/gen.log\n"

        with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False) as tf:
            tf.write(script)
            local_script = tf.name

        r = scp_upload(local_script, f"{remote_dir}/run.sh", timeout=30)
        os.unlink(local_script)
        if r.returncode != 0:
            print(f"[gen] SCP upload of run.sh FAILED: {r.stderr}")
            raise Exception(f"Failed to upload run.sh: {r.stderr}")
        ssh_run(f"chmod +x {remote_dir}/run.sh && tmux new-session -d -s apil_{project_id} bash {remote_dir}/run.sh", timeout=30)

        # Poll for progress — Qwen pipeline outputs {room}/{room}_8k.png per room
        for attempt in range(400):  # max ~40 min (6s intervals)
            time.sleep(6)
            try:
                completed = 0
                for room in rooms:
                    r = ssh_run(f"test -f {remote_dir}/output/{room['dir']}/{room['dir']}_8k.png && echo 1 || echo 0", timeout=10)
                    if r.stdout.strip() == "1":
                        completed += 1

                r2 = ssh_run(f"grep DONE {remote_dir}/gen.log 2>/dev/null | wc -l", timeout=10)
                is_done = int(r2.stdout.strip()) > 0 if r2.stdout.strip().isdigit() else False

                # Parse gen.log for real-time step progress
                # Log uses \r for progress bars, use tr with octal to convert
                r3 = ssh_run(f"tr \\\\015 \\\\012 < {remote_dir}/gen.log 2>/dev/null | grep -oP [0-9]+/[0-9]+ | tail -1", timeout=10)
                current_step = 0
                total_steps = 25
                stage = "generating"
                log_tail = r3.stdout.strip() if r3.stdout else ""

                # Try to extract step progress from log (format: "20/25")
                import re
                step_match = re.search(r'(\d+)/(\d+)', log_tail)
                if step_match:
                    s1 = int(step_match.group(1))
                    s2 = int(step_match.group(2))
                    # Only use if it looks like diffusion steps (total >= 10)
                    if s2 >= 10:
                        current_step = s1
                        total_steps = s2

                # Determine stage from log
                r4 = ssh_run(f"tr \\\\015 \\\\012 < {remote_dir}/gen.log 2>/dev/null | grep -c stage3_post", timeout=10)
                in_upscale = int(r4.stdout.strip()) > 0 if r4.stdout.strip().isdigit() else False

                r5 = ssh_run(f"tr \\\\015 \\\\012 < {remote_dir}/gen.log 2>/dev/null | grep -c loading", timeout=10)
                in_loading = int(r5.stdout.strip()) > 0 if r5.stdout.strip().isdigit() else False

                if in_upscale:
                    stage = "8K upscaling"
                    current_step = 0
                elif current_step > 0:
                    stage = f"diffusing (step {current_step}/{total_steps})"
                elif in_loading:
                    stage = "loading AI model"
                    current_step = 0

                # Calculate overall percentage
                # Per room: loading=5%, diffusion=70%, upscale=20%, done=100%
                if completed >= total:
                    overall_pct = 100
                elif completed > 0:
                    # Some rooms done, current room in progress
                    room_pct = 0
                    if "loading" in stage:
                        room_pct = 5
                    elif "diffusing" in stage:
                        room_pct = 5 + int(70 * current_step / total_steps)
                    elif "8K" in stage or "upscal" in stage:
                        room_pct = 90
                    overall_pct = int(100 * completed / total) + int((100 / total) * room_pct / 100)
                    if overall_pct > 99:
                        overall_pct = 99
                else:
                    # First room in progress
                    if "loading" in stage:
                        overall_pct = 3
                    elif "diffusing" in stage:
                        overall_pct = 5 + int(70 * current_step / total_steps)
                    elif "8K" in stage or "upscal" in stage:
                        overall_pct = 90
                    else:
                        overall_pct = 0

                # Write detailed progress
                with open(pdir / "progress.json", "w") as f:
                    json.dump({
                        "total": total, "completed": completed,
                        "status": stage, "updated": time.time(),
                        "pct": overall_pct,
                        "current_step": current_step, "total_steps": total_steps,
                        "stage": stage,
                    }, f)

                if is_done:
                    update_progress(total, "downloading results...")
                    output_dir = pdir / "output"
                    output_dir.mkdir(exist_ok=True)
                    for room in rooms:
                        room_output = output_dir / room["dir"]
                        room_output.mkdir(exist_ok=True)
                        remote_file = f"{remote_dir}/output/{room['dir']}/{room['dir']}_8k.png"
                        local_file = str(room_output / "panorama_8k.png")
                        r = scp_download(remote_file, local_file, timeout=300)
                        if r.returncode != 0:
                            print(f"[gen] DOWNLOAD FAILED for {room['dir']}: {r.stderr}")
                    update_progress(total, "complete")
                    break
            except Exception as e:
                print(f"[gen] poll error: {e}")
                continue

        with open(meta_path) as f:
            meta = json.load(f)
        meta["status"] = "complete"
        meta["generation_completed"] = datetime.utcnow().isoformat()
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        update_progress(total, "complete")

    except Exception as e:
        print(f"[gen] ERROR: {e}")
        update_progress(0, f"error: {str(e)}")
        with open(meta_path) as f:
            meta = json.load(f)
        meta["status"] = "error"
        meta["error"] = str(e)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)


@app.get("/api/projects/{project_id}/status")
async def get_generation_status(project_id: str):
    pdir = PROJECTS_DIR / project_id
    if not pdir.exists():
        raise HTTPException(status_code=404, detail="Project not found")

    with open(pdir / "project.json") as f:
        meta = json.load(f)

    output_dir = pdir / "output"
    completed_rooms = 0
    if output_dir.exists():
        for room_dir in output_dir.iterdir():
            if (room_dir / "panorama_8k.png").exists():
                completed_rooms += 1

    progress_status = "unknown"
    progress_pct = 0
    progress_stage = ""
    current_step = 0
    total_steps = 25
    progress_path = pdir / "progress.json"
    if progress_path.exists():
        with open(progress_path) as f:
            prog = json.load(f)
        progress_status = prog.get("status", "unknown")
        progress_pct = prog.get("pct", 0)
        progress_stage = prog.get("stage", "")
        current_step = prog.get("current_step", 0)
        total_steps = prog.get("total_steps", 25)
        if prog.get("completed", 0) > completed_rooms:
            completed_rooms = prog["completed"]

    return {
        "project_id": project_id,
        "status": meta.get("status", "unknown"),
        "progress_status": progress_status,
        "pct": progress_pct,
        "stage": progress_stage,
        "current_step": current_step,
        "total_steps": total_steps,
        "total_rooms": len(meta.get("rooms", [])),
        "completed_rooms": completed_rooms,
        "rooms_detail": [
            {"index": r.get("index", i), "name": r.get("name", ""), "type": r.get("type", ""),
             "dir": r.get("dir", ""),
             "done": (output_dir / r.get("dir", "") / "panorama_8k.png").exists() if output_dir.exists() else False}
            for i, r in enumerate(meta.get("rooms", []))
        ],
    }


@app.get("/api/projects/{project_id}/output/preview.png")
async def get_preview_image(project_id: str):
    pdir = PROJECTS_DIR / project_id
    output_dir = pdir / "output"
    if not output_dir.exists():
        raise HTTPException(status_code=404, detail="No output yet")
    latest = None
    for room_dir in sorted(output_dir.iterdir()):
        for name in ["panorama_8k.png", "panorama_base.png", "preview.png"]:
            img_path = room_dir / name
            if img_path.exists():
                latest = img_path
                break
        if latest:
            break
    if not latest:
        raise HTTPException(status_code=404, detail="No preview available")
    return FileResponse(str(latest), media_type="image/png")


@app.get("/api/projects/{project_id}/rooms/{room_dir}/panorama.png")
async def get_room_panorama(project_id: str, room_dir: str):
    """Get panorama image for a specific room."""
    pdir = PROJECTS_DIR / project_id
    img_path = pdir / "output" / room_dir / "panorama_8k.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Panorama not yet generated")
    return FileResponse(str(img_path), media_type="image/png")


@app.get("/api/projects/{project_id}/rooms/{room_dir}/prompt")
async def get_room_prompt(project_id: str, room_dir: str):
    """Get the prompt used to generate a specific room's panorama."""
    pdir = PROJECTS_DIR / project_id
    prompt_path = pdir / room_dir / "prompt.txt"
    if not prompt_path.exists():
        raise HTTPException(status_code=404, detail="Prompt not found")
    content = prompt_path.read_text()
    positive = ""
    negative = ""
    for line in content.split("\n"):
        if line.startswith("PROMPT:"):
            positive = line.replace("PROMPT:", "").strip()
        elif line.startswith("NEGATIVE:"):
            negative = line.replace("NEGATIVE:", "").strip()
    config_path = pdir / room_dir / "config.json"
    config = {}
    if config_path.exists():
        import json as _json
        config = _json.loads(config_path.read_text())
    return {
        "positive": positive,
        "negative": negative,
        "room_type": config.get("room_type", ""),
        "name": config.get("name", ""),
        "width": config.get("width", 0),
        "depth": config.get("depth", 0),
        "height": config.get("height", 0),
        "flooring": config.get("flooring"),
        "wall_finish": config.get("wall_finish"),
        "ceiling_finish": config.get("ceiling_finish"),
        "furniture_style": config.get("furniture_style"),
        "lighting_style": config.get("lighting_style"),
        "view_option": config.get("view_option"),
        "kitchen_style": config.get("kitchen_style"),
    }


@app.get("/api/projects/{project_id}/rooms")
async def get_project_rooms(project_id: str):
    pdir = PROJECTS_DIR / project_id
    rooms_path = pdir / "rooms.json"
    if not rooms_path.exists():
        raise HTTPException(status_code=404, detail="No rooms found")
    with open(rooms_path) as f:
        return json.load(f)


app.mount("/", StaticFiles(directory=str(BASE_DIR / "frontend"), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8090)
