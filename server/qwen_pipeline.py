"""
Qwen-Image-2512 + Qwen 360 LoRA pipeline.
Text-to-panorama with auto-generated detailed prompts from floor plan JSONs.
No img2img — pure text-to-panorama for best quality.
Fully dynamic — works with any floor plan JSON without hardcoded room configs.
"""
import math
import torch
import json
import argparse
import subprocess
from pathlib import Path
from PIL import Image

REPO_ROOT = Path("/home/shivang/apil-360/SD-T2I-360PanoImage")
MAIN_VENV = str(REPO_ROOT.parent / "venv" / "bin" / "python")
QWEN_MODEL = "/home/shivang/ComfyUI/models/unet/qwen-image-2512"
QWEN_4BIT = "/home/shivang/ComfyUI/models/unet/qwen-image-2512-4bit"
QWEN_360_LORA = "/home/shivang/ComfyUI/models/loras/qwen-360-diffusion-2512-int8-bf16-v2.safetensors"

# ─── Prompt generation from floor plan JSON ───

FURNITURE_DESC = {
    "sofa": "L-shaped fabric sofa",
    "tv": "wall-mounted flat TV",
    "tv_stand": "low media console",
    "coffee_table": "marble coffee table",
    "dining_table": "round dining table for four",
    "chair": "upholstered dining chair",
    "bed": "single bed with simple headboard",
    "wardrobe": "floor-to-ceiling wardrobe",
    "nightstand": "nightstand with table lamp",
    "desk": "study desk with task lamp",
    "chair_desk": "ergonomic desk chair",
    "toilet": "wall-mounted toilet",
    "basin": "floating vanity with round mirror",
    "shower": "walk-in rain shower with glass enclosure",
    "bathtub": "freestanding soaking tub",
    "washing_machine": "front-load washing machine",
    "fridge": "integrated refrigerator",
    "cooktop": "induction cooktop with extractor hood",
    "sink": "undermount stainless sink",
    "cabinet": "handleless upper cabinets",
    "countertop": "quartz countertop",
    "rug": "geometric patterned area rug",
    "floor_lamp": "slim black floor lamp",
    "plant": "potted fiddle leaf fig",
    "bistro_table": "round bistro table",
    "bistro_chair": "woven bistro chair",
    "railing": "glass balcony railing",
    "shelf": "floating wall shelf",
    "bookshelf": "floor bookshelf",
    "dryer": "stacked dryer",
    "stove": "built-in oven and stove",
    "armchair": "accent armchair",
    "side_table": "round side table",
    "bench": "bedroom bench",
    "wardrobe_walkin": "walk-in closet",
    "fireplace": "modern electric fireplace",
    "bar_counter": "kitchen island bar counter",
    "stool": "bar stool",
    "wardrobe_shoe": "shoe rack cabinet",
    "mirror": "full-length mirror",
    "ladder": "towel ladder",
    "washer_dryer": "stacked washer dryer unit",
    "ironing_board": "wall-mounted ironing board",
    "storage_shelf": "wire storage shelf",
    "tv_wall": "wall-mounted TV",
    "sound_system": "bookshelf speakers",
    "air_conditioner": "wall-mounted AC unit",
    "heater": "wall-mounted panel heater",
    "vacuum": "robot vacuum dock",
    "mop": "mop and bucket",
    "drying_rack": "wall-mounted drying rack",
    "water_heater": "wall-mounted water heater",
    "safe": "wall-mounted safe",
    "luggage": "luggage storage rack",
    # Fire station / commercial
    "fire_truck": "parked fire engine apparatus",
    "apparatus": "fire apparatus equipment rack",
    "bunk_bed": "single bunk bed with storage locker",
    "locker": "metal gear locker",
    "drying_rack_gear": "turnout gear drying rack",
    "dispatch_desk": "dispatch console with radio equipment",
    "whiteboard": "wall-mounted planning whiteboard",
    "conference_table": "large conference table",
    "projector": "wall-mounted projector screen",
    "first_aid": "first aid station",
    "oxygen_tank": "oxygen tank storage rack",
    "hose_rack": "fire hose drying rack",
    "tool_board": "tool board with organized hand tools",
    "booth": "communication booth",
    "bench_gear": "gear donning bench",
    "pole": "fire station sliding pole",
    "exhaust_extractor": "vehicle exhaust extraction system",
}

# Furniture categories for dynamic negative prompt generation
# Each category maps a room keyword to the furniture types that belong there
FURNITURE_CATEGORIES = {
    "living": ["sofa", "tv", "tv_stand", "coffee_table", "dining_table", "chair", "rug", "floor_lamp", "plant", "armchair", "side_table", "fireplace", "sound_system", "bar_counter", "stool"],
    "kitchen": ["fridge", "cooktop", "sink", "cabinet", "countertop", "stove", "bar_counter", "stool"],
    "bedroom": ["bed", "wardrobe", "nightstand", "bench", "rug", "mirror", "wardrobe_walkin", "wardrobe_shoe", "luggage", "safe"],
    "bathroom": ["toilet", "basin", "shower", "bathtub", "mirror", "ladder", "water_heater"],
    "laundry": ["washing_machine", "dryer", "washer_dryer", "ironing_board", "storage_shelf", "drying_rack", "mop", "vacuum"],
    "study": ["desk", "chair_desk", "bookshelf", "shelf", "plant"],
    "outdoor": ["bistro_table", "bistro_chair", "railing", "plant", "sofa", "armchair", "side_table", "rug"],
    "hallway": ["wardrobe_shoe", "mirror", "plant", "storage_shelf"],
    # Fire station / commercial
    "apparatus_bay": ["fire_truck", "apparatus", "hose_rack", "tool_board", "exhaust_extractor", "bench_gear"],
    "dorm": ["bunk_bed", "locker", "bench"],
    "dispatch": ["dispatch_desk", "booth", "whiteboard", "projector"],
    "training": ["conference_table", "chair", "projector", "whiteboard"],
    "gear_locker": ["locker", "drying_rack_gear", "bench_gear"],
}

# Room keywords → category mapping (used for dynamic negative prompts)
ROOM_KEYWORD_CATEGORIES = {
    "living": "living", "dining": "living", "lounge": "living", "family": "living",
    "kitchen": "kitchen", "cook": "kitchen",
    "bed": "bedroom", "master": "bedroom", "sleep": "bedroom",
    "bath": "bathroom", "ensuite": "bathroom", "en_suite": "bathroom", "shower": "bathroom",
    "wc": "bathroom", "cloakroom": "bathroom",
    "laundry": "laundry", "utility": "laundry", "washing": "laundry",
    "study": "study", "office": "study", "library": "study", "maid": "study",
    "balcony": "outdoor", "terrace": "outdoor", "patio": "outdoor", "deck": "outdoor", "garden": "outdoor",
    "hall": "hallway", "corridor": "hallway", "passage": "hallway", "entry": "hallway", "foyer": "hallway",
    # Fire station / commercial
    "apparatus": "apparatus_bay", "engine": "apparatus_bay", "truck": "apparatus_bay", "bay": "apparatus_bay",
    "dorm": "dorm", "barracks": "dorm", "quarters": "dorm",
    "dispatch": "dispatch", "watch": "dispatch", "communication": "dispatch",
    "training": "training", "meeting": "training", "classroom": "training", "briefing": "training",
    "locker": "gear_locker", "gear": "gear_locker", "changing": "gear_locker",
}

# Room keywords → room description fragments
ROOM_DESC_KEYWORDS = {
    "living": "living room",
    "dining": "dining room",
    "kitchen": "modern kitchen",
    "bed": "bedroom",
    "master": "master bedroom",
    "bath": "bathroom",
    "ensuite": "en-suite bathroom",
    "en_suite": "en-suite bathroom",
    "wc": "WC",
    "laundry": "laundry room",
    "utility": "utility room",
    "study": "study room",
    "office": "office",
    "maid": "maid room",
    "balcony": "outdoor balcony",
    "terrace": "outdoor terrace",
    "patio": "patio",
    "deck": "outdoor deck",
    "garden": "garden",
    "hall": "hallway",
    "corridor": "corridor",
    "entry": "entryway",
    "foyer": "foyer",
    "closet": "walk-in closet",
    "garage": "garage",
    "storage": "storage room",
    # Fire station / commercial
    "apparatus": "fire apparatus bay",
    "engine": "fire engine bay",
    "truck": "fire truck bay",
    "dorm": "dormitory",
    "barracks": "barracks dormitory",
    "quarters": "living quarters",
    "dispatch": "dispatch room",
    "watch": "watch office",
    "training": "training room",
    "meeting": "meeting room",
    "briefing": "briefing room",
    "locker": "gear locker room",
    "gear": "gear locker room",
    "day": "day room",
}

# Room keywords → furniture description overrides (for quality)
ROOM_FURNITURE_KEYWORD_OVERRIDES = {
    "master": {"bed": "queen bed with upholstered headboard"},
    "bed": {"bed": "queen bed with upholstered headboard"},
    "maid": {"bed": "single bed with metal frame", "desk": "compact study desk with task lamp"},
    "study": {"desk": "study desk with task lamp"},
    "office": {"desk": "study desk with task lamp"},
    "balcony": {"sofa": "outdoor rattan sofa", "armchair": "outdoor rattan armchair", "side_table": "round side table", "plant": "potted palm plant", "rug": "outdoor area rug"},
    "terrace": {"sofa": "outdoor rattan sofa", "armchair": "outdoor rattan armchair", "side_table": "round side table", "plant": "potted palm plant", "rug": "outdoor area rug"},
    "patio": {"sofa": "outdoor rattan sofa", "armchair": "outdoor rattan armchair", "side_table": "round side table", "plant": "potted palm plant", "rug": "outdoor area rug"},
    "deck": {"sofa": "outdoor rattan sofa", "armchair": "outdoor rattan armchair", "side_table": "round side table", "plant": "potted palm plant", "rug": "outdoor area rug"},
    # Fire station
    "dorm": {"bed": "single bunk bed with storage locker", "locker": "metal personal gear locker"},
    "barracks": {"bed": "single bunk bed with storage locker", "locker": "metal personal gear locker"},
    "apparatus": {"fire_truck": "parked fire engine apparatus", "apparatus": "fire apparatus equipment rack"},
    "dispatch": {"desk": "dispatch console with radio equipment"},
    "training": {"chair": "training room chair", "conference_table": "large training room conference table"},
    "locker": {"locker": "metal turnout gear locker", "bench": "gear donning bench"},
    "gear": {"locker": "metal turnout gear locker", "bench": "gear donning bench"},
    "day": {"sofa": "fire station day room sofa", "tv": "wall-mounted TV", "coffee_table": "common area coffee table"},
}

# Room keywords → emoji icon (for viewer)
ROOM_ICONS = {
    "living": "🛋️", "dining": "🍽️", "kitchen": "🍳", "bed": "🛏️", "master": "🛏️",
    "bath": "🛁", "wc": "🚽", "laundry": "🧺", "utility": "🧺", "study": "📚",
    "office": "💼", "maid": "🛏️", "balcony": "🌿", "terrace": "🌿", "patio": "🌿",
    "deck": "🪵", "garden": "🌳", "hall": "🚪", "corridor": "🚪", "entry": "🚪",
    "foyer": "🚪", "closet": "👔", "garage": "🚗", "storage": "📦",
    # Fire station / commercial
    "apparatus": "🚒", "engine": "🚒", "truck": "🚒", "dorm": "🛏️", "barracks": "🛏️",
    "quarters": "🏠", "dispatch": "📡", "watch": "📡", "training": "🎓",
    "meeting": "🎓", "briefing": "🎓", "locker": "🗄️", "gear": "🗄️", "day": "☕",
}


def detect_room_categories(room_type):
    """Detect which furniture categories a room belongs to based on room_type keywords."""
    rt_lower = room_type.lower()
    categories = set()
    for keyword, cat in ROOM_KEYWORD_CATEGORIES.items():
        if keyword in rt_lower:
            categories.add(cat)
    # If room has multiple keywords (e.g., living_dining), it spans multiple categories
    return categories


# Building type styles — keyed by building type keyword
BUILDING_STYLES = {
    "apartment": {
        "interior": "warm natural daylight from windows, recessed ceiling downlights, light oak wood flooring, smooth matte white walls, sheer curtains, contemporary luxury apartment interior design, part of a cohesive modern apartment with consistent flooring and wall finishes throughout",
        "outdoor": "bright natural daylight, outdoor tile flooring, glass balcony railing, city skyline panorama, contemporary luxury apartment balcony",
        "glass_exterior": "opening to the interior apartment",
        "glass_interior": "leading to balcony with city skyline views",
    },
    "fire_station": {
        "interior": "bright fluorescent industrial lighting, polished concrete floors, durable epoxy floor coating, cinder block walls painted white, exposed ceiling with ductwork, functional institutional fire station interior, part of a cohesive modern fire station with consistent industrial finishes throughout",
        "outdoor": "bright natural daylight, concrete driveway, fire station exterior, apparatus bay doors visible",
        "glass_exterior": "opening to the interior fire station",
        "glass_interior": "leading to the exterior with fire station driveway views",
    },
    "office": {
        "interior": "bright LED office lighting, carpet tile flooring, painted drywall partitions, suspended acoustic ceiling, modern office interior design, part of a cohesive modern office with consistent finishes throughout",
        "outdoor": "bright natural daylight, outdoor terrace, modern office building exterior",
        "glass_exterior": "opening to the interior office space",
        "glass_interior": "leading to outdoor terrace with city views",
    },
    "commercial": {
        "interior": "bright commercial lighting, polished concrete or tile flooring, modern commercial interior design, part of a cohesive commercial space with consistent finishes throughout",
        "outdoor": "bright natural daylight, commercial building exterior",
        "glass_exterior": "opening to the interior commercial space",
        "glass_interior": "leading to the exterior",
    },
}

# Keywords to detect building type from room names
BUILDING_TYPE_KEYWORDS = {
    "fire_station": ["apparatus", "engine", "fire_truck", "dorm", "barracks", "dispatch", "watch_office", "gear_locker", "turnout", "hose"],
    "office": ["cubicle", "conference", "reception", "boardroom", "copy_room", "break_room"],
    "commercial": ["retail", "shop", "store", "showroom", "warehouse"],
}


def detect_building_type(fp_dir):
    """Detect building type from building.json or by scanning room types in floor plans."""
    # Check for explicit building.json
    building_path = fp_dir / "building.json"
    if building_path.exists():
        with open(building_path) as f:
            data = json.load(f)
        btype = data.get("building_type", "apartment")
        if btype in BUILDING_STYLES:
            return btype
        # Custom building type with style overrides
        if "style" in data:
            BUILDING_STYLES[btype] = data["style"]
            return btype

    # Infer from room types
    room_types = []
    for jp in fp_dir.glob("*.json"):
        if jp.stem in ("computed_offsets", "building") or jp.name.startswith("floor_plan"):
            continue
        with open(jp) as f:
            rd = json.load(f)
        room_types.append(rd.get("room_type", "").lower())

    combined = " ".join(room_types)
    for btype, keywords in BUILDING_TYPE_KEYWORDS.items():
        if any(kw in combined for kw in keywords):
            return btype

    return "apartment"  # default


def get_room_description(room_type):
    """Generate a human-readable room description from room_type keywords."""
    rt_lower = room_type.lower()
    # Check for compound names first (e.g., living_dining → "open-plan living and dining room")
    parts = []
    for keyword in ["living", "dining", "lounge", "family"]:
        if keyword in rt_lower and "living" not in parts and "lounge" not in parts:
            parts.append("living")
    for keyword in ["dining"]:
        if keyword in rt_lower and "dining" not in parts:
            parts.append("dining")

    if len(parts) >= 2:
        # Compound room
        room_parts = [ROOM_DESC_KEYWORDS.get(p, p) for p in parts]
        return "open-plan " + " and ".join(room_parts)

    # Check wc + laundry compound
    has_wc = "wc" in rt_lower or "cloakroom" in rt_lower
    has_laundry = "laundry" in rt_lower or "utility" in rt_lower or "washing" in rt_lower
    if has_wc and has_laundry:
        return "guest WC and laundry room"
    if has_wc:
        return "guest WC"

    # Check study + maid compound
    has_study = "study" in rt_lower or "office" in rt_lower or "library" in rt_lower
    has_maid = "maid" in rt_lower
    if has_study and has_maid:
        return "study and maid room"
    if has_study:
        return "study room"
    if has_maid:
        return "maid room"

    # Single keyword match
    for keyword, desc in ROOM_DESC_KEYWORDS.items():
        if keyword in rt_lower:
            return desc

    # Fallback: just title-case the room type
    return room_type.replace("_", " ")


def get_furniture_overrides(room_type):
    """Get room-specific furniture description overrides based on room_type keywords."""
    rt_lower = room_type.lower()
    overrides = {}
    for keyword, kw_overrides in ROOM_FURNITURE_KEYWORD_OVERRIDES.items():
        if keyword in rt_lower:
            overrides.update(kw_overrides)
    return overrides


def get_room_icon(room_type):
    """Get emoji icon for a room type based on keywords."""
    rt_lower = room_type.lower()
    for keyword, icon in ROOM_ICONS.items():
        if keyword in rt_lower:
            return icon
    return "🏠"


def get_room_label(room_type):
    """Generate a short display label for the room (for viewer nav)."""
    desc = get_room_description(room_type)
    # Capitalize first letter of each word, keep short
    return " ".join(w.capitalize() if w not in ("and", "WC") else w for w in desc.split())

def wall_direction(wall):
    p1, p2 = wall["p1"], wall["p2"]
    if abs(p1[1] - p2[1]) < 0.01:
        return "north" if p1[1] > 0 else "south"
    elif abs(p1[0] - p2[0]) < 0.01:
        return "east" if p1[0] > 0 else "west"
    return ""

def get_direction(x, y, cam_x, cam_y):
    dx = x - cam_x
    dy = y - cam_y
    if abs(dx) > abs(dy):
        return "to the left" if dx < 0 else "to the right"
    else:
        return "behind the camera" if dy < 0 else "in front"

def _room_bbox(center, dims):
    """Global axis-aligned bounding box (x0, x1, y0, y1). Offsets are room CENTERS."""
    cx, cy = center[0], center[1]
    w = dims.get("width", 0)
    d = dims.get("depth", 0)
    return (cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2)


def _door_global(wall, door, center):
    """Return (door_position, outward_normal) in global coords.

    Walls are stored in local coords centered on the room origin; the room's
    global position (its center) is `center`. The outward normal points away
    from the room center (i.e. through the doorway into the next space).
    """
    p1, p2 = wall["p1"], wall["p2"]
    cx, cy = center[0], center[1]
    p1g = (p1[0] + cx, p1[1] + cy)
    p2g = (p2[0] + cx, p2[1] + cy)
    dxw, dyw = p2g[0] - p1g[0], p2g[1] - p1g[1]
    length = math.hypot(dxw, dyw) or 1.0
    ux, uy = dxw / length, dyw / length
    off = door.get("offset_along_wall", length / 2)
    dpos = (p1g[0] + ux * off, p1g[1] + uy * off)
    # perpendicular normal, flipped to point away from the room center
    nx, ny = -uy, ux
    midx, midy = (p1g[0] + p2g[0]) / 2, (p1g[1] + p2g[1]) / 2
    if (midx - cx) * nx + (midy - cy) * ny < 0:
        nx, ny = -nx, -ny
    return dpos, (nx, ny)


def _load_building(fp_dir):
    """Load computed_offsets.json + each room's type/dims. Returns {name: {...}} or {}."""
    offsets_path = fp_dir / "computed_offsets.json"
    if not offsets_path.exists():
        return {}
    with open(offsets_path) as f:
        offsets = json.load(f)
    rooms = {}
    for name, offset in offsets.items():
        rp = fp_dir / f"{name}.json"
        if rp.exists():
            with open(rp) as f:
                rd = json.load(f)
            rooms[name] = {
                "center": offset,
                "type": rd.get("room_type", name),
                "dims": rd.get("dimensions", {}),
            }
    return rooms


def door_adjacency(fp_path, room_name, wall, door, probe=0.5):
    """Return the description of the room actually on the other side of a door.

    Computes the door's true global position, steps `probe` metres through the
    wall along the outward normal, and returns the room whose footprint contains
    that point (or the nearest room center as a fallback).
    """
    fp_dir = Path(fp_path).parent
    rooms = _load_building(fp_dir)
    if not rooms or room_name not in rooms:
        return ""
    center = rooms[room_name]["center"]
    dpos, (nx, ny) = _door_global(wall, door, center)
    px, py = dpos[0] + nx * probe, dpos[1] + ny * probe

    best, best_dist = None, float("inf")
    for name, rd in rooms.items():
        if name == room_name:
            continue
        x0, x1, y0, y1 = _room_bbox(rd["center"], rd["dims"])
        cx, cy = rd["center"]
        if x0 - 0.2 <= px <= x1 + 0.2 and y0 - 0.2 <= py <= y1 + 0.2:
            dist = abs(px - cx) + abs(py - cy)
            if dist < best_dist:
                best_dist, best = dist, name

    if best is None:  # fallback: nearest room center within 4m of the probe point
        for name, rd in rooms.items():
            if name == room_name:
                continue
            cx, cy = rd["center"]
            dist = math.hypot(px - cx, py - cy)
            if dist < best_dist and dist < 4.0:
                best_dist, best = dist, name

    return get_room_description(rooms[best]["type"]) if best else ""

def is_window_exterior(fp_path, room_name, wall_id, wdirs):
    """Check if a window on a wall faces the apartment exterior (city views)
    vs facing another room (interior light well).

    Uses apartment bounding box from computed_offsets.json.
    """
    fp_dir = Path(fp_path).parent
    offsets_path = fp_dir / "computed_offsets.json"
    if not offsets_path.exists():
        return True  # Default: assume exterior

    with open(offsets_path) as f:
        offsets = json.load(f)

    if room_name not in offsets:
        return True

    # Compute apartment bounding box
    min_x, max_x, min_y, max_y = float("inf"), float("-inf"), float("inf"), float("-inf")
    for name, offset in offsets.items():
        rp = fp_dir / f"{name}.json"
        if rp.exists():
            with open(rp) as f:
                rd = json.load(f)
            w = rd.get("dimensions", {}).get("width", 0)
            d = rd.get("dimensions", {}).get("depth", 0)
            x, y = offset[0], offset[1]
            min_x = min(min_x, x)
            max_x = max(max_x, x + w)
            min_y = min(min_y, y)
            max_y = max(max_y, y + d)

    my_offset = offsets[room_name]
    rp = fp_dir / f"{room_name}.json"
    with open(rp) as f:
        my_data = json.load(f)
    my_w = my_data.get("dimensions", {}).get("width", 0)
    my_d = my_data.get("dimensions", {}).get("depth", 0)
    my_x, my_y = my_offset[0], my_offset[1]

    direction = wdirs.get(wall_id, "")
    margin = 0.3  # tolerance for shared walls

    if direction == "north":
        return (my_y + my_d) >= max_y - margin
    elif direction == "south":
        return my_y <= min_y + margin
    elif direction == "east":
        return (my_x + my_w) >= max_x - margin
    elif direction == "west":
        return my_x <= min_x + margin
    return True

def generate_prompt(fp_path):
    with open(fp_path) as f:
        data = json.load(f)

    room_type = data.get("room_type", "room")
    dims = data.get("dimensions", {})
    w = dims.get("width", 0)
    d = dims.get("depth", 0)
    h = dims.get("height", 2.7)
    room = get_room_description(room_type)

    walls = data.get("walls", [])
    doors = data.get("doors", [])
    windows = data.get("windows", [])
    furniture = data.get("furniture", [])
    cam = data.get("camera", {"x": 0, "y": 0, "z": 1.6})
    cam_x, cam_y = cam.get("x", 0), cam.get("y", 0)

    # Detect room categories for dynamic behavior
    room_cats = detect_room_categories(room_type)
    is_outdoor = "outdoor" in room_cats
    is_hallway = "hallway" in room_cats

    # Detect building type for dynamic style
    fp_dir = Path(fp_path).parent
    building_type = detect_building_type(fp_dir)
    style = BUILDING_STYLES.get(building_type, BUILDING_STYLES["apartment"])

    # Wall direction map
    wdirs = {wall["id"]: wall_direction(wall) for wall in walls}

    # Compute room name from file path
    room_name = Path(fp_path).stem

    # Wall lookup by id (for resolving which wall a door belongs to)
    wall_by_id = {wall["id"]: wall for wall in walls}

    # Detect arc/curved walls for shape description
    arc_walls = [w for w in walls if w.get("type") == "arc"]

    parts = [f"a {room} measuring {w:.1f}m wide by {d:.1f}m deep, {h:.1f}m ceiling"]

    # Describe curved/bay wall shape if present
    if arc_walls:
        for aw in arc_walls:
            adir = wdirs.get(aw.get("id", ""), wall_direction(aw))
            radius = aw.get("radius")
            rtxt = f" ({radius:.1f}m radius)" if isinstance(radius, (int, float)) else ""
            parts.append(
                f"the outer wall is a distinctive curved semicircular bay{rtxt} sweeping around the {adir} side, "
                f"the floor and glass railing follow the same smooth rounded curve, a rounded bow-front balcony, "
                f"NOT a rectangular room, panoramic curved city skyline views"
            )

    # Openings — only describe ONE regular door to avoid duplicate doorways in panorama
    regular_doors = [d for d in doors if d.get("type", "door") != "sliding_glass"]
    glass_doors = [d for d in doors if d.get("type", "door") == "sliding_glass"]

    for door in glass_doors:
        direction = wdirs.get(door.get("wall_id", ""), "")
        if is_outdoor:
            parts.append(f"floor-to-ceiling glass sliding doors on the {direction} wall {style['glass_exterior']}")
        else:
            parts.append(f"floor-to-ceiling glass sliding doors on the {direction} wall {style['glass_interior']}")

    if regular_doors:
        if is_hallway:
            # Hallway is a corridor with several doors — describe each opening with
            # the actual room behind it (deduplicated by direction+room).
            seen = []
            for d in regular_doors:
                wall = wall_by_id.get(d.get("wall_id", ""))
                if not wall:
                    continue
                ddir = wdirs.get(d.get("wall_id", ""), "")
                adj = door_adjacency(fp_path, room_name, wall, d)
                key = (ddir, adj)
                if key in seen:
                    continue
                seen.append(key)
            openings = []
            for ddir, adj in seen:
                if adj:
                    openings.append(f"a doorway on the {ddir} wall leading to the {adj}")
                elif ddir:
                    openings.append(f"a doorway on the {ddir} wall")
            if openings:
                parts.append(", ".join(openings))
        else:
            # Non-hallway rooms: describe ONE door (widest) with the true room behind it
            primary = max(regular_doors, key=lambda d: d.get("width", 0.8))
            direction = wdirs.get(primary.get("wall_id", ""), "")
            wall = wall_by_id.get(primary.get("wall_id", ""))
            adj_desc = door_adjacency(fp_path, room_name, wall, primary) if wall else ""
            if adj_desc:
                parts.append(f"a single open doorway on the {direction} wall, through which you can see the {adj_desc}")
            else:
                parts.append(f"a single open doorway on the {direction} wall")

    for win in windows:
        direction = wdirs.get(win.get("wall_id", ""), "")
        # Check if this window faces the apartment exterior
        is_exterior = is_window_exterior(fp_path, room_name, win.get("wall_id", ""), wdirs)
        if is_exterior:
            parts.append(f"large floor-to-ceiling window on the {direction} wall with city skyline views and natural daylight")
        else:
            parts.append(f"large window on the {direction} wall with natural light")

    # Furniture with spatial positions — deduplicate globally, use room-specific descriptions
    if furniture:
        overrides = get_furniture_overrides(room_type)
        by_dir = {}
        seen_descs = set()
        for item in furniture:
            ftype = item.get("type", "object")
            desc = overrides.get(ftype, FURNITURE_DESC.get(ftype, ftype.replace("_", " ")))
            if desc in seen_descs:
                continue
            seen_descs.add(desc)
            direction = get_direction(item["x"], item["y"], cam_x, cam_y)
            by_dir.setdefault(direction, [])
            by_dir[direction].append(desc)

        furn_strs = []
        for direction, items in by_dir.items():
            furn_strs.append(f"{', '.join(items)} {direction}")
        if furn_strs:
            parts.append("featuring " + "; ".join(furn_strs))

    # --- User catalogue selections (dynamic, from floor plan JSON) ---
    user_selections = []
    if data.get("flooring"):
        user_selections.append(data["flooring"] + " flooring")
    if data.get("wall_finish"):
        user_selections.append(data["wall_finish"] + " walls")
    if data.get("ceiling"):
        user_selections.append(data["ceiling"] + " ceiling")
    if data.get("kitchen_style"):
        user_selections.append(data["kitchen_style"] + " kitchen design")
    if data.get("furniture_style"):
        user_selections.append(data["furniture_style"] + " furniture style")
    if data.get("lighting_style"):
        user_selections.append(data["lighting_style"] + " lighting")
    if data.get("view_option"):
        user_selections.append(data["view_option"])
    if user_selections:
        parts.append("with " + ", ".join(user_selections))
    if data.get("custom_prompt"):
        parts.append(data["custom_prompt"])

    # Style -- building-type-aware, dynamic
    if is_outdoor:
        parts.append(style["outdoor"])
    else:
        parts.append(style["interior"])
    parts.append("seamless 360 panorama, equirectangular projection, perfect left right continuity, no seam, no duplication, no mirror artifact, smooth spherical projection, coherent reflections, natural reflections, photorealistic 360 equirectangular panorama, ultra-detailed materials and textures, realistic soft shadows, depth of field")

    return ", ".join(parts)

def generate_negative(room_type, data=None):
    base = "blurry, distorted, fisheye lens, low quality, worst quality, watermark, text, logo, people, cartoon, anime, painting, sketch, duplicate furniture, duplicate doors, multiple doorways, floating objects, deformed, overexposed, flat lighting, extra door, second door, (mirror:1.5), (reflection duplication:1.6), (seam artifact:1.6), (duplicated geometry:1.5), (split image:1.4), (broken panorama:1.5), (distorted edges:1.4), (vertical line artifact:1.6), (mirror pillar:1.8), (reflective column:1.8), (vertical pillar:1.6), (structural column:1.6), (freestanding column:1.6), (mirror column:1.8), (glass pillar:1.6), (metal pillar:1.5), (decorative column:1.5), (round pillar:1.5), (square pillar:1.5), (support beam:1.5), (freestanding mirror:1.6), (vertical mirror:1.8), (glass column:1.6), (chrome pillar:1.5), (steel column:1.5), (marble pillar:1.4), (central column:1.8), (middle pillar:1.8), (room divider:1.3), (partition wall:1.3), (half wall:1.3)"

    if data and data.get("custom_negative"):
        base += ", " + data["custom_negative"]
    # Dynamically compute which furniture to exclude based on room categories
    room_cats = detect_room_categories(room_type)

    # Collect all furniture types that belong to this room's categories
    own_furniture = set()
    for cat in room_cats:
        own_furniture.update(FURNITURE_CATEGORIES.get(cat, []))

    # Collect furniture from OTHER categories to exclude
    excluded = []
    for cat, furn_types in FURNITURE_CATEGORIES.items():
        if cat not in room_cats:
            for ft in furn_types:
                desc = FURNITURE_DESC.get(ft, ft.replace("_", " "))
                if desc not in excluded:
                    excluded.append(desc)

    # Build exclusion string (limit to most relevant cross-room items)
    # Prioritize the most visually distinct items from other rooms
    priority_order = [
        "queen bed", "single bed", "king bed",  # bedroom items in non-bedroom
        "kitchen counter", "quartz countertop", "induction cooktop",  # kitchen items
        "wall-mounted toilet", "freestanding soaking tub", "walk-in rain shower",  # bathroom
        "front-load washing machine", "stacked dryer",  # laundry
        "L-shaped fabric sofa", "round dining table for four",  # living
        "study desk with task lamp", "floor bookshelf",  # study
    ]

    # Filter priority items that are actually in the excluded list
    priority_excluded = [item for item in priority_order if item in excluded]
    # Add remaining excluded items (up to a reasonable limit)
    remaining = [item for item in excluded if item not in priority_excluded]
    final_excluded = priority_excluded + remaining[:5]  # Limit to keep prompt manageable

    # Add second doorway for non-hallway rooms
    if "hallway" not in room_cats:
        final_excluded.append("second doorway")

    extra = ", ".join(final_excluded[:12])  # Cap at 12 items
    return f"{base}, {extra}" if extra else base

# ─── Qwen-Image pipeline ───

_qwen_pipe = None

def load_qwen():
    global _qwen_pipe
    if _qwen_pipe is not None:
        return _qwen_pipe
    from diffusers import QwenImagePipeline, QwenImageTransformer2DModel
    print("[qwen] loading model...")
    pipe = QwenImagePipeline.from_pretrained(QWEN_MODEL, torch_dtype=torch.bfloat16)
    transformer = QwenImageTransformer2DModel.from_pretrained(QWEN_4BIT, torch_dtype=torch.bfloat16)
    pipe.transformer = transformer
    pipe.enable_model_cpu_offload()
    print("[qwen] loading 360 LoRA...")
    pipe.load_lora_weights(QWEN_360_LORA)
    pipe.fuse_lora(lora_scale=1.0)
    _qwen_pipe = pipe
    return pipe

def generate_panorama(prompt, negative, output_path, seed=42, steps=25, width=2048, height=1024):
    pipe = load_qwen()
    full_prompt = f"This is a seamless 360 panorama image. {prompt}. The view shows a continuous open interior space with perfect left-right continuity, no seam, no duplicated geometry, no mirror artifacts, smooth spherical projection, coherent natural reflections, unobstructed sight lines, flat ceiling, and smooth walls with no vertical columns, pillars, freestanding mirrors, or structural supports."
    print(f"[qwen] generating {width}x{height}, steps={steps}, seed={seed}")
    print(f"[qwen] prompt: {full_prompt[:150]}...")

    generator = torch.Generator("cuda").manual_seed(seed)
    image = pipe(
        prompt=full_prompt,
        negative_prompt=negative,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=5.5,
        generator=generator,
    ).images[0]

    # Save raw generated image directly — no post-processing
    # The model's raw output already has good seam continuity
    result = image
    result.save(output_path)
    print(f"[qwen] saved: {output_path} ({result.size})")
    return result

# ─── 8K upscale + depth ───

def upscale_and_depth(input_path, color_out, depth_out):
    subprocess.run([
        MAIN_VENV, str(REPO_ROOT / "stage3_post.py"),
        "--input", str(input_path),
        "--output", str(color_out),
        "--depth-output", str(depth_out),
    ], cwd=str(REPO_ROOT), check=True)

# ─── Main ───

def process_room(fp_path, out_dir, seed, steps):
    room_name = Path(fp_path).stem
    room_dir = Path(out_dir) / room_name
    room_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}\n  {room_name}\n{'='*60}")
    prompt = generate_prompt(fp_path)
    import json as _json
    with open(fp_path) as _f:
        _data = _json.load(_f)
    negative = generate_negative(_data.get("room_type", room_name), _data)
    print(f"[prompt] {prompt}\n")

    with open(room_dir / "prompt.txt", "w") as f:
        f.write(f"PROMPT:\n{prompt}\n\nNEGATIVE:\n{negative}\n")

    base = room_dir / f"{room_name}_base.png"
    generate_panorama(prompt, negative, str(base), seed=seed, steps=steps)

    color_8k = room_dir / f"{room_name}_8k.png"
    depth_8k = room_dir / f"{room_name}_depth.png"
    try:
        upscale_and_depth(base, color_8k, depth_8k)
    except Exception as e:
        print(f"[upscale] failed: {e}, using base")
        import shutil
        shutil.copy(base, color_8k)

    print(f"[done] {room_name}: {color_8k}")
    return color_8k


def generate_rooms_manifest(fp_paths, out_dir):
    """Generate rooms.json manifest for the dynamic viewer."""
    rooms = []
    for fp_path in fp_paths:
        with open(fp_path) as f:
            data = json.load(f)
        room_type = data.get("room_type", Path(fp_path).stem)
        room_key = Path(fp_path).stem
        rooms.append({
            "key": room_key,
            "label": get_room_label(room_type),
            "icon": get_room_icon(room_type),
            "room_type": room_type,
        })
    manifest_path = Path(out_dir) / "rooms.json"
    with open(manifest_path, "w") as f:
        json.dump(rooms, f, indent=2)
    print(f"[manifest] {manifest_path} ({len(rooms)} rooms)")
    return manifest_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floorplans-dir", default="/tmp/floor_plans")
    ap.add_argument("--out-dir", default="/tmp/qwen_pipeline_output")
    ap.add_argument("--rooms", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=25)
    args = ap.parse_args()

    fp_dir = Path(args.floorplans_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.rooms:
        jsons = [fp_dir / f"{r}.json" for r in args.rooms]
    else:
        jsons = sorted(j for j in fp_dir.glob("*.json") if j.stem != "computed_offsets" and not j.name.startswith("floor_plan"))

    print(f"Processing {len(jsons)} rooms...")
    results = []
    for jf in jsons:
        if not jf.exists():
            print(f"SKIP: {jf}")
            continue
        try:
            results.append(process_room(str(jf), str(out_dir), args.seed, args.steps))
        except Exception as e:
            print(f"ERROR: {jf}: {e}")
            import traceback; traceback.print_exc()

    # Generate rooms.json manifest for dynamic viewer
    processed_jsons = [jf for jf in jsons if jf.exists()]
    generate_rooms_manifest(processed_jsons, str(out_dir))

    print(f"\nDone! {len(results)}/{len(jsons)} rooms")
    for r in results:
        print(f"  {r}")

if __name__ == "__main__":
    main()
