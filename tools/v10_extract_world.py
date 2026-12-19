#!/usr/bin/env python3
"""Build the v10 static Kanto world pack from a pret/pokefirered checkout.

Usage: python3 tools/v10_extract_world.py /path/to/pokefirered [out.json]

Extracts only data; no ROM is needed.  Maps carry collision (walkable bit rows),
elevation (hex rows, bits 12-15 of each map block), water (surfable metatile
behaviors, unwalkable without Surf), tall_grass ('0'/'1' rows),
ledges ('.'/'E'/'W'/'N'/'S' rows from metatile behaviors 0x38-0x3B) and
directional impassable edges (0x30-0x37), connections, warps, objects and signs.  Encounter tables
are taken from the LeafGreen entries of src/data/wild_encounters.json.  Trainer
ids/names and the major-trainer roster (gyms, Elite Four, Champions) come from
the decomp headers and map scripts.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DIR_MAP = {"left": "LEFT", "right": "RIGHT", "up": "UP", "down": "DOWN"}


def _strip_const(name: str) -> str:
    for prefix in ("SPECIES_", "MAP_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _walkable_grid(blockdata: bytes, width: int, height: int, border_w: int, border_h: int) -> list[str]:
    """Map layout blockdata -> rows of '0' (walkable) / '1' (blocked).

    GBA map block: bits 0-9 metatile id, bits 10-11 collision, bits 12-15 elevation.
    """
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            off = (y * width + x) * 2
            word = blockdata[off] | (blockdata[off + 1] << 8)
            coll = (word >> 10) & 0x3
            row.append("0" if coll == 0 else "1")
        rows.append("".join(row))
    return rows


def _elevation_grid(blockdata: bytes, width: int, height: int) -> list[str]:
    """Map layout blockdata -> rows of hex elevation characters ('0'..'F').

    FRLG checks a walk with ``IsElevationMismatchAt(currentElevation, x, y)``:
    a destination tile whose elevation is not 0/15 must equal the player's
    current elevation (the elevation of the tile they stand on, updated by
    ``ObjectEventUpdateElevation``).  Water is elevation 1 (blocked from
    land elevation 3) even though its collision bits are 0 (surfable).
    """
    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            off = (y * width + x) * 2
            word = blockdata[off] | (blockdata[off + 1] << 8)
            row.append(format((word >> 12) & 0xF, "X"))
        rows.append("".join(row))
    return rows


def extract(root: Path, out: Path) -> None:
    root = Path(root)
    layouts = {
        L["id"]: L
        for L in json.loads((root / "data/layouts/layouts.json").read_text())["layouts"]
        if L.get("id")
    }
    map_dirs = sorted(p for p in (root / "data/maps").iterdir() if p.is_dir())
    raw_maps = []
    for d in map_dirs:
        mj = d / "map.json"
        if not mj.exists():
            continue
        try:
            m = json.loads(mj.read_text())
        except Exception:
            continue
        if not m.get("id", "").startswith("MAP_"):
            continue
        raw_maps.append(m)

    id_to_name = {m["id"]: m["name"] for m in raw_maps}
    maps = {}
    for m in raw_maps:
        lay = layouts.get(m.get("layout", ""), {})
        w = int(lay.get("width", 0) or 0)
        h = int(lay.get("height", 0) or 0)
        grid = None
        elev_grid = None
        blockdata_path = lay.get("blockdata_filepath")
        if w and h and blockdata_path and (root / blockdata_path).exists():
            blob = (root / blockdata_path).read_bytes()
            if len(blob) >= w * h * 2:
                grid = _walkable_grid(blob, w, h, int(lay.get("border_width", 2)), int(lay.get("border_height", 2)))
                elev_grid = _elevation_grid(blob, w, h)
        conns = []
        for c in m.get("connections", []) or []:
            conns.append({
                "direction": DIR_MAP.get(str(c.get("direction", "")).lower(), str(c.get("direction", "")).upper()),
                "map_id": c.get("map", ""),
                "map_name": id_to_name.get(c.get("map", ""), ""),
                "offset": int(c.get("offset", 0) or 0),
            })
        warps = []
        for wr in m.get("warp_events", []) or []:
            warps.append({
                "x": int(wr.get("x", 0)),
                "y": int(wr.get("y", 0)),
                "dest_map_id": wr.get("dest_map", ""),
                "dest_map_name": id_to_name.get(wr.get("dest_map", ""), ""),
                "dest_warp_id": str(wr.get("dest_warp_id", "")),
            })
        objects = []
        for o in m.get("object_events", []) or []:
            tt = str(o.get("trainer_type", "TRAINER_TYPE_NONE"))
            objects.append({
                "local_id": str(o.get("local_id", "")),
                "x": int(o.get("x", 0)),
                "y": int(o.get("y", 0)),
                "kind": "trainer" if tt not in ("TRAINER_TYPE_NONE", "", "0") else "npc",
                "trainer_type": tt,
                "sight": str(o.get("trainer_sight_or_berry_tree_id", "0")),
                "script": str(o.get("script", "")),
                "flag": str(o.get("flag", "0")),
                "graphics": str(o.get("graphics_id", "")),
            })
        signs = []
        for b in m.get("bg_events", []) or []:
            if b.get("type") == "sign":
                signs.append({"x": int(b.get("x", 0)), "y": int(b.get("y", 0)),
                              "script": str(b.get("script", ""))})
        maps[m["name"]] = {
            "id": m["id"],
            "name": m["name"],
            "layout": m.get("layout", ""),
            "layout_width": w,
            "layout_height": h,
            "map_type": str(m.get("map_type", "")),
            "region": str(m.get("region_map_section", "")),
            "connections": conns,
            "warps": warps,
            "objects": objects,
            "signs": signs,
            "collision": grid,
            "elevation": elev_grid,
        }

    # Species constant -> internal species id (matches national dex for 1..386).
    species_h = (root / "include/constants/species.h").read_text()
    species_ids: dict[str, int] = {}
    for mt in re.finditer(r"^#define\s+(SPECIES_[A-Z0-9_]+)\s+(0x[0-9A-Fa-f]+|\d+)\b", species_h, re.M):
        raw_id = mt.group(2)
        species_ids[mt.group(1)] = int(raw_id, 0)
    id_to_mapname = {m["id"]: m["name"] for m in raw_maps}

    # Wild encounters: prefer the LeafGreen entry for each map.
    wild_raw = json.loads((root / "src/data/wild_encounters.json").read_text())
    all_wild = wild_raw["wild_encounter_groups"][0].get("encounters", [])
    lg_maps = {str(x.get("map")) for x in all_wild if "LeafGreen" in str(x.get("base_label", ""))}
    land_by_map: dict[str, list[dict]] = {}
    for e in all_wild:
        label = str(e.get("base_label", ""))
        if "LeafGreen" in lg_maps and "LeafGreen" not in label:
            continue
        mname = id_to_mapname.get(str(e.get("map", ""))) or _strip_const(str(e.get("map", "")))
        land = []
        for field_name in ("land_mons", "water_mons", "rock_smash_mons", "fishing_mons"):
            fld = e.get(field_name) or {}
            groups = fld.get("groups")
            mons_lists = []
            if isinstance(groups, dict):
                mons_lists = [(str(k), g.get("mons") or []) for k, g in groups.items()]
                base = fld.get("mons") or []
                if base:
                    mons_lists.append((field_name, base))
            else:
                mons_lists = [(field_name, fld.get("mons") or [])]
            for slot_name, mons in mons_lists:
                for mon in mons:
                    sc = str(mon.get("species", ""))
                    land.append({
                        "slot": slot_name if field_name != "fishing_mons" else f"fishing:{slot_name}",
                        "species_id": species_ids.get(sc),
                        "species_key": sc,
                        "min_level": int(mon.get("min_level", 0) or 0),
                        "max_level": int(mon.get("max_level", 0) or 0),
                    })
        if land:
            land_by_map[mname] = land
    for name, m in maps.items():
        m["encounters"] = land_by_map.get(name, [])

    # Trainer constants, names, and major-trainer roster.
    opp = (root / "include/constants/opponents.h").read_text()
    tid_const: dict[str, int] = {}
    for mt in re.finditer(r"^#define\s+(TRAINER_[A-Z0-9_]+)\s+(\d+)\b", opp, re.M):
        tid_const[mt.group(1)] = int(mt.group(2))
    trainers_h = (root / "src/data/trainers.h").read_text()
    trainer_names: dict[str, str] = {}
    for mt in re.finditer(r"\[(TRAINER_[A-Z0-9_]+)\]\s*=\s*\{(.*?)\n    \},", trainers_h, re.S):
        nm = re.search(r'\.trainerName\s*=\s*_\("([^"]*)"\)', mt.group(2))
        if nm:
            trainer_names[mt.group(1)] = nm.group(1)
    def _trainer_npc(gym_map: str, const: str):
        objs = maps.get(gym_map, {}).get("objects", [])
        esp = (root / "data/maps" / gym_map / "scripts.inc")
        if not esp.exists():
            return None
        etxt = esp.read_text(errors="ignore")
        blocks = {}
        for b in re.split(r"(?m)^(?=\w+::)", etxt):
            if "::" in b:
                blocks[b.split("::")[0].strip()] = b
        seeds = {lbl for lbl, b in blocks.items() if const in b and "trainerbattle" in b}
        # Expand backwards through call/goto references so the NPC's own script is included.
        changed = True
        while changed:
            changed = False
            for lbl, b in blocks.items():
                if lbl in seeds:
                    continue
                if any(s in b for s in seeds):
                    seeds.add(lbl)
                    changed = True
        for o in objs:
            if o.get("script", "") in seeds:
                return {"x": o["x"], "y": o["y"], "script": o["script"]}
        # Dynamic champion object has script 0x0: identify by graphics name.
        key = const.replace("TRAINER_", "").split("_")[-1].title()
        for o in objs:
            if key.lower() in str(o.get("graphics", "")).lower():
                return {"x": o["x"], "y": o["y"], "script": str(o.get("graphics", ""))}
        if "CHAMPION" in const:
            for o in objs:
                if "BLUE" in str(o.get("graphics", "")).upper():
                    return {"x": o["x"], "y": o["y"], "script": str(o.get("graphics", ""))}
        return None

    major: list[dict] = []
    gym_specs = [
        ("TRAINER_LEADER_BROCK", "PewterCity_Gym", "BoulderBadge", 1),
        ("TRAINER_LEADER_MISTY", "CeruleanCity_Gym", "CascadeBadge", 2),
        ("TRAINER_LEADER_LT_SURGE", "VermilionCity_Gym", "ThunderBadge", 3),
        ("TRAINER_LEADER_ERIKA", "CeladonCity_Gym", "RainbowBadge", 4),
        ("TRAINER_LEADER_KOGA", "FuchsiaCity_Gym", "SoulBadge", 5),
        ("TRAINER_LEADER_SABRINA", "SaffronCity_Gym", "MarshBadge", 6),
        ("TRAINER_LEADER_BLAINE", "CinnabarIsland_Gym", "VolcanoBadge", 7),
        ("TRAINER_LEADER_GIOVANNI", "ViridianCity_Gym", "EarthBadge", 8),
    ]
    for const, gym_map, badge, order in gym_specs:
        tid = tid_const.get(const)
        if tid is None:
            continue
        npc = _trainer_npc(gym_map, const)
        major.append({
            "kind": "gym", "order": order, "trainer_id": tid, "const": const,
            "name": trainer_names.get(const, const.replace("TRAINER_LEADER_", "").title()),
            "map": gym_map, "badge_flag": 0x820 + order - 1, "badge": badge,
            "npc": npc,
        })
    for const, kind, order, room in [
        ("TRAINER_ELITE_FOUR_LORELEI", "elite_four", 1, "PokemonLeague_LoreleisRoom"),
        ("TRAINER_ELITE_FOUR_BRUNO", "elite_four", 2, "PokemonLeague_BrunosRoom"),
        ("TRAINER_ELITE_FOUR_AGATHA", "elite_four", 3, "PokemonLeague_AgathasRoom"),
        ("TRAINER_ELITE_FOUR_LANCE", "elite_four", 4, "PokemonLeague_LancesRoom"),
    ]:
        tid = tid_const.get(const)
        if tid is None:
            continue
        major.append({
            "kind": kind, "order": order, "trainer_id": tid, "const": const,
            "name": trainer_names.get(const, const.replace("TRAINER_ELITE_FOUR_", "").title()),
            "map": room, "badge_flag": None, "badge": None, "npc": _trainer_npc(room, const),
        })
    for const in ("TRAINER_CHAMPION_FIRST_SQUIRTLE", "TRAINER_CHAMPION_FIRST_BULBASAUR",
                  "TRAINER_CHAMPION_FIRST_CHARMANDER"):
        tid = tid_const.get(const)
        if tid is not None:
            major.append({
                "kind": "champion", "order": 5, "trainer_id": tid, "const": const,
                "name": trainer_names.get(const, "Champion"), "map": "PokemonLeague_ChampionsRoom",
                "badge_flag": None, "badge": None, "npc": _trainer_npc("PokemonLeague_ChampionsRoom", const),
            })

    # Tall-grass and one-way ledge rows from metatile attributes
    # (MB_TALL_GRASS = 2; MB_JUMP_EAST/WEST/NORTH/SOUTH = 0x38..0x3B).
    ledge_behaviors = {0x38: "E", 0x39: "W", 0x3A: "N", 0x3B: "S"}
    # Surfable water behaviors (src/metatile_behavior.c sBehaviorSurfable).
    # Their collision bits are 0 (the layout lets Surf pass) so the walk grid
    # alone routes the player straight into ponds; walking is refused by the
    # engine and the bot has no Surf skill.
    water_behaviors = {0x10, 0x11, 0x12, 0x13, 0x15, 0x1A, 0x1B, 0x50, 0x51, 0x52, 0x53}
    # Metatile behaviors that block leaving the tile in a direction
    # (include/constants/metatile_behaviors.h MB_IMPASSABLE_* 0x30-0x37).
    impassable_behaviors = {
        0x30: "→", 0x31: "←", 0x32: "↑", 0x33: "↓",
        0x34: "↗", 0x35: "↖", 0x36: "↘", 0x37: "↙",
    }
    attr_cache: dict[str, bytes] = {}
    # include/fieldmap.h: NUM_METATILES_IN_PRIMARY is 640, not 512.  Metatiles
    # 512..639 live in the primary tileset; indexing them into the secondary one
    # read the wrong metatile behaviour and dropped every cave jump ledge
    # (MtMoon_B2F has 66 MB_JUMP_SOUTH tiles that split/join its regions).
    NUM_METATILES_IN_PRIMARY = 640

    def _tileset_dir(tileset_const: str) -> str:
        """Resolve gTileset_<Name> to its data/tilesets/<kind>/ directory name."""
        base = tileset_const.replace("gTileset_", "")
        key = base.replace("_", "").lower()
        for kind in ("primary", "secondary"):
            d = root / "data" / "tilesets" / kind
            if d.is_dir():
                for sub in d.iterdir():
                    if sub.is_dir() and sub.name.replace("_", "").lower() == key:
                        return sub.name
        return re.sub(r"(?<!^)(?=[A-Z])", "_", base).lower()

    def _attr_bytes(tileset_const: str, secondary: bool) -> bytes:
        snake = _tileset_dir(tileset_const)
        key = ("secondary" if secondary else "primary") + "/" + snake
        if key not in attr_cache:
            sub = "secondary" if secondary else "primary"
            fp = root / "data/tilesets" / sub / snake / "metatile_attributes.bin"
            attr_cache[key] = fp.read_bytes() if fp.exists() else b""
        return attr_cache[key]

    for mname, m in maps.items():
        lay = layouts.get(m.get("layout", ""), {})
        prim = _attr_bytes(str(lay.get("primary_tileset", "")), False)
        sec = _attr_bytes(str(lay.get("secondary_tileset", "")), True)
        blockdata_path = lay.get("blockdata_filepath")
        w, h = int(lay.get("width", 0) or 0), int(lay.get("height", 0) or 0)
        if not (prim and w and h and blockdata_path and (root / blockdata_path).exists()):
            m["tall_grass"] = None
            m["ledges"] = None
            m["impassable"] = None
            m["water"] = None
            continue
        blob = (root / blockdata_path).read_bytes()
        if len(blob) < w * h * 2:
            m["tall_grass"] = None
            m["ledges"] = None
            m["impassable"] = None
            m["water"] = None
            continue
        rows = []
        ledge_rows = []
        imp_rows = []
        water_rows = []
        for y in range(h):
            row = []
            lrow = []
            irow = []
            wrow = []
            for x in range(w):
                off = (y * w + x) * 2
                word = blob[off] | (blob[off + 1] << 8)
                meta = word & 0x3FF
                if meta < NUM_METATILES_IN_PRIMARY:
                    attrs = prim
                    idx = meta
                else:
                    attrs = sec
                    idx = meta - NUM_METATILES_IN_PRIMARY
                behavior = 0
                if attr_bytes_len := len(attrs):
                    if (idx + 1) * 4 <= attr_bytes_len:
                        behavior = int.from_bytes(attrs[idx * 4: idx * 4 + 4], "little") & 0x1FF
                row.append("1" if behavior == 2 else "0")
                lrow.append(ledge_behaviors.get(behavior, "."))
                irow.append(impassable_behaviors.get(behavior, "."))
                wrow.append("1" if behavior in water_behaviors else "0")
            rows.append("".join(row))
            ledge_rows.append("".join(lrow))
            imp_rows.append("".join(irow))
            water_rows.append("".join(wrow))
        m["tall_grass"] = rows
        m["ledges"] = ledge_rows
        m["impassable"] = imp_rows
        m["water"] = water_rows

    # Healing NPC locations (maps with a nurse NPC).
    heal_npcs = {}
    for mname, m in maps.items():
        rows = []
        for o in m["objects"]:
            if "NURSE" in o.get("graphics", "") or "nurse" in o.get("script", "").lower():
                rows.append({"x": o["x"], "y": o["y"], "script": o["script"]})
        if rows:
            heal_npcs[mname] = rows

    # Gift/static species from map scripts, and the evolution table (non-trade).
    gift_consts: set[str] = set()
    static_consts: set[str] = set()
    for sp in sorted((root / "data/maps").glob("*/scripts.inc")):
        text = sp.read_text(errors="ignore")
        for mt in re.finditer(r"\bgivemon\s+(SPECIES_[A-Z0-9_]+)", text):
            gift_consts.add(mt.group(1))
        for mt in re.finditer(r"\bsetwildbattle\s+(SPECIES_[A-Z0-9_]+)", text):
            static_consts.add(mt.group(1))
    gift_species = sorted({species_ids[c] for c in gift_consts if c in species_ids})
    static_species = sorted({species_ids[c] for c in static_consts if c in species_ids})
    starter_species = sorted({species_ids[c] for c in ("SPECIES_BULBASAUR", "SPECIES_CHARMANDER", "SPECIES_SQUIRTLE") if c in species_ids})

    evo_text = (root / "src/data/pokemon/evolution.h").read_text(errors="ignore")
    evolutions: dict[str, list[str]] = {}
    parts = re.split(r"(?=\[SPECIES_[A-Z0-9_]+\]\s*=)", evo_text)
    for part in parts:
        mt = re.match(r"\[(SPECIES_[A-Z0-9_]+)\]\s*=\s*\{(.*)", part, re.S)
        if not mt:
            continue
        src_c, block = mt.group(1), mt.group(2)
        dests = []
        for ent in re.finditer(r"\{([^{}]*)\}", block):
            body = ent.group(1)
            if "EVO_TRADE" in body or "EVO_ITEM" in body and "ITEM_" not in body:
                continue
            dm = re.findall(r"(SPECIES_[A-Z0-9_]+)", body)
            if dm and dm[-1] != src_c and dm[-1] in species_ids:
                dests.append(dm[-1])
        if dests:
            evolutions[src_c] = dests

    # LeafGreen single-cart obtainable set: wild/fishing encounter species plus
    # gift/static species, closed under non-trade evolutions. Starter lines are
    # stored separately (a player has one starter line).
    encounter_species = sorted({mon["species_id"] for m in maps.values() for mon in m["encounters"] if mon.get("species_id")})
    id_to_const = {}
    for k, v in species_ids.items():
        if k.startswith("SPECIES_") and v not in id_to_const:
            id_to_const[v] = k
    obtainable: set[int] = set(encounter_species) | set(gift_species) | set(static_species)
    frontier = [id_to_const.get(i, "") for i in sorted(obtainable)]
    seen_consts = set(frontier)
    while frontier:
        c = frontier.pop()
        for d in evolutions.get(c, []):
            did = species_ids.get(d)
            if did and did not in obtainable:
                obtainable.add(did)
                if d not in seen_consts:
                    seen_consts.add(d)
                    frontier.append(d)
    obtainable_species = sorted(obtainable)

    # Landmark map list for the explore goal (exclude link/test arenas).
    landmarks = sorted(
        name for name, m in maps.items()
        if m.get("collision") is not None
        and not name.startswith(("BattleColosseum", "Link", "TradeCenter", "UnionRoom", "BattleFrontier"))
        and m.get("region", "") not in ("MAPSEC_NONE", "")
    )

    pack = {
        "version": 2,
        "source": "pret/pokefirered",
        "maps": maps,
        "trainer_constants": tid_const,
        "trainer_names": trainer_names,
        "species_constants": species_ids,
        "major_trainers": major,
        "encounter_species_leafgreen": encounter_species,
        "gift_species": gift_species,
        "static_species": static_species,
        "starter_species": starter_species,
        "evolutions": evolutions,
        "obtainable_species_single_cart": obtainable_species,
        "heal_npcs": heal_npcs,
        "landmarks": landmarks,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, separators=(",", ":")))
    print(f"wrote {out} maps={len(maps)} landmarks={len(landmarks)} "
          f"major_trainers={len(major)} enc_species={len(encounter_species)} "
          f"obtainable={len(obtainable_species)} heal_maps={len(heal_npcs)} size={out.stat().st_size}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: v10_extract_world.py <pokefirered_root> [out.json]")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "data/v10_world.json"
    extract(Path(sys.argv[1]), out_path)
