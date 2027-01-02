"""Architectural rules catalog, zoning, relationships, rules engine, and prompt parser."""

from __future__ import annotations

from collections import deque
import difflib
import json
from pathlib import Path
import re
from typing import Any, Literal

from shapely.geometry import Polygon

from src.core.models import (
    WALKABLE_RELATIONSHIPS,
    OpeningsConfig,
    PlotSide,
    PlotSpec,
    RelationshipRule,
    RelationshipTemplatesConfig,
    RelationshipType,
    RoomAliasRule,
    RoomCategory,
    RoomRequirement,
    RoomRuleConfig,
    RoomType,
    SketchConfig,
    SketchDraft,
    SketchNormRect,
    SketchPlotSpec,
    SketchRoomHint,
    SketchSpatialOrder,
    SketchTouchingPair,
    SolverConfig,
    SolvedLayout,
    SolvedRoom,
    StyleConfig,
    ValidationReport,
    ZoneName,
    ZonesConfig,
    format_imperial,
    parse_dimension_pair,
    units_to_sqft,
)


# ==============================================================================
# CATALOG
# ==============================================================================

def _resolve_default_rules_path() -> Path:
    return Path(__file__).resolve().parent / "default_rules.json"


DEFAULT_RULES_PATH = _resolve_default_rules_path()


class RoomCatalog:
    """Single source of truth for configurable room rules, solver params, openings, and style."""

    def __init__(self, config_data: dict[str, Any]) -> None:
        self.raw_config = config_data
        walls = config_data.get("walls", {})
        dataset_cfg = config_data.get("dataset", {})

        self.external_wall_thickness: int = int(walls.get("external_wall_thickness", 18))
        self.internal_wall_thickness: int = int(walls.get("internal_wall_thickness", 9))
        self.open_edge_thickness: int = int(walls.get("open_edge_thickness", 0))
        self.open_threshold_thickness: int = int(walls.get("open_threshold_thickness", 2))

        self.openings = OpeningsConfig(**config_data.get("openings", {}))
        self.zones = ZonesConfig(**config_data.get("zones", {}))
        self.solver_config = SolverConfig(**config_data.get("solver", {}))
        self.style = StyleConfig(**config_data.get("style", {}))
        self.sketch_config = SketchConfig(**config_data.get("sketch", {}))

        # Backwards-compatible convenience attributes backed by self.openings
        self.room_door_width: int = self.openings.room_door_width
        self.service_door_width: int = self.openings.service_door_width
        self.main_door_width: int = self.openings.main_door_width
        self.arch_opening_width: int = self.openings.arch_opening_width
        self.door_jamb_margin: int = self.openings.door_jamb_margin
        self.window_width: int = self.openings.window_width
        self.kitchen_window_width: int = self.openings.kitchen_window_width
        self.ventilator_width: int = self.openings.ventilator_width

        self.default_dataset_paths: list[str] = list(
            dataset_cfg.get("default_paths", ["dataset_518.json", "dataset_200_clean.json"])
        )
        self.ignored_non_room_tokens: set[str] = {
            self._normalize_text(tok) for tok in config_data.get("ignored_non_room_tokens", [])
        }
        self.aliases: list[RoomAliasRule] = [
            RoomAliasRule(**item) for item in config_data.get("aliases", [])
        ]
        self.relationship_templates = RelationshipTemplatesConfig(
            **config_data.get("relationships", {})
        )

        self._rooms: dict[RoomType, RoomRuleConfig] = {}
        for key, spec in config_data.get("rooms", {}).items():
            room_type = RoomType(key)
            self._rooms[room_type] = RoomRuleConfig(**spec)

    @classmethod
    def from_file(cls, path: Path | str = DEFAULT_RULES_PATH) -> "RoomCatalog":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def with_overrides(
        cls,
        room_overrides: dict[str, dict[str, Any]] | None = None,
        base_path: Path | str = DEFAULT_RULES_PATH,
    ) -> "RoomCatalog":
        with Path(base_path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        if room_overrides:
            for rtype, patch in room_overrides.items():
                data.setdefault("rooms", {}).setdefault(rtype, {}).update(patch)
        return cls(data)

    @staticmethod
    def _normalize_text(text: str) -> str:
        cleaned = text.strip().lower().replace("_", " ")
        return re.sub(r"\s+", " ", cleaned)

    def is_ignored_non_room_token(self, raw_name: str) -> bool:
        return self._normalize_text(raw_name) in self.ignored_non_room_tokens

    def resolve_room_alias(self, raw_name: str) -> tuple[RoomType, str]:
        """Resolve a user or dataset room name using config-driven aliases."""
        norm = self._normalize_text(raw_name)
        stripped = re.sub(r"\s*\d+'\s*[xX×]\s*\d+'?\s*$", "", norm).strip()
        stripped = re.sub(r"\s*\([^)]*\)\s*$", "", stripped).strip()
        stripped = re.sub(r"[-\s]+\d+$", "", stripped).strip()
        singular = (
            stripped[:-1]
            if stripped.endswith("s") and not stripped.endswith(("ots", "dress", "ss"))
            else stripped
        )

        candidates: list[str] = []
        for c in (norm, stripped, singular):
            if c and c not in candidates:
                candidates.append(c)

        for cand in candidates:
            for rule in self.aliases:
                if rule.alias == cand:
                    return rule.room_type, rule.label

        punct_candidates = [re.sub(r"[.\s]+", "", c) for c in candidates]
        for pc in punct_candidates:
            for rule in self.aliases:
                if re.sub(r"[.\s]+", "", rule.alias) == pc:
                    return rule.room_type, rule.label

        raise ValueError(
            f"Unrecognized room name: {raw_name!r}. Allowed room types: "
            "'bedroom', 'porch', 'kitchen', 'living room', 'dining room', 'store', "
            "'toilet', 'pooja', 'ots', 'lobby', 'stairs'."
        )

    def fuzzy_resolve_room_alias(
        self,
        raw_name: str,
        score_cutoff: int | None = None,
    ) -> tuple[RoomType, str, float]:
        """Resolve noisy OCR room text using exact lookup first, then RapidFuzz/difflib."""
        cleaned = self._normalize_text(raw_name)
        cleaned = re.sub(r"[^a-z0-9.\s-]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")
        if not cleaned or len(cleaned) < 2:
            raise ValueError(f"Empty or too-short OCR token: {raw_name!r}")

        try:
            rtype, label = self.resolve_room_alias(cleaned)
            return rtype, label, 100.0
        except ValueError:
            pass

        # Strip harmless trailing room index ("bedroom 1" -> "bedroom"), then block numeric/symbol noise
        cleaned_no_idx = re.sub(r"\s+[1-6]$", "", cleaned).strip()
        if cleaned_no_idx != cleaned and len(re.sub(r"[^a-z]", "", cleaned_no_idx)) >= 4:
            try:
                rtype, label = self.resolve_room_alias(cleaned_no_idx)
                return rtype, label, 96.0
            except ValueError:
                pass
            cleaned = cleaned_no_idx

        base_cutoff = float(score_cutoff if score_cutoff is not None else self.sketch_config.fuzzy_alias_cutoff)
        cutoff = min(base_cutoff, 72.0) if len(cleaned) >= 5 else base_cutoff
        alias_strings = [rule.alias for rule in self.aliases]
        compact_map = {re.sub(r"[.\s]+", "", rule.alias): rule for rule in self.aliases}
        compact_query = re.sub(r"[.\s]+", "", cleaned)
        alpha_only = re.sub(r"[^a-z]", "", cleaned)

        # Reject fuzzy matching on <3 char fragments, generic standalone nouns ("room"), or numeric noise
        if len(compact_query) < 3 or len(alpha_only) < 3 or compact_query in {"room", "rooms"}:
            raise ValueError(f"OCR token {raw_name!r} too short or too ambiguous for fuzzy matching.")

        has_digits = any(c.isdigit() for c in cleaned)
        if has_digits and len(alpha_only) < 5:
            raise ValueError(f"OCR token {raw_name!r} contains numeric noise for short room alias.")

        best_alias: str | None = None
        best_score = 0.0

        try:
            from rapidfuzz import fuzz, process

            def _len_ok(q: str, a: str) -> bool:
                cq, ca = re.sub(r"[.\s]+", "", q), re.sub(r"[.\s]+", "", a)
                if has_digits and len(ca) <= 5:
                    return False
                return min(len(cq), len(ca)) >= 0.6 * max(len(cq), len(ca))

            eligible = [a for a in alias_strings if _len_ok(cleaned, a)]
            if eligible:
                match = process.extractOne(cleaned, eligible, scorer=fuzz.WRatio, score_cutoff=cutoff)
                if match is not None:
                    cand_a, cand_s = str(match[0]), float(match[1])
                    ca_cmp = re.sub(r"[.\s]+", "", cand_a)
                    min_char_ratio = 82.0 if (len(compact_query) <= 4 and len(ca_cmp) >= 6) else (72.0 if len(ca_cmp) <= 4 else 62.0)
                    if fuzz.ratio(compact_query, ca_cmp) >= min_char_ratio:
                        best_alias, best_score = cand_a, cand_s

            eligible_compact = [k for k in compact_map if _len_ok(compact_query, k)]
            if eligible_compact:
                compact_match = process.extractOne(
                    compact_query, eligible_compact, scorer=fuzz.WRatio, score_cutoff=cutoff
                )
                if compact_match is not None and float(compact_match[1]) > best_score:
                    cand_k, cand_s = str(compact_match[0]), float(compact_match[1])
                    min_char_ratio = 82.0 if (len(compact_query) <= 4 and len(cand_k) >= 6) else (72.0 if len(cand_k) <= 4 else 62.0)
                    if fuzz.ratio(compact_query, cand_k) >= min_char_ratio:
                        best_alias = compact_map[cand_k].alias
                        best_score = cand_s
        except ImportError:
            matches = difflib.get_close_matches(cleaned, alias_strings, n=1, cutoff=cutoff / 100.0)
            if matches:
                best_alias = matches[0]
                best_score = difflib.SequenceMatcher(None, cleaned, best_alias).ratio() * 100.0

        if best_alias is not None:
            for rule in self.aliases:
                if rule.alias == best_alias:
                    return rule.room_type, rule.label, best_score

        raise ValueError(f"Could not fuzzy-match OCR token {raw_name!r} (cutoff={cutoff}).")

    def resolve_default_dataset_path(self, explicit_path: Path | str | None = None) -> Path:
        """Resolve dataset path from explicit override or configured default paths."""
        if explicit_path is not None:
            return Path(explicit_path)
        for rel in self.default_dataset_paths:
            p = Path(rel)
            if p.exists():
                return p
        return Path(self.default_dataset_paths[0])

    def door_tag_for_width(self, door_width: int) -> str:
        for rule in self.openings.door_tags:
            if rule.max_width is None or door_width <= rule.max_width:
                return rule.tag
        return "D1"

    def get(self, room_type: RoomType) -> RoomRuleConfig:
        if room_type not in self._rooms:
            raise KeyError(f"RoomType {room_type.value!r} not configured in RoomCatalog.")
        return self._rooms[room_type]

    def category_of(self, room_type: RoomType) -> RoomCategory:
        return self.get(room_type).category

    def rooms_in_category(self, category: RoomCategory) -> list[RoomType]:
        return [rt for rt, cfg in self._rooms.items() if cfg.category == category]

    def ventilation_provider_types(self) -> set[RoomType]:
        return {rt for rt, cfg in self._rooms.items() if cfg.provides_ventilation}

    def preferred_zones_for(self, room_type: RoomType) -> list[ZoneName]:
        return list(self.get(room_type).preferred_zones)


# ==============================================================================
# ZONING
# ==============================================================================

ZoneConfig = ZonesConfig


def evaluate_zone_bounds(
    zone: ZoneName,
    plot_length: int,
    config: ZonesConfig | None = None,
) -> tuple[int, int]:
    """Return inclusive (min_y, max_y) in integer half-inch units for a zone."""
    cfg = config or ZonesConfig()
    band_map = {
        ZoneName.REAR: cfg.rear_band,
        ZoneName.CENTRAL: cfg.central_band,
        ZoneName.FRONT: cfg.front_band,
        ZoneName.PRIVATE: cfg.private_band,
        ZoneName.PUBLIC: cfg.public_band,
        ZoneName.SERVICE: cfg.service_band,
    }
    low_f, high_f = band_map[zone]
    return int(round(low_f * plot_length)), int(round(high_f * plot_length))


# ==============================================================================
# RELATIONSHIPS
# ==============================================================================

def _find_ordered(rooms: list[RoomRequirement], types: list[RoomType]) -> list[RoomRequirement]:
    out: list[RoomRequirement] = []
    for rt in types:
        out.extend(r for r in rooms if r.type == rt)
    return out


def infer_default_relationships(
    spec: PlotSpec,
    catalog: "RoomCatalog | None" = None,
) -> list[RelationshipRule]:
    """Generate config-driven default architectural relationships.

    Explicit relationships on PlotSpec always take precedence and are never overridden.
    """
    active_catalog = catalog or RoomCatalog.from_file()
    tmpl = active_catalog.relationship_templates

    explicit_pairs = {tuple(sorted((r.source, r.target))) for r in spec.relationships}
    walkable_pairs = {
        tuple(sorted((r.source, r.target)))
        for r in spec.relationships
        if r.relationship in WALKABLE_RELATIONSHIPS
    }
    existing_pairs = {
        (tuple(sorted((r.source, r.target))), r.relationship) for r in spec.relationships
    }
    rules: list[RelationshipRule] = list(spec.relationships)

    def _add(src: str, dst: str, rel: RelationshipType, mandatory: bool = True) -> None:
        if src == dst:
            return
        pair = tuple(sorted((src, dst)))
        if pair in explicit_pairs:
            return
        # Never stack two walkable openings (e.g. both OPEN_ARCH and DOOR) on the same room pair
        if rel in WALKABLE_RELATIONSHIPS and pair in walkable_pairs:
            return
        key = (pair, rel)
        if key not in existing_pairs:
            existing_pairs.add(key)
            if rel in WALKABLE_RELATIONSHIPS:
                walkable_pairs.add(pair)
            rules.append(
                RelationshipRule(source=src, target=dst, relationship=rel, mandatory=mandatory)
            )

    rooms = spec.rooms
    if not rooms:
        return rules

    by_id = {r.id: r for r in rooms}
    entrances = _find_ordered(rooms, tmpl.entrance_types)
    receptions = _find_ordered(rooms, tmpl.reception_types)
    hubs = _find_ordered(rooms, tmpl.hub_types)

    primary_labels = {lbl.upper() for lbl in tmpl.primary_hub_labels}
    preferred_hub = next(
        (
            h
            for h in hubs
            if (h.label or "").upper() in primary_labels or h.id.lower().startswith("hall")
        ),
        None,
    )
    primary_entrance = entrances[0] if entrances else None
    primary_reception = receptions[0] if receptions else None
    primary_hub = preferred_hub or (hubs[0] if hubs else None)
    spine_anchor = primary_hub or primary_reception or primary_entrance or rooms[0]

    # 1. Main circulation spine: Entrance -> Reception -> Primary Hub (Hall)
    if primary_entrance and primary_reception:
        _add(primary_entrance.id, primary_reception.id, RelationshipType.DOOR_CONNECTION, mandatory=True)
    if primary_reception and primary_hub:
        _add(primary_reception.id, primary_hub.id, RelationshipType.OPEN_ARCH_CONNECTION, mandatory=True)
    elif primary_entrance and primary_hub:
        _add(primary_entrance.id, primary_hub.id, RelationshipType.DOOR_CONNECTION, mandatory=True)

    # 2. Secondary entrances, receptions, and hubs stay connected to the primary hub/spine
    connected_spine: set[str] = {
        rid
        for rid in (
            primary_entrance.id if primary_entrance else None,
            primary_reception.id if primary_reception else None,
            primary_hub.id if primary_hub else None,
        )
        if rid
    }
    if primary_entrance:
        for extra_ent in entrances[1:]:
            anchor = primary_hub if primary_hub is not None else primary_entrance
            _add(anchor.id, extra_ent.id, RelationshipType.OPEN_ARCH_CONNECTION, mandatory=True)
            connected_spine.add(extra_ent.id)

    for extra_rec in receptions[1:]:
        anchor = primary_hub or primary_reception
        if anchor:
            _add(anchor.id, extra_rec.id, RelationshipType.OPEN_ARCH_CONNECTION, mandatory=True)
            connected_spine.add(extra_rec.id)

    lobby_door_hubs = set(tmpl.lobby_door_hub_types)
    has_lobby_hub = primary_hub is not None and primary_hub.type == RoomType.LOBBY
    if primary_hub:
        for extra_hub in hubs:
            if extra_hub.id != primary_hub.id:
                hub_rel = RelationshipType.OPEN_ARCH_CONNECTION
                if primary_hub.type == RoomType.LOBBY and extra_hub.type in lobby_door_hubs:
                    hub_rel = RelationshipType.DOOR_CONNECTION
                _add(primary_hub.id, extra_hub.id, hub_rel, mandatory=True)
                connected_spine.add(extra_hub.id)

    # Prefer primary_hub (e.g. Hall) ahead of secondary hubs when resolving parent_priority
    ordered_candidates = (
        [primary_hub] + [r for r in rooms if r.id != primary_hub.id]
        if primary_hub is not None
        else rooms
    )

    # 3. Config-driven attachment rules for functional/leaf spaces
    type_seen_count: dict[RoomType, int] = {}
    used_parents_by_child_type: dict[RoomType, list[str]] = {}
    used_partners_by_child_type: dict[RoomType, list[str]] = {}

    open_arch_child_parent_pairs = set(tmpl.open_arch_child_parent_pairs)

    for req in rooms:
        if req.id in connected_spine:
            continue

        cfg = active_catalog.get(req.type)
        att_rule = tmpl.attachments.get(req.type)
        occ_idx = type_seen_count.get(req.type, 0)
        type_seen_count[req.type] = occ_idx + 1

        partner_type = tmpl.wall_partner_rules.get(req.type)
        partners = (
            [r for r in ordered_candidates if r.type == partner_type and r.id != req.id]
            if partner_type is not None
            else []
        )

        parent: RoomRequirement | None = None
        if req.attached_to and req.attached_to in by_id and req.attached_to != req.id:
            parent = by_id[req.attached_to]
        elif occ_idx >= 1 and partners:
            # Spread 2nd+ toilets/rooms into distinct bedrooms/partner rooms rather than crowding Lobby
            used_p = used_partners_by_child_type.get(req.type, [])
            parent = next((p for p in partners if p.id not in used_p), None)
            if parent is None:
                parent = partners[occ_idx % len(partners)]
            used_partners_by_child_type.setdefault(req.type, []).append(parent.id)
        elif att_rule:
            all_cands: list[RoomRequirement] = []
            for ptype in att_rule.parent_priority:
                for cand in ordered_candidates:
                    if cand.type == ptype and cand.id != req.id and cand not in all_cands:
                        all_cands.append(cand)
            if occ_idx >= 1 and req.type in tmpl.non_adjacent_same_types and len(all_cands) > 1:
                used_parents = used_parents_by_child_type.get(req.type, [])
                parent = next((c for c in all_cands if c.id not in used_parents), None)
                if parent is None:
                    parent = all_cands[occ_idx % len(all_cands)]
            elif all_cands:
                parent = all_cands[0]

        if parent is None and cfg.requires_access and req.id != spine_anchor.id:
            if req.type == RoomType.PUJA and spine_anchor.type in {RoomType.BEDROOM, RoomType.TOILET}:
                parent = next(
                    (c for c in ordered_candidates if c.type in {RoomType.DINING_ROOM, RoomType.LOBBY, RoomType.LIVING_ROOM, RoomType.KITCHEN}),
                    None,
                )
            else:
                parent = spine_anchor

        if parent is not None:
            used_parents_by_child_type.setdefault(req.type, []).append(parent.id)
            rel_type = att_rule.relationship if att_rule else RelationshipType.DOOR_CONNECTION
            is_mand = att_rule.mandatory if att_rule else True
            if parent.type == RoomType.LOBBY and req.type in lobby_door_hubs:
                rel_type = RelationshipType.DOOR_CONNECTION
            elif (req.type, parent.type) in open_arch_child_parent_pairs and not has_lobby_hub:
                rel_type = RelationshipType.OPEN_ARCH_CONNECTION
            _add(parent.id, req.id, rel_type, mandatory=is_mand)

            # Option A: common 1st toilet opens to Lobby/Hall while preferring to share a wall with a bedroom
            if partners and parent.type != partner_type:
                used_p = used_partners_by_child_type.get(req.type, [])
                partner = next((p for p in partners if p.id not in used_p), partners[0])
                used_partners_by_child_type.setdefault(req.type, []).append(partner.id)
                _add(partner.id, req.id, RelationshipType.ADJACENCY, mandatory=False)

    # 4. Configured optional ventilation pairs (e.g. Toilet/Bath <-> O.T.S.)
    for src_type, dst_type in tmpl.ventilation_pairs:
        src_rooms = [r for r in rooms if r.type == src_type]
        dst_rooms = [r for r in rooms if r.type == dst_type]
        if src_rooms and dst_rooms:
            _add(src_rooms[0].id, dst_rooms[0].id, RelationshipType.VENTILATION_CONNECTION, mandatory=False)

    return rules


def infer_sketch_relationships(
    spec: SketchPlotSpec,
    catalog: "RoomCatalog | None" = None,
) -> list[RelationshipRule]:
    """Infer walkable doors, open arches, and OTS vents strictly from sketch touching pairs."""
    active_catalog = catalog or RoomCatalog.from_file()
    tmpl = active_catalog.relationship_templates
    rules: list[RelationshipRule] = list(spec.relationships)
    if not spec.rooms:
        return rules

    by_id = {r.id: r for r in spec.rooms}
    walkable_pairs: set[tuple[str, str]] = {
        tuple(sorted((r.source, r.target)))
        for r in rules
        if r.relationship in WALKABLE_RELATIONSHIPS
    }
    existing_keys = {(tuple(sorted((r.source, r.target))), r.relationship) for r in rules}

    def _add(src: str, dst: str, rel: RelationshipType, mandatory: bool = True) -> None:
        if src == dst:
            return
        pair = tuple(sorted((src, dst)))
        if rel in WALKABLE_RELATIONSHIPS and pair in walkable_pairs:
            return
        key = (pair, rel)
        if key not in existing_keys:
            existing_keys.add(key)
            if rel in WALKABLE_RELATIONSHIPS:
                walkable_pairs.add(pair)
            rules.append(RelationshipRule(source=src, target=dst, relationship=rel, mandatory=mandatory))

    # Build adjacency map from touching pairs (excluding non-walkable OTS for circulation routing)
    adj: dict[str, list[tuple[str, float]]] = {r.id: [] for r in spec.rooms}
    for tp in spec.touching_pairs:
        if tp.room_a in by_id and tp.room_b in by_id:
            adj[tp.room_a].append((tp.room_b, tp.contact_ratio))
            adj[tp.room_b].append((tp.room_a, tp.contact_ratio))

    # Identify entrance anchor: Porch -> Lobby -> Living Room -> first room
    entry_priority = list(tmpl.entrance_types) + list(tmpl.reception_types) + list(tmpl.hub_types)
    entrance: RoomRequirement | None = None
    for rt in entry_priority:
        entrance = next((r for r in spec.rooms if r.type == rt), None)
        if entrance is not None:
            break
    if entrance is None:
        entrance = spec.rooms[0]

    # Parent preference ranking for routing circulation cleanly (avoid routing via toilets/stores/OTS)
    def _parent_rank(req: RoomRequirement) -> int:
        if req.type == RoomType.LOBBY:
            return 0
        if req.type in {RoomType.LIVING_ROOM, RoomType.DINING_ROOM}:
            return 1
        if req.type == RoomType.PORCH:
            return 2
        if req.type == RoomType.BEDROOM:
            return 3
        if req.type == RoomType.KITCHEN:
            return 4
        if req.type in {RoomType.STAIRCASE, RoomType.STORE, RoomType.PUJA}:
            return 5
        if req.type == RoomType.TOILET:
            return 6
        return 9

    def _edge_rel(parent: RoomRequirement, child: RoomRequirement) -> RelationshipType:
        pair_types = {parent.type, child.type}
        if RoomType.STAIRCASE in pair_types and (
            pair_types & {RoomType.LOBBY, RoomType.LIVING_ROOM, RoomType.DINING_ROOM, RoomType.PORCH}
        ):
            return RelationshipType.OPEN_ARCH_CONNECTION
        if RoomType.DINING_ROOM in pair_types and (
            pair_types & {RoomType.LOBBY, RoomType.LIVING_ROOM, RoomType.PORCH}
        ):
            return RelationshipType.OPEN_ARCH_CONNECTION
        return RelationshipType.DOOR_CONNECTION

    # Q1 Option A: ensure LOBBY hubs can claim near-touching BEDROOMs (<= 0.045 corner gap)
    # so BEDROOM connects directly to LOBBY instead of routing through DINING_ROOM/KITCHEN.
    hints_map = spec.room_hints
    lobby_ids = [r.id for r in spec.rooms if r.type == RoomType.LOBBY]
    for lid in lobby_ids:
        lh = hints_map.get(lid)
        if lh is None:
            continue
        for req in spec.rooms:
            if req.type != RoomType.BEDROOM:
                continue
            bh = hints_map.get(req.id)
            if bh is None or any(nid == req.id for nid, _ in adj[lid]):
                continue
            h_gap = max(lh.norm_x1, bh.norm_x1) - min(lh.norm_x2, bh.norm_x2)
            v_gap = max(lh.norm_y1, bh.norm_y1) - min(lh.norm_y2, bh.norm_y2)
            if (h_gap <= 0.03 and v_gap <= 0.045) or (v_gap <= 0.03 and h_gap <= 0.045):
                adj[lid].append((req.id, 0.35))
                adj[req.id].append((lid, 0.35))

    # Best-parent BFS over touching rooms (hubs expand before bedrooms/service rooms)
    visited: set[str] = {entrance.id}
    queue: deque[str] = deque([entrance.id])
    # Process hubs first by sorting neighbors by child importance & parent priority
    while queue:
        # Pick highest-priority parent currently in queue so hubs claim their neighbors first
        best_idx = min(range(len(queue)), key=lambda i: _parent_rank(by_id[queue[i]]))
        curr_id = queue[best_idx]
        del queue[best_idx]
        curr = by_id[curr_id]
        if active_catalog.get(curr.type).is_open_to_sky:
            continue

        has_hub_neighbor = curr.type == RoomType.PORCH and any(
            by_id[nid].type in {RoomType.LOBBY, RoomType.LIVING_ROOM, RoomType.DINING_ROOM}
            for nid, _ in adj.get(curr_id, [])
        )
        neighbors = sorted(
            adj.get(curr_id, []),
            key=lambda item: (-item[1], _parent_rank(by_id[item[0]])),
        )
        for nbr_id, _ratio in neighbors:
            if nbr_id in visited:
                continue
            nbr = by_id[nbr_id]
            nbr_cfg = active_catalog.get(nbr.type)
            if nbr_cfg.is_open_to_sky:
                continue
            if has_hub_neighbor and nbr.type in {
                RoomType.KITCHEN,
                RoomType.TOILET,
                RoomType.BEDROOM,
                RoomType.STORE,
                RoomType.PUJA,
            }:
                continue
            if nbr_cfg.requires_access:
                _add(curr_id, nbr_id, _edge_rel(curr, nbr), mandatory=True)
                visited.add(nbr_id)
                queue.append(nbr_id)

    # Fallback: if any accessible room wasn't reached (e.g., thin wall missed contact), attach to closest hub/room
    hints = spec.room_hints
    for req in spec.rooms:
        cfg = active_catalog.get(req.type)
        if not cfg.requires_access or req.id in visited:
            continue
        candidates = [by_id[vid] for vid in visited if not active_catalog.get(by_id[vid].type).is_open_to_sky]
        if not candidates:
            continue

        def _dist_score(cand: RoomRequirement) -> tuple[int, float]:
            ha = hints.get(req.id)
            hb = hints.get(cand.id)
            if ha and hb:
                cax, cay = (ha.norm_x1 + ha.norm_x2) / 2.0, (ha.norm_y1 + ha.norm_y2) / 2.0
                cbx, cby = (hb.norm_x1 + hb.norm_x2) / 2.0, (hb.norm_y1 + hb.norm_y2) / 2.0
                dist = abs(cax - cbx) + abs(cay - cby)
            else:
                dist = 1.0
            return (_parent_rank(cand), dist)

        best_parent = min(candidates, key=_dist_score)
        _add(best_parent.id, req.id, _edge_rel(best_parent, req), mandatory=True)
        visited.add(req.id)

    # Connect touching O.T.S. shafts for ventilation (non-mandatory)
    for tp in spec.touching_pairs:
        if tp.room_a not in by_id or tp.room_b not in by_id:
            continue
        ra, rb = by_id[tp.room_a], by_id[tp.room_b]
        ca, cb = active_catalog.get(ra.type), active_catalog.get(rb.type)
        if ca.is_open_to_sky and (cb.requires_ventilation or cb.requires_natural_light):
            _add(rb.id, ra.id, RelationshipType.VENTILATION_CONNECTION, mandatory=False)
        elif cb.is_open_to_sky and (ca.requires_ventilation or ca.requires_natural_light):
            _add(ra.id, rb.id, RelationshipType.VENTILATION_CONNECTION, mandatory=False)

    return rules


# ==============================================================================
# ARCHITECTURAL RULES ENGINE
# ==============================================================================

class ArchitecturalRulesEngine:
    """Evaluates room dimensions, zoning, relationships, and ventilation rules."""

    def __init__(
        self,
        catalog: RoomCatalog | None = None,
        zone_config: ZonesConfig | None = None,
    ) -> None:
        self.catalog = catalog or RoomCatalog.from_file()
        self.zone_config = zone_config or self.catalog.zones

    def effective_room_bounds(self, req: RoomRequirement) -> tuple[int, int, RoomRuleConfig]:
        """Return (min_width, min_length, rule_config) for a RoomRequirement."""
        cfg = self.catalog.get(req.type)
        min_w = req.min_width if req.min_width is not None else cfg.minimum_width
        min_l = req.min_length if req.min_length is not None else cfg.minimum_length
        return min_w, min_l, cfg

    def effective_width_plot_cap(
        self,
        cfg: RoomRuleConfig,
        plot_width: int,
        ext_t: int,
        min_w: int,
        min_l: int,
        room_count: int,
    ) -> int | None:
        """Return snapped max horizontal width for `cfg` on wide plots, or None."""
        scfg = self.catalog.solver_config
        if cfg.max_width_plot_ratio is None or room_count < 4:
            return None
        if plot_width < scfg.full_width_split_min_plot_width:
            return None
        inner_w = max(1, plot_width - 2 * ext_t)
        snap = max(1, scfg.snap_units)
        raw = int((inner_w * cfg.max_width_plot_ratio) // snap) * snap
        cap = max(min_w, min_l, raw)
        return cap if cap < inner_w else None

    def resolved_relationships(self, spec: PlotSpec) -> list[RelationshipRule]:
        """Return explicit + inferred architectural relationship rules."""
        if isinstance(spec, SketchPlotSpec):
            return infer_sketch_relationships(spec, catalog=self.catalog)
        return infer_default_relationships(spec, catalog=self.catalog)

    def effective_zones(self, req: RoomRequirement) -> tuple[list[ZoneName], list[ZoneName]]:
        """Return (mandatory_zones, preferred_zones) combining room overrides & catalog."""
        cfg = self.catalog.get(req.type)
        mandatory = list(req.mandatory_zones or cfg.mandatory_zones)
        preferred = list(req.preferred_zones or cfg.preferred_zones)
        return mandatory, preferred

    def validate_input_spec(self, spec: PlotSpec) -> ValidationReport:
        """Check plot feasibility, required building components, and target room minimums."""
        report = ValidationReport()

        if not spec.rooms:
            report.add_error(
                "EMPTY_ROOMS",
                "Please enter at least one room (for example: '2 bedrooms, kitchen, lobby, toilet, porch').",
            )
            return report

        if not spec.open_sides:
            report.add_error(
                "NO_OPEN_SIDES",
                "At least one exterior plot side must be open to air/road (for example: check 'Front' for a road-facing row house).",
            )

        tmpl = self.catalog.relationship_templates
        circulation_types = set(tmpl.hub_types) | set(tmpl.reception_types) | set(tmpl.entrance_types)
        types_present = {r.type for r in spec.rooms}
        if circulation_types and not (types_present & circulation_types):
            report.add_warning(
                "NO_CIRCULATION_HUB",
                "No central Lobby, Hall, or Porch was included, so rooms connect directly through one another "
                "(for example: adding 'lobby' gives bedrooms and kitchen a shared hallway).",
            )

        is_sketch = isinstance(spec, SketchPlotSpec) and spec.sketch_faithful
        sketch_floor = self.catalog.sketch_config.sketch_min_room_floor_units
        total_min_area = 0
        for req in spec.rooms:
            min_w, min_l, _ = self.effective_room_bounds(req)
            eff_w = min(min_w, sketch_floor) if is_sketch else min_w
            eff_l = min(min_l, sketch_floor) if is_sketch else min_l
            if req.target_width is not None and req.target_length is not None:
                fits_direct = req.target_width >= eff_w and req.target_length >= eff_l
                fits_rotated = req.target_width >= eff_l and req.target_length >= eff_w
                if not (fits_direct or fits_rotated):
                    report.add_error(
                        "BELOW_MIN_DIMENSIONS",
                        f"Room '{req.id}' size ({format_imperial(req.target_width)} × "
                        f"{format_imperial(req.target_length)}) is too small to be usable — minimum is "
                        f"{format_imperial(eff_w)} × {format_imperial(eff_l)} "
                        f"(for example: set '{req.id}' to at least {format_imperial(eff_w)} × {format_imperial(eff_l)}).",
                        [req.id],
                    )
                if req.target_width > spec.width or req.target_length > spec.length:
                    report.add_error(
                        "EXCEEDS_PLOT_DIM",
                        f"Room '{req.id}' size ({format_imperial(req.target_width)} × "
                        f"{format_imperial(req.target_length)}) is larger than the entire "
                        f"{format_imperial(spec.width, compact=True)} × {format_imperial(spec.length, compact=True)} plot "
                        "(for example: shrink that room or use a wider/deeper plot).",
                        [req.id],
                    )
                total_min_area += req.target_width * req.target_length
            else:
                total_min_area += eff_w * eff_l

        plot_area = spec.width * spec.length
        if spec.plot_polygon and len(spec.plot_polygon) >= 3:
            poly = Polygon(spec.plot_polygon)
            if poly.is_valid and poly.area > 0:
                plot_area = int(round(poly.area))
        if total_min_area > plot_area:
            report.add_error(
                "AREA_EXCEEDS_PLOT",
                f"Combined room areas ({round(units_to_sqft(total_min_area, 1), 1)} sq.ft) cannot fit inside the "
                f"{round(units_to_sqft(plot_area, 1), 1)} sq.ft plot because walls also take space "
                "(for example: remove one room or increase plot size).",
            )

        room_ids = {r.id for r in spec.rooms}
        for rel in spec.relationships:
            if rel.source not in room_ids or rel.target not in room_ids:
                report.add_error(
                    "UNKNOWN_REL_ROOM",
                    f"Connection '{rel.source} → {rel.target}' refers to a room not in the room list "
                    "(for example: verify spelling like 'bedroom_1').",
                )

        return report

    def validate_solved_layout(
        self,
        spec: PlotSpec,
        layout: SolvedLayout,
    ) -> ValidationReport:
        """Validate a solved layout against all architectural rules (mandatory vs preferred)."""
        report = ValidationReport()
        room_map: dict[str, SolvedRoom] = {r.id: r for r in layout.rooms}
        req_map: dict[str, RoomRequirement] = {r.id: r for r in spec.rooms}
        solver_cfg = self.catalog.solver_config

        # 1. Missing required rooms
        for req in spec.rooms:
            if req.id not in room_map:
                report.add_error(
                    "MISSING_ROOM",
                    f"Requested room '{req.id}' is missing from the solved layout.",
                    [req.id],
                )

        cutout_rects = [
            (ex1, ey1, ex2, ey2)
            for ex1, ey1, ex2, ey2 in (layout.exclusion_rects or [])
            if ex2 > ex1 and ey2 > ey1
        ]
        plot_poly_shape: Polygon | None = None
        if layout.plot_polygon and len(layout.plot_polygon) >= 3:
            cand_poly = Polygon(layout.plot_polygon)
            if cand_poly.is_valid and cand_poly.area > 0:
                plot_poly_shape = cand_poly
        from shapely.geometry import box as _sbox

        # 2. Plot boundaries & minimum/requested dimensions
        for room in layout.rooms:
            if room.polygon and len(room.polygon) >= 3:
                rpoly = Polygon(room.polygon)
                if plot_poly_shape is not None and not plot_poly_shape.buffer(0.5).covers(rpoly):
                    report.add_error(
                        "OUT_OF_PLOT_BOUNDS",
                        f"Room '{room.id}' steps outside the irregular plot polygon.",
                        [room.id],
                    )
            elif room.x < 0 or room.y < 0 or room.x2 > layout.plot_width or room.y2 > layout.plot_length:
                report.add_error(
                    "OUT_OF_PLOT_BOUNDS",
                    f"Room '{room.id}' extends outside the {format_imperial(layout.plot_width, compact=True)} × "
                    f"{format_imperial(layout.plot_length, compact=True)} plot boundary "
                    "(for example: reduce its width/length or enable flex).",
                    [room.id],
                )
            elif plot_poly_shape is not None or cutout_rects:
                for rc in room.all_rects:
                    if plot_poly_shape is not None:
                        rbox = _sbox(rc.x, rc.y, rc.x2, rc.y2)
                        if not plot_poly_shape.buffer(1e-3).covers(rbox):
                            report.add_error(
                                "OUT_OF_PLOT_BOUNDS",
                                f"Room '{room.id}' steps outside the irregular plot polygon.",
                                [room.id],
                            )
                            break
                    for ex1, ey1, ex2, ey2 in cutout_rects:
                        if rc.x < ex2 and rc.x2 > ex1 and rc.y < ey2 and rc.y2 > ey1:
                            report.add_error(
                                "CUTOUT_OVERLAP",
                                f"Room '{room.id}' overlaps an exterior cutout notch.",
                                [room.id],
                            )
                            break
            req = req_map.get(room.id)
            if req:
                min_w, min_l, _ = self.effective_room_bounds(req)
                fits_direct = room.width >= min_w and room.length >= min_l
                fits_rotated = room.width >= min_l and room.length >= min_w
                if not (fits_direct or fits_rotated):
                    if isinstance(spec, SketchPlotSpec) and spec.sketch_faithful:
                        floor_u = self.catalog.sketch_config.sketch_min_room_floor_units
                        is_poly_clipped = room.polygon is not None and len(room.polygon) >= 3
                        if (room.width >= floor_u and room.length >= floor_u) or is_poly_clipped:
                            report.add_warning(
                                "SKETCH_COMPACT_ROOM",
                                f"Room '{room.id}' solved to {format_imperial(room.width)} × "
                                f"{format_imperial(room.length)} to stay faithful to the sketch "
                                f"(catalog minimum is {format_imperial(min_w)} × {format_imperial(min_l)}).",
                                [room.id],
                            )
                        else:
                            report.add_error(
                                "SOLVED_BELOW_MIN",
                                f"Room '{room.id}' solved to {format_imperial(room.width)} × "
                                f"{format_imperial(room.length)}, below minimum {format_imperial(floor_u)} × {format_imperial(floor_u)}.",
                                [room.id],
                            )
                    else:
                        report.add_error(
                            "SOLVED_BELOW_MIN",
                            f"Room '{room.id}' solved to {format_imperial(room.width)} × "
                            f"{format_imperial(room.length)}, which is smaller than its minimum usable size "
                            f"{format_imperial(min_w)} × {format_imperial(min_l)} "
                            "(for example: remove a room or try a larger plot).",
                            [room.id],
                        )
                if not req.allow_dimension_flex:
                    if req.target_width is not None and req.target_length is not None:
                        allowed_pairs = {(req.target_width, req.target_length)}
                        if req.allow_rotation:
                            allowed_pairs.add((req.target_length, req.target_width))
                        if (room.width, room.length) not in allowed_pairs:
                            report.add_error(
                                "DIMENSION_MODIFIED",
                                f"Room '{room.id}' changed from requested {format_imperial(req.target_width)} × "
                                f"{format_imperial(req.target_length)} to {format_imperial(room.width)} × "
                                f"{format_imperial(room.length)} without flex enabled (for example: pass --flex to allow fitting).",
                                [room.id],
                            )
                    else:
                        if req.target_width is not None and room.width != req.target_width:
                            report.add_error(
                                "DIMENSION_MODIFIED",
                                f"Room '{room.id}' width changed from requested {format_imperial(req.target_width)} "
                                f"to {format_imperial(room.width)} without flex enabled.",
                                [room.id],
                            )
                        if req.target_length is not None and room.length != req.target_length:
                            report.add_error(
                                "DIMENSION_MODIFIED",
                                f"Room '{room.id}' length changed from requested {format_imperial(req.target_length)} "
                                f"to {format_imperial(room.length)} without flex enabled.",
                                [room.id],
                            )

                mandatory_zones, preferred_zones = self.effective_zones(req)
                axis_pos, axis_len = _zone_axis_pos_and_len(room, layout)
                for z in mandatory_zones:
                    z_min, z_max = evaluate_zone_bounds(z, axis_len, self.zone_config)
                    if not (z_min <= axis_pos <= z_max):
                        report.add_error(
                            "MANDATORY_ZONE_VIOLATION",
                            f"Room '{room.id}' could not stay in the required {z.value} part of the plot "
                            "(for example: a porch must stay at the front entrance).",
                            [room.id],
                        )
                if preferred_zones and not (isinstance(spec, SketchPlotSpec) and spec.sketch_faithful):
                    in_any_pref = any(
                        evaluate_zone_bounds(z, axis_len, self.zone_config)[0]
                        <= axis_pos
                        <= evaluate_zone_bounds(z, axis_len, self.zone_config)[1]
                        for z in preferred_zones
                    )
                    if not in_any_pref:
                        pref_str = "/".join(z.value for z in preferred_zones)
                        report.add_warning(
                            "PREFERRED_ZONE_MISS",
                            f"Room '{room.id}' was shifted outside its typical {pref_str} zone so all doors and rooms could fit "
                            "(for example: moving a store or toilet toward the side/front to avoid blocking hallway doors).",
                            [room.id],
                        )

        # 3. Pairwise overlap check
        rooms_list = layout.rooms
        for i in range(len(rooms_list)):
            a = rooms_list[i]
            for j in range(i + 1, len(rooms_list)):
                b = rooms_list[j]
                if (a.polygon and len(a.polygon) >= 3) or (b.polygon and len(b.polygon) >= 3):
                    pa = Polygon(a.polygon) if (a.polygon and len(a.polygon) >= 3) else _sbox(a.x, a.y, a.x2, a.y2)
                    pb = Polygon(b.polygon) if (b.polygon and len(b.polygon) >= 3) else _sbox(b.x, b.y, b.x2, b.y2)
                    overlaps = pa.intersection(pb).area > 1e-2
                else:
                    overlaps = a.x < b.x2 and a.x2 > b.x and a.y < b.y2 and a.y2 > b.y
                if overlaps:
                    report.add_error(
                        "ROOM_OVERLAP",
                        f"Rooms '{a.id}' and '{b.id}' overlap each other instead of sitting side-by-side with a wall.",
                        [a.id, b.id],
                    )

        # 4. Relationship physical contact check
        min_door_overlap = self.catalog.service_door_width
        min_adj_overlap = solver_cfg.min_adjacency_overlap_units
        for rel in layout.relationships:
            if rel.source not in room_map or rel.target not in room_map:
                continue
            ra = room_map[rel.source]
            rb = room_map[rel.target]
            shared_len = _shared_wall_span(ra, rb, layout.internal_wall_thickness)
            req_span = (
                rel.min_opening_width
                if rel.min_opening_width is not None
                else (
                    min_door_overlap
                    if rel.relationship in {RelationshipType.DOOR_CONNECTION, RelationshipType.OPEN_ARCH_CONNECTION}
                    else min_adj_overlap
                )
            )
            if shared_len < req_span:
                if rel.relationship == RelationshipType.VENTILATION_CONNECTION:
                    msg = (
                        f"'{ra.id}' could not share a {format_imperial(req_span)}+ vent wall with '{rb.id}' "
                        f"(shared wall: {format_imperial(shared_len)}), so '{ra.id}' ventilates elsewhere instead "
                        "(for example: move toilet near an open exterior side or enlarge the O.T.S.)."
                    )
                elif rel.relationship in {RelationshipType.DOOR_CONNECTION, RelationshipType.OPEN_ARCH_CONNECTION}:
                    msg = (
                        f"Walkway between '{ra.id}' and '{rb.id}' needs at least {format_imperial(req_span)} of shared wall "
                        f"to fit a door/arch, but only {format_imperial(shared_len)} overlaps "
                        "(for example: give those rooms more shared wall length)."
                    )
                else:
                    msg = (
                        f"'{ra.id}' and '{rb.id}' prefer at least {format_imperial(req_span)} of shared adjacency "
                        f"(currently {format_imperial(shared_len)})."
                    )
                if rel.mandatory:
                    report.add_error("RELATIONSHIP_UNSATISFIED", msg, [ra.id, rb.id])
                else:
                    report.add_warning("PREFERRED_REL_UNSATISFIED", msg, [ra.id, rb.id])

        # 5. Ventilation & natural light check strictly on open_sides or O.T.S./open provider
        min_vent_span = solver_cfg.min_ventilation_overlap_units
        vent_providers = [
            r for r in layout.rooms if self.catalog.get(r.type).provides_ventilation
        ]
        open_str = ", ".join(s.value.title() for s in layout.open_sides) or "none"
        for room in layout.rooms:
            cfg = self.catalog.get(room.type)
            if not (cfg.requires_natural_light or cfg.requires_ventilation):
                continue
            touches_open_ext = _touches_open_exterior(
                room,
                layout.plot_width,
                layout.plot_length,
                layout.external_wall_thickness,
                layout.open_sides,
                front_edge=layout.front_edge,
                exclusion_rects=layout.exclusion_rects,
                plot_polygon=layout.plot_polygon,
            )
            touches_open_space = any(
                _shared_wall_span(room, vp, layout.internal_wall_thickness) >= min_vent_span
                for vp in vent_providers
                if vp.id != room.id
            )
            if not (touches_open_ext or touches_open_space):
                msg = (
                    f"'{room.id}' has no window/exterior vent because only [{open_str}] is open and '{room.id}' "
                    "is surrounded by interior rooms or closed neighbor walls "
                    "(for example: check Rear/Left/Right if open on your plot, or keep fewer rooms along the Front/O.T.S.)."
                )
                if self.catalog.openings.enforce_window_constraints:
                    report.add_error("VENTILATION_MISSING", msg, [room.id])
                else:
                    report.add_warning("VENTILATION_MISSING", msg, [room.id])

        # 6. Warn if tight/impossible plot forced same-type or paired restricted rooms to share a wall
        non_adj_types = set(self.catalog.relationship_templates.non_adjacent_same_types)
        non_adj_pairs = {
            (a, b) for a, b in self.catalog.relationship_templates.non_adjacent_pairs
        } | {
            (b, a) for a, b in self.catalog.relationship_templates.non_adjacent_pairs
        }
        for i in range(len(rooms_list)):
            ra = rooms_list[i]
            for j in range(i + 1, len(rooms_list)):
                rb = rooms_list[j]
                is_same = rb.type == ra.type and ra.type in non_adj_types
                is_pair = (ra.type, rb.type) in non_adj_pairs
                if not is_same and not is_pair:
                    continue
                span = _shared_wall_span(ra, rb, layout.internal_wall_thickness)
                if span > 0:
                    code = "SAME_TYPE_SHARED_WALL" if is_same else "NON_ADJACENT_PAIR_SHARED_WALL"
                    report.add_warning(
                        code,
                        f"'{ra.id}' and '{rb.id}' share a {format_imperial(span)} wall because the plot was too tight "
                        f"to place them in separate areas (for example: use a slightly larger plot or add another room between them).",
                        [ra.id, rb.id],
                    )

        return report


def _shared_wall_span(a: SolvedRoom, b: SolvedRoom, wall_t: int) -> int:
    """Return total shared parallel overlap length across component rectangles (gap 0 or wall_t)."""
    allowed_gaps = {0, wall_t}
    total = 0
    for ra in a.all_rects:
        for rb in b.all_rects:
            if abs(rb.x - ra.x2) in allowed_gaps or abs(ra.x - rb.x2) in allowed_gaps:
                overlap_y = min(ra.y2, rb.y2) - max(ra.y, rb.y)
                if overlap_y > 0:
                    total += overlap_y
            if abs(rb.y - ra.y2) in allowed_gaps or abs(ra.y - rb.y2) in allowed_gaps:
                overlap_x = min(ra.x2, rb.x2) - max(ra.x, rb.x)
                if overlap_x > 0:
                    total += overlap_x
    return total


def plot_side_to_canvas_edge(
    side: PlotSide,
    front_edge: Literal["top", "bottom", "left", "right"] = "bottom",
) -> Literal["top", "bottom", "left", "right"]:
    """Map an architectural PlotSide (relative to FRONT) to its canvas edge."""
    mapping: dict[str, dict[PlotSide, Literal["top", "bottom", "left", "right"]]] = {
        "bottom": {PlotSide.FRONT: "bottom", PlotSide.REAR: "top", PlotSide.LEFT: "left", PlotSide.RIGHT: "right"},
        "top": {PlotSide.FRONT: "top", PlotSide.REAR: "bottom", PlotSide.LEFT: "right", PlotSide.RIGHT: "left"},
        "left": {PlotSide.FRONT: "left", PlotSide.REAR: "right", PlotSide.LEFT: "bottom", PlotSide.RIGHT: "top"},
        "right": {PlotSide.FRONT: "right", PlotSide.REAR: "left", PlotSide.LEFT: "top", PlotSide.RIGHT: "bottom"},
    }
    return mapping.get(front_edge, mapping["bottom"])[side]


def _zone_axis_pos_and_len(
    room: SolvedRoom,
    layout: SolvedLayout,
) -> tuple[int, int]:
    """Return room center position along the REAR->FRONT axis and total axis length."""
    cx = (room.x + room.x2) // 2
    cy = (room.y + room.y2) // 2
    if layout.front_edge == "bottom":
        return cy, layout.plot_length
    if layout.front_edge == "top":
        return layout.plot_length - cy, layout.plot_length
    if layout.front_edge == "left":
        return layout.plot_width - cx, layout.plot_width
    return cx, layout.plot_width


def _touches_open_exterior(
    room: SolvedRoom,
    plot_w: int,
    plot_l: int,
    ext_t: int,
    open_sides: list[PlotSide],
    front_edge: Literal["top", "bottom", "left", "right"] = "bottom",
    exclusion_rects: list[tuple[int, int, int, int]] | None = None,
    plot_polygon: list[tuple[int, int]] | None = None,
) -> bool:
    """True if any component rect or clipped polygon edge faces an open exterior edge or open cutout."""
    tol = {0, ext_t}
    open_canvas_edges = {plot_side_to_canvas_edge(s, front_edge) for s in open_sides}
    open_cutouts: list[tuple[int, int, int, int]] = []
    for ex1, ey1, ex2, ey2 in (exclusion_rects or []):
        if ex2 <= ex1 or ey2 <= ey1:
            continue
        touches_open = (
            ("left" in open_canvas_edges and ex1 in tol)
            or ("right" in open_canvas_edges and (plot_w - ex2) in tol)
            or ("top" in open_canvas_edges and ey1 in tol)
            or ("bottom" in open_canvas_edges and (plot_l - ey2) in tol)
        )
        if touches_open or not open_canvas_edges:
            open_cutouts.append((ex1, ey1, ex2, ey2))

    if room.polygon and len(room.polygon) >= 3 and plot_polygon and len(plot_polygon) >= 3:
        import math
        from shapely.geometry import LineString
        from shapely.geometry.polygon import orient

        pp = orient(Polygon(plot_polygon), 1.0)
        p_coords = list(pp.exterior.coords)
        rp = orient(Polygon(room.polygon), 1.0)
        r_coords = list(rp.exterior.coords)
        dir_vecs = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "top": (0.0, -1.0), "bottom": (0.0, 1.0)}

        for idx in range(len(r_coords) - 1):
            a, b = r_coords[idx], r_coords[idx + 1]
            mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
            dx, dy = b[0] - a[0], b[1] - a[1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 12.0:
                continue
            # Outward normal for CCW ring in Y-down screen space? Test with centroid point instead:
            n1x, n1y = dy / seg_len, -dx / seg_len
            cx, cy = rp.centroid.x, rp.centroid.y
            if n1x * (mx - cx) + n1y * (my - cy) < 0:
                n1x, n1y = -n1x, -n1y
            matches_open_dir = any(
                (n1x * dir_vecs[e][0] + n1y * dir_vecs[e][1]) >= 0.35 for e in open_canvas_edges
            )
            if not matches_open_dir:
                continue
            # Check proximity to outer plot boundary
            mid_line = LineString([a, b])
            if pp.exterior.distance(mid_line) <= ext_t + 4.0:
                return True

    for rc in room.all_rects:
        if (
            ("left" in open_canvas_edges and rc.x in tol)
            or ("right" in open_canvas_edges and (plot_w - rc.x2) in tol)
            or ("top" in open_canvas_edges and rc.y in tol)
            or ("bottom" in open_canvas_edges and (plot_l - rc.y2) in tol)
        ):
            return True
        for ex1, ey1, ex2, ey2 in open_cutouts:
            ov_y = min(rc.y2, ey2) - max(rc.y, ey1)
            ov_x = min(rc.x2, ex2) - max(rc.x, ex1)
            if ov_y > 0 and (abs(rc.x - ex2) in tol or abs(ex1 - rc.x2) in tol):
                return True
            if ov_x > 0 and (abs(rc.y - ey2) in tol or abs(ey1 - rc.y2) in tol):
                return True
    return False


# ==============================================================================
# INPUT PARSER
# ==============================================================================

def parse_plot_dimensions(plot_text: str) -> tuple[int, int]:
    """Parse imperial plot dimensions like '25x50', '25ft x 50ft', or \"25'-0\\\" x 50'-0\\\"\"."""
    normalized = plot_text.strip()
    if not re.search(r"['\"ft]", normalized, re.IGNORECASE):
        parts = re.split(r"\s*[xX×]\s*", normalized, maxsplit=1)
        if len(parts) != 2:
            raise ValueError(
                f"Could not read plot size {plot_text!r}. Use Width × Length in feet/inches "
                "(for example: '25x50' or \"30'-0\\\" x 40'-0\\\"\")."
            )
        normalized = f"{parts[0].strip()}' x {parts[1].strip()}'"
    w, l = parse_dimension_pair(normalized)
    if w <= 0 or l <= 0:
        raise ValueError(
            f"Plot dimensions must both be greater than 0, got {plot_text!r} (for example: '30x50')."
        )
    return w, l


def parse_room_names(
    rooms_text: str,
    catalog: RoomCatalog | None = None,
) -> list[RoomRequirement]:
    """Parse comma-separated room names (with optional counts and optional dimensions)."""
    active_catalog = catalog or RoomCatalog.from_file()
    chunks = [c.strip() for c in re.split(r"[,;\n]+", rooms_text) if c.strip()]
    if not chunks:
        raise ValueError(
            "Please enter at least one room name (for example: '2 bedrooms, kitchen, lobby, toilet, porch')."
        )

    requirements: list[RoomRequirement] = []
    type_counts: dict[str, int] = {}

    for chunk in chunks:
        dim_match = re.search(
            r"(\d+(?:'-\d+(?:½|\s*1/2)?\"?|'|ft)?\s*[xX×]\s*\d+(?:'-\d+(?:½|\s*1/2)?\"?|'|ft)?)\s*$",
            chunk,
            re.IGNORECASE,
        )
        tw: int | None = None
        tl: int | None = None
        head = chunk
        if dim_match:
            tw, tl = parse_plot_dimensions(dim_match.group(1))
            head = chunk[: dim_match.start()].strip()

        count_match = re.match(r"^(\d+)\s+(.+)$", head)
        if count_match:
            count = int(count_match.group(1))
            raw_name = count_match.group(2).strip()
        else:
            count = 1
            raw_name = head.strip()

        if count < 1:
            raise ValueError(f"Room count must be 1 or more in {chunk!r} (for example: '2 bedrooms').")

        rtype, label = active_catalog.resolve_room_alias(raw_name)
        for _ in range(count):
            idx = type_counts.get(rtype.value, 0) + 1
            type_counts[rtype.value] = idx
            room_id = rtype.value if (count == 1 and idx == 1) else f"{rtype.value}_{idx}"
            requirements.append(
                RoomRequirement(
                    id=room_id,
                    type=rtype,
                    label=label,
                    target_width=tw,
                    target_length=tl,
                    allow_dimension_flex=(tw is None or tl is None),
                )
            )

    seen: dict[str, int] = {}
    for req in requirements:
        if req.id in seen:
            seen[req.id] += 1
            req.id = f"{req.type.value}_{seen[req.id]}"
        else:
            seen[req.id] = 1

    return requirements


def build_spec_from_prompt(
    plot_dimensions: str,
    rooms_text: str,
    open_sides: list[PlotSide | str] | None = None,
    title: str | None = None,
    floor: str = "ground floor",
    spec_id: str = "custom_plan",
    catalog: RoomCatalog | None = None,
) -> PlotSpec:
    """Create a validated PlotSpec solely from plot dimensions and room names."""
    active_catalog = catalog or RoomCatalog.from_file()
    plot_w, plot_l = parse_plot_dimensions(plot_dimensions)
    rooms = parse_room_names(rooms_text, catalog=active_catalog)
    sides = (
        [s if isinstance(s, PlotSide) else PlotSide(s.lower()) for s in open_sides]
        if open_sides is not None
        else [PlotSide.FRONT]
    )

    return PlotSpec(
        id=spec_id,
        width=plot_w,
        length=plot_l,
        open_sides=sides,
        floor=floor,
        external_wall_thickness=active_catalog.external_wall_thickness,
        internal_wall_thickness=active_catalog.internal_wall_thickness,
        rooms=rooms,
        title=title or None,
    )


def _rotate_norm_coords(
    nx1: float,
    ny1: float,
    nx2: float,
    ny2: float,
    front_edge: Literal["top", "bottom", "left", "right"],
) -> tuple[float, float, float, float]:
    """Rotate normalized [0..1] box so `front_edge` lands at bottom (`ny2 == 1.0`)."""
    def _rot_pt(x: float, y: float) -> tuple[float, float]:
        if front_edge == "bottom":
            return x, y
        if front_edge == "top":
            return 1.0 - x, 1.0 - y
        if front_edge == "left":
            return y, 1.0 - x  # 90° CCW puts left edge (x=0) at bottom (y'=1)
        return 1.0 - y, x  # 90° CW puts right edge (x=1) at bottom (y'=1)

    p1 = _rot_pt(nx1, ny1)
    p2 = _rot_pt(nx2, ny2)
    return (
        round(max(0.0, min(1.0, min(p1[0], p2[0]))), 4),
        round(max(0.0, min(1.0, min(p1[1], p2[1]))), 4),
        round(max(0.0, min(1.0, max(p1[0], p2[0]))), 4),
        round(max(0.0, min(1.0, max(p1[1], p2[1]))), 4),
    )


def compute_spatial_orders(
    hints: list[SketchRoomHint],
    tol_ord: float = 0.05,
) -> list[SketchSpatialOrder]:
    """Derive pairwise relative ordering (left_of / above) from normalized room hints."""
    orders: list[SketchSpatialOrder] = []
    for i in range(len(hints)):
        for j in range(i + 1, len(hints)):
            ha, hb = hints[i], hints[j]
            v_ov = min(ha.norm_y2, hb.norm_y2) - max(ha.norm_y1, hb.norm_y1)
            h_ov = min(ha.norm_x2, hb.norm_x2) - max(ha.norm_x1, hb.norm_x1)
            if v_ov > 0.04:
                if ha.norm_x2 <= hb.norm_x1 + tol_ord:
                    orders.append(SketchSpatialOrder(source=ha.id, target=hb.id, relation="left_of"))
                elif hb.norm_x2 <= ha.norm_x1 + tol_ord:
                    orders.append(SketchSpatialOrder(source=hb.id, target=ha.id, relation="left_of"))
            if h_ov > 0.04:
                if ha.norm_y2 <= hb.norm_y1 + tol_ord:
                    orders.append(SketchSpatialOrder(source=ha.id, target=hb.id, relation="above"))
                elif hb.norm_y2 <= ha.norm_y1 + tol_ord:
                    orders.append(SketchSpatialOrder(source=hb.id, target=ha.id, relation="above"))
    return orders


def reorient_sketch_draft(
    draft: SketchDraft,
    front_edge: Literal["top", "bottom", "left", "right"],
) -> SketchDraft:
    """Rotate a SketchDraft so the specified `front_edge` becomes the bottom FRONT edge."""
    if front_edge == "bottom":
        return draft

    rotated_rooms: list[SketchRoomHint] = []
    for hint in draft.rooms:
        rx1, ry1, rx2, ry2 = _rotate_norm_coords(hint.norm_x1, hint.norm_y1, hint.norm_x2, hint.norm_y2, front_edge)
        r_rects = [
            SketchNormRect(
                x1=c[0],
                y1=c[1],
                x2=c[2],
                y2=c[3],
            )
            for rc in hint.norm_rects
            for c in [_rotate_norm_coords(rc.x1, rc.y1, rc.x2, rc.y2, front_edge)]
        ]
        touches: list[PlotSide] = []
        if rx1 <= 0.05:
            touches.append(PlotSide.LEFT)
        if rx2 >= 0.95:
            touches.append(PlotSide.RIGHT)
        if ry1 <= 0.05:
            touches.append(PlotSide.REAR)
        if ry2 >= 0.95:
            touches.append(PlotSide.FRONT)
        rotated_rooms.append(
            hint.model_copy(
                update={
                    "norm_x1": rx1,
                    "norm_y1": ry1,
                    "norm_x2": rx2,
                    "norm_y2": ry2,
                    "norm_rects": r_rects,
                    "touches_sides": touches,
                }
            )
        )

    new_orders = compute_spatial_orders(rotated_rooms)

    flip_axis = front_edge in ("left", "right")
    new_touching = [
        tp.model_copy(
            update={
                "axis": ("vertical" if tp.axis == "horizontal" else "horizontal") if flip_axis else tp.axis
            }
        )
        for tp in draft.touching_pairs
    ]

    new_gate_x = draft.gate_hint_x
    if new_gate_x is not None:
        new_gate_x = (1.0 - new_gate_x) if front_edge == "top" else None

    return draft.model_copy(
        update={
            "front_edge_detected": "bottom",
            "gate_hint_x": new_gate_x,
            "rooms": rotated_rooms,
            "spatial_orders": new_orders,
            "touching_pairs": new_touching,
        }
    )


def infer_front_edge_from_perimeter(
    room_boxes: list[tuple[RoomType, float, float, float, float, bool]],
    catalog: RoomCatalog,
    gate_edges: set[str] | None = None,
) -> Literal["top", "bottom", "left", "right"]:
    """Universally infer which sketch edge is FRONT using config-driven room & gate signals.

    Each item in `room_boxes` is (room_type, nx1, ny1, nx2, ny2, is_fallback).
    """
    if not room_boxes:
        return "bottom"

    tmpl = catalog.relationship_templates
    scfg = catalog.solver_config
    entrance_types = set(tmpl.entrance_types)
    gate_hosts = set(catalog.style.main_gate_room_priority) | set(scfg.front_anchored_room_types)
    avoid_front = set(scfg.avoid_front_edge_room_types) | {RoomType.KITCHEN}

    hub_count = sum(1 for rt, *_ in room_boxes if rt in set(tmpl.hub_types))
    edge_tol = 0.08
    gate_set = gate_edges or set()

    def _edge_span(side: str, nx1: float, ny1: float, nx2: float, ny2: float) -> float | None:
        if side == "bottom" and ny2 >= 1.0 - edge_tol:
            return max(0.0, nx2 - nx1)
        if side == "top" and ny1 <= edge_tol:
            return max(0.0, nx2 - nx1)
        if side == "left" and nx1 <= edge_tol:
            return max(0.0, ny2 - ny1)
        if side == "right" and nx2 >= 1.0 - edge_tol:
            return max(0.0, ny2 - ny1)
        return None

    scores: dict[Literal["top", "bottom", "left", "right"], float] = {
        "bottom": 5.0,
        "top": 0.0,
        "left": 0.0,
        "right": 0.0,
    }
    for side in ("bottom", "top", "left", "right"):
        if side in gate_set:
            scores[side] += 80.0
        for rtype, nx1, ny1, nx2, ny2, is_fb in room_boxes:
            span = _edge_span(side, nx1, ny1, nx2, ny2)
            if span is None:
                continue
            if rtype in entrance_types:
                scores[side] += 120.0 * (0.4 + span)
            elif rtype in gate_hosts and not is_fb:
                scores[side] += 25.0 * (0.4 + span)
                if hub_count >= 2:
                    scores[side] += 20.0
            elif rtype in avoid_front:
                scores[side] -= 35.0 * (0.5 + span)

    best_side = max(scores, key=lambda s: scores[s])
    if best_side != "bottom" and scores[best_side] > scores["bottom"] + 10.0:
        return best_side
    return "bottom"


def _infer_porch_rotation_edge(
    draft: SketchDraft,
    catalog: RoomCatalog | None = None,
) -> Literal["top", "bottom", "left", "right"] | None:
    """Determine the effective architectural FRONT edge of the sketch without rotating it."""
    active_catalog = catalog or RoomCatalog.from_file()
    boxes = [
        (
            r.type,
            r.norm_x1,
            r.norm_y1,
            r.norm_x2,
            r.norm_y2,
            r.ocr_engine == "fallback",
        )
        for r in draft.rooms
    ]
    detected = draft.front_edge if draft.front_edge != "bottom" else draft.front_edge_detected
    gate_edges = {detected} if detected in ("top", "bottom", "left", "right") and detected != "bottom" else None
    best = infer_front_edge_from_perimeter(boxes, active_catalog, gate_edges=gate_edges)
    if best == "bottom" and detected in ("top", "left", "right"):
        return detected
    return best if best != "bottom" else None


def _snap_norm_coord(val: float, max_units: int, snap: int) -> int:
    """Snap a normalized [0..1] coordinate onto the integer structural half-inch grid."""
    snapped = int(round((val * max_units) / max(1, snap)) * max(1, snap))
    return max(0, min(max_units, snapped))


def build_spec_from_sketch_draft(
    draft: SketchDraft,
    plot_override: str | None = None,
    open_sides_override: list[PlotSide | str] | None = None,
    front_edge_override: Literal["auto", "top", "bottom", "left", "right"] | None = "auto",
    plot_shape_override: Literal["auto", "rectangle", "orthogonal_polygon", "non_orthogonal"] | None = None,
    title: str | None = None,
    floor: str = "ground floor",
    spec_id: str = "sketch_plan",
    sketch_faithful: bool = True,
    catalog: RoomCatalog | None = None,
) -> SketchPlotSpec:
    """Convert an extracted/reviewed SketchDraft into a SketchPlotSpec in native orientation."""
    active_catalog = catalog or RoomCatalog.from_file()
    effective_front_edge: Literal["top", "bottom", "left", "right"] = (
        draft.front_edge if draft.front_edge != "bottom" else draft.front_edge_detected
    )
    if front_edge_override in ("top", "bottom", "left", "right"):
        effective_front_edge = front_edge_override  # type: ignore[assignment]
    elif front_edge_override in ("auto", None) and draft.front_edge_source != "ocr_label":
        inferred = _infer_porch_rotation_edge(draft, catalog=active_catalog)
        if inferred is not None:
            effective_front_edge = inferred

    plot_text = (plot_override or draft.plot_text or "30x50").strip()
    plot_w, plot_l = parse_plot_dimensions(plot_text)
    snap = max(1, active_catalog.sketch_config.snap_units)

    plot_polygon_units: list[tuple[int, int]] | None = None
    if draft.plot_polygon_norm and len(draft.plot_polygon_norm) >= 3:
        pts = [
            (_snap_norm_coord(px, plot_w, snap), _snap_norm_coord(py, plot_l, snap))
            for px, py in draft.plot_polygon_norm
        ]
        dedup_pts: list[tuple[int, int]] = []
        for pt in pts:
            if not dedup_pts or dedup_pts[-1] != pt:
                dedup_pts.append(pt)
        if len(dedup_pts) >= 3:
            plot_polygon_units = dedup_pts

    exclusion_rects_units: list[tuple[int, int, int, int]] = []
    for er in draft.exclusion_rects_norm:
        ex1 = _snap_norm_coord(er.x1, plot_w, snap)
        ey1 = _snap_norm_coord(er.y1, plot_l, snap)
        ex2 = _snap_norm_coord(er.x2, plot_w, snap)
        ey2 = _snap_norm_coord(er.y2, plot_l, snap)
        if ex2 > ex1 and ey2 > ey1:
            exclusion_rects_units.append((ex1, ey1, ex2, ey2))

    req_shape = plot_shape_override if plot_shape_override in ("rectangle", "orthogonal_polygon", "non_orthogonal") else None
    if req_shape == "rectangle":
        shape_kind: Literal["rectangle", "orthogonal_polygon", "non_orthogonal"] = "rectangle"
        plot_polygon_units = None
        exclusion_rects_units = []
    elif req_shape == "non_orthogonal":
        shape_kind = "non_orthogonal"
        exclusion_rects_units = []
        if not plot_polygon_units:
            plot_polygon_units = [(0, 0), (plot_w, 0), (plot_w, plot_l), (0, plot_l)]
    elif req_shape == "orthogonal_polygon":
        if exclusion_rects_units and plot_polygon_units:
            shape_kind = "orthogonal_polygon"
        else:
            shape_kind = "orthogonal_polygon" if exclusion_rects_units else "rectangle"
    elif draft.plot_shape_kind == "non_orthogonal" and not exclusion_rects_units:
        shape_kind = "non_orthogonal"
    else:
        shape_kind = "orthogonal_polygon" if exclusion_rects_units else "rectangle"
        if shape_kind == "rectangle":
            plot_polygon_units = None

    if open_sides_override is not None:
        sides = [s if isinstance(s, PlotSide) else PlotSide(s.lower()) for s in open_sides_override]
    elif draft.open_sides:
        sides = list(draft.open_sides)
    else:
        sides = [PlotSide.FRONT]

    rooms: list[RoomRequirement] = []
    room_hints: dict[str, SketchRoomHint] = {}
    seen_ids: dict[str, int] = {}

    for hint in draft.rooms:
        base_id = hint.id.strip() or hint.type.value
        if base_id in seen_ids:
            seen_ids[base_id] += 1
            rid = f"{base_id}_{seen_ids[base_id]}"
        else:
            seen_ids[base_id] = 1
            rid = base_id

        normalized_hint = hint.model_copy(update={"id": rid})
        room_hints[rid] = normalized_hint
        rooms.append(
            RoomRequirement(
                id=rid,
                type=normalized_hint.type,
                label=normalized_hint.label or active_catalog.get(normalized_hint.type).label_prefix,
                target_width=normalized_hint.target_width,
                target_length=normalized_hint.target_length,
                allow_dimension_flex=(
                    normalized_hint.target_width is None or normalized_hint.target_length is None
                ),
            )
        )

    gate_pos = draft.gate_hint_pos if draft.gate_hint_pos is not None else draft.gate_hint_x

    return SketchPlotSpec(
        id=spec_id,
        width=plot_w,
        length=plot_l,
        open_sides=sides,
        floor=floor,
        external_wall_thickness=active_catalog.external_wall_thickness,
        internal_wall_thickness=active_catalog.internal_wall_thickness,
        front_edge=effective_front_edge,
        plot_shape_kind=shape_kind,
        plot_polygon=plot_polygon_units,
        exclusion_rects=exclusion_rects_units,
        rooms=rooms,
        title=title or None,
        room_hints=room_hints,
        spatial_orders=list(draft.spatial_orders),
        touching_pairs=list(draft.touching_pairs),
        gate_hint_x=gate_pos,
        sketch_faithful=sketch_faithful,
    )
