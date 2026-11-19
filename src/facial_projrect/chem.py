import argparse
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# --------------------------------------------------------------------- Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ChemStudio")

# ------------------------------------------------------------------- Constants
WIN_W, WIN_H = 1360, 820
WINDOW = "Interactive Chemistry Lab & Hand Structure Studio"
FONT = cv2.FONT_HERSHEY_SIMPLEX
DEFAULT_TXT_PATH = Path(__file__).resolve().parent / "chemistry_data.txt"

FINGERS = {
    "index": (8, 6, 5),
    "middle": (12, 10, 9),
    "ring": (16, 14, 13),
    "pinky": (20, 18, 17),
}
PINCH_ON, PINCH_OFF = 0.28, 0.38

CAT_COLORS = {
    "alkali": (90, 110, 240),
    "alkaline": (80, 170, 245),
    "transition": (210, 150, 70),
    "post_trans": (160, 190, 90),
    "metalloid": (100, 200, 140),
    "nonmetal": (90, 215, 90),
    "halogen": (60, 215, 230),
    "noble": (230, 120, 190),
    "lanthanide": (180, 130, 220),
    "actinide": (140, 100, 200),
}


# =============================================================================
# 1. SAFE HELPERS & DATA MODELS
# =============================================================================
def safe_float(val: str, default: float = 0.0) -> float:
    try:
        res = float(val)
        return res if math.isfinite(res) else default
    except (ValueError, TypeError):
        return default


def safe_int(val: str, default: int = 0) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def dist(a, b) -> float:
    try:
        return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))
    except Exception:
        return 0.0


@dataclass
class Element:
    z: int
    sym: str
    name: str
    group: int
    period: int
    cat: str
    mass: float
    ie1: float
    ea: float
    radius: float
    en: float
    config: str


@dataclass
class FunctionalGroup:
    code: str
    name: str
    formula: str
    suffix: str
    ir_peak: str
    example: str
    reactions: Dict[str, Tuple[str, str, str]] = field(default_factory=dict)


class ChemistryTxtDatabase:
    """Strictly reads Elements, Combinations, Functional Groups, and Reactions from a .txt file with full error recovery."""

    def __init__(self, txt_path: Path):
        self.txt_path = txt_path.expanduser().resolve()
        self.elements: Dict[int, Element] = {}
        self.sym_to_el: Dict[str, Element] = {}
        self.combinations: Dict[Tuple[str, ...], Tuple[str, str, str]] = {}
        self.functional_groups: List[FunctionalGroup] = []
        self.last_loaded_msg = ""
        self.reload(initial=True)

    def reload(self, initial: bool = False) -> bool:
        if not self.txt_path.exists():
            msg = (
                f"[ERROR] Data file not found: {self.txt_path}\n"
                "Please place 'chemistry_data.txt' in the same directory or pass --data-file PATH."
            )
            if initial:
                sys.exit(msg)
            logger.error(msg)
            self.last_loaded_msg = f"Reload failed: {self.txt_path.name} not found!"
            return False

        try:
            raw_text = self.txt_path.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            msg = f"[ERROR] Could not read {self.txt_path}: {e}"
            if initial:
                sys.exit(msg)
            logger.error(msg)
            self.last_loaded_msg = f"Read error: {e}"
            return False

        els: Dict[int, Element] = {}
        combos: Dict[Tuple[str, ...], Tuple[str, str, str]] = {}
        fgs_by_code: Dict[str, FunctionalGroup] = {}
        fg_list: List[FunctionalGroup] = []

        section = ""
        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip().upper()
                continue

            parts = [p.strip() for p in line.split("|")]
            try:
                if section == "ELEMENTS":
                    if len(parts) < 12:
                        logger.warning("Line %d in [ELEMENTS] has %d fields (expected 12); skipping.", line_no, len(parts))
                        continue
                    z = safe_int(parts[0], -1)
                    if z <= 0 or not parts[1]:
                        continue
                    grp = max(1, min(18, safe_int(parts[3], 1)))
                    per = max(1, min(9, safe_int(parts[4], 1)))
                    els[z] = Element(
                        z=z,
                        sym=parts[1],
                        name=parts[2] or parts[1],
                        group=grp,
                        period=per,
                        cat=(parts[5] or "transition").lower(),
                        mass=max(0.0, safe_float(parts[6], 1.0)),
                        ie1=max(0.0, safe_float(parts[7], 0.0)),
                        ea=safe_float(parts[8], 0.0),
                        radius=max(0.0, safe_float(parts[9], 0.0)),
                        en=max(0.0, safe_float(parts[10], 0.0)),
                        config=parts[11] or "-",
                    )
                elif section == "COMBINATIONS":
                    if len(parts) < 4:
                        logger.warning("Line %d in [COMBINATIONS] has <4 fields; skipping.", line_no)
                        continue
                    syms = tuple(sorted(s.strip() for s in parts[0].split(",") if s.strip()))
                    if syms:
                        combos[syms] = (parts[1], parts[2], parts[3])
                elif section == "FUNCTIONAL_GROUPS":
                    if len(parts) < 6:
                        logger.warning("Line %d in [FUNCTIONAL_GROUPS] has <6 fields; skipping.", line_no)
                        continue
                    code = parts[0].upper()
                    if not code:
                        continue
                    fg = FunctionalGroup(code, parts[1], parts[2], parts[3], parts[4], parts[5])
                    fgs_by_code[code] = fg
                    fg_list.append(fg)
                elif section == "REACTIONS":
                    if len(parts) < 5:
                        logger.warning("Line %d in [REACTIONS] has <5 fields; skipping.", line_no)
                        continue
                    code = parts[0].upper()
                    reagent = parts[1]
                    if code in fgs_by_code and reagent:
                        fgs_by_code[code].reactions[reagent] = (parts[2], parts[3], parts[4])
            except Exception as e:
                logger.warning("Skipping malformed line %d in %s: %s", line_no, self.txt_path.name, e)
                continue

        if not els:
            msg = f"[ERROR] No valid [ELEMENTS] entries found in {self.txt_path}"
            if initial:
                sys.exit(msg)
            self.last_loaded_msg = "Reload aborted: [ELEMENTS] section was empty!"
            return False

        self.elements = els
        self.sym_to_el = {e.sym: e for e in els.values()}
        self.combinations = combos
        self.functional_groups = fg_list
        self.last_loaded_msg = (
            f"Loaded {len(els)} elements, {len(combos)} combinations, "
            f"{len(fg_list)} functional groups from {self.txt_path.name}"
        )
        logger.info(self.last_loaded_msg)
        return True


# =============================================================================
# 2. HAND TRACKING & MOLECULAR STRUCTURE GRAPH (TAB 4)
# =============================================================================
def is_finger_extended(pts: np.ndarray, tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
    if pts is None or len(pts) <= max(tip_idx, pip_idx, mcp_idx):
        return False
    tip, pip, mcp = pts[tip_idx], pts[pip_idx], pts[mcp_idx]
    v1, v2 = tip - pip, pip - mcp
    norm_prod = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if norm_prod < 1e-6:
        return False
    cos_angle = float(np.dot(v1, v2)) / norm_prod
    return bool(cos_angle > 0.55 and dist(tip, mcp) > dist(pip, mcp))


class OneEuro:
    def __init__(self, min_cutoff: float = 1.4, beta: float = 10.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: Optional[float] = None
        self.t: Optional[float] = None
        self.dx: float = 0.0

    def reset(self) -> None:
        self.x = self.t = None
        self.dx = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        cutoff = max(1e-3, cutoff)
        dt = max(1e-4, dt)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if not math.isfinite(x):
            return self.x if self.x is not None else 0.0
        if self.x is None or self.t is None:
            self.x, self.t = x, t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1.0 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x = a * x + (1.0 - a) * self.x
        self.t = t
        return self.x


@dataclass
class AtomNode:
    x: float
    y: float
    symbol: str = "C"


@dataclass
class BondEdge:
    u: int
    v: int
    order: int = 1


class MolecularCanvas:
    ATOM_PALETTE = ["C", "O", "N", "H", "Cl", "Br", "OH", "COOH", "NH2"]
    RING_PRESETS = [
        ("Benzene (6)", 6, True),
        ("Cyclohexane (6)", 6, False),
        ("Cyclopentane (5)", 5, False),
        ("Cyclopropane (3)", 3, False),
    ]

    def __init__(self):
        self.atoms: List[AtomNode] = []
        self.bonds: List[BondEdge] = []
        self.selected_atom_sym = "C"
        self.ring_sides = 6
        self.ring_aromatic = True
        self.drag_start_idx: Optional[int] = None
        self.drag_curr_pos: Optional[Tuple[float, float]] = None
        self.dual_ring_preview: Optional[np.ndarray] = None
        self.status = "Pinch & drag (or mouse drag) to draw bonds; 2-Hand pinch stretches rings!"
        self._seed_demo_molecule()

    def _seed_demo_molecule(self) -> None:
        cx, cy = 780.0, 440.0
        self.atoms = [
            AtomNode(cx - 110, cy + 20, "C"),
            AtomNode(cx - 40, cy - 20, "C"),
            AtomNode(cx + 30, cy + 20, "OH"),
            AtomNode(cx - 40, cy - 100, "O"),
        ]
        self.bonds = [BondEdge(0, 1, 1), BondEdge(1, 2, 1), BondEdge(1, 3, 2)]

    def _sanitize_bonds(self) -> None:
        """Removes any out-of-range or self-loop bonds to guarantee no IndexError."""
        n = len(self.atoms)
        self.bonds = [b for b in self.bonds if 0 <= b.u < n and 0 <= b.v < n and b.u != b.v]
        if self.drag_start_idx is not None and not (0 <= self.drag_start_idx < n):
            self.drag_start_idx = None
            self.drag_curr_pos = None

    def find_atom(self, pt: Tuple[float, float], radius: float = 26.0) -> Optional[int]:
        for i, a in enumerate(self.atoms):
            if dist(pt, (a.x, a.y)) <= radius:
                return i
        return None

    def find_bond(self, pt: Tuple[float, float], tol: float = 16.0) -> Optional[int]:
        self._sanitize_bonds()
        p = np.asarray(pt, dtype=np.float64)
        for i, b in enumerate(self.bonds):
            p1 = np.array([self.atoms[b.u].x, self.atoms[b.u].y])
            p2 = np.array([self.atoms[b.v].x, self.atoms[b.v].y])
            l2 = float(np.sum((p2 - p1) ** 2))
            if l2 < 1e-4:
                continue
            t = max(0.0, min(1.0, float(np.dot(p - p1, p2 - p1)) / l2))
            proj = p1 + t * (p2 - p1)
            if dist(p, proj) <= tol and 0.15 < t < 0.85:
                return i
        return None

    @staticmethod
    def snap_bond_endpoint(start: Tuple[float, float], end: Tuple[float, float]) -> Tuple[float, float]:
        dx, dy = end[0] - start[0], end[1] - start[1]
        raw_len = math.hypot(dx, dy)
        if raw_len < 28.0:
            return end
        angle = math.atan2(dy, dx)
        snapped_angle = round(angle / (math.pi / 6.0)) * (math.pi / 6.0)
        bond_len = max(55.0, min(115.0, round(raw_len / 75.0) * 75.0))
        return (start[0] + bond_len * math.cos(snapped_angle), start[1] + bond_len * math.sin(snapped_angle))

    def start_stroke(self, pt: Tuple[float, float]) -> None:
        self._sanitize_bonds()
        idx = self.find_atom(pt)
        if idx is None:
            b_idx = self.find_bond(pt)
            if b_idx is not None and 0 <= b_idx < len(self.bonds):
                self.bonds[b_idx].order = (self.bonds[b_idx].order % 3) + 1
                self.status = f"Cycled bond order to {self.bonds[b_idx].order}x"
                return
            self.atoms.append(AtomNode(float(pt[0]), float(pt[1]), self.selected_atom_sym))
            idx = len(self.atoms) - 1
        self.drag_start_idx = idx
        self.drag_curr_pos = pt

    def move_stroke(self, pt: Tuple[float, float]) -> None:
        self._sanitize_bonds()
        if self.drag_start_idx is not None and 0 <= self.drag_start_idx < len(self.atoms):
            a0 = self.atoms[self.drag_start_idx]
            near = self.find_atom(pt)
            if near is not None and near != self.drag_start_idx and 0 <= near < len(self.atoms):
                self.drag_curr_pos = (self.atoms[near].x, self.atoms[near].y)
            else:
                self.drag_curr_pos = self.snap_bond_endpoint((a0.x, a0.y), pt)
        else:
            self.drag_start_idx = None
            self.drag_curr_pos = None

    def end_stroke(self) -> None:
        self._sanitize_bonds()
        if (
            self.drag_start_idx is not None
            and 0 <= self.drag_start_idx < len(self.atoms)
            and self.drag_curr_pos is not None
        ):
            a0 = self.atoms[self.drag_start_idx]
            d = dist((a0.x, a0.y), self.drag_curr_pos)
            if d < 22.0:
                self.atoms[self.drag_start_idx].symbol = self.selected_atom_sym
                self.status = f"Relabeled atom to '{self.selected_atom_sym}'"
            else:
                target_idx = self.find_atom(self.drag_curr_pos)
                if target_idx is None:
                    self.atoms.append(AtomNode(float(self.drag_curr_pos[0]), float(self.drag_curr_pos[1]), self.selected_atom_sym))
                    target_idx = len(self.atoms) - 1
                if target_idx != self.drag_start_idx and 0 <= target_idx < len(self.atoms):
                    existing = next((b for b in self.bonds if {b.u, b.v} == {self.drag_start_idx, target_idx}), None)
                    if existing:
                        existing.order = (existing.order % 3) + 1
                    else:
                        self.bonds.append(BondEdge(self.drag_start_idx, target_idx, 1))
                    self.status = f"Crafted bond -> Formula: {self.molecular_formula()}"
        self.drag_start_idx = None
        self.drag_curr_pos = None

    def spawn_ring(self, pts: np.ndarray, aromatic: bool = False) -> None:
        if pts is None or len(pts) < 3:
            return
        n = len(pts)
        base_idx = len(self.atoms)
        for x, y in pts:
            self.atoms.append(AtomNode(float(x), float(y), "C"))
        for i in range(n):
            u = base_idx + i
            v = base_idx + ((i + 1) % n)
            order = 2 if (aromatic and i % 2 == 0) else 1
            self.bonds.append(BondEdge(u, v, order))
        self._sanitize_bonds()
        self.status = f"Spawned {'Benzene' if (n == 6 and aromatic) else f'{n}-GON'} Ring -> Formula: {self.molecular_formula()}"

    def erase_at(self, pt: Tuple[float, float]) -> None:
        self.drag_start_idx = None
        self.drag_curr_pos = None
        a_idx = self.find_atom(pt)
        if a_idx is not None and 0 <= a_idx < len(self.atoms):
            self.atoms.pop(a_idx)
            new_bonds = []
            for b in self.bonds:
                if b.u == a_idx or b.v == a_idx:
                    continue
                u = b.u - (1 if b.u > a_idx else 0)
                v = b.v - (1 if b.v > a_idx else 0)
                if 0 <= u < len(self.atoms) and 0 <= v < len(self.atoms):
                    new_bonds.append(BondEdge(u, v, b.order))
            self.bonds = new_bonds
            self.status = "Erased atom & connected bonds"
            return
        b_idx = self.find_bond(pt)
        if b_idx is not None and 0 <= b_idx < len(self.bonds):
            self.bonds.pop(b_idx)
            self.status = "Erased bond"

    def undo(self) -> None:
        """Safely undo the last bond or atom without leaving dangling bond indices."""
        self.drag_start_idx = None
        self.drag_curr_pos = None
        self._sanitize_bonds()
        if self.bonds:
            self.bonds.pop()
            self.status = "Undid last bond"
        elif self.atoms:
            last_idx = len(self.atoms) - 1
            self.atoms.pop()
            self.bonds = [b for b in self.bonds if b.u != last_idx and b.v != last_idx]
            self.status = "Undid last atom"

    def clear(self) -> None:
        self.drag_start_idx = None
        self.drag_curr_pos = None
        self.dual_ring_preview = None
        self.atoms.clear()
        self.bonds.clear()
        self.status = "Cleared molecular canvas"

    def molecular_formula(self) -> str:
        self._sanitize_bonds()
        counts: Dict[str, int] = {}
        h_total = 0
        for i, a in enumerate(self.atoms):
            bond_sum = sum(b.order for b in self.bonds if b.u == i or b.v == i)
            if a.symbol == "C":
                counts["C"] = counts.get("C", 0) + 1
                h_total += max(0, 4 - bond_sum)
            elif a.symbol == "N":
                counts["N"] = counts.get("N", 0) + 1
                h_total += max(0, 3 - bond_sum)
            elif a.symbol == "O":
                counts["O"] = counts.get("O", 0) + 1
                h_total += max(0, 2 - bond_sum)
            elif a.symbol == "OH":
                counts["O"] = counts.get("O", 0) + 1
                h_total += 1
            elif a.symbol == "NH2":
                counts["N"] = counts.get("N", 0) + 1
                h_total += 2
            elif a.symbol == "COOH":
                counts["C"] = counts.get("C", 0) + 1
                counts["O"] = counts.get("O", 0) + 2
                h_total += 1
            elif a.symbol == "H":
                h_total += 1
            else:
                counts[a.symbol] = counts.get(a.symbol, 0) + 1
        if h_total > 0:
            counts["H"] = counts.get("H", 0) + h_total
        if not counts:
            return "Empty"
        parts = []
        for k in ["C", "H"] + sorted(k for k in counts if k not in ("C", "H")):
            if k in counts:
                n = counts[k]
                parts.append(f"{k}{n if n > 1 else ''}")
        return "".join(parts)


# =============================================================================
# 3. MAIN APPLICATION CONTROLLER & 4-TAB RENDERER
# =============================================================================
@dataclass
class Button:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    action: str
    payload: object = None
    color: Tuple[int, int, int] = (55, 60, 75)

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class ChemStudioApp:
    def __init__(self, db: ChemistryTxtDatabase, cap: Optional[cv2.VideoCapture], mp_hands, mp_draw):
        self.db = db
        self.cap = cap
        self.mp_hands = mp_hands
        self.mp_draw = mp_draw
        self.tab = 1
        self.buttons: List[Button] = []

        # Tab 1 state
        self.selected_el: Element = self.db.elements.get(6, next(iter(self.db.elements.values())))
        self.tray: List[str] = ["Na", "Cl"]
        self.synthesis_title = ""
        self.synthesis_eq = ""
        self.synthesis_desc = ""
        self.evaluate_tray()

        # Tab 2 state
        self.graph_prop = "ie1"
        self.graph_scope = "Z1_36"

        # Tab 3 state
        self.fg_search = ""
        self.selected_fg: Optional[FunctionalGroup] = None
        self.selected_reagent: str = ""
        self._sync_fg_selection()

        # Tab 4 state
        self.mol = MolecularCanvas()
        self.fx = {0: OneEuro(1.4, 10.0), 1: OneEuro(1.4, 10.0)}
        self.fy = {0: OneEuro(1.4, 10.0), 1: OneEuro(1.4, 10.0)}
        self.hand_pinch = {0: False, 1: False}
        self.mouse_down = False

    def _sync_fg_selection(self) -> None:
        if self.db.functional_groups:
            cur_code = self.selected_fg.code if self.selected_fg else ""
            default_fg = self.db.functional_groups[1] if len(self.db.functional_groups) > 1 else self.db.functional_groups[0]
            self.selected_fg = next((f for f in self.db.functional_groups if f.code == cur_code), default_fg)
            if self.selected_reagent not in self.selected_fg.reactions:
                self.selected_reagent = next(iter(self.selected_fg.reactions.keys()), "")
        else:
            self.selected_fg = None
            self.selected_reagent = ""

    def reload_txt_database(self) -> None:
        if self.db.reload(initial=False):
            self.selected_el = self.db.elements.get(self.selected_el.z, next(iter(self.db.elements.values())))
            self.evaluate_tray()
            self._sync_fg_selection()

    def evaluate_tray(self) -> None:
        if not self.tray:
            self.synthesis_title = "Combiner Tray is Empty"
            self.synthesis_eq = "Click any element tile and press '+ Add to Combiner' (or add combinations to chemistry_data.txt)"
            self.synthesis_desc = ""
            return
        unique_syms = tuple(sorted(set(self.tray)))
        if unique_syms in self.db.combinations:
            self.synthesis_title, self.synthesis_eq, self.synthesis_desc = self.db.combinations[unique_syms]
            return

        if len(unique_syms) == 1:
            s = unique_syms[0]
            el = self.db.sym_to_el.get(s)
            if s in ("H", "N", "O", "F", "Cl", "Br", "I"):
                self.synthesis_title = f"Diatomic Homonuclear Molecule ({s}2)"
                self.synthesis_eq = f"2{s} -> {s}2  (Nonpolar Covalent Bond)"
                self.synthesis_desc = f"Standard elemental state of {el.name if el else s}."
            elif el and el.cat == "noble":
                self.synthesis_title = f"Monatomic Noble Gas ({s})"
                self.synthesis_eq = f"{s} (Closed valence shell - chemically inert)"
                self.synthesis_desc = "Requires extreme conditions to react."
            else:
                self.synthesis_title = f"Metallic / Elemental Lattice ({s})"
                self.synthesis_eq = f"n{s} -> {s}_n (Delocalized metallic lattice)"
                self.synthesis_desc = "Conductive solid phase."
            return

        els = [self.db.sym_to_el[s] for s in unique_syms if s in self.db.sym_to_el]
        if any(e.cat == "noble" for e in els):
            self.synthesis_title = "No Spontaneous Reaction (Noble Gas Present)"
            self.synthesis_eq = " + ".join(unique_syms) + " -> No Reaction under standard conditions"
            self.synthesis_desc = "Complete valence octet resists bond formation."
            return

        en_vals = [e.en for e in els if e.en > 0]
        delta_en = (max(en_vals) - min(en_vals)) if len(en_vals) >= 2 else 0.0
        bond_type = (
            "Ionic Compound"
            if delta_en >= 1.7
            else ("Polar Covalent Compound" if delta_en >= 0.5 else "Covalent / Alloy System")
        )
        formula_str = "".join(f"{s}{self.tray.count(s) if self.tray.count(s) > 1 else ''}" for s in unique_syms)
        self.synthesis_title = f"Synthesized {formula_str} ({bond_type})"
        self.synthesis_eq = f"Reactants: {' + '.join(self.tray)} -> {formula_str}  (Delta EN = {delta_en:.2f})"
        self.synthesis_desc = "Tip: Add a custom row under [COMBINATIONS] in chemistry_data.txt and press 'r'!"

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        try:
            # Snapshot button list to avoid concurrent modification
            current_buttons = list(self.buttons)
            if event == cv2.EVENT_LBUTTONDOWN:
                for b in current_buttons:
                    if b.contains(x, y):
                        self._trigger_button(b)
                        return
                if self.tab == 4 and y > 70 and x > 310:
                    self.mouse_down = True
                    self.mol.start_stroke((float(x), float(y)))
            elif event == cv2.EVENT_MOUSEMOVE:
                if self.tab == 4 and self.mouse_down:
                    self.mol.move_stroke((float(x), float(y)))
            elif event == cv2.EVENT_LBUTTONUP:
                if self.tab == 4 and self.mouse_down:
                    self.mouse_down = False
                    self.mol.end_stroke()
            elif event == cv2.EVENT_RBUTTONDOWN:
                if self.tab == 4 and y > 70 and x > 310:
                    self.mol.erase_at((float(x), float(y)))
        except Exception as e:
            logger.debug("Mouse handler error ignored: %s", e)

    def _trigger_button(self, b: Button) -> None:
        act = b.action
        if act == "tab":
            self.tab = int(b.payload)
            self.mouse_down = False
        elif act == "reload_txt":
            self.reload_txt_database()
        elif act == "select_el":
            z = int(b.payload)
            if z in self.db.elements:
                self.selected_el = self.db.elements[z]
        elif act == "add_el":
            if len(self.tray) < 12:
                self.tray.append(str(b.payload))
                self.evaluate_tray()
        elif act == "clear_tray":
            self.tray.clear()
            self.evaluate_tray()
        elif act == "preset_rxn":
            if isinstance(b.payload, list):
                self.tray = list(b.payload)
                self.evaluate_tray()
        elif act == "graph_prop":
            self.graph_prop = str(b.payload)
        elif act == "graph_scope":
            self.graph_scope = str(b.payload)
        elif act == "select_fg":
            if isinstance(b.payload, FunctionalGroup):
                self.selected_fg = b.payload
                self.selected_reagent = next(iter(self.selected_fg.reactions.keys()), "")
        elif act == "select_reagent":
            self.selected_reagent = str(b.payload)
        elif act == "load_fg_to_drawer":
            self.tab = 4
            if self.selected_fg:
                self.mol.status = f"Loaded {self.selected_fg.name} ({self.selected_fg.formula}) workspace"
        elif act == "select_atom":
            self.mol.selected_atom_sym = str(b.payload)
            self.mol.status = f"Selected atom/group stamp: {self.mol.selected_atom_sym}"
        elif act == "spawn_preset_ring":
            sides, arom = b.payload
            sides = max(3, min(12, int(sides)))
            self.mol.ring_sides, self.mol.ring_aromatic = sides, bool(arom)
            pts = np.array(
                [[830 + 68 * math.cos(2 * math.pi * i / sides), 440 + 68 * math.sin(2 * math.pi * i / sides)] for i in range(sides)]
            )
            self.mol.spawn_ring(pts, bool(arom))
        elif act == "clear_mol":
            self.mol.clear()
        elif act == "undo_mol":
            self.mol.undo()

    # -------------------------------------------------------- Top Bar
    def _draw_top_nav(self, canvas: np.ndarray) -> None:
        cv2.rectangle(canvas, (0, 0), (WIN_W, 56), (22, 24, 32), -1)
        tabs = [
            (1, "1. Periodic Table & Combiner"),
            (2, "2. Property Trend Graphs"),
            (3, "3. Functional Groups & Reactions"),
            (4, "4. Hand & Mouse Structure Drawer"),
        ]
        x = 14
        for t_id, title in tabs:
            active = self.tab == t_id
            col = (210, 130, 40) if active else (48, 52, 68)
            w_btn = 285
            btn = Button(x, 8, x + w_btn, 48, title, "tab", t_id, col)
            self.buttons.append(btn)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), col, -1)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), (120, 180, 255) if active else (90, 95, 110), 1)
            cv2.putText(canvas, title, (btn.x1 + 10, btn.y1 + 26), FONT, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            x += w_btn + 10

        r_btn = Button(WIN_W - 165, 8, WIN_W - 14, 48, "Reload TXT ('r')", "reload_txt", None, (50, 120, 70))
        self.buttons.append(r_btn)
        cv2.rectangle(canvas, (r_btn.x1, r_btn.y1), (r_btn.x2, r_btn.y2), r_btn.color, -1)
        cv2.rectangle(canvas, (r_btn.x1, r_btn.y1), (r_btn.x2, r_btn.y2), (120, 220, 140), 1)
        cv2.putText(canvas, r_btn.label, (r_btn.x1 + 12, r_btn.y1 + 26), FONT, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    # -------------------------------------------------------- TAB 1: Periodic Table
    def _draw_tab1_periodic(self, canvas: np.ndarray) -> None:
        ox, oy = 18, 72
        tw, th, gap = 48, 45, 3

        for g in range(1, 19):
            gx = ox + (g - 1) * (tw + gap)
            cv2.putText(canvas, f"G{g}", (gx + 10, oy - 4), FONT, 0.36, (160, 170, 190), 1, cv2.LINE_AA)

        for el in self.db.elements.values():
            gx = ox + (max(1, min(18, el.group)) - 1) * (tw + gap)
            gy = oy + (max(1, min(9, el.period)) - 1) * (th + gap) + (12 if el.period >= 8 else 0)
            col = CAT_COLORS.get(el.cat, (100, 100, 100))
            is_sel = el.z == self.selected_el.z
            btn = Button(gx, gy, gx + tw, gy + th, el.sym, "select_el", el.z, col)
            self.buttons.append(btn)

            cv2.rectangle(canvas, (gx, gy), (gx + tw, gy + th), col, -1)
            cv2.rectangle(canvas, (gx, gy), (gx + tw, gy + th), (255, 255, 255) if is_sel else (25, 25, 35), 2 if is_sel else 1)
            cv2.putText(canvas, str(el.z), (gx + 3, gy + 11), FONT, 0.32, (15, 15, 15), 1, cv2.LINE_AA)
            cv2.putText(canvas, el.sym[:3], (gx + 9, gy + 29), FONT, 0.52, (10, 10, 10), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"{int(el.ie1)}", (gx + 3, gy + 41), FONT, 0.28, (30, 30, 30), 1, cv2.LINE_AA)

        ix, iy, iw, ih = 950, 72, 392, 430
        cv2.rectangle(canvas, (ix, iy), (ix + iw, iy + ih), (30, 34, 46), -1)
        cv2.rectangle(canvas, (ix, iy), (ix + iw, iy + ih), (90, 110, 150), 1)

        el = self.selected_el
        c_badge = CAT_COLORS.get(el.cat, (120, 120, 120))
        cv2.rectangle(canvas, (ix + 16, iy + 16), (ix + 96, iy + 96), c_badge, -1)
        cv2.putText(canvas, str(el.z), (ix + 22, iy + 36), FONT, 0.5, (15, 15, 15), 1, cv2.LINE_AA)
        cv2.putText(canvas, el.sym[:3], (ix + 30, iy + 78), FONT, 1.15, (15, 15, 15), 3, cv2.LINE_AA)

        cv2.putText(canvas, f"{el.name}", (ix + 112, iy + 44), FONT, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Category: {el.cat.upper()}  |  Group {el.group}, Period {el.period}", (ix + 112, iy + 70), FONT, 0.44, (190, 200, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Config: {el.config}", (ix + 112, iy + 94), FONT, 0.46, (120, 230, 255), 1, cv2.LINE_AA)

        props = [
            f"Atomic Mass            : {el.mass:.3f} u",
            f"1st Ionization Enthalpy: {el.ie1:.0f} kJ/mol",
            f"Electron Gain Affinity : {el.ea:.0f} kJ/mol",
            f"Atomic Radius          : {el.radius:.0f} pm",
            f"Electronegativity (EN) : {el.en:.2f} (Pauling)",
        ]
        py = iy + 132
        for line in props:
            cv2.putText(canvas, line, (ix + 18, py), FONT, 0.50, (230, 235, 245), 1, cv2.LINE_AA)
            py += 32

        add_btn = Button(ix + 18, iy + 310, ix + iw - 18, iy + 356, f"+ Add {el.sym} ({el.name}) to Combiner Tray", "add_el", el.sym, (50, 150, 80))
        self.buttons.append(add_btn)
        cv2.rectangle(canvas, (add_btn.x1, add_btn.y1), (add_btn.x2, add_btn.y2), add_btn.color, -1)
        cv2.putText(canvas, add_btn.label, (add_btn.x1 + 24, add_btn.y1 + 30), FONT, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(canvas, f"DB Source: {self.db.txt_path.name}", (ix + 18, iy + 395), FONT, 0.42, (150, 170, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, self.db.last_loaded_msg[:58], (ix + 18, iy + 415), FONT, 0.38, (140, 155, 175), 1, cv2.LINE_AA)

        bx, by, bw, bh = 18, 535, 1324, 265
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (28, 32, 44), -1)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (100, 140, 200), 1)

        cv2.putText(canvas, "ELEMENT COMBINATION SANDBOX (Play with Element Combinations):", (bx + 16, by + 28), FONT, 0.58, (0, 220, 255), 2, cv2.LINE_AA)
        tray_str = " + ".join(self.tray) if self.tray else "[Empty - Click elements above or preset buttons below]"
        cv2.putText(canvas, f"Active Reactant Tray:  {tray_str}", (bx + 16, by + 64), FONT, 0.58, (255, 255, 255), 1, cv2.LINE_AA)

        clr_btn = Button(bx + bw - 170, by + 14, bx + bw - 16, by + 50, "Clear Tray", "clear_tray", None, (160, 60, 60))
        self.buttons.append(clr_btn)
        cv2.rectangle(canvas, (clr_btn.x1, clr_btn.y1), (clr_btn.x2, clr_btn.y2), clr_btn.color, -1)
        cv2.putText(canvas, clr_btn.label, (clr_btn.x1 + 32, clr_btn.y1 + 24), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.rectangle(canvas, (bx + 16, by + 82), (bx + bw - 16, by + 188), (20, 24, 32), -1)
        cv2.putText(canvas, f"Product : {self.synthesis_title}", (bx + 28, by + 114), FONT, 0.62, (100, 255, 130), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Equation: {self.synthesis_eq}", (bx + 28, by + 146), FONT, 0.54, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Details : {self.synthesis_desc}", (bx + 28, by + 174), FONT, 0.48, (180, 195, 220), 1, cv2.LINE_AA)

        presets = [
            ("Water (H+O)", ["H", "H", "O"]),
            ("Table Salt (Na+Cl)", ["Na", "Cl"]),
            ("Methane (C+H)", ["C", "H", "H", "H", "H"]),
            ("Ammonia (N+H)", ["N", "H", "H", "H"]),
            ("Sulfuric Acid (H+S+O)", ["H", "S", "O"]),
            ("Rust (Fe+O)", ["Fe", "O"]),
            ("Caustic Soda (Na+O+H)", ["Na", "O", "H"]),
            ("Permanganate (K+Mn+O)", ["K", "Mn", "O"]),
        ]
        px = bx + 16
        for label, syms in presets:
            p_btn = Button(px, by + 204, px + 154, by + 248, label, "preset_rxn", syms, (55, 75, 110))
            self.buttons.append(p_btn)
            cv2.rectangle(canvas, (p_btn.x1, p_btn.y1), (p_btn.x2, p_btn.y2), p_btn.color, -1)
            cv2.putText(canvas, label, (p_btn.x1 + 8, p_btn.y1 + 27), FONT, 0.40, (240, 240, 240), 1, cv2.LINE_AA)
            px += 162

    # -------------------------------------------------------- TAB 2: Property Graphs
    def _draw_tab2_graphs(self, canvas: np.ndarray) -> None:
        prop_meta = {
            "ie1": ("First Ionization Enthalpy (kJ/mol)", (0, 220, 255), "Energy required to remove 1 mole of valence electrons: X(g) -> X+(g) + e-"),
            "ea": ("Electron Gain Affinity (kJ/mol)", (100, 255, 120), "Energy released when 1 mole of neutral atoms gains an electron: X(g) + e- -> X-(g)"),
            "radius": ("Atomic Radius (pm)", (255, 150, 80), "Covalent/metallic atomic radius in picometers (decreases across period, increases down group)"),
            "en": ("Pauling Electronegativity", (240, 110, 255), "Tendency of a bonded atom to attract shared electron density"),
        }

        x = 24
        for code, (title, col, _) in prop_meta.items():
            active = self.graph_prop == code
            btn = Button(x, 72, x + 315, 114, title.split(" (")[0], "graph_prop", code, (70, 95, 140) if active else (45, 50, 65))
            self.buttons.append(btn)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), btn.color, -1)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), col if active else (90, 90, 100), 2 if active else 1)
            cv2.putText(canvas, btn.label, (btn.x1 + 14, btn.y1 + 27), FONT, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            x += 328

        scopes = [
            ("Z1_36", "Z = 1..36 (All)"),
            ("P2", "Period 2 (Li-Ne)"),
            ("P3", "Period 3 (Na-Ar)"),
            ("P4", "Period 4 (K-Kr)"),
            ("G1", "Group 1 (Alkali)"),
            ("G2", "Group 2 (Alkaline)"),
            ("G17", "Group 17 (Halogens)"),
            ("G18", "Group 18 (Noble)"),
        ]
        sx = 24
        for sc_code, sc_label in scopes:
            active = self.graph_scope == sc_code
            btn = Button(sx, 126, sx + 155, 162, sc_label, "graph_scope", sc_code, (180, 110, 40) if active else (42, 46, 58))
            self.buttons.append(btn)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), btn.color, -1)
            cv2.putText(canvas, sc_label, (btn.x1 + 8, btn.y1 + 23), FONT, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
            sx += 164

        all_els = sorted(self.db.elements.values(), key=lambda e: e.z)
        if self.graph_scope == "Z1_36":
            plot_els = [e for e in all_els if 1 <= e.z <= 36]
        elif self.graph_scope.startswith("P"):
            p_num = safe_int(self.graph_scope[1:], 2)
            plot_els = [e for e in all_els if e.period == p_num and e.z <= 54]
        else:
            g_num = safe_int(self.graph_scope[1:], 1)
            plot_els = [e for e in all_els if e.group == g_num and e.period <= 7]

        title, line_col, subtitle = prop_meta.get(self.graph_prop, prop_meta["ie1"])
        gx0, gy0, gw, gh = 75, 185, 1245, 560
        cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (24, 28, 38), -1)
        cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (90, 105, 130), 1)

        cv2.putText(canvas, f"{title}  [{self.graph_scope}]", (gx0 + 20, gy0 + 34), FONT, 0.68, line_col, 2, cv2.LINE_AA)
        cv2.putText(canvas, subtitle, (gx0 + 20, gy0 + 60), FONT, 0.46, (190, 200, 215), 1, cv2.LINE_AA)

        if not plot_els:
            cv2.putText(canvas, "No matching elements for this filter in chemistry_data.txt", (gx0 + 40, gy0 + 220), FONT, 0.6, (180, 180, 200), 1, cv2.LINE_AA)
            return

        vals = [float(getattr(e, self.graph_prop, 0.0)) for e in plot_els]
        max_v = max(vals) if vals else 1.0
        min_v = min(0.0, min(vals)) if vals else 0.0
        span_v = max(1e-6, (max_v * 1.12) - min_v)

        px0, py0, pw, ph = gx0 + 70, gy0 + 85, gw - 105, gh - 135
        for i in range(6):
            frac = i / 5.0
            yy = int(py0 + ph - frac * ph)
            val_lbl = min_v + frac * span_v
            cv2.line(canvas, (px0, yy), (px0 + pw, yy), (45, 50, 65), 1)
            cv2.putText(canvas, f"{val_lbl:.1f}" if self.graph_prop == "en" else f"{val_lbl:.0f}", (gx0 + 10, yy + 5), FONT, 0.40, (170, 175, 190), 1, cv2.LINE_AA)

        pts_plot = []
        n = len(plot_els)
        for idx, (el, v) in enumerate(zip(plot_els, vals)):
            xx = int(px0 + (idx / max(1, n - 1)) * pw) if n > 1 else px0 + pw // 2
            yy = int(py0 + ph - ((v - min_v) / span_v) * ph)
            pts_plot.append((xx, yy, el, v))

        for i in range(len(pts_plot) - 1):
            cv2.line(canvas, pts_plot[i][:2], pts_plot[i + 1][:2], line_col, 2, cv2.LINE_AA)

        for xx, yy, el, v in pts_plot:
            c_dot = CAT_COLORS.get(el.cat, (255, 255, 255))
            cv2.circle(canvas, (xx, yy), 6, c_dot, -1, cv2.LINE_AA)
            cv2.circle(canvas, (xx, yy), 6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, el.sym, (xx - 10, yy - 12), FONT, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, el.sym, (xx - 8, py0 + ph + 24), FONT, 0.38, (200, 205, 220), 1, cv2.LINE_AA)
            val_txt = f"{v:.2f}" if self.graph_prop == "en" else f"{v:.0f}"
            cv2.putText(canvas, val_txt, (xx - 12, py0 + ph + 42), FONT, 0.32, (140, 160, 185), 1, cv2.LINE_AA)

    # -------------------------------------------------------- TAB 3: Functional Groups
    def _draw_tab3_functional(self, canvas: np.ndarray) -> None:
        sx, sy, sw, sh = 20, 72, 430, 44
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (32, 38, 52), -1)
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (0, 220, 255), 1)
        q_disp = self.fg_search if self.fg_search else "[Type on keyboard to search functional groups...]"
        cv2.putText(canvas, f"Search: {q_disp}", (sx + 12, sy + 28), FONT, 0.46, (240, 240, 240), 1, cv2.LINE_AA)

        q = self.fg_search.lower().strip()
        filtered = [
            fg for fg in self.db.functional_groups
            if not q or q in fg.name.lower() or q in fg.formula.lower() or q in fg.suffix.lower() or q in fg.example.lower()
        ]

        ly = 126
        for fg in filtered[:15]:
            active = self.selected_fg is not None and fg.code == self.selected_fg.code
            btn = Button(20, ly, 450, ly + 40, fg.name, "select_fg", fg, (190, 115, 35) if active else (40, 45, 60))
            self.buttons.append(btn)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), btn.color, -1)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), (255, 220, 120) if active else (75, 80, 95), 1)
            cv2.putText(canvas, f"{fg.name}", (btn.x1 + 10, btn.y1 + 25), FONT, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, fg.formula, (btn.x2 - 145, btn.y1 + 25), FONT, 0.42, (160, 235, 255), 1, cv2.LINE_AA)
            ly += 44

        rx, ry, rw, rh = 475, 72, 865, 725
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (28, 32, 44), -1)
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (95, 120, 165), 1)

        if self.selected_fg is None:
            cv2.putText(canvas, "No [FUNCTIONAL_GROUPS] loaded from chemistry_data.txt", (rx + 40, ry + 100), FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
            return

        fg = self.selected_fg
        cv2.putText(canvas, f"{fg.name}", (rx + 22, ry + 42), FONT, 0.82, (0, 225, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"General Formula: {fg.formula}    |    IUPAC Suffix/Prefix: {fg.suffix}", (rx + 22, ry + 78), FONT, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"IR Spectroscopy: {fg.ir_peak}    |    Classic Example: {fg.example}", (rx + 22, ry + 110), FONT, 0.50, (180, 220, 190), 1, cv2.LINE_AA)

        load_btn = Button(rx + rw - 290, ry + 18, rx + rw - 18, ry + 60, "Open in Hand Structure Drawer ->", "load_fg_to_drawer", None, (60, 140, 80))
        self.buttons.append(load_btn)
        cv2.rectangle(canvas, (load_btn.x1, load_btn.y1), (load_btn.x2, load_btn.y2), load_btn.color, -1)
        cv2.putText(canvas, load_btn.label, (load_btn.x1 + 12, load_btn.y1 + 27), FONT, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.line(canvas, (rx + 18, ry + 132), (rx + rw - 18, ry + 132), (70, 80, 100), 1)
        cv2.putText(canvas, "SELECT A REAGENT TO PROCEED WITH CHEMICAL REACTION:", (rx + 22, ry + 166), FONT, 0.56, (255, 210, 90), 2, cv2.LINE_AA)

        bx, by = rx + 22, ry + 186
        for idx, reagent in enumerate(fg.reactions.keys()):
            active = reagent == self.selected_reagent
            r_btn = Button(bx, by, bx + 260, by + 48, reagent, "select_reagent", reagent, (200, 110, 40) if active else (48, 56, 78))
            self.buttons.append(r_btn)
            cv2.rectangle(canvas, (r_btn.x1, r_btn.y1), (r_btn.x2, r_btn.y2), r_btn.color, -1)
            cv2.rectangle(canvas, (r_btn.x1, r_btn.y1), (r_btn.x2, r_btn.y2), (255, 230, 130) if active else (95, 105, 130), 2 if active else 1)
            cv2.putText(canvas, f"+ {reagent}", (r_btn.x1 + 12, r_btn.y1 + 30), FONT, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            bx += 276
            if (idx + 1) % 3 == 0:
                bx = rx + 22
                by += 60

        out_y = ry + 390
        cv2.rectangle(canvas, (rx + 22, out_y), (rx + rw - 22, ry + rh - 24), (18, 22, 30), -1)
        cv2.rectangle(canvas, (rx + 22, out_y), (rx + rw - 22, ry + rh - 24), (80, 180, 120), 1)

        if self.selected_reagent in fg.reactions:
            prod, eq, mech = fg.reactions[self.selected_reagent]
            cv2.putText(canvas, "REACTION PATHWAY & PRODUCT PREDICTION:", (rx + 40, out_y + 40), FONT, 0.55, (140, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Reactants :  {fg.name}  +  {self.selected_reagent}", (rx + 40, out_y + 85), FONT, 0.56, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Product   :  {prod}", (rx + 40, out_y + 135), FONT, 0.68, (90, 255, 130), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"Equation  :  {eq}", (rx + 40, out_y + 190), FONT, 0.58, (0, 225, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Mechanism :  {mech}", (rx + 40, out_y + 240), FONT, 0.54, (255, 200, 110), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Add more reactions anytime under [REACTIONS] in chemistry_data.txt!", (rx + 40, out_y + 295), FONT, 0.42, (140, 155, 175), 1, cv2.LINE_AA)

    # -------------------------------------------------------- TAB 4: Hand Structure Drawer
    def _draw_tab4_structure_drawer(
        self,
        canvas: np.ndarray,
        cam_frame: Optional[np.ndarray],
        hand_pts_list: List[np.ndarray],
        hand_lms: list,
        now: float,
    ) -> None:
        sx, sy, sw, sh = 16, 70, 280, 730
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (28, 32, 44), -1)
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), (90, 110, 145), 1)

        cv2.putText(canvas, "ATOM & GROUP STAMPS", (sx + 14, sy + 28), FONT, 0.50, (0, 220, 255), 1, cv2.LINE_AA)
        ax, ay = sx + 14, sy + 42
        for idx, sym in enumerate(MolecularCanvas.ATOM_PALETTE):
            active = self.mol.selected_atom_sym == sym
            btn = Button(ax, ay, ax + 80, ay + 38, sym, "select_atom", sym, (200, 115, 35) if active else (48, 54, 72))
            self.buttons.append(btn)
            cv2.rectangle(canvas, (btn.x1, btn.y1), (btn.x2, btn.y2), btn.color, -1)
            cv2.putText(canvas, sym, (btn.x1 + 14, btn.y1 + 25), FONT, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            ax += 86
            if (idx + 1) % 3 == 0:
                ax = sx + 14
                ay += 44

        cv2.putText(canvas, "STAMP RINGS (OR 2-HAND PINCH)", (sx + 14, sy + 195), FONT, 0.46, (255, 210, 90), 1, cv2.LINE_AA)
        ry = sy + 210
        for label, sides, arom in MolecularCanvas.RING_PRESETS:
            r_btn = Button(sx + 14, ry, sx + sw - 14, ry + 36, label, "spawn_preset_ring", (sides, arom), (50, 75, 110))
            self.buttons.append(r_btn)
            cv2.rectangle(canvas, (r_btn.x1, r_btn.y1), (r_btn.x2, r_btn.y2), r_btn.color, -1)
            cv2.putText(canvas, label, (r_btn.x1 + 14, r_btn.y1 + 24), FONT, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            ry += 42

        u_btn = Button(sx + 14, sy + 390, sx + 132, sy + 430, "Undo ('u')", "undo_mol", None, (90, 90, 110))
        c_btn = Button(sx + 144, sy + 390, sx + sw - 14, sy + 430, "Clear ('c')", "clear_mol", None, (160, 60, 60))
        self.buttons.extend([u_btn, c_btn])
        for b in (u_btn, c_btn):
            cv2.rectangle(canvas, (b.x1, b.y1), (b.x2, b.y2), b.color, -1)
            cv2.putText(canvas, b.label, (b.x1 + 14, b.y1 + 26), FONT, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        guide = [
            "HAND & MOUSE CONTROLS:",
            "- 1-Hand Pinch & Drag:",
            "  Draws 30/60/120 deg bond",
            "- 1-Hand Tap Bond Midpoint:",
            "  Cycles 1x / 2x / 3x bond",
            "- 1-Hand Tap Atom Vertex:",
            "  Stamps selected group",
            "- 2-Hand Pinch & Stretch:",
            "  Spawns Ring between hands",
            "- Peace Sign (Idx+Mid):",
            "  Erases atom or bond",
        ]
        gy = sy + 462
        for gl in guide:
            cv2.putText(canvas, gl, (sx + 14, gy), FONT, 0.40, (200, 210, 225), 1, cv2.LINE_AA)
            gy += 23

        cx0, cy0, cw, ch = 310, 70, 1034, 730
        cv2.rectangle(canvas, (cx0, cy0), (cx0 + cw, cy0 + ch), (18, 22, 30), -1)

        if cam_frame is not None and cam_frame.size > 0:
            try:
                cam_resized = cv2.resize(cam_frame, (cw, ch))
                if self.mp_draw and self.mp_hands:
                    for lm in hand_lms:
                        self.mp_draw.draw_landmarks(cam_resized, lm, self.mp_hands.HAND_CONNECTIONS)
                cv2.addWeighted(
                    canvas[cy0 : cy0 + ch, cx0 : cx0 + cw],
                    0.65,
                    cam_resized,
                    0.35,
                    0,
                    canvas[cy0 : cy0 + ch, cx0 : cx0 + cw],
                )
            except cv2.error:
                pass

        cv2.rectangle(canvas, (cx0, cy0), (cx0 + cw, cy0 + ch), (90, 125, 175), 1)

        mapped_hands = []
        for idx, pts in enumerate(hand_pts_list[:2]):
            if pts is None or len(pts) < 21:
                continue
            ix = self.fx[idx](float(cx0 + pts[8][0] * cw), now)
            iy = self.fy[idx](float(cy0 + pts[8][1] * ch), now)
            tx = float(cx0 + pts[4][0] * cw)
            ty = float(cy0 + pts[4][1] * ch)
            px, py = (ix + tx) * 0.5, (iy + ty) * 0.5
            hs = math.hypot((pts[0][0] - pts[9][0]) * cw, (pts[0][1] - pts[9][1]) * ch) + 1e-6
            r_pinch = math.hypot(ix - tx, iy - ty) / hs
            prev_p = self.hand_pinch[idx]
            if not prev_p and r_pinch < PINCH_ON:
                self.hand_pinch[idx] = True
            elif prev_p and r_pinch > PINCH_OFF:
                self.hand_pinch[idx] = False

            pts_px = np.array([(cx0 + p[0] * cw, cy0 + p[1] * ch) for p in pts])
            up = {k: is_finger_extended(pts_px, t, p, m) for k, (t, p, m) in FINGERS.items()}
            mapped_hands.append((px, py, (ix, iy), self.hand_pinch[idx], prev_p, up))

        if len(mapped_hands) == 2 and mapped_hands[0][3] and mapped_hands[1][3]:
            p0 = (mapped_hands[0][0], mapped_hands[0][1])
            p1 = (mapped_hands[1][0], mapped_hands[1][1])
            mid = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
            rad = max(35.0, dist(p0, p1) * 0.5)
            ang0 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            n_s = max(3, self.mol.ring_sides)
            self.mol.dual_ring_preview = np.array(
                [[mid[0] + rad * math.cos(ang0 + 2 * math.pi * i / n_s), mid[1] + rad * math.sin(ang0 + 2 * math.pi * i / n_s)] for i in range(n_s)]
            )
        else:
            if self.mol.dual_ring_preview is not None:
                self.mol.spawn_ring(self.mol.dual_ring_preview, self.mol.ring_aromatic)
                self.mol.dual_ring_preview = None

            if len(mapped_hands) >= 1:
                px, py, idx_pos, is_p, was_p, up = mapped_hands[0]
                if up["index"] and up["middle"] and not up["ring"] and not up["pinky"] and not is_p:
                    self.mol.erase_at(idx_pos)
                    cv2.circle(canvas, (int(idx_pos[0]), int(idx_pos[1])), 16, (0, 0, 255), 2, cv2.LINE_AA)
                elif is_p and not was_p:
                    for b in list(self.buttons):
                        if b.contains(int(px), int(py)):
                            self._trigger_button(b)
                            break
                    else:
                        if px > cx0 and py > cy0:
                            self.mol.start_stroke((px, py))
                elif is_p and was_p:
                    self.mol.move_stroke((px, py))
                elif not is_p and was_p:
                    self.mol.end_stroke()

                c_cur = (0, 255, 120) if is_p else (0, 220, 255)
                cv2.circle(canvas, (int(px), int(py)), 9, c_cur, -1 if is_p else 2, cv2.LINE_AA)

        self.mol._sanitize_bonds()
        for b in self.mol.bonds:
            a1, a2 = self.mol.atoms[b.u], self.mol.atoms[b.v]
            p1, p2 = np.array([a1.x, a1.y]), np.array([a2.x, a2.y])
            v = p2 - p1
            L = float(np.linalg.norm(v)) + 1e-6
            perp = np.array([-v[1] / L, v[0] / L]) * 6.0

            if b.order == 1:
                cv2.line(canvas, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (235, 240, 245), 3, cv2.LINE_AA)
            elif b.order == 2:
                cv2.line(canvas, (int(p1[0] + perp[0]), int(p1[1] + perp[1])), (int(p2[0] + perp[0]), int(p2[1] + perp[1])), (100, 240, 255), 3, cv2.LINE_AA)
                cv2.line(canvas, (int(p1[0] - perp[0]), int(p1[1] - perp[1])), (int(p2[0] - perp[0]), int(p2[1] - perp[1])), (100, 240, 255), 3, cv2.LINE_AA)
            else:
                cv2.line(canvas, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 160, 255), 2, cv2.LINE_AA)
                cv2.line(canvas, (int(p1[0] + perp[0] * 1.3), int(p1[1] + perp[1] * 1.3)), (int(p2[0] + perp[0] * 1.3), int(p2[1] + perp[1] * 1.3)), (255, 160, 255), 2, cv2.LINE_AA)
                cv2.line(canvas, (int(p1[0] - perp[0] * 1.3), int(p1[1] - perp[1] * 1.3)), (int(p2[0] - perp[0] * 1.3), int(p2[1] - perp[1] * 1.3)), (255, 160, 255), 2, cv2.LINE_AA)

        if (
            self.mol.drag_start_idx is not None
            and 0 <= self.mol.drag_start_idx < len(self.mol.atoms)
            and self.mol.drag_curr_pos is not None
        ):
            a0 = self.mol.atoms[self.mol.drag_start_idx]
            p2 = self.mol.drag_curr_pos
            cv2.line(canvas, (int(a0.x), int(a0.y)), (int(p2[0]), int(p2[1])), (0, 255, 180), 2, cv2.LINE_AA)
            cv2.circle(canvas, (int(p2[0]), int(p2[1])), 7, (0, 255, 180), 2, cv2.LINE_AA)

        if self.mol.dual_ring_preview is not None:
            pts_i = self.mol.dual_ring_preview.astype(np.int32)
            cv2.polylines(canvas, [pts_i], True, (0, 255, 255), 3, cv2.LINE_AA)

        atom_cols = {
            "C": (180, 180, 180),
            "O": (80, 80, 255),
            "OH": (80, 80, 255),
            "COOH": (80, 120, 255),
            "N": (255, 150, 60),
            "NH2": (255, 150, 60),
            "Cl": (80, 230, 80),
            "Br": (60, 120, 200),
        }
        for a in self.mol.atoms:
            ax_i, ay_i = int(a.x), int(a.y)
            c_at = atom_cols.get(a.symbol, (220, 220, 220))
            if a.symbol == "C":
                cv2.circle(canvas, (ax_i, ay_i), 5, c_at, -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (ax_i, ay_i), 16, (24, 28, 38), -1, cv2.LINE_AA)
                cv2.circle(canvas, (ax_i, ay_i), 16, c_at, 2, cv2.LINE_AA)
                off_x = -8 * len(a.symbol)
                cv2.putText(canvas, a.symbol, (ax_i + off_x, ay_i + 6), FONT, 0.50, c_at, 2, cv2.LINE_AA)

        cv2.rectangle(canvas, (cx0 + 12, cy0 + 12), (cx0 + cw - 12, cy0 + 62), (25, 30, 42), -1)
        cv2.putText(
            canvas,
            f"Live Molecular Formula: {self.mol.molecular_formula()}   |   Active Stamp: {self.mol.selected_atom_sym}   |   {self.mol.status}",
            (cx0 + 24, cy0 + 43),
            FONT,
            0.50,
            (120, 240, 180),
            1,
            cv2.LINE_AA,
        )

    def render(self, cam_frame: Optional[np.ndarray], hand_pts_list: List[np.ndarray], hand_lms: list, now: float) -> np.ndarray:
        canvas = np.full((WIN_H, WIN_W, 3), (18, 20, 28), dtype=np.uint8)
        self.buttons.clear()
        self._draw_top_nav(canvas)

        if self.tab == 1:
            self._draw_tab1_periodic(canvas)
        elif self.tab == 2:
            self._draw_tab2_graphs(canvas)
        elif self.tab == 3:
            self._draw_tab3_functional(canvas)
        elif self.tab == 4:
            self._draw_tab4_structure_drawer(canvas, cam_frame, hand_pts_list, hand_lms, now)
        return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive Chemistry Lab & Hand Structure Studio")
    ap.add_argument("--data-file", type=Path, default=DEFAULT_TXT_PATH, help="Path to chemistry_data.txt")
    ap.add_argument("--camera", type=int, default=0, help="Webcam index for Tab 4 hand drawing")
    args = ap.parse_args()

    db = ChemistryTxtDatabase(args.data_file)

    mp_hands = mp_draw = hands_ctx = None
    try:
        import mediapipe as mp
        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
        hands_ctx = mp_hands.Hands(
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
        )
    except Exception as e:
        logger.info("MediaPipe Hands unavailable (%s); Tab 4 will work in Mouse Drawing mode.", e)

    cap = None
    try:
        if args.camera >= 0:
            cap = cv2.VideoCapture(args.camera)
            if not cap.isOpened():
                cap.release()
                cap = None
    except Exception:
        cap = None

    app = ChemStudioApp(db, cap, mp_hands, mp_draw)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, WIN_W, WIN_H)
    cv2.setMouseCallback(WINDOW, app.on_mouse)

    try:
        while True:
            now = time.monotonic()
            cam_frame = None
            hand_pts_list: List[np.ndarray] = []
            hand_lms = []

            if app.tab == 4 and cap is not None:
                try:
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        cam_frame = cv2.flip(frame, 1)
                        if hands_ctx is not None:
                            rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
                            rgb.flags.writeable = False
                            res = hands_ctx.process(rgb)
                            if res.multi_hand_landmarks:
                                for lm in res.multi_hand_landmarks:
                                    if len(lm.landmark) >= 21:
                                        hand_lms.append(lm)
                                        hand_pts_list.append(
                                            np.array([(p.x, p.y) for p in lm.landmark], dtype=np.float64)
                                        )
                except Exception as e:
                    logger.debug("Camera/MediaPipe frame error ignored: %s", e)

            ui = app.render(cam_frame, hand_pts_list, hand_lms, now)
            cv2.imshow(WINDOW, ui)

            key = cv2.waitKey(16) & 0xFF
            if key == 27:  # Esc to quit
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")) and (app.tab != 3 or not app.fg_search):
                app.tab = key - ord("0")
                app.mouse_down = False
            elif key in (ord("r"), ord("R")) and app.tab != 3:
                app.reload_txt_database()
            elif app.tab == 3:
                if key in (8, 127):  # Backspace
                    app.fg_search = app.fg_search[:-1]
                elif 32 <= key <= 126:
                    app.fg_search += chr(key)
            elif app.tab == 4:
                if key == ord("c"):
                    app.mol.clear()
                elif key == ord("u"):
                    app.mol.undo()

            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if hands_ctx is not None:
            try:
                hands_ctx.close()
            except Exception:
                pass
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
