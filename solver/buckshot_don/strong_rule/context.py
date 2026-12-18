from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from ..core import ADRENALINE, LIVE, BLANK


def _key(action: dict) -> tuple:
    return (action.get("type"), action.get("target"), action.get("item"), action.get("steal"))


@dataclass(frozen=True)
class TacticalContext:
    observation: dict
    legal_actions: List[dict]
    hp: int
    max_hp: int
    dealer_hp: int
    dealer_max_hp: int
    live: float
    blank: float
    shells: int
    p_live: float
    known_current: Optional[int]
    self_items: Dict[str, int]
    dealer_items: Dict[str, int]
    self_cuffed: bool
    dealer_cuffed: bool
    sawed_active: bool
    stage: int
    group: int
    load: int
    turn: int

    @property
    def missing_hp(self) -> int:
        return max(0, self.max_hp - self.hp)

    @property
    def known_live(self) -> bool:
        return self.known_current == LIVE

    @property
    def known_blank(self) -> bool:
        return self.known_current == BLANK

    @property
    def current_unknown(self) -> bool:
        return self.known_current is None

    @property
    def preserve_items_after_stage(self) -> bool:
        return self.stage == 3

    def find(self, *, type_: str, target=None, item=None, steal=None) -> Optional[dict]:
        for action in self.legal_actions:
            if action.get("type") != type_:
                continue
            if target is not None and action.get("target") != target:
                continue
            if item is not None and action.get("item") != item:
                continue
            if steal is not None and action.get("steal") != steal:
                continue
            return action
        return None

    def effective_item_action(self, item: str) -> Optional[dict]:
        """Prefer our own item; otherwise steal that item with Adrenaline and use it."""
        direct = self.find(type_="USE_ITEM", item=item)
        if direct is not None:
            return direct
        if self.self_items.get(ADRENALINE, 0) and self.dealer_items.get(item, 0):
            return self.find(type_="USE_ITEM", item=ADRENALINE, steal=item)
        return None

    @staticmethod
    def build(observation: dict, legal_actions: List[dict]) -> "TacticalContext":
        known = observation.get("known_shells") or {}
        current = known.get(0, known.get("0"))
        if current is not None:
            current = int(current)
        else:
            # Never infer certainty from physical/live-count fields.  After an
            # unknown Inverter those counts can vary across public-belief worlds.
            # Probability 0/1, however, is genuine public certainty.
            p_now = float(observation.get("current_live_probability", 0.0))
            if p_now <= 1e-12:
                current = BLANK
            elif p_now >= 1.0 - 1e-12:
                current = LIVE

        return TacticalContext(
            observation=observation,
            legal_actions=legal_actions,
            hp=int(observation.get("self_hp", 0)),
            max_hp=int(observation.get("self_max_hp", 0)),
            dealer_hp=int(observation.get("opponent_hp", 0)),
            dealer_max_hp=int(observation.get("opponent_max_hp", 0)),
            live=float(observation.get("live_remaining", 0.0)),
            blank=float(observation.get("blank_remaining", 0.0)),
            shells=int(observation.get("shells_remaining", 0)),
            p_live=float(observation.get("current_live_probability", 0.0)),
            known_current=current,
            self_items={str(k): int(v) for k, v in (observation.get("self_items") or {}).items()},
            dealer_items={str(k): int(v) for k, v in (observation.get("opponent_items") or {}).items()},
            self_cuffed=bool(observation.get("self_cuffed")),
            dealer_cuffed=bool(observation.get("opponent_cuffed")),
            sawed_active=bool(observation.get("self_sawed_active")),
            stage=int(observation.get("stage_index", 1)),
            group=int(observation.get("group_index", 1)),
            load=int(observation.get("load_index", 1)),
            turn=int(observation.get("turn_index", 0)),
        )
