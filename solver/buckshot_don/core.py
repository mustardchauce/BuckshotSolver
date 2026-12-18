from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from collections import Counter, OrderedDict
from typing import Optional, Dict, List, Tuple, Any, Callable
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
import atexit
import copy
import gc
import os
import math
import multiprocessing
import random
import time

try:
    import psutil  # 可选：用于实时内存保护和进度显示
except Exception:  # pragma: no cover - 没安装时仍可运行，只关闭系统内存监控
    psutil = None

class BoundedCache(OrderedDict):
    """有容量上限的搜索缓存。

    缓存只影响速度，不影响搜索答案。达到上限时淘汰最久未使用条目，
    用重复计算换取稳定内存，避免单次 decision 的数百万状态把机器内存耗尽。
    """

    def __init__(self, max_entries: int = 0):
        super().__init__()
        self.max_entries = max(0, int(max_entries or 0))
        self.evictions = 0

    def __getitem__(self, key):
        value = super().__getitem__(key)
        try:
            self.move_to_end(key)
        except Exception:
            pass
        return value

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key, value):
        if self.max_entries <= 0:
            return
        if key in self:
            super().__setitem__(key, value)
            self.move_to_end(key)
            return
        super().__setitem__(key, value)
        while len(self) > self.max_entries:
            self.popitem(last=False)
            self.evictions += 1

    def trim_to(self, target_entries: int) -> int:
        target = max(0, int(target_entries))
        removed = 0
        while len(self) > target:
            self.popitem(last=False)
            self.evictions += 1
            removed += 1
        return removed

    def disable_and_clear(self) -> int:
        removed = len(self)
        self.clear()
        self.max_entries = 0
        return removed


# ---------- 常量 ----------

PLAYER = "PLAYER"
DEALER = "DEALER"

LIVE = 1
BLANK = 0

SELF = "SELF"
OPPONENT = "OPPONENT"

BEER = "BEER"
CIGARETTE = "CIGARETTE"
HANDSAW = "HANDSAW"
HANDCUFFS = "HANDCUFFS"
MAGNIFIER = "MAGNIFIER"
ADRENALINE = "ADRENALINE"
BURNER_PHONE = "BURNER_PHONE"
EXPIRED_MEDICINE = "EXPIRED_MEDICINE"
INVERTER = "INVERTER"

ITEM_POOL = (
    BEER, CIGARETTE, HANDSAW, HANDCUFFS, MAGNIFIER,
    ADRENALINE, BURNER_PHONE, EXPIRED_MEDICINE, INVERTER,
)

ITEM_ZH = {
    BEER: "啤酒",
    CIGARETTE: "香烟",
    HANDSAW: "手锯",
    HANDCUFFS: "手铐",
    MAGNIFIER: "放大镜",
    ADRENALINE: "肾上腺素",
    BURNER_PHONE: "一次性电话",
    EXPIRED_MEDICINE: "过期药",
    INVERTER: "逆转器",
}

ROLE_ZH = {PLAYER: "玩家", DEALER: "庄家"}
SHELL_ZH = {LIVE: "实弹", BLANK: "空弹"}
TARGET_ZH = {SELF: "自己", OPPONENT: "对手"}

ITEM_VALUE = {
    BEER: 2.4,
    CIGARETTE: 1.3,
    HANDSAW: 3.0,
    HANDCUFFS: 3.4,
    MAGNIFIER: 2.5,
    ADRENALINE: 3.8,
    BURNER_PHONE: 1.8,
    EXPIRED_MEDICINE: 0.9,
    INVERTER: 2.9,
}

BASELINE_ITEM_VALUE = dict(ITEM_VALUE)

SEARCH_PRESETS = {
    "baseline": {
        "description": "原始 v4.x 配置。",
        "item_value": BASELINE_ITEM_VALUE,
        "search": {},
        "low_hp_penalty_1": 0.0,
        "low_hp_penalty_2": 0.0,
    },
    "balanced": {
        "description": "平衡版：更重视保命、信息、手铐，但仍保留推进阶段能力。",
        "item_value": {
            BEER: 2.5,
            CIGARETTE: 2.3,
            HANDSAW: 3.2,
            HANDCUFFS: 4.0,
            MAGNIFIER: 3.0,
            ADRENALINE: 4.0,
            BURNER_PHONE: 2.2,
            EXPIRED_MEDICINE: 1.0,
            INVERTER: 2.8,
        },
        "search": {
            "death_penalty": -1250.0,
            "stage_win_reward": 130.0,
            "group_reward": 300.0,
            "stage_index_reward": 35.0,
            "hp_weight": 16.0,
            "hp_diff_weight": 5.0,
            "dealer_low_hp_weight": 7.0,
            "item_weight": 1.0,
            "turn_bonus": 4.0,
            "opponent_cuffed_bonus": 10.0,
            "self_cuffed_penalty": -16.0,
            "sawed_bonus": 4.0,
            "preserve_items_after_stage": True,
            "stage_end_hp_weight": 0.0,
            "stage_threshold_excess_prob_weight": 100.0,
            "stage_until_end_mode": False,
            "finish_dealer_turn_at_leaf": True,
        },
        "low_hp_penalty_1": 180.0,
        "low_hp_penalty_2": 45.0,
    },
    "survival": {
        "description": "保命版：重点减少 0 阶段/1 阶段暴毙。",
        "item_value": {
            BEER: 2.6,
            CIGARETTE: 3.0,
            HANDSAW: 3.0,
            HANDCUFFS: 4.2,
            MAGNIFIER: 3.2,
            ADRENALINE: 4.0,
            BURNER_PHONE: 2.4,
            EXPIRED_MEDICINE: 1.0,
            INVERTER: 2.6,
        },
        "search": {
            "death_penalty": -1400.0,
            "stage_win_reward": 115.0,
            "group_reward": 260.0,
            "stage_index_reward": 30.0,
            "hp_weight": 20.0,
            "hp_diff_weight": 3.0,
            "dealer_low_hp_weight": 5.0,
            "item_weight": 1.1,
            "turn_bonus": 4.0,
            "opponent_cuffed_bonus": 12.0,
            "self_cuffed_penalty": -20.0,
            "sawed_bonus": 3.5,
        },
        "low_hp_penalty_1": 220.0,
        "low_hp_penalty_2": 60.0,
    },
    "stage_push": {
        "description": "推阶段版：更激进地追求赢阶段，可能牺牲低尾稳定性。",
        "item_value": {
            BEER: 2.3,
            CIGARETTE: 1.6,
            HANDSAW: 3.7,
            HANDCUFFS: 3.6,
            MAGNIFIER: 2.7,
            ADRENALINE: 3.8,
            BURNER_PHONE: 1.8,
            EXPIRED_MEDICINE: 0.8,
            INVERTER: 3.2,
        },
        "search": {
            "death_penalty": -1000.0,
            "stage_win_reward": 150.0,
            "group_reward": 320.0,
            "stage_index_reward": 45.0,
            "hp_weight": 10.0,
            "hp_diff_weight": 8.0,
            "dealer_low_hp_weight": 10.0,
            "item_weight": 0.75,
            "turn_bonus": 3.0,
            "opponent_cuffed_bonus": 8.0,
            "self_cuffed_penalty": -12.0,
            "sawed_bonus": 5.0,
        },
        "low_hp_penalty_1": 120.0,
        "low_hp_penalty_2": 30.0,
    },
}

def available_presets() -> list[str]:
    return list(SEARCH_PRESETS.keys())

def _resolve_preset_dict(preset: str = "baseline", preset_config: Optional[dict] = None) -> dict:
    """
    返回合并后的 preset dict。

    preset_config 可以来自 JSON，例如：
    {
      "name": "adaptive_round3",
      "base_preset": "balanced",
      "search": {"hp_weight": 18.0},
      "item_value": {"CIGARETTE": 2.8},
      "low_hp_penalty_1": 210,
      "low_hp_penalty_2": 55
    }
    """
    if preset_config:
        base_name = preset_config.get("base_preset") or preset_config.get("base") or preset or "baseline"
    else:
        base_name = preset

    if base_name not in SEARCH_PRESETS:
        raise ValueError(f"未知 preset={base_name!r}，可选：{available_presets()}")

    base = SEARCH_PRESETS[base_name]
    merged = {
        "name": preset_config.get("name", base_name) if preset_config else base_name,
        "description": preset_config.get("description", base.get("description", "")) if preset_config else base.get("description", ""),
        "item_value": dict(base.get("item_value", BASELINE_ITEM_VALUE)),
        "search": dict(base.get("search", {})),
        "low_hp_penalty_1": float(base.get("low_hp_penalty_1", 0.0)),
        "low_hp_penalty_2": float(base.get("low_hp_penalty_2", 0.0)),
    }

    if preset_config:
        if "item_value" in preset_config and isinstance(preset_config["item_value"], dict):
            for k, v in preset_config["item_value"].items():
                if k in ITEM_POOL:
                    merged["item_value"][k] = float(v)
        if "search" in preset_config and isinstance(preset_config["search"], dict):
            for k, v in preset_config["search"].items():
                merged["search"][k] = float(v)
        if "low_hp_penalty_1" in preset_config:
            merged["low_hp_penalty_1"] = float(preset_config["low_hp_penalty_1"])
        if "low_hp_penalty_2" in preset_config:
            merged["low_hp_penalty_2"] = float(preset_config["low_hp_penalty_2"])

    return merged

def apply_item_value_preset(preset: str, preset_config: Optional[dict] = None) -> None:
    """把全局 ITEM_VALUE 切到指定 preset / 自定义配置。每个 worker 进程内单独调用。"""
    resolved = _resolve_preset_dict(preset, preset_config)
    ITEM_VALUE.clear()
    ITEM_VALUE.update(resolved["item_value"])

def build_search_config(depth: int, max_branch: int, preset: str = "baseline", preset_config: Optional[dict] = None) -> SearchConfig:
    resolved = _resolve_preset_dict(preset, preset_config)
    cfg = SearchConfig(depth=depth, max_branch_actions=max_branch)
    for k, v in resolved.get("search", {}).items():
        setattr(cfg, k, v)
    cfg.low_hp_penalty_1 = float(resolved.get("low_hp_penalty_1", 0.0))
    cfg.low_hp_penalty_2 = float(resolved.get("low_hp_penalty_2", 0.0))
    return cfg


def item_multiset_signature(items: List[str] | Tuple[str, ...]) -> Tuple[Tuple[str, int], ...]:
    return tuple(sorted(Counter(items).items()))


def unique_item_order_count(items: List[str] | Tuple[str, ...]) -> int:
    """重复道具只算一次的唯一排列数。"""
    n = len(items)
    if n <= 1:
        return 1
    out = math.factorial(n)
    for count in Counter(items).values():
        out //= math.factorial(count)
    return int(out)


@lru_cache(maxsize=512)
def _unique_item_orders_cached(
    signature: Tuple[Tuple[str, int], ...],
    limit: int,
) -> Tuple[Tuple[str, ...], ...]:
    """按多重集合生成唯一排列；结果跨搜索节点复用。"""
    if not signature:
        return (tuple(),)
    counter = {k: int(v) for k, v in signature}
    keys = tuple(k for k, _ in signature)
    n = sum(counter.values())
    out: List[Tuple[str, ...]] = []
    path: List[str] = []

    def backtrack() -> None:
        if len(out) >= limit:
            return
        if len(path) == n:
            out.append(tuple(path))
            return
        for k in keys:
            if counter[k] <= 0:
                continue
            counter[k] -= 1
            path.append(k)
            backtrack()
            path.pop()
            counter[k] += 1
            if len(out) >= limit:
                return

    backtrack()
    return tuple(out)


def unique_item_orders_limited(items: List[str], limit: int = 50000) -> List[Tuple[str, ...]]:
    """
    有重复道具的唯一排列，最多 limit 个。

    v5.9 默认上限覆盖 8 个不同道具的 8!，并缓存同一多重集合的排列，
    避免每个搜索节点重复回溯生成。
    """
    items = list(items)
    if not items:
        return [tuple()]
    limit = max(1, int(limit))
    orders = _unique_item_orders_cached(item_multiset_signature(items), limit)
    return list(orders) or [tuple(items)]

def item_order_zh(order: Tuple[str, ...] | List[str]) -> str:
    return ", ".join(item_zh(x) for x in order) if order else "无"


def item_zh(item: str) -> str:
    return ITEM_ZH.get(item, item)

def role_zh(role: str) -> str:
    return ROLE_ZH.get(role, role)

def shell_zh(shell: int) -> str:
    return SHELL_ZH.get(shell, "未知")

def target_zh(target: str) -> str:
    return TARGET_ZH.get(target, target)

# ---------- 动作 ----------

@dataclass(frozen=True)
class Action:
    type: str
    target: Optional[str] = None
    item: Optional[str] = None
    steal: Optional[str] = None

    def key(self) -> tuple:
        return (self.type, self.target, self.item, self.steal)

    def zh(self) -> str:
        if self.type == "SHOOT":
            return f"开枪 → {target_zh(self.target or '')}"
        if self.type == "USE_ITEM":
            if self.steal:
                return f"使用{item_zh(self.item or '')}偷{item_zh(self.steal)}并立即使用"
            return f"使用{item_zh(self.item or '')}"
        return self.type

    def to_dict(self) -> dict:
        return {"type": self.type, "target": self.target, "item": self.item, "steal": self.steal}

    @staticmethod
    def from_dict(data: dict) -> "Action":
        return Action(data.get("type"), data.get("target"), data.get("item"), data.get("steal"))

def shoot_self() -> Action:
    return Action("SHOOT", target=SELF)

def shoot_opponent() -> Action:
    return Action("SHOOT", target=OPPONENT)

def use_item(item: str, steal: Optional[str] = None) -> Action:
    return Action("USE_ITEM", item=item, steal=steal)

# ---------- 配置 ----------

@dataclass
class GameConfig:
    max_item_slots: int = 8
    min_hp: int = 2
    max_hp: int = 4
    min_item_draw: int = 2
    max_item_draw: int = 5
    min_shells: int = 2
    max_shells: int = 8

    clear_items_stage_1_to_2: bool = True
    clear_items_stage_2_to_3: bool = True
    keep_items_group_3_to_next_1: bool = True
    player_starts_each_load: bool = True

    expired_medicine_success_prob: float = 0.5
    expired_medicine_heal: int = 2
    expired_medicine_fail_damage: int = 1
    handsaw_damage: int = 2
    normal_damage: int = 1

    burner_phone_can_reveal_current: bool = False
    burner_phone_consumed_when_no_valid_target: bool = True
    adrenaline_can_steal_adrenaline: bool = False
    adrenaline_can_steal_handcuffs_if_target_cuffed: bool = False

    max_episode_steps: int = 500

    # v5.6：当前阶段战术搜索用。
    # True 时，玩家击杀庄家赢下当前小阶段后，环境直接视为终止，
    # 不继续模拟下一小阶段/下一大阶段。
    stop_at_stage_win: bool = False

@dataclass
class SearchConfig:
    depth: int = 4
    max_branch_actions: int = 10
    discount: float = 0.995
    action_cost: float = 0.015

    death_penalty: float = -1000.0
    stage_win_reward: float = 120.0
    group_reward: float = 300.0
    stage_index_reward: float = 35.0
    hp_weight: float = 12.0
    hp_diff_weight: float = 6.0
    dealer_low_hp_weight: float = 8.0
    item_weight: float = 0.8

    # v5.6：阶段末道具价值权重。
    # player_item_weight / dealer_item_weight 用于普通启发式；
    # stage_end_* 用于“当前阶段已胜利”时，在能赢的基础上偏向保留己方高价值道具、减少对方高价值道具。
    player_item_weight: float = 0.8
    dealer_item_weight: float = 0.35
    stage_end_player_item_weight: float = 1.25
    stage_end_dealer_item_weight: float = 0.75
    stage_end_hp_weight: float = 8.0

    # v5.7：当前阶段字典序/分层目标。
    # 先按当前阶段胜率筛选；若存在胜率 >= 阈值的动作，只在这些动作里比较价值。
    # 只有 preserve_items_after_stage=True 时，阶段末道具价值才参与比较。
    use_stage_threshold_policy: bool = True
    stage_win_probability_threshold: float = 0.90
    preserve_items_after_stage: bool = False

    # v5.8：当前阶段搜索到阶段结束。
    # v5.12 默认关闭；训练默认按 --depth 搜索，并在叶子若停在庄家半回合则补完庄家阶段。
    stage_until_end_mode: bool = False
    stage_until_end_max_actions: int = 40

    # v5.12：90% 阈值后的分数 = 阶段末质量 + (胜率 - 阈值) * 权重。
    # 默认 100 表示“高出 10% 胜率”约等价于 10 分阶段末质量，
    # 大约相当于保留两到三个中高价值道具。
    stage_threshold_excess_prob_weight: float = 100.0

    # v5.12：如果深度耗尽时还停在庄家回合，额外把庄家阶段模拟到结束/换回玩家再评分，
    # 避免“庄家用了一半道具”这种半截局面直接被启发式打分。
    finish_dealer_turn_at_leaf: bool = True
    finish_dealer_turn_max_actions: int = 12

    # v5.8/v5.11：庄家道具顺序不确定。
    # False：沿用状态里的道具顺序，庄家动作确定。
    # True ：把庄家道具顺序视为隐藏随机变量。
    dealer_item_order_uncertain: bool = False
    # fast_distribution：不枚举 8!，直接按“随机顺序下第一个满足条件的道具”生成动作概率分布。
    # permutation：保留旧版完整唯一排列枚举，最精确但非常慢。
    dealer_item_order_model: str = "fast_distribution"
    dealer_item_order_permutation_limit: int = 50000

    turn_bonus: float = 3.0
    opponent_cuffed_bonus: float = 8.0
    self_cuffed_penalty: float = -12.0
    sawed_bonus: float = 4.0

    # v5.2：修正搜索器对“未知弹先手锯/手锯后打自己”的过度乐观。
    # 这些不是游戏规则，而是搜索评分的风险修正。
    blind_handsaw_penalty: float = 35.0
    sawed_self_unknown_penalty: float = 160.0
    sawed_self_known_live_penalty: float = 600.0

    # 直接实例化 SearchConfig 时也必须存在；旧版只有 build_search_config 动态添加，
    # 会导致测试/第三方代码 AttributeError。
    low_hp_penalty_1: float = 0.0
    low_hp_penalty_2: float = 0.0

    # v5.9：等价结果合并、缓存与庄家整回合压缩。
    aggregate_equivalent_outcomes: bool = True
    aggregate_dealer_phase: bool = True
    canonical_stage_cache: bool = True
    cache_successors: bool = True

    # v5.9：单次搜索内部的 CPU 并行。批量 episode 多进程内会自动关闭嵌套并行。
    search_workers: int = 1
    parallel_frontier_mode: str = "auto"  # off / auto / first_layer / second_layer
    parallel_tasks_per_worker: int = 2
    # 至少两个独立任务才值得开多进程。v5.9 的默认 4 会让常见局面直接回退串行。
    parallel_min_tasks: int = 2
    parallel_max_frontier_depth: int = 2
    # 这是“估算搜索叶子量”，不是节点数。v5.9 使用 depth² 且阈值 1000，
    # 对深度 4~8 的 UI 局面几乎永远达不到，因此多核实际上没有启动。
    parallel_min_estimated_work: int = 256

    # 当根动作已经被数学上证明达到 100% 胜率和阶段价值上界时，
    # 其余候选只做短探测用于展示，不再展开完整巨大子树；不会改变最优动作。
    prune_root_after_proven_optimum: bool = True
    pruned_candidate_probe_depth: int = 3
    exact_all_candidate_metrics: bool = False

    # v5.17：内存有界搜索。缓存淘汰不会改变答案，只会让部分状态重新计算。
    memory_safe_mode: bool = True
    value_cache_max_entries: int = 40000
    public_cache_max_entries: int = 12000
    stage_cache_max_entries: int = 60000
    stage_public_cache_max_entries: int = 16000
    successor_cache_max_entries: int = 5000
    # 系统内存达到软阈值时主动缩减缓存；达到硬阈值时本 decision 禁用缓存。
    # 设为 0 可关闭对应阈值。
    memory_soft_limit_percent: float = 76.0
    memory_hard_limit_percent: float = 88.0
    memory_max_process_mb: float = 0.0
    memory_check_interval_nodes: int = 2048
    memory_gc_cooldown_nodes: int = 20000

    # v5.10：UI 防卡死预算与进度。0 表示不限制；普通库调用默认保持无限制。
    search_timeout_seconds: float = 0.0
    search_max_nodes: int = 0
    progress_interval_seconds: float = 0.35
    # 仅供主进程把同一全局截止时间传给 worker。
    search_absolute_deadline_epoch: float = 0.0


class SearchBudgetExceeded(RuntimeError):
    """搜索达到时间/节点预算；UI 可返回最后一个完整渐进深度。

    v5.15：让异常可以被 multiprocessing 正常 pickle/unpickle。
    旧版只把 message 传给 RuntimeError，多进程回传异常时会按 args 重建对象，
    造成 SearchBudgetExceeded.__init__ 缺少 message，进而 BrokenProcessPool。
    """

    def __init__(self, reason: str = "budget_exceeded", message: str = "", snapshot: Optional[dict] = None):
        self.reason = str(reason or "budget_exceeded")
        self.message = str(message or self.reason)
        self.snapshot = dict(snapshot or {})
        super().__init__(self.reason, self.message, self.snapshot)

    def __str__(self) -> str:
        return self.message


# ---------- 状态 ----------

@dataclass
class PlayerState:
    hp: int = 0
    max_hp: int = 0
    items: List[str] = field(default_factory=list)
    cuffed: bool = False
    sawed_active: bool = False
    dead: bool = False
    known_shells: Dict[int, int] = field(default_factory=dict)

    # v5.4：角色自己的“可见信念”弹序集合。
    # 平时为空，表示用 live_remaining / blank_remaining + known_shells 枚举。
    # 未知当前弹使用逆转器后，实弹/空弹总数也可能不确定，
    # 此时用 belief_sequences 保存仍可能的弹序，避免搜索递归偷用隐藏弹序。
    belief_sequences: Tuple[Tuple[int, ...], ...] = field(default_factory=tuple)

    def has(self, item: str) -> bool:
        return item in self.items

    def remove_item(self, item: str) -> bool:
        try:
            self.items.remove(item)
            return True
        except ValueError:
            return False

    def key(self) -> tuple:
        # 道具顺序会影响庄家规则和肾上腺素扫描，精确 key 必须保留顺序。
        return (
            self.hp, self.max_hp, tuple(self.items),
            self.cuffed, self.sawed_active, self.dead,
            tuple(sorted(self.known_shells.items())),
            tuple(tuple(seq) for seq in self.belief_sequences),
        )

    def public_key(self, item_order_matters: bool = True) -> tuple:
        items_key = tuple(self.items) if item_order_matters else tuple(sorted(Counter(self.items).items()))
        return (
            self.hp, self.max_hp, items_key,
            self.cuffed, self.sawed_active, self.dead,
            tuple(sorted(self.known_shells.items())),
            tuple(tuple(seq) for seq in self.belief_sequences),
        )

    def fast_clone(self) -> "PlayerState":
        """只复制会影响规则和搜索结果的字段，比 copy.deepcopy 快很多。"""
        return PlayerState(
            hp=self.hp,
            max_hp=self.max_hp,
            items=list(self.items),
            cuffed=self.cuffed,
            sawed_active=self.sawed_active,
            dead=self.dead,
            known_shells=dict(self.known_shells),
            belief_sequences=tuple(tuple(seq) for seq in self.belief_sequences),
        )

@dataclass
class GameState:
    group_index: int = 1
    stage_index: int = 1
    load_index: int = 0
    turn_index: int = 0
    total_steps: int = 0
    stage_wins: int = 0

    players: Dict[str, PlayerState] = field(
        default_factory=lambda: {PLAYER: PlayerState(), DEALER: PlayerState()}
    )
    current_actor: str = PLAYER

    shells: List[int] = field(default_factory=list)
    live_remaining: int = 0
    blank_remaining: int = 0

    terminal: bool = False
    winner: Optional[str] = None
    last_event: Dict[str, Any] = field(default_factory=dict)

    @property
    def player(self) -> PlayerState:
        return self.players[PLAYER]

    @property
    def dealer(self) -> PlayerState:
        return self.players[DEALER]

    def opponent_of(self, actor: str) -> str:
        return DEALER if actor == PLAYER else PLAYER

    def shells_remaining(self) -> int:
        return self.live_remaining + self.blank_remaining

    def key(self) -> tuple:
        return (
            self.group_index, self.stage_index, self.load_index,
            self.turn_index, self.total_steps, self.stage_wins,
            self.current_actor, tuple(self.shells),
            self.live_remaining, self.blank_remaining,
            self.terminal, self.winner,
            self.player.key(), self.dealer.key(),
        )

    def stage_search_key(
        self,
        *,
        include_hidden_shells: bool = True,
        dealer_order_matters: bool = True,
    ) -> tuple:
        """
        当前阶段搜索的规范 key。

        不包含 group/stage/load/累计步数等不会改变当前阶段规则的计数器；
        但保留距离总步数上限的余量，避免临近 TIME_LIMIT 时错误合并。
        """
        hidden = tuple(self.shells) if include_hidden_shells else None
        return (
            self.current_actor,
            hidden,
            self.live_remaining,
            self.blank_remaining,
            self.terminal,
            self.winner,
            self.player.public_key(item_order_matters=False),
            self.dealer.public_key(item_order_matters=dealer_order_matters),
        )

    def fast_clone(self) -> "GameState":
        """轻量状态复制：不复制无关对象，只复制会影响游戏结果的字段。"""
        return GameState(
            group_index=self.group_index,
            stage_index=self.stage_index,
            load_index=self.load_index,
            turn_index=self.turn_index,
            total_steps=self.total_steps,
            stage_wins=self.stage_wins,
            players={
                PLAYER: self.players[PLAYER].fast_clone(),
                DEALER: self.players[DEALER].fast_clone(),
            },
            current_actor=self.current_actor,
            shells=list(self.shells),
            live_remaining=self.live_remaining,
            blank_remaining=self.blank_remaining,
            terminal=self.terminal,
            winner=self.winner,
            last_event=dict(self.last_event),
        )

# ---------- belief ----------

KnownTuple = Tuple[Tuple[int, int], ...]

def normalize_known(known_shells: Dict[int, int], n: int) -> KnownTuple:
    return tuple(sorted((int(k), int(v)) for k, v in known_shells.items() if 0 <= int(k) < n))

@lru_cache(maxsize=8192)
def enumerate_sequences_cached(live: int, blank: int, known: KnownTuple) -> Tuple[Tuple[int, ...], ...]:
    n = live + blank
    if live < 0 or blank < 0:
        return tuple()
    kd = dict(known)
    if sum(1 for v in kd.values() if v == LIVE) > live:
        return tuple()
    if sum(1 for v in kd.values() if v == BLANK) > blank:
        return tuple()

    out = []
    for live_positions in combinations(range(n), live):
        live_set = set(live_positions)
        ok = True
        for pos, val in kd.items():
            if pos < 0 or pos >= n:
                ok = False
                break
            if val == LIVE and pos not in live_set:
                ok = False
                break
            if val == BLANK and pos in live_set:
                ok = False
                break
        if ok:
            out.append(tuple(LIVE if i in live_set else BLANK for i in range(n)))
    return tuple(out)

def enumerate_sequences(live: int, blank: int, known_shells: Dict[int, int]) -> Tuple[Tuple[int, ...], ...]:
    return enumerate_sequences_cached(live, blank, normalize_known(known_shells, live + blank))

def live_probabilities(live: int, blank: int, known_shells: Dict[int, int]) -> List[float]:
    n = live + blank
    if n <= 0:
        return []
    seqs = enumerate_sequences(live, blank, known_shells)
    if not seqs:
        p = live / max(1, n)
        return [p] * n
    return [sum(1 for s in seqs if s[i] == LIVE) / len(seqs) for i in range(n)]

def current_live_probability(live: int, blank: int, known_shells: Dict[int, int]) -> float:
    probs = live_probabilities(live, blank, known_shells)
    return probs[0] if probs else 0.0

def _seq_consistent_with_known(seq: Tuple[int, ...], known_shells: Dict[int, int]) -> bool:
    n = len(seq)
    for pos, val in known_shells.items():
        pos = int(pos)
        if 0 <= pos < n and seq[pos] != int(val):
            return False
    return True

def normalize_belief_sequences(seqs, n: Optional[int] = None) -> Tuple[Tuple[int, ...], ...]:
    out = []
    seen = set()
    for seq in seqs:
        t = tuple(int(x) for x in seq)
        if n is not None and len(t) != n:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return tuple(out)

def set_actor_belief_sequences(state: "GameState", actor: str, seqs) -> None:
    n = state.shells_remaining()
    ps = state.players[actor]
    norm = normalize_belief_sequences(seqs, n=n)
    norm = tuple(seq for seq in norm if _seq_consistent_with_known(seq, ps.known_shells))
    ps.belief_sequences = norm

def actor_belief_sequences(state: "GameState", actor: str) -> Tuple[Tuple[int, ...], ...]:
    """
    actor 当前可见信息下认为可能的弹序。
    Expectimax 递归里只能基于这个 belief 决策，不能基于 state.shells 的具体隐藏弹序。
    """
    ps = state.players[actor]
    n = state.shells_remaining()

    if ps.belief_sequences:
        valid = tuple(
            seq for seq in ps.belief_sequences
            if len(seq) == n and _seq_consistent_with_known(seq, ps.known_shells)
        )
        if valid:
            return valid

    return enumerate_sequences(state.live_remaining, state.blank_remaining, ps.known_shells)

def live_probabilities_for_actor(state: "GameState", actor: str) -> List[float]:
    seqs = actor_belief_sequences(state, actor)
    if not seqs:
        return live_probabilities(state.live_remaining, state.blank_remaining, state.players[actor].known_shells)
    n = len(seqs[0]) if seqs else 0
    if n <= 0:
        return []
    return [sum(1 for seq in seqs if seq[i] == LIVE) / len(seqs) for i in range(n)]

def current_live_probability_for_actor(state: "GameState", actor: str) -> float:
    probs = live_probabilities_for_actor(state, actor)
    return probs[0] if probs else 0.0

def infer_current_for_actor(state: "GameState", actor: str) -> Optional[int]:
    ps = state.players[actor]
    if state.shells_remaining() == 0:
        return None
    if 0 in ps.known_shells:
        return ps.known_shells[0]

    seqs = actor_belief_sequences(state, actor)
    if seqs:
        firsts = {seq[0] for seq in seqs if len(seq) > 0}
        if len(firsts) == 1:
            return next(iter(firsts))

    if not ps.belief_sequences:
        if state.live_remaining == 0:
            return BLANK
        if state.blank_remaining == 0:
            return LIVE

    return None

# ---------- 环境 ----------

class BuckshotDonEnv:
    def __init__(self, config: Optional[GameConfig] = None, seed: Optional[int] = None):
        self.config = config or GameConfig()
        self.rng = random.Random(seed)
        self.initial_seed = seed
        self.state = GameState()
        self.reset(seed=seed)

    def clone(self) -> "BuckshotDonEnv":
        """
        v2 轻量 clone。

        旧版使用 copy.deepcopy(self)，Expectimax 每展开一个分支都要深拷贝整个环境，
        成本很高。这里手写复制必要字段：
        - config 可共享；
        - rng 只复制随机状态；
        - state 使用 fast_clone；
        - 不复制任何 UI/日志/缓存对象。

        这应当与 deepcopy 在规则结果上等价，但速度明显更快。
        """
        new_env = self.__class__.__new__(self.__class__)
        new_env.config = self.config
        new_env.rng = random.Random()
        new_env.rng.setstate(self.rng.getstate())
        new_env.initial_seed = self.initial_seed
        new_env.state = self.state.fast_clone()
        return new_env

    def clone_for_search(self) -> "BuckshotDonEnv":
        """
        搜索专用轻量 clone。

        v5.14 修正：
        搜索根环境会把 config.stop_at_stage_win 临时打开，用于“当前阶段战术搜索”。
        旧版这里共享 config，导致搜索环境修改 stop_at_stage_win 时把真实 episode 环境也改了，
        于是实战里击杀庄家一个小阶段后会错误地 winner=PLAYER 并提前终止。
        现在 clone_for_search 单独复制一份 GameConfig，搜索内部节点仍可共享这份搜索配置。
        """
        new_env = self.__class__.__new__(self.__class__)
        new_env.config = copy.copy(self.config)
        new_env.rng = self.rng
        new_env.initial_seed = self.initial_seed
        new_env.state = self.state.fast_clone()
        return new_env

    def clone_deep(self) -> "BuckshotDonEnv":
        """调试用：保留旧版深拷贝，方便做一致性测试。"""
        return copy.deepcopy(self)

    def reset(self, seed: Optional[int] = None) -> dict:
        if seed is not None:
            self.rng.seed(seed)
            self.initial_seed = seed
        self.state = GameState()
        self._start_stage(clear_items=True, reason="新游戏开始")
        return self.observe(PLAYER)

    def _start_stage(self, clear_items: bool, reason: str) -> None:
        hp = self.rng.randint(self.config.min_hp, self.config.max_hp)
        for side in (PLAYER, DEALER):
            ps = self.state.players[side]
            ps.hp = hp
            ps.max_hp = hp
            ps.dead = False
            ps.cuffed = False
            ps.sawed_active = False
            ps.known_shells.clear()
            ps.belief_sequences = tuple()
            if clear_items:
                ps.items.clear()
        self.state.load_index = 0
        self.state.turn_index = 0
        self._start_load(reason)

    def _next_stage_clears_items(self, old_stage: int) -> bool:
        if old_stage == 1:
            return self.config.clear_items_stage_1_to_2
        if old_stage == 2:
            return self.config.clear_items_stage_2_to_3
        return not self.config.keep_items_group_3_to_next_1

    def _advance_stage(self) -> None:
        old = self.state.stage_index
        if self.state.stage_index < 3:
            self.state.stage_index += 1
        else:
            self.state.group_index += 1
            self.state.stage_index = 1
        self._start_stage(self._next_stage_clears_items(old), "玩家击败庄家，进入下一阶段")

    def _start_load(self, reason: str) -> None:
        s = self.state
        draw_count = self.rng.randint(self.config.min_item_draw, self.config.max_item_draw)
        for side in (PLAYER, DEALER):
            ps = s.players[side]
            for _ in range(draw_count):
                if len(ps.items) < self.config.max_item_slots:
                    ps.items.append(self.rng.choice(ITEM_POOL))

        shell_count = self.rng.randint(self.config.min_shells, self.config.max_shells)
        live = shell_count // 2
        blank = shell_count - live
        shells = [LIVE] * live + [BLANK] * blank
        self.rng.shuffle(shells)

        s.shells = shells
        s.live_remaining = live
        s.blank_remaining = blank
        s.load_index += 1
        if self.config.player_starts_each_load:
            s.current_actor = PLAYER
        for side in (PLAYER, DEALER):
            s.players[side].known_shells.clear()
            s.players[side].belief_sequences = tuple()
            s.players[side].sawed_active = False
        s.last_event = {
            "event": "START_LOAD",
            "reason": reason,
            "draw_count": draw_count,
            "shell_count": shell_count,
            "live": live,
            "blank": blank,
        }

    def observe(self, actor: str) -> dict:
        s = self.state
        me = s.players[actor]
        opp = s.players[s.opponent_of(actor)]
        belief_seqs = actor_belief_sequences(s, actor)
        probs = live_probabilities_for_actor(s, actor)

        # Public ammo counts must come from the actor's belief, not from the hidden
        # physical chamber.  This matters after an unknown Inverter: the real live
        # count changes, but the actor does not learn which way it changed until a
        # later observation (shot/beer/magnifier/etc.).  Older revisions exposed the
        # physical counters here, producing contradictory observations such as
        # ``live_remaining=0`` together with ``P(current live)=2/3``.
        if belief_seqs:
            live_counts = [sum(1 for x in seq if x == LIVE) for seq in belief_seqs]
            expected_live = sum(live_counts) / len(live_counts)
            count_dist = {}
            for c in live_counts:
                count_dist[c] = count_dist.get(c, 0) + 1
            live_count_distribution = {
                str(k): v / len(live_counts) for k, v in sorted(count_dist.items())
            }
        else:
            expected_live = float(s.live_remaining)
            live_count_distribution = {str(int(s.live_remaining)): 1.0}
        expected_blank = max(0.0, float(s.shells_remaining()) - expected_live)

        return {
            "role": actor,
            "group_index": s.group_index,
            "stage_index": s.stage_index,
            "load_index": s.load_index,
            "turn_index": s.turn_index,
            "total_steps": s.total_steps,
            "stage_wins": s.stage_wins,
            "current_actor": s.current_actor,
            "is_my_turn": s.current_actor == actor,
            "self_hp": me.hp,
            "self_max_hp": me.max_hp,
            "opponent_hp": opp.hp,
            "opponent_max_hp": opp.max_hp,
            "self_items": dict(Counter(me.items)),
            "opponent_items": dict(Counter(opp.items)),
            "self_cuffed": me.cuffed,
            "opponent_cuffed": opp.cuffed,
            "self_sawed_active": me.sawed_active,
            "opponent_sawed_active": opp.sawed_active,
            "live_remaining": expected_live,
            "blank_remaining": expected_blank,
            "shells_remaining": s.shells_remaining(),
            "known_shells": dict(me.known_shells),
            "public_belief_sequences": [list(seq) for seq in belief_seqs],
            "live_count_distribution": live_count_distribution,
            "future_live_probabilities": probs,
            "current_live_probability": probs[0] if probs else 0.0,
            "terminal": s.terminal,
            "winner": s.winner,
        }

    def legal_actions(self, actor: Optional[str] = None) -> List[Action]:
        s = self.state
        actor = actor or s.current_actor
        if s.terminal or actor != s.current_actor or s.shells_remaining() <= 0:
            return []

        me = s.players[actor]
        opp = s.players[s.opponent_of(actor)]
        counts = Counter(me.items)
        actions = [shoot_self(), shoot_opponent()]

        def has(item: str) -> bool:
            return counts.get(item, 0) > 0

        if has(BEER):
            actions.append(use_item(BEER))
        if has(CIGARETTE):
            actions.append(use_item(CIGARETTE))
        if has(HANDSAW) and not me.sawed_active:
            actions.append(use_item(HANDSAW))
        if has(HANDCUFFS) and not opp.cuffed:
            actions.append(use_item(HANDCUFFS))
        if has(MAGNIFIER):
            actions.append(use_item(MAGNIFIER))
        if has(BURNER_PHONE) and (self.config.burner_phone_consumed_when_no_valid_target or s.shells_remaining() > 1):
            actions.append(use_item(BURNER_PHONE))
        if has(EXPIRED_MEDICINE):
            actions.append(use_item(EXPIRED_MEDICINE))
        if has(INVERTER):
            actions.append(use_item(INVERTER))
        if has(ADRENALINE):
            for item in sorted(Counter(opp.items)):
                if item == ADRENALINE and not self.config.adrenaline_can_steal_adrenaline:
                    continue
                if item == HANDCUFFS and opp.cuffed and not self.config.adrenaline_can_steal_handcuffs_if_target_cuffed:
                    continue
                actions.append(use_item(ADRENALINE, steal=item))
        return actions

    def step(self, action: Action | dict, forced: Optional[dict] = None) -> Tuple[dict, float, bool, dict]:
        if isinstance(action, dict):
            action = Action.from_dict(action)
        forced = forced or {}
        s = self.state
        if s.terminal:
            return self.observe(PLAYER), 0.0, True, {"event": "ALREADY_TERMINAL"}

        legal = {a.key(): a for a in self.legal_actions(s.current_actor)}
        if action.key() not in legal:
            raise ValueError(f"非法动作：{action.zh()}；合法动作：{[a.zh() for a in legal.values()]}")

        actor = s.current_actor
        event: Dict[str, Any] = {
            "event": "ACTION",
            "actor": actor,
            "actor_zh": role_zh(actor),
            "action": action.to_dict(),
            "action_zh": action.zh(),
        }

        if action.type == "USE_ITEM":
            self._use_item(actor, action.item, action.steal, event, forced, consume=True)
        elif action.type == "SHOOT":
            self._shoot(actor, action.target, event)
        else:
            raise ValueError(action.type)

        s.total_steps += 1
        if action.type == "SHOOT":
            s.turn_index += 1

        if s.total_steps >= self.config.max_episode_steps and not s.terminal:
            s.terminal = True
            s.winner = "TIME_LIMIT"
            event["time_limit"] = True

        event["after"] = {
            "player_hp": s.player.hp,
            "dealer_hp": s.dealer.hp,
            "live": s.live_remaining,
            "blank": s.blank_remaining,
            "current_actor": s.current_actor,
            "terminal": s.terminal,
            "winner": s.winner,
            "group": s.group_index,
            "stage": s.stage_index,
            "load": s.load_index,
        }
        s.last_event = event
        reward = self._event_reward(event)
        return self.observe(PLAYER), reward, s.terminal, event

    def _event_reward(self, event: dict) -> float:
        reward = -0.01
        if event.get("stage_won"):
            reward += 120.0
            reward += float(event.get("stage_end_player_hp", self.state.player.hp)) * 2.0
            reward += float(event.get("stage_end_player_item_value", 0.0)) * 0.5
            reward -= float(event.get("stage_end_dealer_item_value", 0.0)) * 0.3
        if self.state.terminal and self.state.winner == DEALER:
            reward -= 1000.0
        return reward

    def _update_beliefs_after_revealed_pop(self, shell: int) -> None:
        """开枪/啤酒公开弹种并消耗当前弹；custom belief 需要过滤并前移。"""
        n_after = max(0, self.state.shells_remaining() - 1)
        for side in (PLAYER, DEALER):
            ps = self.state.players[side]
            if not ps.belief_sequences:
                continue
            filtered = [tuple(seq[1:]) for seq in ps.belief_sequences if len(seq) > 0 and seq[0] == shell]
            ps.belief_sequences = normalize_belief_sequences(filtered, n=n_after)

    def _filter_actor_belief_by_observation(self, actor: str, pos: int, shell: int) -> None:
        seqs = actor_belief_sequences(self.state, actor)
        if not seqs:
            return
        filtered = [seq for seq in seqs if 0 <= pos < len(seq) and seq[pos] == shell]
        if filtered:
            set_actor_belief_sequences(self.state, actor, filtered)

    def _transform_actor_belief_after_inverter(self, actor: str) -> None:
        """
        逆转器不会透露当前弹。
        对 actor 来说，应把 actor 当前所有可能弹序的第一发翻转，
        而不是把实际 hidden shell 写入 known_shells。
        """
        ps = self.state.players[actor]
        seqs = actor_belief_sequences(self.state, actor)
        if not seqs:
            return

        had_explicit_current = 0 in ps.known_shells
        flipped = []
        for seq in seqs:
            if not seq:
                continue
            new0 = BLANK if seq[0] == LIVE else LIVE
            flipped.append(tuple([new0] + list(seq[1:])))
        set_actor_belief_sequences(self.state, actor, flipped)

        if had_explicit_current:
            old = ps.known_shells[0]
            ps.known_shells[0] = BLANK if old == LIVE else LIVE
        else:
            ps.known_shells.pop(0, None)


    def _shift_known_after_pop(self) -> None:
        n = self.state.shells_remaining()
        for ps in self.state.players.values():
            ps.known_shells = {
                pos - 1: val
                for pos, val in ps.known_shells.items()
                if pos > 0 and pos - 1 < n
            }

    def _pop_shell(self) -> int:
        shell = self.state.shells.pop(0)
        self._update_beliefs_after_revealed_pop(shell)
        if shell == LIVE:
            self.state.live_remaining -= 1
        else:
            self.state.blank_remaining -= 1
        self._shift_known_after_pop()
        return shell

    def _use_item(self, actor: str, item: Optional[str], steal: Optional[str], event: dict, forced: dict, consume: bool) -> None:
        if item is None:
            raise ValueError("USE_ITEM 缺少 item")
        me = self.state.players[actor]
        opp = self.state.players[self.state.opponent_of(actor)]

        if item == ADRENALINE:
            if consume and not me.remove_item(ADRENALINE):
                raise ValueError("没有肾上腺素")
            if not steal:
                raise ValueError("肾上腺素缺少 steal")
            if not opp.remove_item(steal):
                raise ValueError("对手没有可偷道具")
            event["stolen_item"] = steal
            event["stolen_item_zh"] = item_zh(steal)
            self._apply_item_effect(actor, steal, event, forced)
            return

        if consume and not me.remove_item(item):
            raise ValueError(f"没有道具 {item}")
        self._apply_item_effect(actor, item, event, forced)

    def _apply_item_effect(self, actor: str, item: str, event: dict, forced: dict) -> None:
        s = self.state
        me = s.players[actor]
        opp = s.players[s.opponent_of(actor)]
        event.setdefault("item_effects", []).append(item)

        if item == BEER:
            shell = self._pop_shell()
            event["revealed_shell"] = shell
            event["revealed_shell_zh"] = shell_zh(shell)
            event["beer_ejected"] = shell_zh(shell)
            if s.shells_remaining() == 0 and not s.terminal:
                self._start_load("啤酒退掉最后一发，重新装填")
                event["load_ended"] = True
            return

        if item == CIGARETTE:
            before = me.hp
            me.hp = min(me.max_hp, me.hp + 1)
            event["heal"] = me.hp - before
            return

        if item == HANDSAW:
            me.sawed_active = True
            event["sawed_active"] = True
            return

        if item == HANDCUFFS:
            opp.cuffed = True
            event["cuffed"] = s.opponent_of(actor)
            return

        if item == MAGNIFIER:
            if s.shells_remaining() > 0:
                seen = s.shells[0]
                self._filter_actor_belief_by_observation(actor, 0, seen)
                me.known_shells[0] = seen
                event["magnifier_seen"] = shell_zh(seen)
            return

        if item == BURNER_PHONE:
            start = 0 if self.config.burner_phone_can_reveal_current else 1
            valid = list(range(start, s.shells_remaining()))
            if valid:
                pos = forced.get("phone_pos")
                if pos not in valid:
                    pos = self.rng.choice(valid)
                seen = s.shells[int(pos)]
                self._filter_actor_belief_by_observation(actor, int(pos), seen)
                me.known_shells[int(pos)] = seen
                event["phone_pos"] = int(pos)
                event["phone_seen"] = shell_zh(seen)
            else:
                event["phone_no_valid_target"] = True
            return

        if item == EXPIRED_MEDICINE:
            success = bool(forced["medicine_success"]) if "medicine_success" in forced else (
                self.rng.random() < self.config.expired_medicine_success_prob
            )
            event["medicine_success"] = success
            if success:
                before = me.hp
                me.hp = min(me.max_hp, me.hp + self.config.expired_medicine_heal)
                event["heal"] = me.hp - before
            else:
                me.hp -= self.config.expired_medicine_fail_damage
                event["damage"] = self.config.expired_medicine_fail_damage
                if me.hp <= 0:
                    self._handle_death(actor, event)
            return

        if item == INVERTER:
            if s.shells_remaining() == 0:
                return

            # v5.4：先按每个角色自己的 belief 做“第一发翻转”。
            # 未知当前弹时不会把实际 hidden shell 写进后续搜索。
            for side in (PLAYER, DEALER):
                self._transform_actor_belief_after_inverter(side)

            old = s.shells[0]
            new = BLANK if old == LIVE else LIVE
            s.shells[0] = new
            if old == LIVE:
                s.live_remaining -= 1
                s.blank_remaining += 1
            else:
                s.blank_remaining -= 1
                s.live_remaining += 1

            event["inverter_used"] = True
            event["inverter_old_hidden"] = shell_zh(old)
            event["inverter_new_hidden"] = shell_zh(new)
            return

        raise ValueError(f"未实现道具 {item}")

    def _shoot(self, actor: str, target: Optional[str], event: dict) -> None:
        if target not in (SELF, OPPONENT):
            raise ValueError("开枪目标必须是 SELF 或 OPPONENT")
        s = self.state
        target_side = actor if target == SELF else s.opponent_of(actor)

        # v5.2 修正：
        # 手锯效果应该在“开枪动作发生后”消耗，不管打出实弹还是空弹，
        # 也不管是打自己还是打对手。旧版只在部分换回合分支清除，
        # 导致“手锯 + 空弹打自己”后手锯仍保留，搜索器会严重高估该策略。
        had_saw = bool(s.players[actor].sawed_active)

        shell = self._pop_shell()
        event["revealed_shell"] = shell
        event["revealed_shell_zh"] = shell_zh(shell)

        turn_continues = False
        if shell == LIVE:
            damage = self.config.handsaw_damage if had_saw else self.config.normal_damage
            s.players[target_side].hp -= damage
            event["damage"] = damage
            event["damaged_side"] = target_side
            if s.players[target_side].hp <= 0:
                self._handle_death(target_side, event)
        else:
            event["damage"] = 0
            if target_side == actor:
                turn_continues = True

        if had_saw:
            s.players[actor].sawed_active = False
            event["sawed_consumed"] = True

        if s.terminal or event.get("stage_won"):
            return

        if s.shells_remaining() == 0:
            self._start_load("开枪后弹仓为空，重新装填")
            event["load_ended"] = True
            return

        if turn_continues:
            event["turn_continues"] = True
        else:
            self._pass_turn(event)

    def _handle_death(self, side: str, event: dict) -> None:
        s = self.state
        s.players[side].hp = max(0, s.players[side].hp)
        s.players[side].dead = True
        if side == PLAYER:
            s.terminal = True
            s.winner = DEALER
            event["player_dead"] = True
        else:
            # v5.6：先记录“当前阶段结束瞬间”的状态。
            # 后续真实环境可能会 _advance_stage()，导致血量重置、道具清空；
            # 但搜索评分需要知道本阶段胜利时自己还剩多少道具、对方还剩多少道具。
            event["stage_won"] = True
            event["stage_end_group"] = s.group_index
            event["stage_end_stage"] = s.stage_index
            event["stage_end_player_hp"] = s.player.hp
            event["stage_end_dealer_hp"] = s.dealer.hp
            event["stage_end_player_items"] = list(s.player.items)
            event["stage_end_dealer_items"] = list(s.dealer.items)
            event["stage_end_player_item_value"] = sum(ITEM_VALUE.get(it, 0.0) for it in s.player.items)
            event["stage_end_dealer_item_value"] = sum(ITEM_VALUE.get(it, 0.0) for it in s.dealer.items)

            s.stage_wins += 1

            # 实战/当前阶段搜索：击杀庄家就是当前问题的终点。
            # 不再模拟下一小阶段，也不模拟大阶段切换后的局面。
            if self.config.stop_at_stage_win:
                s.terminal = True
                s.winner = PLAYER
                event["stopped_at_stage_win"] = True
                return

            # 完整训练/跨阶段评估仍然可以继续。
            self._advance_stage()

    def _pass_turn(self, event: dict) -> None:
        s = self.state
        nxt = s.opponent_of(s.current_actor)
        if s.players[nxt].cuffed:
            s.players[nxt].cuffed = False
            event["cuff_skipped"] = nxt
        else:
            s.current_actor = nxt

    def set_hidden_shells_for_search(self, seq: Tuple[int, ...]) -> None:
        self.state.shells = list(seq)
        self.state.live_remaining = sum(1 for x in seq if x == LIVE)
        self.state.blank_remaining = sum(1 for x in seq if x == BLANK)

    def debug_hidden_shells_zh(self) -> List[str]:
        return [shell_zh(x) for x in self.state.shells]

# ---------- 庄家规则 ----------

class DealerRuleAgent:
    def __init__(self, deterministic_tie: bool = True):
        self.deterministic_tie = deterministic_tie

    def _infer_current(self, env: BuckshotDonEnv, actor: str) -> Optional[int]:
        return infer_current_for_actor(env.state, actor)

    def wanted_action_for_effective_item(
        self,
        env: BuckshotDonEnv,
        actor: str,
        item: str,
    ) -> Optional[Action]:
        s = env.state
        me = s.players[actor]
        opp = s.players[s.opponent_of(actor)]
        known = self._infer_current(env, actor)

        if item == MAGNIFIER and known is None and s.shells_remaining() != 1:
            return use_item(MAGNIFIER)
        if item == CIGARETTE and me.hp < me.max_hp:
            return use_item(CIGARETTE)
        if item == EXPIRED_MEDICINE and me.hp < me.max_hp and me.hp != 1 and CIGARETTE not in me.items:
            return use_item(EXPIRED_MEDICINE)
        if item == BEER and known != LIVE and s.shells_remaining() != 1:
            return use_item(BEER)
        if item == HANDCUFFS and not opp.cuffed and s.shells_remaining() != 1:
            return use_item(HANDCUFFS)
        if item == HANDSAW and not me.sawed_active and known == LIVE:
            return use_item(HANDSAW)
        if item == BURNER_PHONE and s.shells_remaining() > 2:
            return use_item(BURNER_PHONE)
        if item == INVERTER and known == BLANK:
            return use_item(INVERTER)
        return None

    def action_for_inventory_item(
        self,
        env: BuckshotDonEnv,
        actor: str,
        item: str,
        legal_by_key: Optional[Dict[tuple, Action]] = None,
    ) -> Optional[Action]:
        """判断扫描到某一个庄家道具时是否会立即使用它。"""
        s = env.state
        opp = s.players[s.opponent_of(actor)]
        if legal_by_key is None:
            legal_by_key = {a.key(): a for a in env.legal_actions(actor)}

        if item == ADRENALINE:
            for steal in list(opp.items):
                if steal == ADRENALINE and not env.config.adrenaline_can_steal_adrenaline:
                    continue
                if steal == HANDCUFFS and opp.cuffed and not env.config.adrenaline_can_steal_handcuffs_if_target_cuffed:
                    continue
                eff = self.wanted_action_for_effective_item(env, actor, steal)
                if eff is not None:
                    action = legal_by_key.get(use_item(ADRENALINE, steal=steal).key())
                    if action is not None:
                        return action
            return None

        eff = self.wanted_action_for_effective_item(env, actor, item)
        if eff is None:
            return None
        return legal_by_key.get(eff.key())

    def choose_shot_action(self, env: BuckshotDonEnv, actor: Optional[str] = None) -> Action:
        """没有道具可用时的庄家开枪决策。"""
        actor = actor or env.state.current_actor
        s = env.state
        known = self._infer_current(env, actor)
        if known == LIVE:
            return shoot_opponent()
        if known == BLANK:
            return shoot_self()

        p_live = current_live_probability_for_actor(s, actor)
        if p_live > 0.5:
            return shoot_opponent()
        if p_live < 0.5:
            return shoot_self()
        return shoot_opponent() if self.deterministic_tie else shoot_self()

    def choose_action(self, env: BuckshotDonEnv, actor: Optional[str] = None) -> Action:
        actor = actor or env.state.current_actor
        s = env.state
        me = s.players[actor]
        legal = env.legal_actions(actor)
        if not legal:
            raise RuntimeError("庄家没有合法动作")

        legal_by_key = {a.key(): a for a in legal}

        # 关键修正：不是“全局放大镜优先”，而是按 me.items 的顺序扫描。
        for item in list(me.items):
            action = self.action_for_inventory_item(env, actor, item, legal_by_key)
            if action is not None:
                return action

        return self.choose_shot_action(env, actor)

    def action_distribution_for_random_item_order(
        self,
        env: BuckshotDonEnv,
        actor: Optional[str] = None,
    ) -> List[Tuple[float, Action, str]]:
        """
        庄家道具顺序不可观测时的快速概率模型。

        假设当前庄家道具的内部扫描顺序在所有同多重集合排列中等概率。
        庄家会使用“随机顺序中第一个满足条件的道具”。

        若有 k 个满足条件的道具副本，则每个副本成为最早满足条件者的概率相同，
        因此某个动作的概率等于“会导向该动作的满足条件道具副本数 / 满足条件副本总数”。
        这样避免在每个庄家节点枚举 8! 个排列。
        """
        actor = actor or env.state.current_actor
        s = env.state
        me = s.players[actor]
        legal = env.legal_actions(actor)
        if not legal:
            raise RuntimeError("庄家没有合法动作")
        legal_by_key = {a.key(): a for a in legal}

        action_counts: Dict[tuple, list] = {}
        total_valid_copies = 0
        for item, count in Counter(me.items).items():
            action = self.action_for_inventory_item(env, actor, item, legal_by_key)
            if action is None:
                continue
            c = int(count)
            if c <= 0:
                continue
            total_valid_copies += c
            key = action.key()
            row = action_counts.get(key)
            if row is None:
                action_counts[key] = [c, action, item_zh(item)]
            else:
                row[0] += c

        if total_valid_copies <= 0:
            action = self.choose_shot_action(env, actor)
            return [(1.0, action, "无可用道具，直接开枪")]

        out: List[Tuple[float, Action, str]] = []
        for count, action, label in action_counts.values():
            out.append((float(count) / float(total_valid_copies), action, f"随机顺序首个可用道具={label}"))
        out.sort(key=lambda row: (-row[0], row[1].zh()))
        return out

# ---------- Expectimax ----------

@dataclass
class Decision:
    action: Action
    score: float
    candidates: List[dict]
    nodes: int
    depth: int
    belief_count: int
    principal_variation: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

class ExpectimaxAgent:
    def __init__(
        self,
        search_config: Optional[SearchConfig] = None,
        dealer_agent: Optional[DealerRuleAgent] = None,
        progress_callback: Optional[Callable[[dict], Any]] = None,
    ):
        self.cfg = search_config or SearchConfig()
        self.dealer_agent = dealer_agent or DealerRuleAgent()
        self.progress_callback = progress_callback
        if bool(getattr(self.cfg, "memory_safe_mode", True)):
            self._cache = BoundedCache(getattr(self.cfg, "value_cache_max_entries", 40000))
            self._public_cache = BoundedCache(getattr(self.cfg, "public_cache_max_entries", 12000))
            self._stage_cache = BoundedCache(getattr(self.cfg, "stage_cache_max_entries", 60000))
            self._stage_public_cache = BoundedCache(getattr(self.cfg, "stage_public_cache_max_entries", 16000))
            self._successor_cache = BoundedCache(getattr(self.cfg, "successor_cache_max_entries", 5000))
        else:
            # 0 代表不存储；关闭 memory_safe_mode 时保留旧版无限 dict 行为。
            self._cache: Dict[tuple, float] = {}
            self._public_cache: Dict[tuple, float] = {}
            self._stage_cache: Dict[tuple, tuple] = {}
            self._stage_public_cache: Dict[tuple, tuple] = {}
            self._successor_cache: Dict[tuple, Tuple[Tuple[float, BuckshotDonEnv, float], ...]] = {}
        self.nodes = 0
        self.diagnostics: Dict[str, Any] = self._fresh_diagnostics()
        self._search_started_monotonic = 0.0
        self._search_started_epoch = 0.0
        self._deadline_monotonic = 0.0
        self._absolute_deadline_epoch = 0.0
        self._last_progress_monotonic = 0.0
        self._status: Dict[str, Any] = {}
        self._memory_last_check_node = 0
        self._memory_last_gc_node = -10**18
        self._memory_emergency_mode = False
        self._memory_process = None
        if psutil is not None:
            try:
                self._memory_process = psutil.Process(os.getpid())
            except Exception:
                self._memory_process = None

    @staticmethod
    def _fresh_diagnostics() -> Dict[str, Any]:
        return {
            "belief_raw_branches": 0,
            "belief_merged_outcomes": 0,
            "dealer_raw_orders": 0,
            "dealer_raw_leaves": 0,
            "dealer_merged_outcomes": 0,
            "successor_cache_hits": 0,
            "successor_cache_misses": 0,
            "stage_cache_hits": 0,
            "stage_public_cache_hits": 0,
            "parallel_used": False,
            "parallel_configured_workers": 1,
            "parallel_workers": 1,
            "parallel_frontier_tasks": 0,
            "parallel_frontier_depth": 0,
            "parallel_estimated_work": 0,
            "parallel_skip_reason": "",
            "parallel_root_scope": "",
            "search_budget_exhausted": False,
            "search_budget_reason": "",
            "search_elapsed_seconds": 0.0,
            "search_nodes_per_second": 0.0,
            "search_last_phase": "",
            "memory_safe_mode": False,
            "memory_soft_purges": 0,
            "memory_hard_purges": 0,
            "memory_cache_entries_evicted": 0,
            "memory_peak_process_mb": 0.0,
            "memory_peak_system_percent": 0.0,
            "memory_emergency_mode": False,
        }

    def _start_search_runtime(self) -> None:
        now_mono = time.monotonic()
        now_epoch = time.time()
        self._search_started_monotonic = now_mono
        self._search_started_epoch = now_epoch
        self._last_progress_monotonic = 0.0
        self._memory_last_check_node = 0
        self._memory_last_gc_node = -10**18
        self._memory_emergency_mode = False
        self.diagnostics["memory_safe_mode"] = bool(getattr(self.cfg, "memory_safe_mode", True))
        self._absolute_deadline_epoch = float(getattr(self.cfg, "search_absolute_deadline_epoch", 0.0) or 0.0)
        timeout = max(0.0, float(getattr(self.cfg, "search_timeout_seconds", 0.0) or 0.0))
        deadlines = []
        if timeout > 0.0:
            deadlines.append(now_mono + timeout)
        if self._absolute_deadline_epoch > 0.0:
            deadlines.append(now_mono + max(0.0, self._absolute_deadline_epoch - now_epoch))
        self._deadline_monotonic = min(deadlines) if deadlines else 0.0
        self._status = {
            "phase": "准备搜索",
            "root_action": "",
            "root_action_index": 0,
            "root_action_total": 0,
            "depth_remaining": None,
            "frontier_size": 0,
            "frontier_raw_size": 0,
            "parallel_completed": 0,
            "parallel_total": 0,
            "parallel_running": 0,
            "parallel_wait_seconds": 0.0,
            "heartbeat_index": 0,
            "dealer_orders_processed": 0,
            "dealer_orders_total": 0,
            "dealer_layer": 0,
        }
        self._emit_progress(force=True)

    def _memory_snapshot(self) -> dict:
        if self._memory_process is None or psutil is None:
            return {
                "process_rss_mb": 0.0,
                "system_memory_percent": 0.0,
                "system_available_mb": 0.0,
            }
        try:
            rss_mb = float(self._memory_process.memory_info().rss) / (1024.0 * 1024.0)
            vm = psutil.virtual_memory()
            system_percent = float(vm.percent)
            available_mb = float(vm.available) / (1024.0 * 1024.0)
        except Exception:
            return {
                "process_rss_mb": 0.0,
                "system_memory_percent": 0.0,
                "system_available_mb": 0.0,
            }
        self.diagnostics["memory_peak_process_mb"] = max(
            float(self.diagnostics.get("memory_peak_process_mb", 0.0)), rss_mb
        )
        self.diagnostics["memory_peak_system_percent"] = max(
            float(self.diagnostics.get("memory_peak_system_percent", 0.0)), system_percent
        )
        return {
            "process_rss_mb": rss_mb,
            "system_memory_percent": system_percent,
            "system_available_mb": available_mb,
        }

    def _all_search_caches(self):
        return (
            self._cache, self._public_cache, self._stage_cache,
            self._stage_public_cache, self._successor_cache,
        )

    def _trim_search_caches(self, emergency: bool = False) -> int:
        removed = 0
        caches = self._all_search_caches()
        if emergency:
            for cache in caches:
                if isinstance(cache, BoundedCache):
                    removed += cache.disable_and_clear()
                else:
                    removed += len(cache)
                    cache.clear()
            self._memory_emergency_mode = True
            self.diagnostics["memory_emergency_mode"] = True
        else:
            # successor cache 保存完整环境模板，优先全部清理；其余保留最近约 20%。
            succ = self._successor_cache
            removed += len(succ)
            succ.clear()
            for cache in (self._cache, self._public_cache, self._stage_cache, self._stage_public_cache):
                target = max(0, int(len(cache) * 0.20))
                if isinstance(cache, BoundedCache):
                    removed += cache.trim_to(target)
                else:
                    # 普通 dict 无顺序淘汰能力，软保护时直接清空。
                    removed += len(cache)
                    cache.clear()
        self.diagnostics["memory_cache_entries_evicted"] = int(
            self.diagnostics.get("memory_cache_entries_evicted", 0)
        ) + removed
        return removed

    def _check_memory_pressure(self, force: bool = False) -> None:
        if not bool(getattr(self.cfg, "memory_safe_mode", True)):
            return
        if self._memory_emergency_mode:
            return
        interval = max(128, int(getattr(self.cfg, "memory_check_interval_nodes", 2048) or 2048))
        if not force and self.nodes - self._memory_last_check_node < interval:
            return
        self._memory_last_check_node = self.nodes
        mem = self._memory_snapshot()
        rss_mb = float(mem.get("process_rss_mb", 0.0))
        sys_pct = float(mem.get("system_memory_percent", 0.0))
        soft_pct = max(0.0, float(getattr(self.cfg, "memory_soft_limit_percent", 76.0) or 0.0))
        hard_pct = max(0.0, float(getattr(self.cfg, "memory_hard_limit_percent", 88.0) or 0.0))
        max_rss = max(0.0, float(getattr(self.cfg, "memory_max_process_mb", 0.0) or 0.0))
        hard = (hard_pct > 0.0 and sys_pct >= hard_pct) or (max_rss > 0.0 and rss_mb >= max_rss)
        soft = hard or (soft_pct > 0.0 and sys_pct >= soft_pct)
        if not soft:
            return

        cooldown = max(interval, int(getattr(self.cfg, "memory_gc_cooldown_nodes", 20000) or 20000))
        if not hard and self.nodes - self._memory_last_gc_node < cooldown:
            return
        self._memory_last_gc_node = self.nodes
        removed = self._trim_search_caches(emergency=hard)
        gc.collect()
        if hard:
            self.diagnostics["memory_hard_purges"] = int(self.diagnostics.get("memory_hard_purges", 0)) + 1
            phase = f"内存硬保护：清空并禁用缓存（释放 {removed:,} 条）"
        else:
            self.diagnostics["memory_soft_purges"] = int(self.diagnostics.get("memory_soft_purges", 0)) + 1
            phase = f"内存软保护：缩减缓存（释放 {removed:,} 条）"
        self._emit_progress(force=True, phase=phase, **mem)

    def _progress_snapshot(self) -> dict:
        now = time.monotonic()
        elapsed = max(0.0, now - self._search_started_monotonic) if self._search_started_monotonic else 0.0
        nps = float(self.nodes) / elapsed if elapsed > 1e-9 else 0.0
        timeout = max(0.0, float(getattr(self.cfg, "search_timeout_seconds", 0.0) or 0.0))
        if self._absolute_deadline_epoch > 0.0:
            timeout = max(timeout, max(0.0, self._absolute_deadline_epoch - self._search_started_epoch))
        mem = self._memory_snapshot()
        return {
            **self._status,
            **mem,
            "nodes": int(self.nodes),
            "elapsed_seconds": elapsed,
            "nodes_per_second": nps,
            "timeout_seconds": timeout,
            "max_nodes": max(0, int(getattr(self.cfg, "search_max_nodes", 0) or 0)),
            "stage_cache_size": len(self._stage_cache),
            "stage_public_cache_size": len(self._stage_public_cache),
            "successor_cache_size": len(self._successor_cache),
            "cache_entries_total": (
                len(self._cache) + len(self._public_cache) + len(self._stage_cache)
                + len(self._stage_public_cache) + len(self._successor_cache)
            ),
            "cache_evictions_total": sum(
                int(getattr(cache, "evictions", 0)) for cache in self._all_search_caches()
            ),
            "memory_emergency_mode": bool(self._memory_emergency_mode),
            "parallel_used": bool(self.diagnostics.get("parallel_used", False)),
            "configured_workers": max(1, int(getattr(self.cfg, "search_workers", 1))),
        }

    def _emit_progress(self, force: bool = False, **updates: Any) -> None:
        if updates:
            self._status.update(updates)
        callback = self.progress_callback
        now = time.monotonic()
        interval = max(0.05, float(getattr(self.cfg, "progress_interval_seconds", 0.35) or 0.35))
        if callback is None or (not force and now - self._last_progress_monotonic < interval):
            return
        self._last_progress_monotonic = now
        snapshot = self._progress_snapshot()
        self.diagnostics["search_elapsed_seconds"] = snapshot["elapsed_seconds"]
        self.diagnostics["search_nodes_per_second"] = snapshot["nodes_per_second"]
        self.diagnostics["search_last_phase"] = str(snapshot.get("phase", ""))
        try:
            callback(snapshot)
        except Exception as exc:
            self.diagnostics.setdefault("progress_callback_error", f"{type(exc).__name__}: {exc}")

    def _raise_budget(self, reason: str, message: str) -> None:
        snapshot = self._progress_snapshot()
        self.diagnostics["search_budget_exhausted"] = True
        self.diagnostics["search_budget_reason"] = reason
        self.diagnostics["search_elapsed_seconds"] = snapshot["elapsed_seconds"]
        self.diagnostics["search_nodes_per_second"] = snapshot["nodes_per_second"]
        self._emit_progress(force=True, phase=f"已停止：{message}")
        raise SearchBudgetExceeded(reason, message, snapshot)

    def _check_budget(self, force_progress: bool = False, **updates: Any) -> None:
        # 即使节点数暂时不增加，也要按刷新间隔发心跳。某个“节点”内部可能正在
        # 枚举大量庄家排列、合并前沿，或等待 worker 子树；旧版因此看起来像卡死。
        self._emit_progress(force=force_progress, **updates)
        max_nodes = max(0, int(getattr(self.cfg, "search_max_nodes", 0) or 0))
        if max_nodes > 0 and self.nodes >= max_nodes:
            self._raise_budget("node_limit", f"达到节点上限 {max_nodes:,}")
        if self._deadline_monotonic > 0.0 and time.monotonic() >= self._deadline_monotonic:
            self._raise_budget("time_limit", "达到搜索时间上限")

    def _visit_node(self, **updates: Any) -> None:
        self.nodes += 1
        if updates:
            self._status.update(updates)
        if (self.nodes & 63) == 0:
            self._check_budget()
        if bool(getattr(self.cfg, "memory_safe_mode", True)):
            self._check_memory_pressure()

    def _finish_search_runtime(self, phase: str = "搜索完成") -> None:
        snapshot = self._progress_snapshot()
        self.diagnostics["search_elapsed_seconds"] = snapshot["elapsed_seconds"]
        self.diagnostics["search_nodes_per_second"] = snapshot["nodes_per_second"]
        self.diagnostics["search_last_phase"] = phase
        self._emit_progress(force=True, phase=phase)

    def _collect_parallel_results(
        self,
        executor: ProcessPoolExecutor,
        futures: Dict[Any, int],
        active_workers: int,
        *,
        phase: str,
        total: int,
        **status: Any,
    ) -> List[dict]:
        """等待并行任务，同时持续心跳并在预算到期时强制回收卡住的进程池。"""
        ordered_results: List[Optional[dict]] = [None] * total
        pending = set(futures)
        completed = 0
        waiting_started = time.monotonic()
        heartbeat_index = 0
        try:
            while pending:
                done, pending = wait(pending, timeout=0.20, return_when=FIRST_COMPLETED)
                heartbeat_index += 1
                self._check_budget(
                    phase=phase,
                    parallel_completed=completed,
                    parallel_total=total,
                    parallel_running=min(active_workers, len(pending)),
                    parallel_wait_seconds=max(0.0, time.monotonic() - waiting_started),
                    heartbeat_index=heartbeat_index,
                    **status,
                )
                if not done:
                    continue
                for future in done:
                    idx = futures[future]
                    result = future.result()
                    if result.get("aborted"):
                        for other in pending:
                            other.cancel()
                        _terminate_search_executor(active_workers)
                        self._raise_budget(
                            str(result.get("reason") or "worker_budget"),
                            str(result.get("message") or "搜索 worker 达到预算"),
                        )
                    ordered_results[idx] = result
                    completed += 1
                self._check_budget(
                    phase=phase,
                    parallel_completed=completed,
                    parallel_total=total,
                    parallel_running=min(active_workers, len(pending)),
                    parallel_wait_seconds=max(0.0, time.monotonic() - waiting_started),
                    heartbeat_index=heartbeat_index,
                    **status,
                )
        except SearchBudgetExceeded:
            for future in pending:
                future.cancel()
            _terminate_search_executor(active_workers)
            raise
        return [result for result in ordered_results if result is not None]

    def choose_action(self, env: BuckshotDonEnv, actor: str = PLAYER, include_sequence: bool = False) -> Decision:
        self._cache.clear()
        self._public_cache.clear()
        self._stage_cache.clear()
        self._stage_public_cache.clear()
        self._successor_cache.clear()
        self.nodes = 0
        self.diagnostics = self._fresh_diagnostics()
        self._start_search_runtime()
        s = env.state
        legal = env.legal_actions(actor)
        if not legal:
            raise RuntimeError("没有合法动作")

        if (
            actor == PLAYER
            and getattr(env.config, "stop_at_stage_win", False)
            and getattr(self.cfg, "use_stage_threshold_policy", True)
        ):
            decision = self._choose_action_stage_threshold(env, actor, include_sequence)
            self._finish_search_runtime()
            decision.diagnostics = dict(self.diagnostics)
            return decision

        belief = actor_belief_sequences(s, actor) or (tuple(s.shells),)
        ordered = self._order_actions(env, legal, actor, root=True)
        self._emit_progress(force=True, phase="展开根动作", root_action_total=len(ordered), depth_remaining=int(self.cfg.depth))
        candidates = []
        best_action = ordered[0]
        best_score = -math.inf

        parallel_results = None
        estimated_work = self._estimate_parallel_work([int(self.cfg.depth)] * len(ordered))
        self.diagnostics["parallel_estimated_work"] = estimated_work
        min_tasks = max(1, int(getattr(self.cfg, "parallel_min_tasks", 2)))
        min_work = max(0, int(getattr(self.cfg, "parallel_min_estimated_work", 256)))
        if self._parallel_search_allowed():
            if len(ordered) < min_tasks:
                self.diagnostics["parallel_skip_reason"] = f"独立根任务只有 {len(ordered)} 个，小于下限 {min_tasks}"
            elif estimated_work < min_work:
                self.diagnostics["parallel_skip_reason"] = f"估算工作量 {estimated_work} 小于下限 {min_work}"
            else:
                worker_cfg = copy.copy(self.cfg)
                worker_cfg.search_workers = 1
                worker_cfg.parallel_frontier_mode = "off"
                worker_cfg.search_timeout_seconds = 0.0
                if self._absolute_deadline_epoch > 0.0:
                    worker_cfg.search_absolute_deadline_epoch = self._absolute_deadline_epoch
                elif self._deadline_monotonic > 0.0:
                    worker_cfg.search_absolute_deadline_epoch = time.time() + max(0.0, self._deadline_monotonic - time.monotonic())
                task_count = len(ordered)
                max_nodes = max(0, int(getattr(worker_cfg, "search_max_nodes", 0) or 0))
                if max_nodes > 0:
                    remaining_budget = max(1, max_nodes - int(self.nodes))
                    worker_cfg.search_max_nodes = max(1, remaining_budget // max(1, task_count))
                payloads = [(env.clone_for_search(), action, actor, worker_cfg) for action in ordered]
                active_workers = min(max(1, int(self.cfg.search_workers)), len(payloads))
                try:
                    executor = _get_search_executor(active_workers)
                    futures = {executor.submit(score_root_action_parallel_task, payload): idx for idx, payload in enumerate(payloads)}
                    self._emit_progress(
                        force=True,
                        phase="多核计算根动作",
                        parallel_completed=0,
                        parallel_total=len(payloads),
                        parallel_running=active_workers,
                    )
                    parallel_results = self._collect_parallel_results(
                        executor,
                        futures,
                        active_workers,
                        phase="多核计算根动作",
                        total=len(payloads),
                    )
                    self.diagnostics["parallel_used"] = True
                    self.diagnostics["parallel_workers"] = active_workers
                    self.diagnostics["parallel_frontier_tasks"] = len(payloads)
                    self.diagnostics["parallel_frontier_depth"] = 1
                    self.diagnostics["parallel_root_scope"] = "all_root_actions"
                    self.diagnostics["parallel_skip_reason"] = ""
                except SearchBudgetExceeded:
                    raise
                except Exception as exc:
                    _terminate_search_executor(active_workers)
                    self.diagnostics["parallel_error"] = f"{type(exc).__name__}: {exc}"
                    self.diagnostics["parallel_skip_reason"] = "进程池异常，已回退串行"
                    parallel_results = None

        if parallel_results is not None:
            for result in parallel_results:
                action = result["action"]
                score = float(result["score"])
                self.nodes += int(result.get("nodes", 0))
                self._check_budget()
                candidates.append({"action": action, "action_zh": action.zh(), "score": score})
                if score > best_score:
                    best_score = score
                    best_action = action
        else:
            total = len(ordered)
            for idx, action in enumerate(ordered, start=1):
                self._check_budget(force_progress=True, phase="串行计算根动作", root_action=action.zh(), root_action_index=idx, root_action_total=total, depth_remaining=int(self.cfg.depth))
                score = self._expected_action_over_belief(env, action, actor, belief, self.cfg.depth)
                candidates.append({"action": action, "action_zh": action.zh(), "score": score})
                if score > best_score:
                    best_score = score
                    best_action = action

        candidates.sort(key=lambda x: x["score"], reverse=True)
        root_nodes = self.nodes
        # 旧版 include_sequence 会在主搜索结束后偷偷再跑一次搜索，进度条已经到尾部却仍在算。
        # 这里仅返回已确定的首个动作；后续动作应在应用真实结果后重新搜索。
        pv = [best_action.zh()] if include_sequence else []
        self._finish_search_runtime()
        return Decision(best_action, best_score, candidates, root_nodes, self.cfg.depth, len(belief), pv, dict(self.diagnostics))

    def _effective_stage_search_depth(self) -> int:
        if getattr(self.cfg, "stage_until_end_mode", False):
            return max(1, int(getattr(self.cfg, "stage_until_end_max_actions", self.cfg.depth)))
        return int(self.cfg.depth)

    def _stage_state_key(
        self,
        env: BuckshotDonEnv,
        include_hidden_shells: bool = True,
        dealer_order_matters_override: Optional[bool] = None,
    ) -> tuple:
        s = env.state
        if dealer_order_matters_override is None:
            dealer_order_matters = not bool(getattr(self.cfg, "dealer_item_order_uncertain", False))
        else:
            dealer_order_matters = bool(dealer_order_matters_override)
        return (
            s.stage_search_key(
                include_hidden_shells=include_hidden_shells,
                dealer_order_matters=dealer_order_matters,
            ),
            max(0, int(env.config.max_episode_steps) - int(s.total_steps)),
        )

    def _public_stage_player_key(self, env: BuckshotDonEnv, perspective: str, depth: int) -> tuple:
        s = env.state
        dealer_order_matters = not bool(getattr(self.cfg, "dealer_item_order_uncertain", False))
        return (
            "PUBLIC_STAGE_PLAYER",
            depth,
            perspective,
            bool(self.cfg.preserve_items_after_stage),
            float(self.cfg.stage_win_probability_threshold),
            s.current_actor,
            s.shells_remaining(),
            s.terminal,
            s.winner,
            s.player.public_key(item_order_matters=False),
            s.dealer.public_key(item_order_matters=dealer_order_matters),
            actor_belief_sequences(s, PLAYER),
            actor_belief_sequences(s, DEALER),
            max(0, int(env.config.max_episode_steps) - int(s.total_steps)),
        )

    def _outcome_group_key(
        self,
        env: BuckshotDonEnv,
        actions_used: int = 1,
        preserve_dealer_order: bool = False,
    ) -> tuple:
        if getattr(env.config, "stop_at_stage_win", False):
            return (
                actions_used,
                self._stage_state_key(
                    env,
                    include_hidden_shells=True,
                    dealer_order_matters_override=True if preserve_dealer_order else None,
                ),
            )
        return (actions_used, env.state.key())

    def _stage_items_carry_over_after_win(self, env: BuckshotDonEnv, event: Optional[dict] = None) -> bool:
        """
        当前阶段击杀庄家后，道具是否会继承到下一阶段。

        默认规则：
        - stage 1 -> stage 2：道具清空
        - stage 2 -> stage 3：道具清空
        - stage 3 -> 下一大阶段 stage 1：道具保留

        只有返回 True 时，阶段末道具价值才参与 90% 阈值后的比较。
        血量默认重置，因此阶段末血量不参与阈值后评分。
        """
        s = env.state
        ev = event if event is not None else (s.last_event or {})
        try:
            old_stage = int(ev.get("stage_end_stage", s.stage_index))
        except Exception:
            old_stage = int(s.stage_index)

        if old_stage == 1:
            return not bool(env.config.clear_items_stage_1_to_2)
        if old_stage == 2:
            return not bool(env.config.clear_items_stage_2_to_3)
        return bool(env.config.keep_items_group_3_to_next_1)

    def _stage_value_upper_bound(self, env: BuckshotDonEnv) -> float:
        """当前配置下阶段末可继承资源价值的保守上界，用于安全根剪枝。"""
        if not self.cfg.preserve_items_after_stage:
            return 0.0
        if not self._stage_items_carry_over_after_win(env):
            return 0.0

        slots = max(0, int(env.config.max_item_slots))
        item_values = [0.0] + [float(v) for v in ITEM_VALUE.values()]
        min_total = slots * min(item_values)
        max_total = slots * max(item_values)

        value = 0.0
        own_weight = float(self.cfg.stage_end_player_item_weight)
        value += max(min_total * own_weight, max_total * own_weight)

        # 阶段末价值中庄家道具项是 -dealer_value * weight。
        dealer_weight = float(self.cfg.stage_end_dealer_item_weight)
        value += max(-min_total * dealer_weight, -max_total * dealer_weight)
        return value

    def _accumulate_outcome(
        self,
        grouped: Dict[tuple, list],
        prob: float,
        nxt: BuckshotDonEnv,
        immediate: float,
        actions_used: int,
        *,
        preserve_dealer_order: bool = False,
    ) -> None:
        if prob <= 0.0:
            return
        key = self._outcome_group_key(nxt, actions_used, preserve_dealer_order=preserve_dealer_order)
        row = grouped.get(key)
        if row is None:
            grouped[key] = [float(prob), nxt, float(prob) * float(immediate), int(actions_used)]
        else:
            row[0] += float(prob)
            row[2] += float(prob) * float(immediate)

    @staticmethod
    def _finish_outcome_accumulator(grouped: Dict[tuple, list]) -> List[Tuple[float, BuckshotDonEnv, float, int]]:
        merged: List[Tuple[float, BuckshotDonEnv, float, int]] = []
        for total_prob, nxt, weighted_immediate, actions_used in grouped.values():
            if total_prob > 0.0:
                merged.append((total_prob, nxt, weighted_immediate / total_prob, actions_used))
        grouped.clear()
        return merged

    def _merge_weighted_outcomes(
        self,
        outcomes: List[Tuple[float, BuckshotDonEnv, float, int]],
        *,
        preserve_dealer_order: bool = False,
    ) -> List[Tuple[float, BuckshotDonEnv, float, int]]:
        """合并到达同一搜索状态的概率分支，并尽早释放原始列表。"""
        if not outcomes or not getattr(self.cfg, "aggregate_equivalent_outcomes", True):
            return outcomes

        grouped: Dict[tuple, list] = {}
        total = len(outcomes)
        for outcome_index, (prob, nxt, immediate, actions_used) in enumerate(outcomes, start=1):
            if (outcome_index & 1023) == 0:
                self._check_budget(phase="合并等价结果", frontier_size=total)
                self._check_memory_pressure()
            self._accumulate_outcome(
                grouped, prob, nxt, immediate, actions_used,
                preserve_dealer_order=preserve_dealer_order,
            )
        # 旧版在构造 merged 时仍同时保留完整 outcomes 和 grouped，峰值内存接近翻倍。
        outcomes.clear()
        return self._finish_outcome_accumulator(grouped)

    def _dealer_order_model(self) -> str:
        return str(getattr(self.cfg, "dealer_item_order_model", "fast_distribution") or "fast_distribution")

    def _dealer_action_cases(self, env: BuckshotDonEnv, actor: str) -> List[Tuple[float, BuckshotDonEnv, Action, str]]:
        """
        返回庄家动作 chance cases。

        - dealer_item_order_uncertain=False：沿用当前道具列表顺序，返回一个确定动作。
        - dealer_item_order_uncertain=True 且 dealer_item_order_model="fast_distribution"：
          不枚举 8!，直接计算随机内部顺序下的庄家动作概率分布。
        - dealer_item_order_uncertain=True 且 dealer_item_order_model="permutation"：
          保留旧版完整唯一排列枚举，精确但慢。
        """
        uncertain = actor == DEALER and bool(getattr(self.cfg, "dealer_item_order_uncertain", False))
        if not uncertain:
            try:
                a = self.dealer_agent.choose_action(env, actor)
            except Exception:
                legal = env.legal_actions(actor)
                a = self._order_actions(env, legal, actor, root=False)[0]
            return [(1.0, env, a, item_order_zh(env.state.players[actor].items))]

        if self._dealer_order_model() != "permutation":
            try:
                dist = self.dealer_agent.action_distribution_for_random_item_order(env, actor)
            except Exception:
                legal = env.legal_actions(actor)
                a = self._order_actions(env, legal, actor, root=False)[0]
                dist = [(1.0, a, "概率分布失败，回退启发式动作")]
            self.diagnostics["dealer_distribution_cases"] = max(
                int(self.diagnostics.get("dealer_distribution_cases", 0)),
                len(dist),
            )
            return [(prob, env, action, label) for prob, action, label in dist if prob > 0.0]

        orders = unique_item_orders_limited(
            env.state.players[actor].items,
            int(getattr(self.cfg, "dealer_item_order_permutation_limit", 50000)),
        )
        if not orders:
            orders = [tuple(env.state.players[actor].items)]

        cases: List[Tuple[float, BuckshotDonEnv, Action, str]] = []
        p = 1.0 / len(orders)

        for order_index, order in enumerate(orders, start=1):
            if (order_index & 127) == 0:
                self._check_budget(
                    phase="分析庄家道具排列",
                    dealer_orders_processed=order_index,
                    dealer_orders_total=len(orders),
                )
            sim = env.clone_for_search()
            sim.state.players[actor].items = list(order)
            try:
                a = self.dealer_agent.choose_action(sim, actor)
            except Exception:
                legal = sim.legal_actions(actor)
                a = self._order_actions(sim, legal, actor, root=False)[0]
            cases.append((p, sim, a, item_order_zh(order)))

        return cases

    def _canonicalize_uncertain_dealer_order(self, env: BuckshotDonEnv) -> None:
        """
        结果分布模型：庄家顺序未知时，玩家只观察道具多重集合和本阶段结果，
        不把某个隐藏排列泄漏给后续玩家决策。未来庄家回合会对剩余多重集合重新取
        唯一排列分布。
        """
        if not getattr(self.cfg, "dealer_item_order_uncertain", False):
            return
        rank = {item: i for i, item in enumerate(ITEM_POOL)}
        env.state.dealer.items.sort(key=lambda item: (rank.get(item, 999), item))

    def _dealer_phase_outcomes(
        self,
        env: BuckshotDonEnv,
        actor: str,
        depth: int,
    ) -> List[Tuple[float, BuckshotDonEnv, float, int]]:
        """
        从庄家节点一直模拟到庄家回合结束/阶段终止/动作预算耗尽，再按结果状态合并。

        返回 (概率, 结果环境, 庄家阶段内折扣后的即时分前缀, 消耗动作数)。
        这把大量“不同排列但结果相同”的子树压成一次递归。
        """
        if actor != DEALER or not getattr(self.cfg, "aggregate_dealer_phase", True):
            cases = self._dealer_action_cases(env, actor)
            out: List[Tuple[float, BuckshotDonEnv, float, int]] = []
            for case_prob, base_env, action, _label in cases:
                risk = self._action_risk_adjustment(base_env, action)
                for succ_prob, nxt, reward in self._successors(base_env, action):
                    out.append((case_prob * succ_prob, nxt, risk + reward, 1))
            return self._merge_weighted_outcomes(out)

        uncertain = bool(getattr(self.cfg, "dealer_item_order_uncertain", False))

        # v5.11：庄家道具顺序不可观测时的快速概率模型。
        # 这里不再建立 8! 个隐藏排列前沿，而是在庄家的每一步根据当前道具多重集合
        # 直接生成“随机顺序下第一个满足条件的动作分布”，再按概率展开。
        if uncertain and self._dealer_order_model() != "permutation":
            self.diagnostics["dealer_order_model"] = self._dealer_order_model()
            frontier: List[Tuple[float, BuckshotDonEnv, float, int]] = [(1.0, env.clone_for_search(), 0.0, 0)]
            finished_grouped: Dict[tuple, list] = {}
            dealer_layer = 0
            while frontier:
                dealer_layer += 1
                self._check_budget(
                    phase=f"庄家概率阶段第 {dealer_layer} 层",
                    frontier_size=len(frontier),
                    depth_remaining=depth,
                )
                self._check_memory_pressure(force=True)
                next_grouped: Dict[tuple, list] = {}
                raw_count = 0
                for frontier_index, (path_prob, cur, discounted_immediate, used) in enumerate(frontier, start=1):
                    if (frontier_index & 127) == 0:
                        self._check_budget(
                            phase=f"庄家概率阶段第 {dealer_layer} 层",
                            frontier_size=len(frontier),
                            depth_remaining=max(0, depth - used),
                        )
                        self._check_memory_pressure()
                    state = cur.state
                    if path_prob <= 0.0 or state.terminal or state.current_actor != actor or used >= depth:
                        self._canonicalize_uncertain_dealer_order(cur)
                        self._accumulate_outcome(
                            finished_grouped, path_prob, cur, discounted_immediate, used,
                            preserve_dealer_order=False,
                        )
                        continue

                    legal = cur.legal_actions(actor)
                    if not legal:
                        self._canonicalize_uncertain_dealer_order(cur)
                        self._accumulate_outcome(
                            finished_grouped, path_prob, cur, discounted_immediate, used,
                            preserve_dealer_order=False,
                        )
                        continue

                    self._visit_node(
                        phase=f"庄家概率阶段第 {dealer_layer} 层",
                        depth_remaining=max(0, depth - used),
                        frontier_size=len(frontier),
                    )
                    cases = self._dealer_action_cases(cur, actor)
                    self.diagnostics["dealer_distribution_expansions"] = int(self.diagnostics.get("dealer_distribution_expansions", 0)) + 1
                    for case_prob, base_env, action, _label in cases:
                        if case_prob <= 0.0:
                            continue
                        risk = self._action_risk_adjustment(base_env, action)
                        for succ_prob, nxt, reward in self._successors(base_env, action):
                            raw_count += 1
                            new_used = used + 1
                            new_immediate = discounted_immediate + (self.cfg.discount ** used) * (risk + reward)
                            self._canonicalize_uncertain_dealer_order(nxt)
                            self._accumulate_outcome(
                                next_grouped, path_prob * case_prob * succ_prob, nxt, new_immediate, new_used,
                                preserve_dealer_order=False,
                            )

                # 不再同时持有 raw next_frontier 与 grouped；内存与“合并后唯一状态数”成正比。
                frontier.clear()
                frontier = self._finish_outcome_accumulator(next_grouped)
                self._emit_progress(
                    phase=f"庄家概率阶段第 {dealer_layer} 层流式合并完成",
                    frontier_size=len(frontier),
                    frontier_raw_size=raw_count,
                    depth_remaining=max(0, depth - dealer_layer),
                )

            merged = self._finish_outcome_accumulator(finished_grouped)
            self.diagnostics["dealer_raw_leaves"] += len(merged)
            self.diagnostics["dealer_merged_outcomes"] += len(merged)
            return merged

        items = list(env.state.players[actor].items)
        if uncertain:
            total_orders = unique_item_order_count(items)
            limit = max(1, int(getattr(self.cfg, "dealer_item_order_permutation_limit", 50000)))
            orders = unique_item_orders_limited(items, limit)
            if not orders:
                orders = [tuple(items)]
            self.diagnostics["dealer_raw_orders"] += len(orders)
            self.diagnostics["dealer_total_unique_orders"] = max(
                int(self.diagnostics.get("dealer_total_unique_orders", 0)),
                total_orders,
            )
            if len(orders) < total_orders:
                self.diagnostics["dealer_orders_truncated"] = True
                self.diagnostics["dealer_orders_kept"] = len(orders)
        else:
            orders = [tuple(items)]
            self.diagnostics["dealer_raw_orders"] += 1

        order_prob = 1.0 / max(1, len(orders))
        frontier: List[Tuple[float, BuckshotDonEnv, float, int]] = []
        self._check_budget(
            phase="建立庄家排列前沿",
            dealer_orders_processed=0,
            dealer_orders_total=len(orders),
            frontier_size=len(orders),
            depth_remaining=depth,
        )
        for order_index, order in enumerate(orders, start=1):
            if (order_index & 127) == 0:
                self._check_budget(
                    phase="建立庄家排列前沿",
                    dealer_orders_processed=order_index,
                    dealer_orders_total=len(orders),
                    frontier_size=len(frontier),
                    depth_remaining=depth,
                )
                self._check_memory_pressure()
            base = env.clone_for_search()
            base.state.players[actor].items = list(order)
            frontier.append((order_prob, base, 0.0, 0))

        finished_grouped: Dict[tuple, list] = {}
        dealer_layer = 0
        while frontier:
            dealer_layer += 1
            self._check_budget(
                phase=f"庄家阶段第 {dealer_layer} 层",
                frontier_size=len(frontier),
                depth_remaining=depth,
                dealer_orders_processed=len(orders),
                dealer_orders_total=len(orders),
            )
            self._check_memory_pressure(force=True)
            next_grouped: Dict[tuple, list] = {}
            raw_count = 0
            for frontier_index, (path_prob, cur, discounted_immediate, used) in enumerate(frontier, start=1):
                if (frontier_index & 127) == 0:
                    self._check_budget(
                        phase=f"庄家阶段第 {dealer_layer} 层",
                        frontier_size=len(frontier),
                        depth_remaining=max(0, depth - used),
                    )
                    self._check_memory_pressure()
                state = cur.state
                if path_prob <= 0.0 or state.terminal or state.current_actor != actor or used >= depth:
                    self._canonicalize_uncertain_dealer_order(cur)
                    self._accumulate_outcome(
                        finished_grouped, path_prob, cur, discounted_immediate, used, preserve_dealer_order=True
                    )
                    continue

                legal = cur.legal_actions(actor)
                if not legal:
                    self._canonicalize_uncertain_dealer_order(cur)
                    self._accumulate_outcome(
                        finished_grouped, path_prob, cur, discounted_immediate, used, preserve_dealer_order=True
                    )
                    continue

                self._visit_node(
                    phase=f"庄家阶段第 {dealer_layer} 层",
                    depth_remaining=max(0, depth - used),
                    frontier_size=len(frontier),
                )
                try:
                    action = self.dealer_agent.choose_action(cur, actor)
                except Exception:
                    action = self._order_actions(cur, legal, actor, root=False)[0]

                risk = self._action_risk_adjustment(cur, action)
                for succ_prob, nxt, reward in self._successors(cur, action):
                    raw_count += 1
                    new_used = used + 1
                    new_immediate = discounted_immediate + (self.cfg.discount ** used) * (risk + reward)
                    self._accumulate_outcome(
                        next_grouped, path_prob * succ_prob, nxt, new_immediate, new_used, preserve_dealer_order=True
                    )

            frontier.clear()
            frontier = self._finish_outcome_accumulator(next_grouped)
            self._emit_progress(
                phase=f"庄家阶段第 {dealer_layer} 层流式合并完成",
                frontier_size=len(frontier),
                frontier_raw_size=raw_count,
                depth_remaining=max(0, depth - dealer_layer),
            )

        merged = self._finish_outcome_accumulator(finished_grouped)
        self.diagnostics["dealer_raw_leaves"] += len(merged)
        self.diagnostics["dealer_merged_outcomes"] += len(merged)
        return merged



    def _stage_end_value(self, env: BuckshotDonEnv) -> float:
        """
        当前阶段胜利后的可继承资源价值。

        v5.13 规则：
        - 血量会重置，所以阶段末血量价值永远不计入这里。
        - 如果击杀庄家后道具会清空，阶段末道具价值也为 0。
        - 只有 stage 3 -> 下一大阶段 stage 1 这种道具会保留的情况，
          才计算：玩家剩余道具价值 × 权重 - 庄家剩余道具价值 × 权重。
        """
        if not self.cfg.preserve_items_after_stage:
            return 0.0
        if not self._stage_items_carry_over_after_win(env):
            return 0.0

        s = env.state
        ev = s.last_event or {}
        own_item_value = float(
            ev.get("stage_end_player_item_value", sum(ITEM_VALUE.get(it, 0.0) for it in s.player.items))
        )
        dealer_item_value = float(
            ev.get("stage_end_dealer_item_value", sum(ITEM_VALUE.get(it, 0.0) for it in s.dealer.items))
        )
        return (
            own_item_value * self.cfg.stage_end_player_item_weight
            - dealer_item_value * self.cfg.stage_end_dealer_item_weight
        )

    def _stage_stats_key(self, env: BuckshotDonEnv, perspective: str, depth: int) -> tuple:
        return (
            "STAGE_STATS",
            depth,
            perspective,
            self.cfg.preserve_items_after_stage,
            self.cfg.stage_win_probability_threshold,
            self._stage_state_key(env, include_hidden_shells=True),
        )

    def _stage_leaf_after_dealer_finished_stats(self, env: BuckshotDonEnv, perspective: str) -> tuple:
        """深度用完但仍在庄家回合时，补完庄家阶段再做阶段统计叶子评分。"""
        if (
            not bool(getattr(self.cfg, "finish_dealer_turn_at_leaf", True))
            or env.state.terminal
            or env.state.current_actor != DEALER
        ):
            return (0.0, 0.0, self._heuristic(env))

        max_actions = max(1, int(getattr(self.cfg, "finish_dealer_turn_max_actions", 12)))
        weighted_w: List[float] = []
        weighted_v: List[float] = []
        weighted_f: List[float] = []
        outcomes = self._dealer_phase_outcomes(env, DEALER, max_actions)
        self.diagnostics["leaf_dealer_finish_calls"] = int(self.diagnostics.get("leaf_dealer_finish_calls", 0)) + 1
        for prob, nxt, immediate, used in outcomes:
            s2 = nxt.state
            if s2.terminal and s2.winner == PLAYER:
                w, v, f = (1.0, self._stage_end_value(nxt), self._heuristic(nxt))
            elif s2.terminal and s2.winner == DEALER:
                w, v, f = (0.0, 0.0, self.cfg.death_penalty)
            else:
                w, v, f = (0.0, 0.0, self._heuristic(nxt))
            weighted_w.append(prob * w)
            weighted_v.append(prob * v)
            weighted_f.append(prob * (immediate + (self.cfg.discount ** used) * f))
        return (math.fsum(weighted_w), math.fsum(weighted_v), math.fsum(weighted_f))

    def _evaluate_leaf_after_dealer_finished(self, env: BuckshotDonEnv, perspective: str) -> float:
        """普通 Expectimax 叶子：若停在庄家半回合，补完庄家阶段再打分。"""
        if (
            not bool(getattr(self.cfg, "finish_dealer_turn_at_leaf", True))
            or env.state.terminal
            or env.state.current_actor != DEALER
        ):
            return self._heuristic(env)
        max_actions = max(1, int(getattr(self.cfg, "finish_dealer_turn_max_actions", 12)))
        vals: List[float] = []
        for prob, nxt, immediate, used in self._dealer_phase_outcomes(env, DEALER, max_actions):
            vals.append(prob * (immediate + (self.cfg.discount ** used) * self._heuristic(nxt)))
        self.diagnostics["leaf_dealer_finish_calls"] = int(self.diagnostics.get("leaf_dealer_finish_calls", 0)) + 1
        return math.fsum(vals)

    def _stage_stats_eval(self, env: BuckshotDonEnv, perspective: str, depth: int) -> tuple:
        """
        返回：
        (win_prob, win_value_sum, fallback_score)

        win_prob: 当前阶段胜利概率
        win_value_sum: 胜利分支上的阶段末价值概率加权和
        fallback_score: 旧式 expectimax 分数，用于阈值外/平局时兜底
        """
        self._visit_node(phase="递归评估阶段胜率", depth_remaining=depth)
        s = env.state
        key = self._stage_stats_key(env, perspective, depth)
        if key in self._stage_cache:
            self.diagnostics["stage_cache_hits"] += 1
            return self._stage_cache[key]

        if s.terminal:
            if s.winner == PLAYER:
                out = (1.0, self._stage_end_value(env), self._heuristic(env))
            elif s.winner == DEALER:
                out = (0.0, 0.0, self.cfg.death_penalty)
            else:
                out = (0.0, 0.0, self._heuristic(env))
            self._stage_cache[key] = out
            return out

        if depth <= 0:
            out = self._stage_leaf_after_dealer_finished_stats(env, perspective)
            self._stage_cache[key] = out
            return out

        actor = s.current_actor
        legal = env.legal_actions(actor)
        if not legal:
            out = (0.0, 0.0, self._heuristic(env))
            self._stage_cache[key] = out
            return out

        if actor == perspective:
            if getattr(self.cfg, "canonical_stage_cache", True):
                public_key = self._public_stage_player_key(env, perspective, depth)
                cached_public = self._stage_public_cache.get(public_key)
                if cached_public is not None:
                    self.diagnostics["stage_public_cache_hits"] += 1
                    self._stage_cache[key] = cached_public
                    return cached_public

            actions = self._order_actions(env, legal, actor, root=False)
            if self.cfg.max_branch_actions > 0:
                actions = actions[: self.cfg.max_branch_actions]
            belief = actor_belief_sequences(s, actor) or (tuple(s.shells),)

            best = None
            for a in actions:
                stats = self._stage_stats_action_over_belief(env, a, perspective, belief, depth)
                if best is None or self._stage_stats_better(stats, best):
                    best = stats
                    # 精确上界：100% 胜率且阶段末价值已达到理论上限，不可能被超越。
                    if (
                        stats[0] >= 1.0 - 1e-12
                        and self._stage_stats_conditional_value(stats) >= self._stage_value_upper_bound(env) - 1e-9
                    ):
                        break
            out = best if best is not None else (0.0, 0.0, self._heuristic(env))
            if getattr(self.cfg, "canonical_stage_cache", True):
                self._stage_public_cache[public_key] = out
        else:
            weighted_w = []
            weighted_v = []
            weighted_f = []
            for prob, nxt, immediate, used in self._dealer_phase_outcomes(env, actor, depth):
                if used <= 0:
                    w, v, f = (0.0, 0.0, self._heuristic(nxt))
                else:
                    w, v, f = self._stage_stats_eval(nxt, perspective, depth - used)
                weighted_w.append(prob * w)
                weighted_v.append(prob * v)
                weighted_f.append(prob * (immediate + (self.cfg.discount ** used) * f))
            out = (math.fsum(weighted_w), math.fsum(weighted_v), math.fsum(weighted_f))

        self._stage_cache[key] = out
        return out

    def _stage_action_frontier_over_belief(
        self,
        env: BuckshotDonEnv,
        action: Action,
        perspective: str,
        belief,
    ) -> List[Tuple[float, BuckshotDonEnv, float, int]]:
        p = 1.0 / max(1, len(belief))
        raw: List[Tuple[float, BuckshotDonEnv, float, int]] = []
        for seq in belief:
            sim = env.clone_for_search()
            sim.set_hidden_shells_for_search(seq)
            risk_adjustment = self._action_risk_adjustment(sim, action)
            for succ_prob, nxt, reward in self._successors(sim, action):
                raw.append((p * succ_prob, nxt, risk_adjustment + reward, 1))

        self.diagnostics["belief_raw_branches"] += len(raw)
        merged = self._merge_weighted_outcomes(raw)
        self.diagnostics["belief_merged_outcomes"] += len(merged)
        return merged

    def _stage_stats_action_over_belief(self, env: BuckshotDonEnv, action: Action, perspective: str, belief, depth: int) -> tuple:
        weighted_w = []
        weighted_v = []
        weighted_f = []
        for prob, nxt, immediate, used in self._stage_action_frontier_over_belief(env, action, perspective, belief):
            w, v, f = self._stage_stats_eval(nxt, perspective, depth - used)
            weighted_w.append(prob * w)
            weighted_v.append(prob * v)
            weighted_f.append(prob * (immediate + (self.cfg.discount ** used) * f))
        return (math.fsum(weighted_w), math.fsum(weighted_v), math.fsum(weighted_f))

    def _stage_stats_after_action(self, env: BuckshotDonEnv, action: Action, perspective: str, depth: int) -> tuple:
        risk_adjustment = self._action_risk_adjustment(env, action)
        succ = self._successors(env, action)
        raw = [(prob, nxt, risk_adjustment + reward, 1) for prob, nxt, reward in succ]
        merged = self._merge_weighted_outcomes(raw)
        weighted_w = []
        weighted_v = []
        weighted_f = []
        for prob, nxt, immediate, used in merged:
            w, v, f = self._stage_stats_eval(nxt, perspective, depth - used)
            weighted_w.append(prob * w)
            weighted_v.append(prob * v)
            weighted_f.append(prob * (immediate + (self.cfg.discount ** used) * f))
        return (math.fsum(weighted_w), math.fsum(weighted_v), math.fsum(weighted_f))

    def _stage_stats_conditional_value(self, stats: tuple) -> float:
        win_prob, win_value_sum, _fallback = stats
        if win_prob <= 1e-12:
            return -math.inf
        return win_value_sum / win_prob

    def _stage_threshold_score(self, stats: tuple) -> float:
        """
        v5.12：达到 90% 阈值后的根动作比较分。

        分数 = 胜利分支阶段末质量 + max(0, 胜率 - 阈值) * 超额胜率权重

        阶段末质量由 _stage_end_value 决定。
        v5.13 中，血量会重置，因此不计阶段末血量；
        道具也只有在跨大阶段会保留时才参与比较。
        """
        win_prob, _win_value_sum, fallback = stats
        cond = self._stage_stats_conditional_value(stats)
        if not math.isfinite(cond):
            return fallback
        threshold = float(self.cfg.stage_win_probability_threshold)
        excess = max(0.0, float(win_prob) - threshold)
        weight = float(getattr(self.cfg, "stage_threshold_excess_prob_weight", 100.0))
        return cond + excess * weight

    def _stage_stats_better(self, a: tuple, b: tuple) -> bool:
        aw, _av, af = a
        bw, _bv, bf = b
        threshold = float(self.cfg.stage_win_probability_threshold)
        a_ok = aw >= threshold
        b_ok = bw >= threshold

        if a_ok and not b_ok:
            return True
        if b_ok and not a_ok:
            return False

        if a_ok and b_ok:
            # v5.12：90% 以上后，不再只比较保留价值；超出 90% 的胜率也按权重计入。
            ac = self._stage_threshold_score(a)
            bc = self._stage_threshold_score(b)
            if abs(ac - bc) > 1e-9:
                return ac > bc
            if abs(aw - bw) > 1e-9:
                return aw > bw
            return af > bf

        # 没有任何动作达到阈值时，优先提高胜率。
        if abs(aw - bw) > 1e-9:
            return aw > bw
        return af > bf

    def _parallel_search_allowed(self) -> bool:
        workers = max(1, int(getattr(self.cfg, "search_workers", 1)))
        self.diagnostics["parallel_configured_workers"] = workers
        mode = str(getattr(self.cfg, "parallel_frontier_mode", "auto") or "auto").lower()
        if workers <= 1:
            self.diagnostics["parallel_skip_reason"] = "search_workers=1（单进程）"
            return False
        if mode == "off":
            self.diagnostics["parallel_skip_reason"] = "并行前沿模式已关闭"
            return False
        try:
            proc = multiprocessing.current_process()
            # episode-level worker / daemon 内禁止再开进程池，防止 workers 相乘。
            if proc.daemon or proc.name != "MainProcess":
                self.diagnostics["parallel_skip_reason"] = "当前位于 episode 子进程，已禁用嵌套搜索进程池"
                return False
        except Exception as exc:
            self.diagnostics["parallel_skip_reason"] = f"无法确认主进程：{type(exc).__name__}"
            return False
        return True

    def _estimate_parallel_work(self, depths) -> int:
        """
        粗略估算每个独立子树前三层的潜在叶子量。

        v5.9 使用 tasks * depth²，而默认阈值是 1000；UI 常见的 4~10 个动作、
        深度 4~8 通常只有几十到几百，导致多核分支永远不执行。这里用受限分支因子
        估算前三层，既能过滤真正很小的搜索，又能让正常复杂局面启动进程池。
        """
        branch = max(2, min(8, int(getattr(self.cfg, "max_branch_actions", 8) or 8)))
        total = 0
        for raw_depth in depths:
            depth = max(0, int(raw_depth))
            exponent = min(max(depth - 1, 0), 3)
            total += branch ** exponent
        return int(total)

    def _merge_parallel_components(self, components: List[dict]) -> List[dict]:
        grouped: Dict[tuple, dict] = {}
        for component_index, comp in enumerate(components, start=1):
            if (component_index & 1023) == 0:
                self._check_budget(phase="合并并行前沿", frontier_size=len(components))
            prob = float(comp["prob"])
            if prob <= 0.0:
                continue
            key = (
                comp["action"].key(),
                int(comp["depth"]),
                round(float(comp["continuation_discount"]), 15),
                self._outcome_group_key(comp["env"], 0),
            )
            row = grouped.get(key)
            if row is None:
                grouped[key] = {
                    **comp,
                    "prob": prob,
                    "weighted_prefix": prob * float(comp["prefix"]),
                }
            else:
                row["prob"] += prob
                row["weighted_prefix"] += prob * float(comp["prefix"])
        out = []
        for row in grouped.values():
            prob = float(row["prob"])
            row["prefix"] = float(row.pop("weighted_prefix")) / prob
            out.append(row)
        return out

    def _parallel_stage_root_stats(
        self,
        env: BuckshotDonEnv,
        actor: str,
        ordered: List[Action],
        belief,
        depth: int,
    ) -> Optional[Dict[tuple, tuple]]:
        if not self._parallel_search_allowed():
            return None

        workers = max(1, int(self.cfg.search_workers))
        mode = str(getattr(self.cfg, "parallel_frontier_mode", "auto") or "auto").lower()
        target = max(
            int(getattr(self.cfg, "parallel_min_tasks", 2)),
            workers * max(1, int(getattr(self.cfg, "parallel_tasks_per_worker", 2))),
        )

        components: List[dict] = []
        self._check_budget(
            force_progress=True,
            phase="展开并行第一层前沿",
            root_action_total=len(ordered),
            depth_remaining=depth,
        )
        for action_index, action in enumerate(ordered, start=1):
            self._check_budget(
                phase="展开并行第一层前沿",
                root_action=action.zh(),
                root_action_index=action_index,
                root_action_total=len(ordered),
                depth_remaining=depth,
                frontier_size=len(components),
            )
            for prob, nxt, immediate, used in self._stage_action_frontier_over_belief(env, action, actor, belief):
                components.append({
                    "action": action,
                    "prob": prob,
                    "env": nxt,
                    "prefix": immediate,
                    "continuation_discount": self.cfg.discount ** used,
                    "depth": depth - used,
                })
        components = self._merge_parallel_components(components)
        frontier_depth = 1
        self._emit_progress(force=True, phase="并行第一层前沿合并完成", frontier_size=len(components), depth_remaining=depth)

        allow_second = mode in {"auto", "second_layer", "2", "two"}
        if allow_second and len(components) < target and int(getattr(self.cfg, "parallel_max_frontier_depth", 2)) >= 2:
            expanded: List[dict] = []
            for comp_index, comp in enumerate(components, start=1):
                self._check_budget(
                    phase="展开并行第二层前沿",
                    frontier_size=len(components),
                    parallel_completed=comp_index - 1,
                    parallel_total=len(components),
                    depth_remaining=int(comp["depth"]),
                )
                nxt = comp["env"]
                remaining_depth = int(comp["depth"])
                if remaining_depth > 0 and not nxt.state.terminal and nxt.state.current_actor == DEALER:
                    phase = self._dealer_phase_outcomes(nxt, DEALER, remaining_depth)
                    for p2, nxt2, dealer_immediate, used2 in phase:
                        expanded.append({
                            "action": comp["action"],
                            "prob": float(comp["prob"]) * p2,
                            "env": nxt2,
                            "prefix": float(comp["prefix"]) + float(comp["continuation_discount"]) * dealer_immediate,
                            "continuation_discount": float(comp["continuation_discount"]) * (self.cfg.discount ** used2),
                            "depth": remaining_depth - used2,
                        })
                else:
                    expanded.append(comp)
            components = self._merge_parallel_components(expanded)
            frontier_depth = 2
            self._emit_progress(force=True, phase="并行第二层前沿合并完成", frontier_size=len(components), depth_remaining=depth)

        min_tasks = max(1, int(getattr(self.cfg, "parallel_min_tasks", 2)))
        if len(components) < min_tasks:
            self.diagnostics["parallel_skip_reason"] = f"合并后独立前沿只有 {len(components)} 个，小于下限 {min_tasks}"
            return None

        estimated_work = self._estimate_parallel_work(int(comp["depth"]) for comp in components)
        self.diagnostics["parallel_estimated_work"] = estimated_work
        min_work = max(0, int(getattr(self.cfg, "parallel_min_estimated_work", 256)))
        if estimated_work < min_work:
            self.diagnostics["parallel_skip_reason"] = f"估算工作量 {estimated_work} 小于下限 {min_work}"
            return None

        worker_cfg = copy.copy(self.cfg)
        worker_cfg.search_workers = 1
        worker_cfg.parallel_frontier_mode = "off"
        worker_cfg.search_timeout_seconds = 0.0
        if self._absolute_deadline_epoch > 0.0:
            worker_cfg.search_absolute_deadline_epoch = self._absolute_deadline_epoch
        elif self._deadline_monotonic > 0.0:
            worker_cfg.search_absolute_deadline_epoch = time.time() + max(0.0, self._deadline_monotonic - time.monotonic())
        task_count = len(components)
        max_nodes = max(0, int(getattr(worker_cfg, "search_max_nodes", 0) or 0))
        if max_nodes > 0:
            remaining_budget = max(1, max_nodes - int(self.nodes))
            worker_cfg.search_max_nodes = max(1, remaining_budget // max(1, task_count))
        payloads = [(comp["env"], actor, int(comp["depth"]), worker_cfg) for comp in components]
        active_workers = min(workers, len(payloads))

        try:
            executor = _get_search_executor(active_workers)
            futures = {executor.submit(_stage_frontier_worker, payload): idx for idx, payload in enumerate(payloads)}
            self._emit_progress(
                force=True,
                phase="多核计算搜索子树",
                parallel_completed=0,
                parallel_total=len(payloads),
                parallel_running=active_workers,
                frontier_size=len(components),
                depth_remaining=depth,
            )
            results = self._collect_parallel_results(
                executor,
                futures,
                active_workers,
                phase="多核计算搜索子树",
                total=len(payloads),
                frontier_size=len(components),
                depth_remaining=depth,
            )
        except SearchBudgetExceeded:
            raise
        except Exception as exc:
            _terminate_search_executor(active_workers)
            self.diagnostics["parallel_error"] = f"{type(exc).__name__}: {exc}"
            self.diagnostics["parallel_skip_reason"] = "进程池异常，已回退串行"
            return None

        by_action: Dict[tuple, list] = {}
        for comp, result in zip(components, results):
            action_key = comp["action"].key()
            row = by_action.setdefault(action_key, [[], [], []])
            prob = float(comp["prob"])
            w, v, f = result["stats"]
            row[0].append(prob * w)
            row[1].append(prob * v)
            row[2].append(prob * (float(comp["prefix"]) + float(comp["continuation_discount"]) * f))
            self.nodes += int(result.get("nodes", 0))
            self._check_budget()

        stats_by_action = {
            key: (math.fsum(parts[0]), math.fsum(parts[1]), math.fsum(parts[2]))
            for key, parts in by_action.items()
        }
        self.diagnostics["parallel_used"] = True
        self.diagnostics["parallel_workers"] = active_workers
        self.diagnostics["parallel_frontier_tasks"] = len(components)
        self.diagnostics["parallel_frontier_depth"] = frontier_depth
        self.diagnostics["parallel_root_scope"] = "all_root_actions"
        self.diagnostics["parallel_skip_reason"] = ""
        return stats_by_action

    def _choose_action_stage_threshold(self, env: BuckshotDonEnv, actor: str, include_sequence: bool) -> Decision:
        s = env.state
        legal = env.legal_actions(actor)
        if not legal:
            raise RuntimeError("没有合法动作")

        belief = actor_belief_sequences(s, actor) or (tuple(s.shells),)
        ordered = self._order_actions(env, legal, actor, root=True)
        depth = self._effective_stage_search_depth()
        self._check_budget(
            force_progress=True,
            phase="准备阶段胜率搜索",
            root_action_total=len(ordered),
            depth_remaining=depth,
        )

        stats_by_action: Dict[tuple, tuple] = {}
        exact_by_action: Dict[tuple, bool] = {}
        pruned_by_action: Dict[tuple, bool] = {}

        # 多核模式必须从所有根动作一起拆分。v5.9 先把排序第一的动作完整串行算完，
        # 而它通常正是最慢的动作；若它达到 100% 胜率还会直接进入短探测，进程池完全不会启动。
        # v5.9.1 在显式配置 search_workers>1 时先尝试并行计算全部根动作；并行成功后
        # 所有候选都是精确值，不再执行串行首动作/短探测路径。
        parallel_all = self._parallel_stage_root_stats(env, actor, ordered, belief, depth)
        if parallel_all is not None and all(action.key() in parallel_all for action in ordered):
            for action in ordered:
                stats_by_action[action.key()] = parallel_all[action.key()]
                exact_by_action[action.key()] = True
                pruned_by_action[action.key()] = False
            self.diagnostics["root_decisive_win_pruning"] = False
            self.diagnostics["root_pruned_candidates"] = 0
        else:
            # 串行回退仍保留原有 100% 路线短探测优化。
            first = ordered[0]
            self._check_budget(
                force_progress=True,
                phase="串行计算根动作",
                root_action=first.zh(),
                root_action_index=1,
                root_action_total=len(ordered),
                depth_remaining=depth,
            )
            first_stats = self._stage_stats_action_over_belief(env, first, actor, belief, depth)
            stats_by_action[first.key()] = first_stats
            exact_by_action[first.key()] = True
            pruned_by_action[first.key()] = False

            first_is_certain_win = first_stats[0] >= 1.0 - 1e-12
            proven_optimum = (
                first_is_certain_win
                and self._stage_stats_conditional_value(first_stats) >= self._stage_value_upper_bound(env) - 1e-9
            )
            can_prune_root = (
                first_is_certain_win
                and bool(getattr(self.cfg, "prune_root_after_proven_optimum", True))
                and not bool(getattr(self.cfg, "exact_all_candidate_metrics", False))
            )

            remaining = ordered[1:]
            if can_prune_root:
                probe_depth = max(1, min(depth, int(getattr(self.cfg, "pruned_candidate_probe_depth", 3))))
                for offset, action in enumerate(remaining, start=2):
                    self._check_budget(
                        force_progress=True,
                        phase="短探测其他候选",
                        root_action=action.zh(),
                        root_action_index=offset,
                        root_action_total=len(ordered),
                        depth_remaining=probe_depth,
                    )
                    stats = self._stage_stats_action_over_belief(env, action, actor, belief, probe_depth)
                    stats_by_action[action.key()] = stats
                    exact = stats[0] >= 1.0 - 1e-12
                    exact_by_action[action.key()] = exact
                    pruned_by_action[action.key()] = not exact
                self.diagnostics["root_proven_optimum"] = bool(proven_optimum)
                self.diagnostics["root_decisive_win_pruning"] = True
                self.diagnostics["root_pruned_candidates"] = sum(1 for v in pruned_by_action.values() if v)
                self.diagnostics["candidate_probe_depth"] = probe_depth
            else:
                for offset, action in enumerate(remaining, start=2):
                    self._check_budget(
                        force_progress=True,
                        phase="串行计算根动作",
                        root_action=action.zh(),
                        root_action_index=offset,
                        root_action_total=len(ordered),
                        depth_remaining=depth,
                    )
                    stats = self._stage_stats_action_over_belief(env, action, actor, belief, depth)
                    stats_by_action[action.key()] = stats
                    exact_by_action[action.key()] = True
                    pruned_by_action[action.key()] = False

        rows = []
        best_row = None

        for action in ordered:
            stats = stats_by_action[action.key()]
            win_prob, win_value_sum, fallback = stats
            cond_value = self._stage_stats_conditional_value(stats)
            threshold_score = self._stage_threshold_score(stats)
            meets_threshold = win_prob >= self.cfg.stage_win_probability_threshold
            row = {
                "action": action,
                "action_zh": action.zh(),
                "score": threshold_score if meets_threshold else fallback,
                "fallback_score": fallback,
                "win_probability": win_prob,
                "stage_value_sum": win_value_sum,
                "stage_value_conditional": cond_value,
                "stage_threshold_score": threshold_score,
                "stage_probability_excess_score": max(0.0, win_prob - self.cfg.stage_win_probability_threshold) * float(getattr(self.cfg, "stage_threshold_excess_prob_weight", 100.0)),
                "meets_threshold": meets_threshold,
                "selection_mode": "threshold_surplus_value" if meets_threshold else "win_probability",
                "items_preserved": bool(self.cfg.preserve_items_after_stage),
                "stage_until_end_mode": bool(self.cfg.stage_until_end_mode),
                "dealer_order_uncertain": bool(self.cfg.dealer_item_order_uncertain),
                "candidate_exact": bool(exact_by_action.get(action.key(), True)),
                "pruned_by_proven_optimum": bool(pruned_by_action.get(action.key(), False)),
            }
            rows.append(row)
            if best_row is None or self._stage_stats_better(stats, best_row["_stats"]):
                best_row = dict(row)
                best_row["_stats"] = stats

        any_ok = any(r["meets_threshold"] for r in rows)
        if any_ok:
            rows.sort(key=lambda r: (
                not r["meets_threshold"],
                -(r["stage_threshold_score"] if math.isfinite(r["stage_threshold_score"]) else -1e18),
                -r["win_probability"],
                -r["fallback_score"],
            ))
        else:
            rows.sort(key=lambda r: (-r["win_probability"], -r["fallback_score"]))

        best_action = best_row["action"]
        best_score = float(best_row["score"])
        root_nodes = self.nodes
        pv = [best_action.zh()] if include_sequence else []
        decision_depth = depth

        for r in rows:
            r.pop("_stats", None)

        return Decision(best_action, best_score, rows, root_nodes, decision_depth, len(belief), pv, dict(self.diagnostics))


    def recommend_sequence(self, env: BuckshotDonEnv, actor: str = PLAYER, max_actions: int = 5) -> List[str]:
        # v5.4：旧版 PV 会沿着某一条隐藏弹序继续模拟，展示上可能泄漏信息。
        # 现在只展示首个建议动作，避免把“未来隐藏结果”伪装成确定计划。
        try:
            shallow = ExpectimaxAgent(
                SearchConfig(
                    depth=max(1, min(2, self.cfg.depth)),
                    max_branch_actions=min(8, self.cfg.max_branch_actions),
                    discount=self.cfg.discount,
                    action_cost=self.cfg.action_cost,
                ),
                self.dealer_agent,
            )
            d = shallow.choose_action(env.clone(), actor, include_sequence=False)
            return [d.action.zh()]
        except Exception:
            return []

    def _expected_action_over_belief(self, env: BuckshotDonEnv, action: Action, perspective: str, belief, depth: int) -> float:
        p = 1.0 / max(1, len(belief))
        raw: List[Tuple[float, BuckshotDonEnv, float, int]] = []
        for seq in belief:
            sim = env.clone_for_search()
            sim.set_hidden_shells_for_search(seq)
            risk_adjustment = self._action_risk_adjustment(sim, action)
            for succ_prob, nxt, reward in self._successors(sim, action):
                raw.append((p * succ_prob, nxt, risk_adjustment + reward, 1))
        self.diagnostics["belief_raw_branches"] += len(raw)
        merged = self._merge_weighted_outcomes(raw)
        self.diagnostics["belief_merged_outcomes"] += len(merged)
        return math.fsum(
            prob * (immediate + (self.cfg.discount ** used) * self._evaluate(nxt, perspective, depth - used))
            for prob, nxt, immediate, used in merged
        )

    def _expected_after_action(self, env: BuckshotDonEnv, action: Action, perspective: str, depth: int) -> float:
        risk_adjustment = self._action_risk_adjustment(env, action)
        succ = self._successors(env, action)
        merged = self._merge_weighted_outcomes([
            (prob, nxt, risk_adjustment + reward, 1)
            for prob, nxt, reward in succ
        ])
        return math.fsum(
            prob * (immediate + (self.cfg.discount ** used) * self._evaluate(nxt, perspective, depth - used))
            for prob, nxt, immediate, used in merged
        )

    def _action_risk_adjustment(self, env: BuckshotDonEnv, action: Action) -> float:
        s = env.state
        actor = s.current_actor
        me = s.players[actor]
        opp = s.players[s.opponent_of(actor)]
        known = infer_current_for_actor(s, actor)
        p_live = current_live_probability_for_actor(s, actor)
        p_blank = 1.0 - p_live
        adj = 0.0

        effective_item = action.steal if action.item == ADRENALINE and action.steal else action.item

        # 未知当前弹时先上手锯，本质是在拿“当前为空就浪费手锯”的风险。
        # 如果手里有放大镜，还先手锯，额外惩罚。
        if action.type == "USE_ITEM" and effective_item == HANDSAW:
            if known == BLANK:
                adj -= self.cfg.blind_handsaw_penalty * 2.0
            elif known is None:
                has_info = (MAGNIFIER in me.items) or (BURNER_PHONE in me.items and s.shells_remaining() > 2)
                multiplier = 1.35 if has_info else 1.0
                adj -= self.cfg.blind_handsaw_penalty * multiplier * max(0.20, p_blank)

        # 手锯状态下对自己开枪：未知时风险非常大，已知实弹时几乎一定是坏动作。
        if action.type == "SHOOT" and action.target == SELF and me.sawed_active:
            if known == LIVE:
                adj -= self.cfg.sawed_self_known_live_penalty
            elif known is None:
                adj -= self.cfg.sawed_self_unknown_penalty * max(0.10, p_live)
            elif known == BLANK:
                # 已知空弹打自己虽然安全，但手锯会被消耗，也不应被当成免费继续回合。
                adj -= self.cfg.blind_handsaw_penalty * 0.35

        return adj

    def _successors(self, env: BuckshotDonEnv, action: Action) -> List[Tuple[float, BuckshotDonEnv, float]]:
        effective_item = action.steal if action.item == ADRENALINE and action.steal else action.item
        forced_cases: List[Tuple[float, dict]] = [(1.0, {})]

        if action.type == "USE_ITEM" and effective_item == EXPIRED_MEDICINE:
            p_success = min(1.0, max(0.0, float(env.config.expired_medicine_success_prob)))
            forced_cases = [
                (p_success, {"medicine_success": True}),
                (1.0 - p_success, {"medicine_success": False}),
            ]
        elif action.type == "USE_ITEM" and effective_item == BURNER_PHONE:
            s = env.state
            start = 0 if env.config.burner_phone_can_reveal_current else 1
            valid = list(range(start, s.shells_remaining()))
            if valid:
                p = 1.0 / len(valid)
                forced_cases = [(p, {"phone_pos": pos}) for pos in valid]

        # 会触发重新装填/跨阶段 RNG 的动作不使用转换缓存，避免不同 RNG 状态被错误合并。
        may_consume_last_shell = (
            env.state.shells_remaining() <= 1
            and (action.type == "SHOOT" or effective_item == BEER)
        )
        may_advance_stage = action.type == "SHOOT" and not env.config.stop_at_stage_win
        deterministic_no_rng = not may_consume_last_shell and not may_advance_stage
        cacheable = (
            bool(getattr(self.cfg, "cache_successors", True))
            and deterministic_no_rng
            and not self._memory_emergency_mode
        )
        cache_key = None
        if cacheable:
            cache_key = (
                env.state.key(), action.key(),
                env.config.expired_medicine_success_prob,
                env.config.burner_phone_can_reveal_current,
                env.config.burner_phone_consumed_when_no_valid_target,
            )
            cached = self._successor_cache.get(cache_key)
            if cached is not None:
                self.diagnostics["successor_cache_hits"] += 1
                # 缓存中的环境是模板；每次返回轻量 clone，避免后续规范化/搜索修改污染缓存。
                return [(prob, cached_env.clone_for_search(), reward) for prob, cached_env, reward in cached]
            self.diagnostics["successor_cache_misses"] += 1

        out: List[Tuple[float, BuckshotDonEnv, float]] = []
        for prob, forced in forced_cases:
            if prob <= 0.0:
                continue
            # 已显式强制所有随机结果且不会触发装填/跨阶段时，step 不会读取 RNG；
            # 共享只读 RNG 可避免每个节点复制 Random 的大型内部状态。
            sim = env.clone_for_search() if deterministic_no_rng else env.clone()
            try:
                _, _, _, event = sim.step(action, forced=forced)
                reward = self._event_reward(sim, event)
            except Exception:
                reward = -999.0
            out.append((prob, sim, reward))

        if getattr(self.cfg, "aggregate_equivalent_outcomes", True) and len(out) > 1:
            grouped: Dict[tuple, list] = {}
            for prob, sim, reward in out:
                key = self._outcome_group_key(sim, 1)
                row = grouped.get(key)
                if row is None:
                    grouped[key] = [prob, sim, prob * reward]
                else:
                    row[0] += prob
                    row[2] += prob * reward
            out = [
                (prob, sim, weighted_reward / prob)
                for prob, sim, weighted_reward in grouped.values()
                if prob > 0.0
            ]

        if cacheable and cache_key is not None:
            # 单独保存模板副本，调用者可自由修改返回节点而不会反向污染缓存。
            self._successor_cache[cache_key] = tuple(
                (prob, sim.clone_for_search(), reward) for prob, sim, reward in out
            )
        return out

    def _public_player_decision_key(self, s: GameState, perspective: str, depth: int) -> tuple:
        def pack_player(ps: PlayerState, item_order_matters: bool) -> tuple:
            return (
                ps.hp, ps.max_hp,
                tuple(ps.items) if item_order_matters else tuple(sorted(Counter(ps.items).items())),
                ps.cuffed, ps.sawed_active, ps.dead,
                tuple(sorted(ps.known_shells.items())),
                tuple(tuple(seq) for seq in ps.belief_sequences),
            )

        return (
            "PUBLIC_PLAYER_DECISION",
            depth,
            perspective,
            s.group_index, s.stage_index, s.load_index,
            s.turn_index, s.total_steps, s.stage_wins,
            s.current_actor,
            s.shells_remaining(),
            s.terminal, s.winner,
            pack_player(s.player, False),
            pack_player(s.dealer, not bool(getattr(self.cfg, "dealer_item_order_uncertain", False))),
            actor_belief_sequences(s, PLAYER),
            actor_belief_sequences(s, DEALER),
        )


    def _evaluate(self, env: BuckshotDonEnv, perspective: str, depth: int) -> float:
        self._visit_node(phase="递归评估 Expectimax", depth_remaining=depth)
        s = env.state
        key = (depth, perspective, s.key())
        if key in self._cache:
            return self._cache[key]

        if depth <= 0 or s.terminal:
            val = self._evaluate_leaf_after_dealer_finished(env, perspective) if depth <= 0 and not s.terminal else self._heuristic(env)
            self._cache[key] = val
            return val

        actor = s.current_actor
        legal = env.legal_actions(actor)
        if not legal:
            val = self._heuristic(env)
            self._cache[key] = val
            return val

        if actor == perspective:
            pub_key = self._public_player_decision_key(s, perspective, depth)
            if pub_key in self._public_cache:
                return self._public_cache[pub_key]

            actions = self._order_actions(env, legal, actor, root=False)
            if self.cfg.max_branch_actions > 0:
                actions = actions[: self.cfg.max_branch_actions]

            # v5.4：每次玩家再次决策，都按玩家当前 belief 重新对动作取期望；
            # 不能直接沿用当前递归分支里的 concrete hidden shells。
            belief = actor_belief_sequences(s, actor)
            if not belief:
                belief = (tuple(s.shells),)
            val = max(self._expected_action_over_belief(env, a, perspective, belief, depth) for a in actions)
            self._public_cache[pub_key] = val
        else:
            val = math.fsum(
                prob * (
                    immediate
                    + (self.cfg.discount ** used) * self._evaluate(nxt, perspective, depth - used)
                )
                for prob, nxt, immediate, used in self._dealer_phase_outcomes(env, actor, depth)
            )

        self._cache[key] = val
        return val

    def _event_reward(self, env: BuckshotDonEnv, event: dict) -> float:
        s = env.state
        reward = -self.cfg.action_cost
        if event.get("stage_won"):
            # v5.13：阶段胜利基础奖励保留；
            # 血量会重置，所以阶段末血量不再奖励；
            # 道具只有在跨大阶段会继承时才奖励/扣分。
            reward += self.cfg.stage_win_reward
            if self.cfg.preserve_items_after_stage and self._stage_items_carry_over_after_win(env, event):
                reward += float(event.get("stage_end_player_item_value", 0.0)) * self.cfg.stage_end_player_item_weight
                reward -= float(event.get("stage_end_dealer_item_value", 0.0)) * self.cfg.stage_end_dealer_item_weight
        if s.terminal and s.winner == DEALER:
            reward += self.cfg.death_penalty
        return reward

    def _heuristic(self, env: BuckshotDonEnv) -> float:
        s = env.state
        p = s.player
        d = s.dealer

        if s.terminal:
            if s.winner == DEALER:
                return self.cfg.death_penalty
            if s.winner == "TIME_LIMIT":
                return 500.0 + s.stage_wins * self.cfg.stage_win_reward
            return 1000.0

        val = 0.0
        val += s.stage_wins * self.cfg.stage_win_reward
        val += (s.group_index - 1) * self.cfg.group_reward
        val += (s.stage_index - 1) * self.cfg.stage_index_reward
        val += p.hp * self.cfg.hp_weight
        # 低血量非线性风险惩罚：1 血和 2 血的危险性不是线性的。
        if p.hp <= 1:
            val -= self.cfg.low_hp_penalty_1
        elif p.hp == 2:
            val -= self.cfg.low_hp_penalty_2
        val += (p.hp - d.hp) * self.cfg.hp_diff_weight
        val += (d.max_hp - d.hp) * self.cfg.dealer_low_hp_weight
        # v5.6：己方道具和对方道具分开加权。
        # 实战当前阶段搜索里，这会让 AI 在能赢的基础上尽量少浪费己方高价值道具，
        # 并倾向于让庄家剩余道具价值更低。
        val += sum(ITEM_VALUE.get(it, 0.0) for it in p.items) * self.cfg.player_item_weight
        val -= sum(ITEM_VALUE.get(it, 0.0) for it in d.items) * self.cfg.dealer_item_weight

        if s.current_actor == PLAYER:
            val += self.cfg.turn_bonus
        if d.cuffed:
            val += self.cfg.opponent_cuffed_bonus
        if p.cuffed:
            val += self.cfg.self_cuffed_penalty
        if p.sawed_active:
            val += self.cfg.sawed_bonus
        if d.sawed_active:
            val -= self.cfg.sawed_bonus

        return val

    def _order_actions(self, env: BuckshotDonEnv, actions: List[Action], actor: str, root: bool) -> List[Action]:
        s = env.state
        me = s.players[actor]
        opp = s.players[s.opponent_of(actor)]
        p_live = current_live_probability_for_actor(s, actor)
        known = infer_current_for_actor(s, actor)

        def prior(a: Action) -> float:
            score = 0.0
            if a.type == "SHOOT":
                if a.target == OPPONENT:
                    score += 10 * p_live
                    if known == LIVE:
                        score += 20
                    if me.sawed_active and opp.hp <= 2:
                        score += 10
                else:
                    score += 10 * (1 - p_live)
                    if known == BLANK:
                        score += 20
                    if known == LIVE:
                        score -= 20
                    if me.sawed_active and known != BLANK:
                        # 手锯状态下未知/实弹打自己风险很高。
                        score -= 50 * max(0.1, p_live)
                    elif me.sawed_active and known == BLANK:
                        # 已知空弹打自己会消耗手锯，不是免费继续回合。
                        score -= 6
            elif a.type == "USE_ITEM":
                item = a.steal if a.item == ADRENALINE and a.steal else a.item
                if a.item == ADRENALINE:
                    score += 4 + ITEM_VALUE.get(a.steal or "", 0)
                if item == MAGNIFIER and known is None:
                    score += 12
                if item == INVERTER:
                    score += 13 if known == BLANK else 8 if known == LIVE else 2
                if item == HANDSAW:
                    if known == LIVE:
                        score += 18 + (8 if opp.hp <= 2 else 0)
                    elif known == BLANK:
                        score -= 25
                    else:
                        score += 4 * p_live - 10 * (1 - p_live)
                        if MAGNIFIER in me.items:
                            score -= 15
                if item == HANDCUFFS and not opp.cuffed:
                    score += 7
                if item == BEER:
                    score += 4 + 4 * p_live + (7 if known == LIVE else 0)
                if item == CIGARETTE:
                    score += 5 if me.hp < me.max_hp else 0.8
                if item == EXPIRED_MEDICINE:
                    score += 3 if 1 < me.hp < me.max_hp else -2
                if item == BURNER_PHONE:
                    score += 3 if s.shells_remaining() > 2 else 1
            return score

        return sorted(actions, key=prior, reverse=True)


# ---------- v5.9 常驻搜索进程池 ----------

_SEARCH_EXECUTORS: Dict[int, ProcessPoolExecutor] = {}


def _discard_search_executor(workers: int) -> None:
    executor = _SEARCH_EXECUTORS.pop(max(1, int(workers)), None)
    if executor is not None:
        try:
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


def _terminate_search_executor(workers: int) -> None:
    """硬回收可能卡住的 worker；下次搜索会自动创建干净的新进程池。"""
    executor = _SEARCH_EXECUTORS.pop(max(1, int(workers)), None)
    if executor is None:
        return
    processes = list(getattr(executor, "_processes", {}).values())
    for process in processes:
        try:
            if process.is_alive():
                process.terminate()
        except Exception:
            pass
    for process in processes:
        try:
            process.join(timeout=0.5)
            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
        except Exception:
            pass
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass


def _get_search_executor(workers: int) -> ProcessPoolExecutor:
    workers = max(1, int(workers))
    # Streamlit 中用户可能改 worker 数；只保留当前一个池，避免闲置进程越积越多。
    for old_workers in list(_SEARCH_EXECUTORS):
        if old_workers != workers:
            _discard_search_executor(old_workers)
    executor = _SEARCH_EXECUTORS.get(workers)
    if executor is None:
        executor = ProcessPoolExecutor(max_workers=workers)
        _SEARCH_EXECUTORS[workers] = executor
    return executor


def _shutdown_search_executors() -> None:
    for executor in list(_SEARCH_EXECUTORS.values()):
        try:
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
    _SEARCH_EXECUTORS.clear()


atexit.register(_shutdown_search_executors)


def _stage_frontier_worker(payload: tuple) -> dict:
    env, perspective, depth, search_config = payload
    agent = ExpectimaxAgent(search_config, DealerRuleAgent())
    agent._start_search_runtime()
    try:
        stats = agent._stage_stats_eval(env, perspective, depth)
        agent._finish_search_runtime()
        return {"stats": stats, "nodes": agent.nodes, "aborted": False}
    except SearchBudgetExceeded as exc:
        return {
            "aborted": True,
            "reason": exc.reason,
            "message": str(exc),
            "nodes": agent.nodes,
            "snapshot": exc.snapshot,
        }


# ---------- 并行根动作评分工具 ----------

def score_root_action_parallel_task(payload: tuple) -> dict:
    """
    给 train_eval_steal 使用的 worker 函数。

    每个任务只负责“当前局面下的一个根动作”打分。
    这样一个很慢的玩家决策可以被拆给多个进程并行评分。
    """
    env, action, actor, search_config = payload
    dealer = DealerRuleAgent()
    agent = ExpectimaxAgent(search_config, dealer)

    s = env.state
    belief = actor_belief_sequences(s, actor)
    if not belief:
        belief = (tuple(s.shells),)

    agent._start_search_runtime()
    try:
        score = agent._expected_action_over_belief(env, action, actor, belief, search_config.depth)
        agent._finish_search_runtime()
        return {
            "action": action,
            "action_zh": action.zh(),
            "score": score,
            "nodes": agent.nodes,
            "belief_count": len(belief),
            "aborted": False,
        }
    except SearchBudgetExceeded as exc:
        return {
            "action": action,
            "action_zh": action.zh(),
            "aborted": True,
            "reason": exc.reason,
            "message": str(exc),
            "nodes": agent.nodes,
            "belief_count": len(belief),
            "snapshot": exc.snapshot,
        }

def progressive_depth_schedule(target_depth: int) -> List[int]:
    """为 UI 生成渐进深度：先确保深度 1 有答案，再逐步逼近目标。"""
    target = max(1, int(target_depth))
    anchors = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 120]
    out = [depth for depth in anchors if depth < target]
    out.append(target)
    return list(dict.fromkeys(out))


# 兼容早期 v5.10 测试/外部脚本中的私有名称。
_progressive_depth_schedule = progressive_depth_schedule


def choose_action_progressive(
    env: BuckshotDonEnv,
    actor: str = PLAYER,
    search_config: Optional[SearchConfig] = None,
    dealer_agent: Optional[DealerRuleAgent] = None,
    include_sequence: bool = False,
    progress_callback: Optional[Callable[[dict], Any]] = None,
) -> Decision:
    """
    带硬预算的渐进加深搜索。

    每一轮只在完整完成后才替换当前答案。下一深度超时、超过节点上限，或根据前两轮
    增长率判断几乎不可能在剩余预算内完成时，立即返回最后一个完整深度，而不是让 UI
    永久停在某个节点。并行 worker 使用同一绝对截止时间，超时后主进程会硬回收进程池。
    """
    base_cfg = copy.copy(search_config or SearchConfig())
    stage_mode = bool(
        getattr(env.config, "stop_at_stage_win", False)
        and getattr(base_cfg, "use_stage_threshold_policy", True)
        and getattr(base_cfg, "stage_until_end_mode", False)
    )
    target_depth = max(1, int(base_cfg.stage_until_end_max_actions if stage_mode else base_cfg.depth))
    schedule = progressive_depth_schedule(target_depth)

    total_timeout = max(0.0, float(getattr(base_cfg, "search_timeout_seconds", 0.0) or 0.0))
    absolute_deadline = float(getattr(base_cfg, "search_absolute_deadline_epoch", 0.0) or 0.0)
    if absolute_deadline <= 0.0 and total_timeout > 0.0:
        absolute_deadline = time.time() + total_timeout
    total_node_budget = max(0, int(getattr(base_cfg, "search_max_nodes", 0) or 0))

    progressive_started = time.monotonic()
    total_nodes = 0
    attempts: List[dict] = []
    best: Optional[Decision] = None
    stop_reason = ""
    stop_message = ""
    aborted_snapshot: dict = {}
    predicted_next_seconds = 0.0
    predicted_next_nodes = 0

    def emit(info: dict) -> Any:
        if progress_callback is None:
            return None
        enriched = dict(info)
        enriched.setdefault("progressive", True)
        enriched.setdefault("progressive_search", True)
        enriched["progressive_elapsed_seconds"] = max(0.0, time.monotonic() - progressive_started)
        enriched.setdefault("requested_depth", target_depth)
        enriched.setdefault("completed_depth", int(best.depth) if best is not None else 0)
        enriched.setdefault("total_nodes_all_iterations", total_nodes + int(enriched.get("nodes", 0) or 0))
        return progress_callback(enriched)

    for iteration_index, attempt_depth in enumerate(schedule, start=1):
        if absolute_deadline > 0.0 and time.time() >= absolute_deadline:
            stop_reason = "time_limit"
            stop_message = "达到搜索时间上限"
            break
        remaining_nodes = 0 if total_node_budget <= 0 else max(0, total_node_budget - total_nodes)
        if total_node_budget > 0 and remaining_nodes <= 0:
            stop_reason = "node_limit"
            stop_message = f"达到节点上限 {total_node_budget:,}"
            break

        cfg = copy.copy(base_cfg)
        if stage_mode:
            cfg.stage_until_end_max_actions = attempt_depth
        else:
            cfg.depth = attempt_depth
        cfg.search_absolute_deadline_epoch = absolute_deadline
        # 所有轮次共享一个绝对截止时间；不能让每个深度重新获得完整 timeout。
        cfg.search_timeout_seconds = 0.0
        cfg.search_max_nodes = remaining_nodes

        def wrapped_progress(snapshot: dict, *, _idx=iteration_index, _depth=attempt_depth) -> Any:
            enriched = dict(snapshot)
            enriched.update({
                "progressive": True,
                "progressive_search": True,
                "iteration_index": _idx,
                "iteration_total": len(schedule),
                "attempt_depth": _depth,
                "requested_depth": target_depth,
                "completed_depth": int(best.depth) if best is not None else 0,
                "total_nodes_all_iterations": total_nodes + int(snapshot.get("nodes", 0) or 0),
                "progressive_elapsed_seconds": max(0.0, time.monotonic() - progressive_started),
            })
            if progress_callback is not None:
                return progress_callback(enriched)
            return None

        emit({
            "phase": f"开始深度 {attempt_depth}",
            "iteration_index": iteration_index,
            "iteration_total": len(schedule),
            "attempt_depth": attempt_depth,
            "nodes": 0,
            "elapsed_seconds": 0.0,
            "nodes_per_second": 0.0,
            "timeout_seconds": max(0.0, absolute_deadline - time.time()) if absolute_deadline > 0.0 else 0.0,
            "max_nodes": remaining_nodes,
        })

        agent = ExpectimaxAgent(cfg, dealer_agent or DealerRuleAgent(), progress_callback=wrapped_progress)
        started = time.monotonic()
        try:
            decision = agent.choose_action(env.clone_for_search(), actor, include_sequence=include_sequence)
        except SearchBudgetExceeded as exc:
            elapsed = max(0.0, time.monotonic() - started)
            attempts.append({
                "depth": attempt_depth,
                "completed": False,
                "nodes": int(agent.nodes),
                "elapsed_seconds": elapsed,
                "reason": exc.reason,
            })
            total_nodes += int(agent.nodes)
            stop_reason = exc.reason
            stop_message = str(exc)
            aborted_snapshot = dict(exc.snapshot)
            break

        elapsed = max(0.0, time.monotonic() - started)
        total_nodes += int(decision.nodes)
        attempts.append({
            "depth": attempt_depth,
            "completed": True,
            "nodes": int(decision.nodes),
            "elapsed_seconds": elapsed,
        })
        best = decision
        emit({
            "phase": f"深度 {attempt_depth} 已完整完成",
            "iteration_index": iteration_index,
            "iteration_total": len(schedule),
            "attempt_depth": attempt_depth,
            "completed_depth": attempt_depth,
            "nodes": 0,
            "total_nodes_all_iterations": total_nodes,
            "elapsed_seconds": elapsed,
            "nodes_per_second": float(decision.diagnostics.get("search_nodes_per_second", 0.0)),
            "timeout_seconds": max(0.0, absolute_deadline - time.time()) if absolute_deadline > 0.0 else 0.0,
            "parallel_completed": int(decision.diagnostics.get("parallel_frontier_tasks", 0) or 0),
            "parallel_total": int(decision.diagnostics.get("parallel_frontier_tasks", 0) or 0),
            "parallel_running": 0,
        })

        if bool(decision.diagnostics.get("root_proven_optimum", False)):
            stop_reason = "proven_optimum"
            stop_message = "根动作已达到可证明上界，无需继续加深"
            break

        # 深度断崖保护：根据最近两轮的每深度增长率，保守估计下一轮。
        if iteration_index < len(schedule):
            completed_attempts = [row for row in attempts if row.get("completed")]
            if len(completed_attempts) >= 2:
                prev, last = completed_attempts[-2], completed_attempts[-1]
                depth_delta = max(1, int(last["depth"]) - int(prev["depth"]))
                next_depth = int(schedule[iteration_index])
                next_delta = max(1, next_depth - int(last["depth"]))
                prev_seconds = max(1e-4, float(prev["elapsed_seconds"]))
                last_seconds = max(1e-4, float(last["elapsed_seconds"]))
                prev_nodes = max(1, int(prev["nodes"]))
                last_nodes = max(1, int(last["nodes"]))
                sec_growth_per_depth = max(1.0, (last_seconds / prev_seconds) ** (1.0 / depth_delta))
                node_growth_per_depth = max(1.0, (last_nodes / prev_nodes) ** (1.0 / depth_delta))
                predicted_next_seconds = last_seconds * (sec_growth_per_depth ** next_delta)
                predicted_next_nodes = int(math.ceil(last_nodes * (node_growth_per_depth ** next_delta)))

                enough_signal = last_seconds >= 0.10 or last_nodes >= 500
                remaining_seconds = math.inf if absolute_deadline <= 0.0 else max(0.0, absolute_deadline - time.time())
                remaining_node_budget = math.inf if total_node_budget <= 0 else max(0, total_node_budget - total_nodes)
                # 留出 20% 误差余量，只有预测明显超过预算才提前停。
                predicted_over_time = enough_signal and math.isfinite(remaining_seconds) and predicted_next_seconds > remaining_seconds * 1.20
                predicted_over_nodes = enough_signal and math.isfinite(remaining_node_budget) and predicted_next_nodes > remaining_node_budget * 1.20
                if predicted_over_time or predicted_over_nodes:
                    stop_reason = "predicted_over_budget"
                    reasons = []
                    if predicted_over_time:
                        reasons.append(f"预计下一深度约 {predicted_next_seconds:.1f} 秒，剩余 {remaining_seconds:.1f} 秒")
                    if predicted_over_nodes:
                        reasons.append(f"预计下一深度约 {predicted_next_nodes:,} 节点，剩余 {int(remaining_node_budget):,}")
                    stop_message = "；".join(reasons)
                    emit({
                        "phase": f"跳过深度 {next_depth}：预测将超过预算",
                        "attempt_depth": next_depth,
                        "completed_depth": int(best.depth),
                        "predicted_next_seconds": predicted_next_seconds,
                        "predicted_next_nodes": predicted_next_nodes,
                        "total_nodes_all_iterations": total_nodes,
                    })
                    break

    if best is None:
        reason = stop_reason or "no_completed_iteration"
        message = stop_message or "在预算内连深度 1 都未完成；请增加预算或降低分支/庄家排列上限"
        raise SearchBudgetExceeded(
            reason,
            message,
            {
                "attempts": attempts,
                "total_nodes": total_nodes,
                "progressive_elapsed_seconds": max(0.0, time.monotonic() - progressive_started),
                **aborted_snapshot,
            },
        )

    completed_depth = int(best.depth)
    exact_target = completed_depth >= target_depth or stop_reason == "proven_optimum"
    total_elapsed = max(0.0, time.monotonic() - progressive_started)
    best.nodes = total_nodes
    best.diagnostics = dict(best.diagnostics)
    budget_reasons = {"time_limit", "node_limit", "worker_budget", "predicted_over_budget"}
    best.diagnostics.update({
        "progressive_search": True,
        "progressive_schedule": schedule,
        "progressive_attempts": attempts,
        "search_requested_depth": target_depth,
        "search_completed_depth": completed_depth,
        "search_incomplete": not exact_target,
        "search_budget_exhausted": bool(stop_reason in budget_reasons),
        "search_budget_reason": stop_reason,
        "search_budget_message": stop_message,
        "search_aborted_snapshot": aborted_snapshot,
        "search_total_nodes_all_iterations": total_nodes,
        "search_elapsed_seconds": total_elapsed,
        "search_nodes_per_second": (float(total_nodes) / total_elapsed) if total_elapsed > 1e-9 else 0.0,
        "predicted_next_seconds": predicted_next_seconds,
        "predicted_next_nodes": predicted_next_nodes,
    })
    emit({
        "phase": (
            f"完成目标深度 {completed_depth}"
            if exact_target
            else f"已停止加深，返回最后完整深度 {completed_depth}"
        ),
        "attempt_depth": completed_depth,
        "completed_depth": completed_depth,
        "total_nodes_all_iterations": total_nodes,
        "nodes": 0,
        "parallel_running": 0,
        "search_budget_reason": stop_reason,
    })
    return best


def choose_action_parallel_root(
    env: BuckshotDonEnv,
    executor,
    actor: str = PLAYER,
    search_config: Optional[SearchConfig] = None,
    max_tasks: Optional[int] = None,
) -> Decision:
    """
    根动作并行版 Expectimax。

    只并行根层候选动作；每个候选动作内部仍然是普通 Expectimax。
    这比把整局分给一个 worker 更适合“少数 seed 特别慢”的情况。
    """
    cfg = search_config or SearchConfig()
    agent_for_order = ExpectimaxAgent(cfg, DealerRuleAgent())

    legal = env.legal_actions(actor)
    if not legal:
        raise RuntimeError("没有合法动作")

    ordered = agent_for_order._order_actions(env, legal, actor, root=True)
    if max_tasks is not None and max_tasks > 0:
        ordered = ordered[:max_tasks]

    # 每个 action 一份轻量 clone，避免 worker 修改主进程局面。
    payloads = [(env.clone(), action, actor, cfg) for action in ordered]
    results = list(executor.map(score_root_action_parallel_task, payloads))

    results.sort(key=lambda x: x["score"], reverse=True)
    best = results[0]
    candidates = [
        {"action": r["action"], "action_zh": r["action_zh"], "score": r["score"]}
        for r in results
    ]

    return Decision(
        action=best["action"],
        score=best["score"],
        candidates=candidates,
        nodes=sum(int(r.get("nodes", 0)) for r in results),
        depth=cfg.depth,
        belief_count=int(best.get("belief_count", 0)),
        principal_variation=[],
    )


# ---------- 回放 / 记录辅助 ----------

def snapshot_env_for_replay(env: BuckshotDonEnv) -> dict:
    """把当前环境压成适合 JSON/可视化回放的结构。"""
    s = env.state

    def pack_player(ps: PlayerState) -> dict:
        return {
            "hp": ps.hp,
            "max_hp": ps.max_hp,
            "items": list(ps.items),
            "items_zh": [item_zh(x) for x in ps.items],
            "known_shells": {str(pos): val for pos, val in ps.known_shells.items()},
            "known_shells_zh": {str(pos): shell_zh(val) for pos, val in ps.known_shells.items()},
            "cuffed": ps.cuffed,
            "sawed_active": ps.sawed_active,
            "dead": ps.dead,
        }

    obs = env.observe(PLAYER)
    return {
        "group_index": s.group_index,
        "stage_index": s.stage_index,
        "load_index": s.load_index,
        "turn_index": s.turn_index,
        "total_steps": s.total_steps,
        "stage_wins": s.stage_wins,
        "current_actor": s.current_actor,
        "current_actor_zh": role_zh(s.current_actor),
        "live_remaining": s.live_remaining,
        "blank_remaining": s.blank_remaining,
        "shells_remaining": s.shells_remaining(),
        "terminal": s.terminal,
        "winner": s.winner,
        "player": pack_player(s.player),
        "dealer": pack_player(s.dealer),
        "future_live_probabilities": obs["future_live_probabilities"],
        "player_belief_count": len(actor_belief_sequences(s, PLAYER)),
        "dealer_belief_count": len(actor_belief_sequences(s, DEALER)),
        "hidden_shells_zh": env.debug_hidden_shells_zh(),
    }


# ---------- 单局运行工具 ----------


def run_episode(
    seed: int,
    depth: int = 4,
    max_branch: int = 10,
    max_steps: int = 500,
    record_candidates: bool = True,
    max_seconds: Optional[float] = None,
    capture_snapshots: bool = False,
    preset: str = "baseline",
    preset_config: Optional[dict] = None,
    search_workers: int = 1,
    parallel_frontier_mode: str = "auto",
    parallel_tasks_per_worker: int = 2,
    parallel_min_tasks: int = 2,
    parallel_min_estimated_work: int = 256,
    safe_progressive_search: bool = False,
    search_timeout_seconds: float = 0.0,
    search_max_nodes: int = 0,
    progress_interval_seconds: float = 0.35,
    progress_callback: Optional[Callable[[dict], Any]] = None,
    memory_safe_mode: bool = True,
    memory_soft_limit_percent: float = 76.0,
    memory_hard_limit_percent: float = 88.0,
    memory_max_process_mb: float = 0.0,
    cache_scale: float = 1.0,
    dealer_order_uncertain: bool = False,
    dealer_order_model: str = "fast_distribution",
) -> dict:
    """运行一整局；v5.10 可为每次玩家决策启用渐进加深、硬预算和实时进度。"""
    apply_item_value_preset(preset, preset_config)
    resolved_preset = _resolve_preset_dict(preset, preset_config)
    env = BuckshotDonEnv(GameConfig(max_episode_steps=max_steps), seed=seed)
    dealer = DealerRuleAgent()
    search_cfg = build_search_config(depth=depth, max_branch=max_branch, preset=preset, preset_config=preset_config)
    search_cfg.dealer_item_order_uncertain = bool(dealer_order_uncertain)
    search_cfg.dealer_item_order_model = str(dealer_order_model or "fast_distribution")
    search_cfg.search_workers = max(1, int(search_workers))
    search_cfg.parallel_frontier_mode = str(parallel_frontier_mode or "auto")
    search_cfg.parallel_tasks_per_worker = max(1, int(parallel_tasks_per_worker))
    search_cfg.parallel_min_tasks = max(1, int(parallel_min_tasks))
    search_cfg.parallel_min_estimated_work = max(0, int(parallel_min_estimated_work))
    search_cfg.search_timeout_seconds = max(0.0, float(search_timeout_seconds))
    search_cfg.search_max_nodes = max(0, int(search_max_nodes))
    search_cfg.progress_interval_seconds = max(0.05, float(progress_interval_seconds))
    search_cfg.memory_safe_mode = bool(memory_safe_mode)
    search_cfg.memory_soft_limit_percent = max(0.0, float(memory_soft_limit_percent))
    search_cfg.memory_hard_limit_percent = max(0.0, float(memory_hard_limit_percent))
    search_cfg.memory_max_process_mb = max(0.0, float(memory_max_process_mb))
    scale = max(0.05, float(cache_scale or 1.0))
    for field_name in (
        "value_cache_max_entries", "public_cache_max_entries", "stage_cache_max_entries",
        "stage_public_cache_max_entries", "successor_cache_max_entries",
    ):
        setattr(search_cfg, field_name, max(1, int(getattr(search_cfg, field_name) * scale)))
    episode_started_at = time.perf_counter()

    events = []
    snapshots = []
    total_reward = 0.0
    player_decisions = 0
    total_nodes = 0
    max_decision_nodes = 0
    max_belief_count = 0
    search_budget_stops = 0
    decision_depths: List[int] = []

    if capture_snapshots:
        snapshots.append({
            "step": 0,
            "event": {"event_zh": "新游戏开始"},
            "state": snapshot_env_for_replay(env),
        })

    while not env.state.terminal and env.state.total_steps < max_steps:
        if max_seconds is not None and (time.perf_counter() - episode_started_at) >= max_seconds:
            env.state.terminal = True
            env.state.winner = "TIME_BUDGET"
            event = {
                "event": "TIME_BUDGET",
                "event_zh": "达到单局时间预算",
                "episode_time_budget_exceeded": True,
                "max_seconds": max_seconds,
                "steps": env.state.total_steps,
            }
            events.append(event)
            if capture_snapshots:
                snapshots.append({
                    "step": len(events),
                    "event": event,
                    "state": snapshot_env_for_replay(env),
                })
            break

        if env.state.current_actor == PLAYER:
            player_decisions += 1

            def episode_progress(info: dict) -> Any:
                if progress_callback is None:
                    return None
                enriched = dict(info)
                enriched.update({
                    "episode_step": int(env.state.total_steps),
                    "episode_max_steps": int(max_steps),
                    "player_decision_index": int(player_decisions),
                })
                return progress_callback(enriched)

            # v5.12：训练决策只评估“当前阶段战术”。搜索环境在击杀庄家时停止，
            # 真实 episode 环境仍继续推进到下一阶段。
            search_env = env.clone_for_search()
            # 搜索环境使用独立 config，打开 stop_at_stage_win 不会污染真实 episode 环境。
            search_env.config.stop_at_stage_win = True

            try:
                if safe_progressive_search:
                    decision = choose_action_progressive(
                        search_env,
                        PLAYER,
                        search_cfg,
                        dealer,
                        include_sequence=False,
                        progress_callback=episode_progress if progress_callback is not None else None,
                    )
                else:
                    decision = ExpectimaxAgent(
                        search_cfg,
                        dealer,
                        progress_callback=episode_progress if progress_callback is not None else None,
                    ).choose_action(search_env, PLAYER, include_sequence=False)
            except SearchBudgetExceeded as exc:
                # v5.15：如果预算太紧，连一个完整渐进深度都没有完成，不让整局/进程崩掉。
                # 退回到轻量启发式排序的第一个动作，并在 diagnostics 里标记。
                legal = search_env.legal_actions(PLAYER)
                if not legal:
                    raise
                try:
                    fallback_agent = ExpectimaxAgent(copy.copy(search_cfg), dealer)
                    ordered = fallback_agent._order_actions(search_env, legal, PLAYER, root=True)
                    fallback_action = ordered[0] if ordered else legal[0]
                except Exception:
                    fallback_action = legal[0]
                snap = dict(getattr(exc, "snapshot", {}) or {})
                decision = Decision(
                    action=fallback_action,
                    score=0.0,
                    candidates=[{"action_zh": fallback_action.zh(), "score": 0.0}],
                    nodes=int(snap.get("total_nodes", snap.get("nodes", 0)) or 0),
                    depth=0,
                    belief_count=len(actor_belief_sequences(search_env.state, PLAYER)),
                    diagnostics={
                        "search_incomplete": True,
                        "search_budget_exhausted": True,
                        "search_budget_reason": getattr(exc, "reason", "budget_exceeded"),
                        "search_budget_message": str(exc),
                        "fallback_policy": "heuristic_order_first",
                        "budget_exception_handled": True,
                    },
                )
            action = decision.action
            total_nodes += int(decision.nodes)
            max_decision_nodes = max(max_decision_nodes, int(decision.nodes))
            max_belief_count = max(max_belief_count, int(decision.belief_count))
            decision_depths.append(int(decision.depth))
            if bool(decision.diagnostics.get("search_incomplete", False)):
                search_budget_stops += 1
            decision_log = {
                "recommended": action.zh(),
                "score": decision.score,
                "nodes": decision.nodes,
                "depth": decision.depth,
                "belief_count": decision.belief_count,
                "diagnostics": dict(decision.diagnostics),
            }
            if record_candidates:
                decision_log["candidates"] = [
                    {"action": row["action_zh"], "score": row["score"]}
                    for row in decision.candidates[:10]
                ]
        else:
            if bool(dealer_order_uncertain):
                if str(dealer_order_model or "fast_distribution") == "permutation":
                    orders = unique_item_orders_limited(env.state.dealer.items, 50000)
                    order = env.rng.choice(orders) if orders else tuple(env.state.dealer.items)
                    sim_for_dealer = env.clone_for_search()
                    sim_for_dealer.state.dealer.items = list(order)
                    action = dealer.choose_action(sim_for_dealer, DEALER)
                    decision_log = {
                        "dealer_action": action.zh(),
                        "dealer_rule": True,
                        "dealer_order_uncertain": True,
                        "dealer_order_model": "permutation",
                        "sampled_dealer_order": item_order_zh(order),
                    }
                else:
                    dist = dealer.action_distribution_for_random_item_order(env, DEALER)
                    r = env.rng.random()
                    acc = 0.0
                    action = dist[-1][1]
                    for prob, candidate_action, _label in dist:
                        acc += float(prob)
                        if r <= acc:
                            action = candidate_action
                            break
                    decision_log = {
                        "dealer_action": action.zh(),
                        "dealer_rule": True,
                        "dealer_order_uncertain": True,
                        "dealer_order_model": str(dealer_order_model or "fast_distribution"),
                        "dealer_action_distribution": [
                            {"prob": prob, "action": a.zh(), "label": label}
                            for prob, a, label in dist
                        ],
                    }
            else:
                action = dealer.choose_action(env, DEALER)
                decision_log = {
                    "dealer_action": action.zh(),
                    "dealer_rule": True,
                }

        _, reward, _, event = env.step(action)
        total_reward += reward
        event["decision"] = decision_log
        event["hidden_shells_after"] = env.debug_hidden_shells_zh()
        events.append(event)

        if capture_snapshots:
            snapshots.append({
                "step": len(events),
                "event": event,
                "state": snapshot_env_for_replay(env),
            })

    state = env.state
    result = {
        "seed": seed,
        "preset": resolved_preset.get("name", preset),
        "search_workers": max(1, int(search_workers)),
        "dealer_order_uncertain": bool(dealer_order_uncertain),
        "dealer_order_model": str(dealer_order_model or "fast_distribution"),
        "winner": state.winner,
        "player_dead": state.winner == DEALER,
        "time_limit": state.winner == "TIME_LIMIT",
        "time_budget": state.winner == "TIME_BUDGET",
        "stage_wins": state.stage_wins,
        "group_index": state.group_index,
        "stage_index": state.stage_index,
        "steps": state.total_steps,
        "player_decisions": player_decisions,
        "search_budget_stops": search_budget_stops,
        "total_reward": total_reward,
        "final_player_hp": state.player.hp,
        "final_dealer_hp": state.dealer.hp,
        "total_nodes": total_nodes,
        "max_decision_nodes": max_decision_nodes,
        "max_belief_count": max_belief_count,
        "avg_decision_depth": (sum(decision_depths) / len(decision_depths)) if decision_depths else 0.0,
        "max_decision_depth": max(decision_depths) if decision_depths else 0,
        "events": events,
    }
    if capture_snapshots:
        result["snapshots"] = snapshots
    return result


# ---------- 调试/测试工具 ----------


def state_signature(env: BuckshotDonEnv) -> tuple:
    """用于比较 fast clone 和 deepcopy clone 的规则状态是否一致。"""
    s = env.state
    return (
        s.group_index, s.stage_index, s.load_index, s.turn_index,
        s.total_steps, s.stage_wins, s.current_actor,
        tuple(s.shells), s.live_remaining, s.blank_remaining,
        s.terminal, s.winner,
        s.player.key(), s.dealer.key(),
    )
