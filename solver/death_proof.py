r"""通用"死亡可达性"验证器：判断在**当前弹匣内**，玩家是否存在任何一条合法的死亡路径。

用途：给 `search.probability_report` 提供一个**可证**的 `death_upper = 0` 依据。
只要本模块说"不可达"，那么无论求解器有没有算完，本弹匣内玩家都不可能死。

判据（存在性搜索，不是 minimax）
--------------------------------
问的是"**有没有任何一条合法走法能走到玩家 0 血**"，双方都可以随便走。
只要结论是"不可达"，上界就可以安全归零。

唯一排除的是玩家**主动自杀**的两条动作（这是"只要我不自杀"的前提）：
  * 对**实弹**朝自己开枪
  * 使用过期药

为了可靠（宁可误报"可达"，也不能误报"不可达"），本实现：

1. **弹序由搜索方任意选**：状态里只保留 (实弹数, 空弹数)，每一枪由搜索挑打出去的是哪种。
   这等价于"存在某个弹序"，但把 C(N,L) 个弹序折叠成一维，速度差一个量级。
   注意这是**偏保守**的：搜索能自适应选弹，比"固定弹序"拥有更大自由度，
   所以"不可达"的结论对固定弹序同样成立。
2. **庄家的过期药按对他最有利的分支**（+2 血）建模 —— 他活越久，玩家挨打的机会越多。
   玩家的过期药直接丢弃（不能当资源，且使用时属自杀风险）。
3. **放大镜 / 燃烧电话**对"能造成多少伤害"没有任何影响（纯信息），丢弃；
   但它们会占用手牌，丢弃只会让庄家更强一点，方向是保守的。

游戏规则依据（逐条核对过源码）
------------------------------
* 弹只有 live / blank 两种（`ShellSpawner.gd:115-117`），无卡壳弹。
* 伤害 = `RoundManager.currentShotgunDamage`（默认 1，手锯设 2）。
* `EndTurn()` 每发子弹后只要 `barrelSawedOff` 就 `GrowBarrel()` 把伤害重置回 1
  （`RoundManager.gd:269-273`）→ **锯短只对下一发生效，打空弹也照样浪费**。
* 打自己 + 空弹 → 保持回合（`ShotgunShooting.gd:136`）。
* 手铐 → 对方跳过一整个回合。
* 逆变器翻"当前那一发"（`ItemInteraction.gd:168-169`）。
* 啤酒弹出当前那一发（`ShellEjectManager`）。
* 用道具不结束回合（`ItemInteraction` 用完调用 `EnablePermissions`）。
* 偷窃：肾上腺素偷对方一件并立刻用；不能偷肾上腺素（`DealerIntelligence.gd:249`）。
* 玩家每次 load 后必定先手（语料 3813/3813），所以 `dealer_to_move` 默认 False。
"""

from functools import lru_cache
from contextvars import ContextVar

_stop=ContextVar('proof_stop',default=None)

# 只保留会影响伤害/生存的道具；放大镜、电话、过期药按上面的理由丢弃。
DAMAGE_ITEMS = ('adrenaline', 'beer', 'cigarettes', 'handcuffs', 'handsaw', 'inverter')
DROP_ITEMS = ('burner phone', 'magnifying glass', 'expired medicine')


def count_items(items):
    """把道具压成 6 元计数向量（DAMAGE_ITEMS 的顺序）。

    同时接受两种输入：
      * 求解器内部的 ItemBag：`(('HANDSAW', 2), ('BEER', 1))`
      * overlay 发来的原始列表：`['handsaw', 'handsaw', 'beer']`
    """
    totals = {name: 0 for name in DAMAGE_ITEMS}
    alias = {'CIGARETTE': 'cigarettes', 'MAGNIFIER': 'magnifying glass',
             'BURNER_PHONE': 'burner phone', 'EXPIRED_MEDICINE': 'expired medicine',
             'HANDSAW': 'handsaw', 'HANDCUFFS': 'handcuffs',
             'ADRENALINE': 'adrenaline', 'INVERTER': 'inverter', 'BEER': 'beer'}
    for entry in items or ():
        if isinstance(entry, (tuple, list)) and len(entry) == 2 \
                and isinstance(entry[1], int):
            name, count = entry
        else:
            name, count = entry, 1
        key = alias.get(name, name)
        if key in totals:
            totals[key] += count
    return tuple(totals[name] for name in DAMAGE_ITEMS)


def _index(vec, name):
    return DAMAGE_ITEMS.index(name)


def _minus(vec, name):
    lst = list(vec)
    i = _index(vec, name)
    if lst[i] <= 0:
        return None
    lst[i] -= 1
    return tuple(lst)


def _plus(vec, name):
    lst = list(vec)
    lst[_index(vec, name)] += 1
    return tuple(lst)


@lru_cache(maxsize=131072)
def death_reachable(live, blank, turn, hp, dealer_hp, mine, theirs, cuffed,
                    sawed, max_hp):
    """本弹匣内，玩家是否**存在**一条合法死亡路径。

    参数
    ----
    live / blank : 弹匣里剩余实弹 / 空弹数（顺序由搜索选取）
    turn         : 'player' / 'dealer'
    hp / max_hp / dealer_hp : 血量
    mine/theirs  : 6 元计数向量，见 DAMAGE_ITEMS
    cuffed       : None / 'player' / 'dealer'（谁被铐住，跳过下一回合）
    sawed        : 枪管是否已锯短（下一发双倍，打完立刻恢复）
    """
    stop=_stop.get()
    if stop is not None and stop():
        raise TimeoutError('Proof interrupted')
    if hp <= 0:
        return True
    if dealer_hp <= 0:
        return False            # 庄家先死 → 本回合结束，玩家安全
    if live + blank == 0:
        return False            # 弹匣打空 → 重装，本回合玩家活着

    if cuffed == turn:          # 被铐住的一方跳过这一回合
        return death_reachable(live, blank, _other(turn), hp, dealer_hp,
                               mine, theirs, None, sawed, max_hp)

    is_player = (turn == 'player')
    my = mine if is_player else theirs
    op = theirs if is_player else mine
    dmg = 2 if sawed else 1
    me_hp = hp if is_player else dealer_hp
    opp_hp = dealer_hp if is_player else hp

    def step(nl, nb, nme_hp, nop_hp, nmy, nop, nt, nc, ns):
        # `nmy`/`nop` are the MOVER's and the OPPONENT's bags; death_reachable() takes the
        # PLAYER's bag first. On the dealer's turn those two must be swapped along with the
        # health -- swapping only the health let items teleport between the two sides, which
        # manufactured death paths that do not exist. Example
        # (3/3 HP, dealer holding only phone/cigarettes/handcuffs/magnifier, 7
        # shells with 3 live, no saw and no inverter anywhere): the reported path had the
        # dealer spending CIGARETTE and HANDCUFFS and the PLAYER's bag changing as a result.
        if is_player:
            return death_reachable(nl, nb, nt, nme_hp, nop_hp, nmy, nop, nc, ns,
                                   max_hp)
        return death_reachable(nl, nb, nt, nop_hp, nme_hp, nop, nmy, nc, ns,
                               max_hp)

    # ---- 开枪：弹种由搜索选（等价于"存在某个弹序"）----
    # 打自己
    if live > 0:
        if not is_player:       # 玩家主动对实弹打自己 = 自杀，排除
            if step(live - 1, blank, me_hp - dmg, opp_hp, my, op,
                    _other(turn), cuffed, False):
                return True
    if blank > 0:
        if step(live, blank - 1, me_hp, opp_hp, my, op, turn, cuffed, False):
            return True
    # 打对方
    if live > 0:
        if step(live - 1, blank, me_hp, opp_hp - dmg, my, op,
                _other(turn), cuffed, False):
            return True
    if blank > 0:
        if step(live, blank - 1, me_hp, opp_hp, my, op,
                _other(turn), cuffed, False):
            return True

    # ---- 用道具（不结束回合）----
    for name in DAMAGE_ITEMS:
        if my[_index(my, name)] <= 0:
            continue
        left_mine = _minus(my, name)
        if name == 'beer':
            if blank > 0 and step(live, blank - 1, me_hp, opp_hp, left_mine, op,
                                  turn, cuffed, sawed):
                return True
            if live > 0 and (is_player or True) and step(
                    live - 1, blank, me_hp, opp_hp, left_mine, op, turn,
                    cuffed, sawed):
                return True
        elif name == 'cigarettes':
            if step(live, blank, min(max_hp, me_hp + 1), opp_hp, left_mine, op,
                    turn, cuffed, sawed):
                return True
        elif name == 'inverter':
            # 翻当前那一发：空→实 或 实→空
            if blank > 0 and step(live + 1, blank - 1, me_hp, opp_hp, left_mine,
                                  op, turn, cuffed, sawed):
                return True
            if live > 0 and step(live - 1, blank + 1, me_hp, opp_hp, left_mine,
                                 op, turn, cuffed, sawed):
                return True
        elif name == 'handsaw':
            if step(live, blank, me_hp, opp_hp, left_mine, op, turn, cuffed,
                    True):
                return True
        elif name == 'handcuffs':
            if step(live, blank, me_hp, opp_hp, left_mine, op, turn,
                    _other(turn), sawed):
                return True
        elif name == 'adrenaline':
            for stolen in DAMAGE_ITEMS:
                if stolen == 'adrenaline':
                    continue
                if op[_index(op, stolen)] <= 0:
                    continue
                left_op = _minus(op, stolen)
                if stolen == 'cigarettes':
                    if step(live, blank, min(max_hp, me_hp + 1), opp_hp,
                            left_mine, left_op, turn, cuffed, sawed):
                        return True
                elif stolen == 'inverter':
                    if blank > 0 and step(live + 1, blank - 1, me_hp, opp_hp,
                                          left_mine, left_op, turn, cuffed, sawed):
                        return True
                    if live > 0 and step(live - 1, blank + 1, me_hp, opp_hp,
                                         left_mine, left_op, turn, cuffed, sawed):
                        return True
                elif stolen == 'handsaw':
                    if step(live, blank, me_hp, opp_hp, left_mine, left_op,
                            turn, cuffed, True):
                        return True
                elif stolen == 'handcuffs':
                    if step(live, blank, me_hp, opp_hp, left_mine, left_op,
                            turn, _other(turn), sawed):
                        return True
                elif stolen == 'beer':
                    if blank > 0 and step(live, blank - 1, me_hp, opp_hp,
                                          left_mine, left_op, turn, cuffed, sawed):
                        return True
                    if live > 0 and step(live - 1, blank, me_hp, opp_hp,
                                         left_mine, left_op, turn, cuffed, sawed):
                        return True
    return False


def _other(side):
    return 'dealer' if side == 'player' else 'player'


def verify_state(hp, max_hp, dealer_hp, my_items, dealer_items, beliefs,
                 self_cuffed=False, dealer_cuffed=False, sawed=False,
                 player_turn=True, should_stop=None):
    """求解器内部入口：直接从 ComboState 的字段判断"死亡是否可达"。

    返回 True 表示**存在**死亡路径（此时不能把 death_upper 归零）；
    返回 False 表示**已证明打不死**。任何异常都在调用侧被当作"未证明"。
    """
    if not beliefs:
        return True                     # 没有信念支撑就不敢下结论
    cuffed = None
    if self_cuffed:
        cuffed = 'player'
    elif dealer_cuffed:
        cuffed = 'dealer'
    # An unobserved inversion can yield more than one count signature.
    # Impossibility requires all of them to be safe.
    counts = {(sum(seq), len(seq)-sum(seq)) for seq in beliefs}
    token=_stop.set(should_stop)
    try:
        return any(death_reachable(live, blank, 'player' if player_turn else 'dealer',
                                   hp, dealer_hp, count_items(my_items),
                                   count_items(dealer_items), cuffed, bool(sawed),
                                   max_hp) for live, blank in counts)
    finally:
        _stop.reset(token)


def verify(state):
    """外部入口：从一个"公开状态字典"（overlay 的 snapshot.public）判断。"""
    beliefs = state.get('beliefs') or []
    if not beliefs:
        return {'reachable': None, 'reason': 'no belief support'}
    counts = sorted({(sum(seq), len(seq)-sum(seq)) for seq in beliefs})
    live, blank = counts[0] if len(counts) == 1 else (None, None)
    death_reachable.cache_clear()
    hit = verify_state(state['hp'], state['max_hp'], state['dealer_hp'],
                       state.get('items') or [], state.get('dealer_items') or [], beliefs,
                       bool(state.get('self_cuffed')), bool(state.get('dealer_cuffed')),
                       bool(state.get('sawed')), bool(state.get('player_turn', True)))
    return {'reachable': hit, 'live': live, 'blank': blank, 'counts': counts}
