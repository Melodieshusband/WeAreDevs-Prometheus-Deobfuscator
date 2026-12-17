from __future__ import annotations

from dataclasses import dataclass, field

from .ast_nodes import Assign, BinOp, Block, Expr, If, Name, Number, Stat, UnOp, While
from .visitor import find_while_loops


@dataclass
class LeafBranch:
    path: list[tuple[Expr, bool]]
    stats: list[Stat]
    index: int = 0


@dataclass
class Dispatcher:
    state_var: str
    while_stat: While
    leaves: list[LeafBranch] = field(default_factory=list)


def _tree_weight(stats: list[Stat]) -> int:
    weight = 0
    for stat in stats:
        if isinstance(stat, If):
            weight += 1
            for clause in stat.clauses:
                weight += _tree_weight(clause.body.stats)
            if stat.orelse:
                weight += _tree_weight(stat.orelse.stats)
    return weight


def _slot_key(expr: Expr) -> tuple[str, str] | None:
    if isinstance(expr, Name):
        return ("N", expr.name)
    from .ast_nodes import Index
    if isinstance(expr, Index) and isinstance(expr.obj, Name) and isinstance(expr.key, Number):
        return ("I", f"{expr.obj.name}:{expr.key.text}")
    return None


def _subst_slots(expr: Expr, env: dict[tuple[str, str], Expr]) -> Expr:
    key = _slot_key(expr)
    if key is not None and key in env:
        return env[key]
    if isinstance(expr, BinOp):
        return BinOp(expr.op, _subst_slots(expr.left, env), _subst_slots(expr.right, env))
    if isinstance(expr, UnOp):
        return UnOp(expr.op, _subst_slots(expr.operand, env))
    return expr


def _collect_leaves(
    stats: list[Stat],
    path: list[tuple[Expr, bool]] | None = None,
    env: dict[tuple[str, str], Expr] | None = None,
) -> list[LeafBranch]:
    path = path or []
    cur_env = dict(env or {})
    prologue: list[Stat] = []
    for position, stat in enumerate(stats):
        if isinstance(stat, If) and position == len(stats) - 1:
            leaves: list[LeafBranch] = []
            failed: list[tuple[Expr, bool]] = []
            for clause in stat.clauses:
                resolved_cond = _subst_slots(clause.cond, cur_env)
                branch_path = path + failed + [(resolved_cond, True)]
                for leaf in _collect_leaves(clause.body.stats, branch_path, cur_env):
                    leaf.stats = prologue + leaf.stats
                    leaves.append(leaf)
                failed.append((resolved_cond, False))
            if stat.orelse is not None:
                for leaf in _collect_leaves(stat.orelse.stats, path + failed, cur_env):
                    leaf.stats = prologue + leaf.stats
                    leaves.append(leaf)
            return leaves
        if isinstance(stat, Assign) and len(stat.targets) == 1 and len(stat.exprs) == 1:
            tkey = _slot_key(stat.targets[0])
            if tkey is not None:
                rhs = _subst_slots(stat.exprs[0], cur_env)
                if isinstance(rhs, (Number, BinOp, UnOp)):
                    cur_env[tkey] = rhs
                else:
                    cur_env.pop(tkey, None)
        prologue.append(stat)
    return [LeafBranch(path=path, stats=prologue)]


def find_dispatcher_candidates(block: Block) -> list[Dispatcher]:
    candidates = []
    for loop in find_while_loops(block):
        if isinstance(loop.cond, Name):
            candidates.append((_tree_weight(loop.body.stats), loop.cond.name, loop))
    if not candidates:
        raise ValueError("no dispatcher-shaped while loop found")
    candidates.sort(key=lambda item: item[0], reverse=True)
    result: list[Dispatcher] = []
    for _, state_name, loop in candidates:
        dispatcher = Dispatcher(state_var=state_name, while_stat=loop)
        dispatcher.leaves = _collect_leaves(loop.body.stats)
        for index, leaf in enumerate(dispatcher.leaves):
            leaf.index = index
        result.append(dispatcher)
    return result


def find_dispatcher(block: Block) -> Dispatcher:
    return find_dispatcher_candidates(block)[0]
