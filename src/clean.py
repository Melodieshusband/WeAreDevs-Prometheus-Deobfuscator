from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass

from .ast_nodes import (
    Assign, Block, Break, Call, CallStat, Continue, Do, Expr, Field, FunctionExpr,
    GenericFor, If, IfClause, Index, LocalAssign, MethodCall, Name, Number, NumericFor,
    Repeat, Return, Stat, String, Table, TableField, TrueLit, While,
)
from .peephole import _declared, _kills, _reads, _ue, peephole
from .simplify import _is_simple, defs_of, simplify_stats
from .strings_layer import _children, _walk

_PURE_PREFIXES = ("math.", "string.", "bit32.", "utf8.")
_PURE_NAMES = {
    "tostring", "tonumber", "type", "select", "unpack", "table.unpack", "table.concat",
    "ipairs", "pairs", "next", "rawget", "rawequal", "rawlen", "getmetatable",
    "os.time", "os.clock", "os.date", "table.pack", "table.find",
}
_MUTATORS = {"table.insert", "table.remove", "table.sort", "table.move", "setmetatable", "rawset", "table.clear"}
_LOOPS = (While, NumericFor, GenericFor, Repeat)


def _strip(expr):
    return expr.inner if hasattr(expr, "inner") else expr


def path_of(expr) -> str | None:
    expr = _strip(expr)
    if isinstance(expr, Name):
        return expr.name
    if isinstance(expr, Field):
        base = path_of(expr.obj)
        return f"{base}.{expr.name}" if base else None
    if isinstance(expr, Index) and isinstance(expr.key, String):
        base = path_of(expr.obj)
        return f"{base}.{expr.key.value}" if base else None
    return None


def base_name(expr) -> str | None:
    expr = _strip(expr)
    if isinstance(expr, Name):
        return expr.name
    if isinstance(expr, (Index, Field)):
        return base_name(expr.obj)
    return None


def _classify(path: str | None) -> str:
    if path is None:
        return "impure"
    if path in _MUTATORS:
        return "mutator"
    if path in _PURE_NAMES or path.startswith(_PURE_PREFIXES):
        return "pure"
    return "impure"


def _scope_nodes(stats):
    stack = list(reversed(stats)) if isinstance(stats, list) else [stats]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(reversed(node))
            continue
        yield node
        if isinstance(node, FunctionExpr):
            continue
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            for item in reversed(list(_children(node))):
                stack.append(item)


def collect_scope(stats: list, params: list[str]):
    locals_: set[str] = set(params)
    paths: dict[str, set] = {}
    for node in _scope_nodes(stats):
        if isinstance(node, LocalAssign):
            locals_.update(node.names)
        elif isinstance(node, NumericFor):
            locals_.add(node.var)
        elif isinstance(node, GenericFor):
            locals_.update(node.names)
        if isinstance(node, Assign):
            if len(node.targets) == len(node.exprs):
                for target, expr in zip(node.targets, node.exprs):
                    if isinstance(target, Name):
                        paths.setdefault(target.name, set()).add(path_of(expr))
            else:
                for target in node.targets:
                    if isinstance(target, Name):
                        paths.setdefault(target.name, set()).add(None)
        elif isinstance(node, LocalAssign) and node.exprs and len(node.exprs) == len(node.names):
            for name, expr in zip(node.names, node.exprs):
                paths.setdefault(name, set()).add(path_of(expr))
        elif isinstance(node, LocalAssign):
            for name in node.names:
                if node.exprs:
                    paths.setdefault(name, set()).add(None)
    aliases = {
        name: next(iter(values))
        for name, values in paths.items()
        if len(values) == 1 and None not in values
    }
    return locals_, aliases


_CELL = re.compile(r"cell\d+|__brk\d+|_ret")


def _is_vm_cell(name: str) -> bool:
    return _CELL.fullmatch(name) is not None


def _target_names(stat) -> list[str]:
    if isinstance(stat, LocalAssign):
        return list(stat.names)
    return [t.name if isinstance(t, Name) else "" for t in stat.targets]


_FRESH = "\0fresh:"


def _bare_name(expr) -> str | None:
    expr = _strip(expr)
    return expr.name if isinstance(expr, Name) else None


def _resolved_path(func, aliases: dict[str, str]) -> str | None:
    path = path_of(func)
    if path is None:
        return None
    head = path.split(".")[0]
    if head in aliases:
        return aliases[head] + path[len(head):]
    return path


def _escaped_names(node, aliases: dict[str, str]) -> set[str]:
    found: set[str] = set()

    def add(expr) -> None:
        name = _bare_name(expr)
        if name is not None:
            found.add(name)

    for item in _walk(node):
        if isinstance(item, FunctionExpr):
            found.update(n.name for n in _walk(item) if isinstance(n, Name))
        elif isinstance(item, (Assign, LocalAssign, Return)):
            for expr in item.exprs:
                add(expr)
        elif isinstance(item, TableField):
            add(item.value)
        elif isinstance(item, Call):
            if _classify(_resolved_path(item.func, aliases)) == "impure":
                for arg in item.args:
                    add(arg)
        elif isinstance(item, MethodCall):
            add(item.obj)
            for arg in item.args:
                add(arg)
    return found


class _Dce:
    def __init__(self, locals_: set[str], aliases: dict[str, str], captured: set[str] | None = None) -> None:
        self.locals = locals_
        self.aliases = aliases
        self.captured = captured or set()
        self.flow: dict[str, str] = {}

    def callee_path(self, func) -> str | None:
        func = _strip(func)
        if isinstance(func, Name):
            if func.name in self.flow:
                return self.flow[func.name]
            if func.name in self.aliases:
                return self.aliases[func.name]
            if func.name in self.locals:
                return None
            return func.name
        path = path_of(func)
        if path is None:
            return None
        head = path.split(".")[0]
        if head in self.locals and head not in self.aliases:
            return None
        if head in self.aliases:
            return self.aliases[head] + path[len(head):]
        return path

    def effects(self, node) -> tuple[bool, set[str]]:
        ok = [True]
        mutated: set[str] = set()

        def visit(item) -> None:
            if isinstance(item, list):
                for sub in item:
                    visit(sub)
                return
            if isinstance(item, FunctionExpr):
                return
            if isinstance(item, Call):
                kind = _classify(self.callee_path(item.func))
                if kind == "impure":
                    ok[0] = False
                elif kind == "mutator":
                    first = _strip(item.args[0]) if item.args else None
                    if isinstance(first, Table):
                        pass
                    else:
                        base = base_name(first) if first is not None else None
                        if base is None:
                            ok[0] = False
                        else:
                            mutated.add(base)
            elif isinstance(item, MethodCall):
                ok[0] = False
            if dataclasses.is_dataclass(item) and not isinstance(item, type):
                for child in _children(item):
                    visit(child)

        visit(node)
        return ok[0], mutated

    def dead_local(self, name: str | None, live: set[str]) -> bool:
        return name is not None and name in self.locals and name not in live

    def inner_flow(self, stat: Stat) -> dict[str, str]:
        taint = defs_of(stat) | _escaped_names(stat, self.aliases)
        return {
            k: v for k, v in self.flow.items()
            if not (k.startswith(_FRESH) and k[len(_FRESH):] in taint)
        }

    def removable(self, stat: Stat, live: set[str], in_loop: bool = False) -> bool:
        if isinstance(stat, (If, Do) + _LOOPS):
            saved = self.flow
            self.flow = self.inner_flow(stat)
            try:
                return self.check_removable(stat, live, in_loop)
            finally:
                self.flow = saved
        return self.check_removable(stat, live, in_loop)

    def check_removable(self, stat: Stat, live: set[str], in_loop: bool = False) -> bool:
        if isinstance(stat, LocalAssign) and stat.exprs and all(_is_simple(e) for e in stat.exprs):
            if not all(_is_vm_cell(n) for n in _target_names(stat)):
                return False
        if isinstance(stat, Assign):
            for target in stat.targets:
                if isinstance(target, Name):
                    if not self.dead_local(target.name, live):
                        return False
                else:
                    base = base_name(target)
                    if base is None or _FRESH + base not in self.flow or not self.dead_local(base, live):
                        return False
            ok, mutated = self.effects([stat.exprs, [t for t in stat.targets if not isinstance(t, Name)]])
            return ok and all(self.dead_local(m, live) for m in mutated)
        if isinstance(stat, LocalAssign):
            if not stat.exprs:
                return False
            if any(name in live for name in stat.names):
                return False
            ok, mutated = self.effects(stat.exprs)
            return ok and all(self.dead_local(m, live) for m in mutated)
        if isinstance(stat, CallStat):
            ok, mutated = self.effects(stat.call)
            return ok and all(self.dead_local(m, live) for m in mutated)
        if isinstance(stat, If):
            conds = [c.cond for c in stat.clauses]
            ok, mutated = self.effects(conds)
            if not ok or not all(self.dead_local(m, live) for m in mutated):
                return False
            bodies = [c.body.stats for c in stat.clauses]
            if stat.orelse is not None:
                bodies.append(stat.orelse.stats)
            return all(self.removable(s, live, in_loop) for body in bodies for s in body)
        if isinstance(stat, _LOOPS):
            values = [getattr(stat, f.name) for f in dataclasses.fields(stat) if not isinstance(getattr(stat, f.name), Block)]
            ok, mutated = self.effects(values)
            if not ok or not all(self.dead_local(m, live) for m in mutated):
                return False
            return all(self.removable(s, live, True) for s in stat.body.stats)
        if isinstance(stat, Do):
            return all(self.removable(s, live, in_loop) for s in stat.body.stats)
        if isinstance(stat, (Break, Continue)):
            return in_loop
        return False

    def advance(self, env: dict[str, str], stat: Stat) -> dict[str, str]:
        env = self.advance_paths(env, stat)
        for name in defs_of(stat) | _escaped_names(stat, self.aliases):
            env.pop(_FRESH + name, None)
        if isinstance(stat, (Assign, LocalAssign)):
            if isinstance(stat, Assign):
                targets = [t.name if isinstance(t, Name) else None for t in stat.targets]
            else:
                targets = list(stat.names)
            if len(targets) == len(stat.exprs):
                escaped = _escaped_names(stat, self.aliases)
                for name, expr in zip(targets, stat.exprs):
                    if name is not None and name not in escaped and isinstance(_strip(expr), Table):
                        env[_FRESH + name] = "1"
        return env

    def advance_paths(self, env: dict[str, str], stat: Stat) -> dict[str, str]:
        env = dict(env)
        if (
            isinstance(stat, Assign) and len(stat.targets) == len(stat.exprs)
            and all(isinstance(t, Name) for t in stat.targets)
        ):
            resolved: list[str | None] = []
            for expr in stat.exprs:
                inner = _strip(expr)
                if isinstance(inner, Name) and inner.name in env:
                    resolved.append(env[inner.name])
                else:
                    resolved.append(path_of(inner))
            for target, path in zip(stat.targets, resolved):
                if path is None:
                    env.pop(target.name, None)
                else:
                    env[target.name] = path
            return env
        for name in defs_of(stat):
            env.pop(name, None)
        return env

    def block(self, stats: list[Stat], live_out: set[str], env: dict[str, str] | None = None) -> tuple[list[Stat], set[str]]:
        envs: list[dict[str, str]] = []
        current = dict(env or {})
        for stat in stats:
            envs.append(current)
            current = self.advance(current, stat)
        live = set(live_out)
        kept: list[Stat] = []
        for index in range(len(stats) - 1, -1, -1):
            stat = stats[index]
            self.flow = envs[index]
            if self.removable(stat, live):
                continue
            if (
                isinstance(stat, Assign) and len(stat.targets) == 1 and len(stat.exprs) == 1
                and isinstance(stat.targets[0], Name) and self.dead_local(stat.targets[0].name, live)
                and isinstance(stat.exprs[0], Call)
            ):
                stat = CallStat(stat.exprs[0])
            new, live = self.stat(stat, live, envs[index])
            kept.append(new)
        kept.reverse()
        return kept, live

    def stat(self, stat: Stat, live: set[str], env: dict[str, str]) -> tuple[Stat, set[str]]:
        if isinstance(stat, If):
            clauses = []
            union: set[str] = set()
            for clause in stat.clauses:
                body, body_live = self.block(clause.body.stats, live, env)
                clauses.append(IfClause(self.expr(clause.cond), Block(body)))
                union |= body_live | _reads(clause.cond)
            orelse = None
            if stat.orelse is not None:
                body, body_live = self.block(stat.orelse.stats, live, env)
                orelse = Block(body)
                union |= body_live
            else:
                union |= live
            self.flow = env
            return If(clauses, orelse), union
        if isinstance(stat, _LOOPS):
            inner = live | _ue(stat)
            killed = defs_of(stat)
            taint = killed | _escaped_names(stat, self.aliases)
            loop_env = {
                k: v for k, v in env.items()
                if k not in killed and not (k.startswith(_FRESH) and k[len(_FRESH):] in taint)
            }
            values = {}
            for f in dataclasses.fields(stat):
                value = getattr(stat, f.name)
                if isinstance(value, Block):
                    body, _ = self.block(value.stats, inner, loop_env)
                    values[f.name] = Block(body)
                else:
                    values[f.name] = self.expr(value)
            self.flow = env
            return type(stat)(**values), inner
        new = self.expr(stat)
        extra = self.captured if (self.captured and any(isinstance(n, (Call, MethodCall, FunctionExpr, Return)) for n in _walk(new))) else set()
        if isinstance(new, Return):
            return new, _ue(new) | extra
        return new, (live - _kills(new)) | _ue(new) | extra

    def expr(self, node):
        if isinstance(node, list):
            return [self.expr(item) for item in node]
        if isinstance(node, FunctionExpr):
            return dce_function(node)
        if not dataclasses.is_dataclass(node) or isinstance(node, type):
            return node
        if isinstance(node, Block):
            return Block(self.block(node.stats, set())[0])
        return type(node)(**{f.name: self.expr(getattr(node, f.name)) for f in dataclasses.fields(node)})


def _prune_declarations(stats: list[Stat]) -> list[Stat]:
    counts: dict[str, int] = {}
    for node in _walk(stats):
        if isinstance(node, Name):
            counts[node.name] = counts.get(node.name, 0) + 1
        elif isinstance(node, Assign):
            for target in node.targets:
                pass
    result: list[Stat] = []
    for stat in stats:
        if isinstance(stat, LocalAssign) and not stat.exprs:
            names = [n for n in stat.names if counts.get(n, 0) > 0]
            if names:
                result.append(LocalAssign(names, []))
            continue
        result.append(stat)
    return result


def _captured_vars(stats: list[Stat]) -> set[str]:
    found: set[str] = set()
    for node in _scope_nodes(stats):
        if isinstance(node, FunctionExpr):
            found |= _free_names(node)
    return found


def dce_function(fn: FunctionExpr) -> FunctionExpr:
    locals_, aliases = collect_scope(fn.body.stats, fn.params)
    captured = _captured_vars(fn.body.stats) & locals_
    engine = _Dce(locals_, aliases, captured)
    body, _ = engine.block(fn.body.stats, set())
    return FunctionExpr(fn.params, fn.is_vararg, Block(_prune_declarations(body)))


def dce_program(stats: list[Stat]) -> list[Stat]:
    locals_, aliases = collect_scope(stats, [])
    captured = _captured_vars(stats) & locals_
    engine = _Dce(locals_, aliases, captured)
    body, _ = engine.block(stats, set())
    return _prune_declarations(body)


def simplify_tree(stats: list[Stat], live_out: set[str]) -> list[Stat]:
    locals_, _ = collect_scope(stats, [])
    captured = _captured_vars(stats) & locals_
    count = len(stats)
    live_after: list[set[str]] = [set() for _ in range(count)]
    live = set(live_out)
    for i in range(count - 1, -1, -1):
        live_after[i] = set(live)
        extra = captured if (captured and any(isinstance(n, (Call, MethodCall, FunctionExpr, Return)) for n in _walk(stats[i]))) else set()
        live = (_ue(stats[i]) if isinstance(stats[i], Return) else (live - _kills(stats[i])) | _ue(stats[i])) | extra
    rebuilt = [_simplify_stat(stat, live_after[i]) for i, stat in enumerate(stats)]
    return simplify_stats(rebuilt, live_out | captured, True)


def _free_names(fn: FunctionExpr) -> set[str]:
    locals_, _ = collect_scope(fn.body.stats, fn.params)
    return {item.name for item in _walk(fn.body.stats) if isinstance(item, Name)} - locals_


def _simplify_expr(node):
    if isinstance(node, list):
        return [_simplify_expr(item) for item in node]
    if isinstance(node, FunctionExpr):
        return FunctionExpr(node.params, node.is_vararg, Block(simplify_tree(node.body.stats, _free_names(node))))
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return node
    return type(node)(**{f.name: _simplify_expr(getattr(node, f.name)) for f in dataclasses.fields(node)})


def _simplify_stat(stat: Stat, live_after: set[str]) -> Stat:
    if isinstance(stat, If):
        clauses = [
            IfClause(_simplify_expr(c.cond), Block(simplify_tree(c.body.stats, live_after)))
            for c in stat.clauses
        ]
        orelse = Block(simplify_tree(stat.orelse.stats, live_after)) if stat.orelse is not None else None
        return If(clauses, orelse)
    if isinstance(stat, _LOOPS):
        inner = live_after | _ue(stat)
        values = {}
        for f in dataclasses.fields(stat):
            value = getattr(stat, f.name)
            if isinstance(value, Block):
                values[f.name] = Block(simplify_tree(value.stats, inner))
            else:
                values[f.name] = _simplify_expr(value)
        return type(stat)(**values)
    return _simplify_expr(stat)


def _trap_like(block: Block) -> bool:
    for node in _walk(block):
        if isinstance(node, While) and isinstance(node.cond, TrueLit):
            if not any(isinstance(item, Break) for item in _walk(node.body)):
                return True
    return False


def _find_tamper(stats: list[Stat]):
    for index in range(len(stats) - 1, -1, -1):
        stat = stats[index]
        if not (isinstance(stat, If) and len(stat.clauses) == 1 and stat.orelse is not None):
            continue
        if not _trap_like(stat.orelse):
            continue
        head = 0
        while head < index and isinstance(stats[head], LocalAssign) and not stats[head].exprs:
            head += 1
        return stats[:head], stats[head:index], list(stat.clauses[0].body.stats)
    return None


def _uninitialized(stats: list[Stat]) -> set[str]:
    declared: set[str] = set()
    for stat in stats:
        if isinstance(stat, LocalAssign) and not stat.exprs:
            declared.update(stat.names)
    assigned: set[str] = set()
    used: set[str] = set()
    for node in _walk(stats):
        if isinstance(node, Name):
            used.add(node.name)
        elif isinstance(node, Assign):
            assigned.update(t.name for t in node.targets if isinstance(t, Name))
        elif isinstance(node, LocalAssign) and node.exprs:
            assigned.update(node.names)
        elif isinstance(node, NumericFor):
            assigned.add(node.var)
        elif isinstance(node, GenericFor):
            assigned.update(node.names)
        elif isinstance(node, FunctionExpr):
            assigned.update(node.params)
    return {name for name in declared if name in used and name not in assigned}


def _slice(preamble: list[Stat], needed: set[str]) -> list[Stat]:
    needed = set(needed)
    kept: list[Stat] = []
    for item in reversed(preamble):
        defs = defs_of(item)
        if defs & needed:
            kept.append(item)
            if isinstance(item, Assign) and all(isinstance(t, Name) for t in item.targets):
                needed -= defs
            elif isinstance(item, LocalAssign):
                needed -= defs
            needed |= _reads(item)
    kept.reverse()
    return kept


def _run_passes(current: list[Stat]) -> list[Stat]:
    for _ in range(12):
        before = repr(current)
        current = simplify_tree(current, set())
        current = dce_program(current)
        current = peephole(current, set())
        if repr(current) == before:
            break
    return current


def _restore_declarations(result: list[Stat], original: list[Stat]) -> list[Stat]:
    known = {name for stat in original if isinstance(stat, LocalAssign) for name in stat.names}
    declared, _ = collect_scope(result, [])
    used = {node.name for node in _scope_nodes(result) if isinstance(node, Name)}
    missing = sorted((used & known) - declared)
    if not missing:
        return result
    return [LocalAssign(missing, [])] + result


_LUA_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LUA_KEYWORDS = {
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
    "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true",
    "until", "while",
}


def _is_valid_ident(name: str) -> bool:
    return bool(_LUA_IDENT.match(name)) and name not in _LUA_KEYWORDS


def _reconstruct_expr(node, local_scope: set[str]):
    if isinstance(node, list):
        return [_reconstruct_expr(item, local_scope) for item in node]
    if isinstance(node, FunctionExpr):
        inner_locals, _ = collect_scope(node.body.stats, node.params)
        return FunctionExpr(
            node.params,
            node.is_vararg,
            Block(_reconstruct_stats(node.body.stats, local_scope | inner_locals)),
        )
    if isinstance(node, Block):
        inner_locals, _ = collect_scope(node.stats, [])
        return Block(_reconstruct_stats(node.stats, local_scope | inner_locals))
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return node
    rebuilt = type(node)(**{
        f.name: _reconstruct_expr(getattr(node, f.name), local_scope)
        for f in dataclasses.fields(node)
    })
    if isinstance(rebuilt, Index) and isinstance(rebuilt.key, String):
        key = rebuilt.key.value
        if _is_valid_ident(key):
            rebuilt = Field(rebuilt.obj, key)
    if isinstance(rebuilt, Field) and isinstance(rebuilt.obj, Name) and rebuilt.obj.name in ("ENV", "_env"):
        if rebuilt.name not in local_scope and _is_valid_ident(rebuilt.name):
            return Name(rebuilt.name)
    if (
        isinstance(rebuilt, Call)
        and isinstance(rebuilt.func, Name)
        and rebuilt.func.name == "unpack"
        and len(rebuilt.args) == 1
        and isinstance(rebuilt.args[0], Table)
        and len(rebuilt.args[0].fields) == 1
        and rebuilt.args[0].fields[0].key is None
    ):
        inner_val = rebuilt.args[0].fields[0].value
        from .ast_nodes import Vararg
        if not isinstance(inner_val, Vararg):
            return inner_val
    if (
        isinstance(rebuilt, Call)
        and isinstance(rebuilt.func, Field)
        and isinstance(rebuilt.func.obj, Name)
        and rebuilt.args
        and isinstance(rebuilt.args[0], Name)
        and rebuilt.args[0].name == rebuilt.func.obj.name
    ):
        return MethodCall(rebuilt.func.obj, rebuilt.func.name, rebuilt.args[1:])
    return rebuilt


def _reconstruct_stats(stats: list[Stat], local_scope: set[str]) -> list[Stat]:
    out = [_reconstruct_expr(s, local_scope) for s in stats]
    merged: list[Stat] = []
    i = 0
    while i < len(out):
        cur = out[i]
        if (
            isinstance(cur, LocalAssign)
            and not cur.exprs
            and len(cur.names) == 1
            and i + 1 < len(out)
            and isinstance(out[i + 1], Assign)
            and len(out[i + 1].targets) == 1
            and len(out[i + 1].exprs) == 1
            and isinstance(out[i + 1].targets[0], Name)
            and out[i + 1].targets[0].name == cur.names[0]
        ):
            merged.append(LocalAssign([cur.names[0]], [out[i + 1].exprs[0]]))
            i += 2
            continue
        merged.append(cur)
        i += 1
    return merged


def scalarize_spill_tables(stats: list[Stat]) -> list[Stat]:
    bad: set[str] = set()
    counts: dict[str, int] = {}
    stack: list[object] = [stats]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if isinstance(node, Index) and isinstance(node.obj, Name):
            if isinstance(node.key, Number) and node.key.text.isdigit():
                counts[node.obj.name] = counts.get(node.obj.name, 0) + 1
                stack.append(node.key)
                continue
            bad.add(node.obj.name)
            stack.append(node.key)
            continue
        if isinstance(node, Assign) and len(node.targets) == 1 and len(node.exprs) == 1 and isinstance(node.targets[0], Name) and isinstance(node.exprs[0], Table) and not node.exprs[0].fields:
            continue
        if isinstance(node, LocalAssign) and not node.exprs:
            continue
        if isinstance(node, LocalAssign) and len(node.names) == 1 and len(node.exprs) == 1 and isinstance(node.exprs[0], Table) and not node.exprs[0].fields:
            continue
        if isinstance(node, Name):
            bad.add(node.name)
            continue
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            for f in dataclasses.fields(node):
                stack.append(getattr(node, f.name))
    candidates = {name for name, cnt in counts.items() if cnt >= 2 and name not in bad}
    if not candidates:
        return stats
    slots: dict[str, set[str]] = {c: set() for c in candidates}

    def rewrite(node):
        if isinstance(node, list):
            out = []
            for item in node:
                if (
                    isinstance(item, Assign) and len(item.targets) == 1 and len(item.exprs) == 1
                    and isinstance(item.targets[0], Name) and item.targets[0].name in candidates
                    and isinstance(item.exprs[0], Table) and not item.exprs[0].fields
                ):
                    continue
                if (
                    isinstance(item, LocalAssign) and len(item.names) == 1 and len(item.exprs) == 1
                    and item.names[0] in candidates
                    and isinstance(item.exprs[0], Table) and not item.exprs[0].fields
                ):
                    continue
                out.append(rewrite(item))
            return out
        if isinstance(node, Index) and isinstance(node.obj, Name) and node.obj.name in candidates and isinstance(node.key, Number) and node.key.text.isdigit():
            sname = f"_{node.obj.name}_{node.key.text}"
            slots[node.obj.name].add(sname)
            return Name(sname)
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            return type(node)(**{f.name: rewrite(getattr(node, f.name)) for f in dataclasses.fields(node)})
        return node

    rebuilt = rewrite(stats)
    all_slots = sorted({s for ss in slots.values() for s in ss})
    if all_slots:
        rebuilt = [LocalAssign(all_slots, [])] + rebuilt
    return rebuilt


def clean_program(stats: list[Stat]) -> tuple[list[Stat], bool]:
    stats = scalarize_spill_tables(stats)
    result, found = _clean_program(stats)
    result = _restore_declarations(result, stats)
    locals_, _ = collect_scope(result, [])
    return _reconstruct_stats(result, locals_), found


def _clean_program(stats: list[Stat]) -> tuple[list[Stat], bool]:
    parts = _find_tamper(stats)
    if parts is None:
        return _strip_tail(_run_passes(stats)), False
    declarations, preamble, branch = parts
    result = _run_passes(declarations + branch)
    missing = _uninitialized(result)
    attempts = 0
    while missing and attempts < 6:
        attempts += 1
        kept = _slice(preamble, missing)
        result = _run_passes(declarations + kept + branch)
        again = _uninitialized(result)
        if again == missing:
            break
        missing = again
    return _strip_tail(result), True


def _strip_tail(current: list[Stat]) -> list[Stat]:
    while current and isinstance(current[-1], Return) and not current[-1].exprs:
        current = current[:-1]
    return current
