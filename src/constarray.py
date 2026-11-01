from __future__ import annotations

import copy
import dataclasses

from .ast_nodes import Block, FunctionExpr, Index, LocalAssign, Name, Number, String, Table
from .fold import _parse_number
from .strings_layer import _walk


def find_constant_array(root) -> tuple[str, list] | None:
    for node in _walk(root):
        if not isinstance(node, LocalAssign) or len(node.names) != 1 or len(node.exprs) != 1:
            continue
        table = node.exprs[0]
        if not isinstance(table, Table) or not table.fields:
            continue
        if not all(f.key is None and isinstance(f.value, (String, Number)) for f in table.fields):
            continue
        if not any(isinstance(f.value, String) for f in table.fields):
            continue
        return node.names[0], [f.value for f in table.fields]
    return None


def _declares(node, name: str) -> bool:
    if isinstance(node, FunctionExpr):
        return name in node.params
    if isinstance(node, LocalAssign):
        return name in node.names
    return False


def _inline(node, name: str, items: list):
    if isinstance(node, list):
        return [_inline(item, name, items) for item in node]
    if not dataclasses.is_dataclass(node) or isinstance(node, type):
        return node
    if isinstance(node, FunctionExpr) and name in node.params:
        return node
    if isinstance(node, Block) and any(_declares(stat, name) for stat in node.stats):
        return node
    rebuilt = type(node)(**{f.name: _inline(getattr(node, f.name), name, items) for f in dataclasses.fields(node)})
    if isinstance(rebuilt, Index) and isinstance(rebuilt.obj, Name) and rebuilt.obj.name == name:
        key = rebuilt.key
        if isinstance(key, Number):
            value = _parse_number(key.text)
            if isinstance(value, (int, float)) and float(value).is_integer() and 1 <= int(value) <= len(items):
                return copy.deepcopy(items[int(value) - 1])
    return rebuilt


def inline_constant_array(stats, name: str, items: list, reserved: set[str] | None = None):
    if reserved and name in reserved:
        return stats
    return _inline(stats, name, items)
