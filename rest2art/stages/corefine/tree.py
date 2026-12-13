from __future__ import annotations

from collections import defaultdict

from rest2art.stages.corefine.config import VerificationConfig
from rest2art.utils.logging import get_logger

_log = get_logger(__name__)


def nested_to_flat(src: dict) -> list[dict]:
    tree: list[dict] = []
    counter = [0]

    def _walk(name: str, value, parent_id: int) -> int:
        node_id = counter[0]
        counter[0] += 1
        entry = {"id": node_id, "parent": parent_id, "name": name, "children": []}
        tree.append(entry)
        for child_name, child_value in _children(value):
            entry["children"].append(_walk(child_name, child_value, node_id))
        return node_id

    for name, value in src.items():
        _walk(name, value, -1)
        break                       # single root

    ordered = [{} for _ in tree]
    for node in tree:
        ordered[node["id"]] = node
    return ordered


def _children(value) -> list[tuple[str, object]]:
    if not value:
        return []
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict) and item:
                out += list(item.items())
        return out
    if isinstance(value, dict):
        out = []
        for name, sub in value.items():
            if isinstance(sub, list) and sub and all(isinstance(s, dict) for s in sub):
                out += [(name, instance) for instance in sub]   # one per instance
            else:
                out.append((name, sub))
        return out
    return []


def sanitize(tree: list[dict]) -> list[dict]:
    known = {n["id"] for n in tree}
    cleaned = []
    dangling = 0
    for node in tree:
        children = [c for c in node.get("children", []) if c in known]
        dangling += len(node.get("children", [])) - len(children)
        parent = node.get("parent", -1)
        cleaned.append({**node, "children": children,
                        "parent": parent if parent in known or parent == -1 else -1})
    if dangling:
        _log.warning("tree referenced %d child node(s) it does not define -- dropped", dangling)
    return cleaned


def depth_of(node: dict, by_id: dict[int, dict]) -> int:
    d, cur = 0, node
    while cur["parent"] != -1:
        cur = by_id[cur["parent"]]
        d += 1
    return d


def group_by_depth(tree: list[dict]) -> dict[int, dict[str, list[dict]]]:
    by_id = {n["id"]: n for n in tree}
    levels: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for node in tree:
        if node["name"] == "base":
            continue
        levels[depth_of(node, by_id)][node["name"]].append(node)
    return {d: dict(labels) for d, labels in sorted(levels.items())}


def union_trees(original: list[dict], revised: list[dict], cfg: VerificationConfig) -> list[dict]:
    """Merge a re-inferred tree into the original, conservatively.
    """
    orig = _depth1_subtrees(original)
    new = _depth1_subtrees(revised)

    dropped = set(new) - set(orig)
    if dropped:
        log_labels = ", ".join(sorted(dropped))
        _log.info("ignoring new labels from re-inference: %s", log_labels)

    chosen: list[list[dict]] = []
    for label in sorted(orig):
        o, r = orig[label], new.get(label, [])
        cap = int(len(o) * cfg.inflation_cap_slope) + cfg.inflation_cap_bias
        if len(r) > cap:
            _log.info("cap '%s': revised=%d over cap=%d -> keep original", label, len(r), cap)
            chosen.extend(o)
        else:
            chosen.extend(r if len(r) >= len(o) else o)
    return _rebuild(chosen)



def _depth1_subtrees(tree: list[dict]) -> dict[str, list[list[dict]]]:
    by_id = {n["id"]: n for n in tree}
    root = next((n for n in tree if n["parent"] == -1), None)
    if root is None:
        return {}
    groups: dict[str, list[list[dict]]] = defaultdict(list)
    for child_id in root.get("children", []):
        child = by_id[child_id]
        subtree, queue = [child], list(child.get("children", []))
        while queue:
            node = by_id[queue.pop(0)]
            subtree.append(node)
            queue.extend(node.get("children", []))
        groups[child["name"]].append(subtree)
    return dict(groups)


def _rebuild(subtrees: list[list[dict]]) -> list[dict]:
    merged = [{"id": 0, "parent": -1, "name": "base", "children": []}]
    next_id = 1
    for subtree in subtrees:
        old_to_new = {subtree[0]["id"]: next_id}
        merged[0]["children"].append(next_id)
        nodes = [{"id": next_id, "parent": 0, "name": subtree[0]["name"], "children": []}]
        next_id += 1
        for node in subtree[1:]:
            old_to_new[node["id"]] = next_id
            nodes.append({"id": next_id, "parent": old_to_new[node["parent"]],
                          "name": node["name"], "children": []})
            next_id += 1
        for node, new_node in zip(subtree, _match_ids(subtree, nodes, old_to_new)):
            new_node["children"] = [old_to_new[c] for c in node.get("children", [])
                                    if c in old_to_new]
        merged.extend(nodes)
    return merged


def _match_ids(subtree, nodes, old_to_new):
    by_new_id = {n["id"]: n for n in nodes}
    return [by_new_id[old_to_new[node["id"]]] for node in subtree]
