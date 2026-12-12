"""Report observed direction separately from possible paths and legitimate feedback."""

import re
from collections import Counter

import networkx as nx


def analyze(nodes, edges, junctions):
    directed = nx.MultiDiGraph()
    possible = nx.MultiDiGraph()
    directed.add_nodes_from(n["id"] for n in nodes)
    possible.add_nodes_from(directed.nodes)
    inspect, unknown, attached = [], [], set()
    for e in edges:
        a, b = e["start"], e["end"]
        u, v = a["node"], b["node"]
        attached.update(n for n in (u, v) if n)
        for end in (a, b):
            if end["status"] not in ("matched", "junction") or end.get("relative_gap_outlier"):
                inspect.append(
                    dict(
                        path=e["id"],
                        xy=end["xy"],
                        reason=("relative_gap" if end.get("relative_gap_outlier") else end["status"]),
                    )
                )
        if not u or not v:
            continue
        if e["direction"] == "unknown":
            unknown.append(e["id"])
        else:
            directed.add_edge(u, v, path=e["id"])
            if e["direction"] == "both":
                directed.add_edge(v, u, path=e["id"])
        possible.add_edge(u, v, path=e["id"])
        if e["direction"] != "forward":
            possible.add_edge(v, u, path=e["id"])

    def labels(pattern):
        return [n["id"] for n in nodes if re.fullmatch(pattern, n["text"].strip(), re.I)]

    inputs = labels(r"input(?:s)?|start|输入|开始")
    outputs = labels(r"output(?:s)?|end|输出|结束")
    routes = []
    for u in inputs[:8]:
        for v in outputs[:8]:
            if nx.has_path(directed, u, v):
                status = "observed"
            elif nx.has_path(possible, u, v):
                status = "direction_unverified"
            elif nx.has_path(directed, v, u):
                status = "reverse_only_observed"
            else:
                status = "not_observed"
            routes.append(dict(source=u, target=v, status=status))
    forks = []
    for j in junctions:
        if j["kind"] not in ("branch_or_merge", "marked_join"):
            continue
        n = j["id"]
        incoming = directed.in_degree(n) if n in directed else 0
        outgoing = directed.out_degree(n) if n in directed else 0
        forks.append(
            dict(
                id=n,
                incoming=incoming,
                outgoing=outgoing,
                kind="split" if outgoing > 1 else "merge" if incoming > 1 else "unresolved",
            )
        )
    for n in nodes:
        key = n["id"]
        incoming, outgoing = directed.in_degree(key), directed.out_degree(key)
        if max(incoming, outgoing) > 1:
            kind = "split_and_merge" if min(incoming, outgoing) > 1 else "split" if outgoing > 1 else "merge"
            forks.append(dict(id=key, incoming=incoming, outgoing=outgoing, kind=kind))
    cycles = [
        sorted(s)
        for s in nx.strongly_connected_components(directed)
        if len(s) > 1 or directed.has_edge(next(iter(s)), next(iter(s)))
    ]
    counts = Counter((u, v) for u, v in directed.edges())
    return dict(
        links=[dict(source=u, target=v, path=d["path"]) for u, v, d in directed.edges(data=True)],
        isolated=sorted(n["id"] for n in nodes if n["id"] not in attached),
        review=inspect,
        undirected=unknown,
        input_output=routes,
        forks=forks,
        cyclic_components=cycles,
        parallel=[[u, v, n] for (u, v), n in counts.items() if n > 1],
    )
