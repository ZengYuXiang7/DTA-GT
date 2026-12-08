from functools import lru_cache
from graphlib import TopologicalSorter


@lru_cache(maxsize=8192)
def directed_depths(adjacency):
    # 相同拓扑的架构复用深度；拓扑顺序由边决定，与节点编号无关。
    num_nodes = len(adjacency)
    predecessors = {node: [] for node in range(num_nodes)}
    for source, row in enumerate(adjacency):
        for target, edge in enumerate(row):
            if edge:
                predecessors[target].append(source)
    order = tuple(TopologicalSorter(predecessors).static_order())

    # 沿拓扑序从输入传播最长路径，逆序从输出传播最长路径。
    forward = [0] * num_nodes
    reverse = [0] * num_nodes
    for target in order:
        for source in predecessors[target]:
            forward[target] = max(forward[target], forward[source] + 1)
    for target in reversed(order):
        for source in predecessors[target]:
            reverse[source] = max(reverse[source], reverse[target] + 1)
    return tuple(forward), tuple(reverse)
