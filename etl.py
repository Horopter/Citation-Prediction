import networkx as nx

def stream_edges(filepath):
    """Memory-efficient generator to stream edges."""
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) == 2:
                yield parts[0], parts[1]

def build_graph(filepath):
    g = nx.DiGraph()
    for u, v in stream_edges(filepath):
        g.add_edge(u, v)
    return g
