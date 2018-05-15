import pytest
import networkx as nx
from features import get_pagerank, extract_features

def test_pagerank_hubs():
    g = nx.DiGraph()
    # Star graph: node 1 points to 2, 3, 4
    # Note: PageRank measures importance by incoming links.
    g.add_edges_from([(1, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 5)])
    
    pr = get_pagerank(g)
    # Node 5 has many incoming links from nodes that have incoming links, so it should have high PR
    assert pr[5] > pr[1]

def test_extract_features():
    g = nx.DiGraph()
    g.add_edges_from([(1, 2), (1, 3), (2, 3)])
    
    pr = {1: 0.1, 2: 0.2, 3: 0.7}
    ind = {1: 0, 2: 1, 3: 2}
    
    X, y = extract_features(g, pr, ind)
    assert len(X) == 3
    assert len(y) == 3
    # Check shape: [pr, in_degree, out_degree]
    assert len(X[0]) == 3
