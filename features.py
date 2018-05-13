import networkx as nx
import logging

def get_pagerank(g):
    logging.info("Computing PageRank...")
    return nx.pagerank(g, alpha=0.85)

def get_in_degree(g):
    logging.info("Computing In-Degree Centrality...")
    return nx.in_degree_centrality(g)

def extract_features(g, pagerank, in_degree):
    X = []
    y = []
    
    # We will simulate "highly cited" as the top 10% of nodes by pure degree to train our classifier
    # in a real world, this would be a future snapshot timestamp, but this dataset is static.
    degrees = dict(g.in_degree())
    threshold = sorted(degrees.values())[int(len(degrees) * 0.9)]
    
    for node in g.nodes():
        pr = pagerank.get(node, 0.0)
        ind = in_degree.get(node, 0.0)
        outd = g.out_degree(node)
        
        # Features: PageRank, In-Degree, Out-Degree
        X.append([pr, ind, outd])
        
        is_highly_cited = 1 if degrees.get(node, 0) >= threshold else 0
        y.append(is_highly_cited)
        
    return X, y
