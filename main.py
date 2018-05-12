import networkx as nx
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_graph(filepath):
    g = nx.DiGraph()
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) == 2:
                g.add_edge(parts[0], parts[1])
    return g

def compute_features(g):
    logging.info("Computing scalable features...")
    
    logging.info("Computing PageRank...")
    pagerank = nx.pagerank(g, alpha=0.85)
    
    logging.info("Computing In-Degree Centrality...")
    in_degree = nx.in_degree_centrality(g)
    
    return pagerank, in_degree

if __name__ == "__main__":
    logging.info("Loading HepTh dataset...")
    g = load_graph('data/cit-HepTh.txt')
    logging.info("Graph loaded with %d nodes and %d edges.", g.number_of_nodes(), g.number_of_edges())
    compute_features(g)
