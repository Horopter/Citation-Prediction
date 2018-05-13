import logging
import argparse
from etl import build_graph
from features import get_pagerank, get_in_degree

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run(dataset):
    logging.info("Loading dataset %s...", dataset)
    g = build_graph(dataset)
    logging.info("Graph loaded: %d nodes, %d edges.", g.number_of_nodes(), g.number_of_edges())
    
    pagerank = get_pagerank(g)
    in_degree = get_in_degree(g)
    
    return g, pagerank, in_degree

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="data/cit-HepTh.txt")
    args = parser.parse_args()
    
    run(args.dataset)
