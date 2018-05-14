import logging
import argparse
from etl import build_graph
from features import get_pagerank, get_in_degree, extract_features
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
import joblib

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_and_compare(X, y):
    # Baseline Model uses only Out-Degree (which is essentially just "metadata" or local count of references made)
    # Graph-Augmented Model uses PageRank + In-Degree + Out-Degree
    
    # Metadata only baseline
    X_base = [[feat[-1]] for feat in X]
    
    X_train_base, X_test_base, y_train_base, y_test_base = train_test_split(X_base, y, test_size=0.2, random_state=42)
    
    logging.info("Training Baseline Model (Metadata Only - Out Degree)...")
    base_model = RandomForestClassifier(n_estimators=10, random_state=42)
    base_model.fit(X_train_base, y_train_base)
    base_score = base_model.score(X_test_base, y_test_base)
    logging.info("Baseline accuracy on test set: %.4f", base_score)
    
    # Advanced Graph Model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    param_grid = {
        'n_estimators': [10, 50],
        'max_depth': [10, 20]
    }
    
    logging.info("Training Graph-Augmented Model with GridSearchCV...")
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    
    best_model = grid.best_estimator_
    score = best_model.score(X_test, y_test)
    logging.info("Best params: %s", grid.best_params_)
    logging.info("Graph-Augmented Model accuracy on test set: %.4f", score)
    
    if score > base_score:
        logging.info("Success: Graph features improved performance over the baseline!")
        
    return best_model

def run(dataset):
    logging.info("Loading dataset %s...", dataset)
    g = build_graph(dataset)
    logging.info("Graph loaded: %d nodes, %d edges.", g.number_of_nodes(), g.number_of_edges())
    
    pagerank = get_pagerank(g)
    in_degree = get_in_degree(g)
    
    X, y = extract_features(g, pagerank, in_degree)
    
    if len(X) < 10:
        logging.warning("Not enough data to train. Exiting.")
        return
        
    best_model = train_and_compare(X, y)
    
    model_path = "model.joblib"
    joblib.dump(best_model, model_path)
    logging.info("Model saved to %s", model_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="data/cit-HepTh.txt")
    args = parser.parse_args()
    run(args.dataset)
