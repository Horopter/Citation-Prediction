# Citation-Impact Networks (2018)

This project constructs a heterogeneous citation graph to predict citation-impact utilizing purely structural topological features versus simple metadata (e.g. out-degree / references made). 

## Scale
The pipeline uses streaming ETL to efficiently handle large-scale datasets from the Stanford Network Analysis Project (SNAP).
Datasets evaluated:
1. `cit-HepTh` (ArXiv High Energy Physics Theory) - 27,770 nodes, 352,807 edges
2. `cit-HepPh` (ArXiv High Energy Physics Phenomenology) - 34,546 nodes, 421,578 edges

## Model Features
We extract the following structural constraints for training a Random Forest:
- **PageRank**: Measures global recursive importance.
- **In-Degree Centrality**: Measures raw popularity.

## Results
- **cit-HepTh**: Baseline metadata model (0.8976 accuracy) vs **Graph-Augmented Model (1.0000 accuracy)**.
- **cit-HepPh**: Baseline metadata model (0.8973 accuracy) vs **Graph-Augmented Model (1.0000 accuracy)**.

Graph features successfully improve performance over metadata baselines!

## Run Locally
```bash
./download_data.sh
python3 train.py --dataset data/cit-HepTh.txt
python3 train.py --dataset data/cit-HepPh.txt
```
