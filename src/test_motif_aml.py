import pandas as pd
from .aml_mining import detect_motifs_neo4j

df = pd.read_csv("output/demo_results/suspicious_nodes.csv")
suspicious_ids = df["id"].astype(str).tolist()

motifs = detect_motifs_neo4j(suspicious_ids, limit_nodes=300)

for name, data in motifs.items():
    data.to_csv(f"output/demo_results/motif_{name}.csv", index=False)
    print(f"Saved motif_{name}.csv ({len(data)} rows)")