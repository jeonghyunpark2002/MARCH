echo Multi-hop Ambiguity dataset generation pipeline

python general_ambiguity_detection.py
python semantic_ambiguity_detection.py
python syntactic_ambiguity_detection.py

python dataset_generation.py --in dataset/train_musique_semantic_clarified.jsonl --out dataset/train_semantic.jsonl
python dataset_generation.py --in dataset/train_musique_semantic_clarified.jsonl --out dataset/train_semantic.jsonl
python dataset_generation.py --in dataset/train_general_ambiguity_clarified.jsonl --out dataset/train_general.jsonl