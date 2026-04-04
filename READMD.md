## Multi-Hop_Amiguity

Download Musique Dataset
```python
bash donwload/download.sh
```

Dataset Construction Pipeline
```python
bash dataset_construction.sh
```

Build FAISS index 
```python
python run_rag.py build-index \
  --data dataset/MARCH.jsonl \
  --index faiss/faiss.index \
  --meta faiss/faiss_meta.json \
  --embed_model Qwen/Qwen3-Embedding-8B
```

CLARION
```python
bash clarion.sh
```

