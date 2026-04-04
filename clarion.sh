echo clarion, agentic ambiguity resolution method is running

python clarion.py --web_or_faiss faiss \
                      --sentence_transformer Qwen/Qwen3-Embedding-8B \
                      --tr_or_api api \
                      --model_id qwen/qwen3-235b-a22b-2507 \
                      --n_search 5 \
                      --faiss_index_path faiss/faiss.index \
                      --faiss_documents_path faiss/faiss_meta.json