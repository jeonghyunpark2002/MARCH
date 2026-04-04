CONFIG = {
    "OPENROUTER_KEY" : "",
    "OPENROUTER_URL" : "https://openrouter.ai/api/v1/chat/completions",
    "WIKI_ENDPOINT" : "https://en.wikipedia.org/w/api.php",
    "TOP_K" : 50,   # top‑k snippets for initial search
    "MAX_RELAX_CAND" : 4,    # max constraints to drop
    "REQUEST_SLEEP" : 0.3,  # base sleep between wiki calls (sec)
    "MAX_SRLIMIT" : 20,   # Wikipedia anon limit → keep ≤20
    "MAX_RETRY" : 4,    # 429 back‑off attempts
    "RELEVANCE_THRESHOLD" : 0.45,  # relevance threshold for sentence filtering
    "PASSAGE_LENGTH" : 5,  # number of sentences to include in passage
    "SUBQUERY_MAX" : 6
}