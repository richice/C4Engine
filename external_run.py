import re
import numpy as np

import os
import json
import asyncio
import argparse

import httpx
from lightrag.utils import EmbeddingFunc
from raganything import RAGAnything, RAGAnythingConfig
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate

CHECK_PROMPT = PromptTemplate(
    input_variables=["user_query", "response"],
    template="""
Your name is John, a strict and highly experienced construction project engineer with 20 years of crane operation expertise.

Your task is to look through all the content step by step to reason about the relevance between the user's question and the model's answer. 
In other word, please determine if the answer contains all critical aspects of the user's question?
____
User Query:
"{user_query}"

Model answer to the user query:
{response}

____

    You should 
    1 repeat the identified feartures, 
    2 rank how much we mention the related feartures
    3 report the relevance with a strict criteria: disrelated, partially related, or related.
    4 if related, try to be very percise and avoid repetition;
    if disrelated or others, explain why (eg. which critical aspects are missed) - remember to underscore the critical aspects that are missed.
    
    You reponse should be included in a paragraph in a very precise way. 
    Do not add generalized or unprovided information. Try to be very very precise!
    No more than 4 sentences! Only give two sentences (result+a brief explanation), and follow the template:
__
Assume there are three key aspects identified: Crane Operations, Highway Construction Overpass, and Precast Concrete Beams.
We may have these results:[disrelated, few related, partially related, or all related] for each aspect.
Example1:
[Partially related content:] 
Crane Operations > Precast Concrete Beams | Highway Construction Overpass.
Notably, we miss or lack depth towards [Highway Construction Overpass] aspect because of lack of knowledge. 

Example2:
[All Related content:] 
Crane Operations > ighway Construction Overpass > Precast Concrete Beams.
We have successfully covered all critical aspects that you mentioned.
    """
)


def check_X_relevance(conclusion_markdown, llmaz4, query):
    relevance_check = (CHECK_PROMPT | llmaz4 | StrOutputParser()).invoke({
        "user_query": query,
        "response": conclusion_markdown,
    })
    return relevance_check


# Short natural-language prototype per modality; the router scores the query against these.
_MODALITY_PROTOTYPES = {
    "row": "individual crane accident case records: specific incidents, cases, and events",
    "colstat": "per-column statistical summaries: value counts, frequencies, and distributions across all cases",
}


def _cosine_matrix(query_vec, doc_matrix):
    """Row-wise cosine similarity between one query vector and a (n, d) doc matrix."""
    q = np.asarray(query_vec, dtype=float)
    M = np.asarray(doc_matrix, dtype=float)
    qn = np.linalg.norm(q) or 1.0
    Mn = np.linalg.norm(M, axis=1)
    Mn[Mn == 0] = 1.0
    return (M @ q) / (Mn * qn)


def _topk_from_modality(query_vec, chunk_texts, embed, k):
    """Embed a modality's chunks and return [(score, text), ...] for its top-k by cosine."""
    if not chunk_texts:
        return []
    doc_vecs = embed.embed_documents(chunk_texts)
    sims = _cosine_matrix(query_vec, doc_vecs)
    order = np.argsort(-sims)[:k]
    return [(float(sims[i]), chunk_texts[i]) for i in order]


def run_mmrag_style_arm(qid, X_df, query, embed_base, llm, llmaz4, top_k=6, row_only=False):
    """mmRAG-protocol reimplementation on the X corpus (see module docstring).

    embed_base : BAAI/bge-large-en-v1.5 (mmRAG's default retriever), = load_models_lite()'s embed_base.
    llm        : llama3.1 (llmlm) — same generator as naive-rag.
    llmaz4     : Azure gpt-4.1, for check_X_relevance only.

    Returns (answer, reference, content, relevance).
    """
    # Imported here (not at module top) to avoid a circular import: ablation_run imports this
    # module, and NAIVE_RAG_PROMPT/serialize_* live in ablation_run.
    from ablation_run import NAIVE_RAG_PROMPT, serialize_X_rows, serialize_X_columns

    query_vec = embed_base.embed_query(query)

    # --- Build the heterogeneous chunk pool (modalities) ---------------------------------
    row_chunks = [c[0] for c in serialize_X_rows(X_df)]
    modalities = {"row": row_chunks}

    used_modalities = ["row"]
    if not row_only:
        col_chunks_meta, err = serialize_X_columns(qid)
        if err:
            # q2/q6/q9/q10/q14: no column-stats JSON. Degrade to row-only rather than crash;
            # the caller/notebook records this. `mmrag-style` == `mmrag-style-rowonly` for these.
            print(f"[q{qid}/mmrag-style] modality B unavailable ({err}); using row modality only.")
        else:
            modalities["colstat"] = [c[0] for c in col_chunks_meta]
            used_modalities.append("colstat")

    # --- Semantic weighted router: route the query across modalities ---------------------
    # Score each modality's prototype so we can report where the query was routed (mmRAG's
    # router concept), then do weighted retrieval: top-k from each modality, keep global top-k.
    proto_texts = [_MODALITY_PROTOTYPES[m] for m in used_modalities]
    proto_sims = _cosine_matrix(query_vec, embed_base.embed_documents(proto_texts))
    routing = {m: round(float(s), 4) for m, s in zip(used_modalities, proto_sims)}

    pooled = []  # (score, text, modality)
    for m in used_modalities:
        for score, text in _topk_from_modality(query_vec, modalities[m], embed_base, top_k):
            pooled.append((score, text, m))
    pooled.sort(key=lambda t: -t[0])
    selected = pooled[:top_k]

    provenance = {m: sum(1 for _, _, mm in selected if mm == m) for m in used_modalities}
    print(f"[q{qid}/mmrag-style{'-rowonly' if row_only else ''}] "
          f"routing={routing}  selected top-{top_k} provenance={provenance}")

    context = "\n\n".join(text for _, text, _ in selected)

    # --- Generation (identical to naive-rag) ---------------------------------------------
    answer_ori = (NAIVE_RAG_PROMPT | llm | StrOutputParser()).invoke(
        {"query": query, "context": context}
    )
    answer = re.sub(r"<think>.*?</think>", "", answer_ori, flags=re.DOTALL).strip()
    relevance = check_X_relevance(answer, llmaz4, query)

    return answer, context, answer, relevance


# ============================================================================
# raganything_arm.py — the RAG-Anything (HKUDS) generator, appended below.
# Runnable standalone (see argparse in main); bundled here for the release.
# ============================================================================

# Same fine-tuned encoder as naive-dense (1024-dim). Hard-coded (not imported from core_utils)
# because this runs in a separate env without the langchain stack; a dim mismatch throws
# immediately in LightRAG. CPU keeps the GPU free for the Ollama generator.
EMB_PATH = ""
_embed = HuggingFaceEmbeddings(model_name=EMB_PATH, model_kwargs={"device": "cpu"})

# Azure (gpt-4.1) for the reliable-JSON graph-extraction path. Pinned from ragas_eval.py so
# this env reaches the same resource without a dotenv load.
AZURE_ENDPOINT = ""
AZURE_API_KEY = ""
AZURE_API_VERSION = "2024-09-01-preview"
AZURE_DEPLOYMENT = "gpt-4.1"


async def ollama_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    """Answer LLM (and, for -hybrid-lm, graph extraction). Mirrors load_models_lite():
    llama3.1, temperature 0, num_predict 1200. Direct /api/generate call (async)."""
    full = (system_prompt + "\n\n" if system_prompt else "") + prompt
    async with httpx.AsyncClient(timeout=600) as c:  # graph build can be slow
        r = await c.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.1",
                "prompt": full,
                "stream": False,
                "options": {"temperature": 0, "num_predict": 1200},
            },
        )
    r.raise_for_status()
    return r.json()["response"]


# LightRAG's Azure helper reads endpoint/key/api-version from the environment. 

async def azure_llm(prompt, system_prompt=None, history_messages=None, **kwargs): 
    from lightrag.llm.azure_openai import azure_openai_complete_if_cache
    return await azure_openai_complete_if_cache(
        AZURE_DEPLOYMENT,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        base_url=AZURE_ENDPOINT,
        api_key=AZURE_API_KEY,
    )


async def embed_func(texts):
    # HuggingFaceEmbeddings.embed_documents is sync; offload so we honor the async contract.
    # LightRAG's nano-vectordb expects an np.ndarray (it calls .size), NOT a plain list.
    vecs = await asyncio.to_thread(_embed.embed_documents, list(texts))
    return np.array(vecs, dtype=np.float32)


def _flatten_context(ctx):
    """only_need_context=True return shape varies by LightRAG version. Coerce to a
    non-empty string for RAGAS, flattening dicts/lists defensively."""
    if ctx is None:
        return ""
    if isinstance(ctx, str):
        return ctx
    if isinstance(ctx, dict):
        parts = [str(v) for v in ctx.values() if v]
        return "\n\n".join(parts)
    if isinstance(ctx, (list, tuple)):
        return "\n\n".join(str(x) for x in ctx if x)
    return str(ctx)


async def run(job, mode, graph_llm):
    qid = job["qid"]
    question = job["question"]
    chunks = job["chunks"]
    working_dir = job["working_dir"]
    os.makedirs(working_dir, exist_ok=True)

    # For hybrid, llm_model_func is ALSO used for entity/relation extraction during the graph
    # build — that is the graph-LLM knob. For naive there is no graph, so llama is used throughout.
    llm_model_func = azure_llm if (mode == "hybrid" and graph_llm == "azure") else ollama_llm

    cfg = RAGAnythingConfig(working_dir=working_dir, enable_table_processing=True)
    rag = RAGAnything(
        config=cfg,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(embedding_dim=1024, max_token_size=8192, func=embed_func),
    )

    # We feed PRE-PARSED content, so MinerU/Docling is never invoked. RAG-Anything still runs a
    # one-time parser-installation check inside insert_content_list; short-circuit it (the parser
    # is genuinely unused here) so we don't need to install the ~GB mineru[core] stack.
    rag._parser_installation_checked = True

    # Same serialized rows naive-rag uses, as text chunks (NOT a markdown table block — that
    # would change the representation and confound the vs-naive-rag comparison).
    content_list = [{"type": "text", "text": t, "page_idx": i} for i, t in enumerate(chunks)]
    await rag.insert_content_list(
        content_list=content_list, file_path=f"X_q{qid}", doc_id=f"X_q{qid}"
    )

    # aquery(query, mode=<str>, **kwargs) — extra QueryParam fields pass through kwargs.
    # vlm_enhanced=False: no vision model here, and the chunks are pure text.
    ctx = await rag.aquery(question, mode=mode, top_k=6, only_need_context=True, vlm_enhanced=False)
    ans = await rag.aquery(question, mode=mode, top_k=6, vlm_enhanced=False)

    return {"answer": (ans or "").strip(), "reference": _flatten_context(ctx)}


def main():
    ap = argparse.ArgumentParser(description="RAG-Anything generator arm (subprocess).")
    ap.add_argument("--job", required=True, help="Path to the job JSON.")
    ap.add_argument("--mode", default="naive", choices=["naive", "local", "global", "hybrid"])
    ap.add_argument("--graph-llm", default="llama", choices=["llama", "azure"],
                    help="Entity-extraction LLM for hybrid mode (azure=gpt-4.1, llama=llama3.1).")
    args = ap.parse_args()

    with open(args.job, "r", encoding="utf-8") as f:
        job = json.load(f)

    result = asyncio.run(run(job, args.mode, args.graph_llm))

    out = job.get("result_path") or (os.path.splitext(args.job)[0] + ".result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[q{job['qid']}/{job.get('tag')}] answer_chars={len(result['answer'])} "
          f"reference_chars={len(result['reference'])} -> {out}")


if __name__ == "__main__":
    main()
