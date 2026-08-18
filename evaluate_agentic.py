#!/usr/bin/env python3
"""Evaluate BM25, Dense, Hybrid RRF and Agentic RAG for RAG_muon_collider."""

import os, re, json, math, time, pickle, random, argparse
from pathlib import Path
import faiss, numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(os.getenv("RAG_BASE_DIR", "/eos/home-r/rjiang/RAG_muon_collider"))
load_dotenv(dotenv_path=BASE_DIR / ".env")
INDEX_DIR = BASE_DIR / "data" / "index"
EVAL_DIR = BASE_DIR / "data" / "eval"
FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"
BUILD_REPORT_PATH = INDEX_DIR / "build_report.json"
DEFAULT_QUERY_PATH = EVAL_DIR / "queries_eval_v4_template.json"
DEFAULT_RESULT_PATH = EVAL_DIR / "eval_results_agentic.json"
LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)
SEARCH_TOP_K, FINAL_TOP_K, RRF_K, BOOTSTRAP_N, RANDOM_SEED = 50, 10, 60, 2000, 42
os.environ["HF_HOME"] = str(BASE_DIR / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(BASE_DIR / "hf_cache" / "hub")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(BASE_DIR / "hf_cache" / "sentence_transformers")
CLIENT = None
EMBED_MODEL = None

class Retrieved:
    def __init__(self, chunk_id, source, title, text, score, channel):
        self.chunk_id, self.source, self.title, self.text, self.score, self.channel = int(chunk_id), source, title, text, float(score), channel

def load_json(p):
    with open(p, "r", encoding="utf-8") as f: return json.load(f)
def save_json(o,p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p,"w",encoding="utf-8") as f: json.dump(o,f,ensure_ascii=False,indent=2)
def tokenize(t): return re.findall(r"[a-zA-Z0-9_+\-\.]+", t.lower())
def get_client():
    global CLIENT
    if CLIENT is None and OPENROUTER_API_KEY: CLIENT = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
    return CLIENT
def call_chat(model, messages, temperature=0.0, max_retries=5):
    client = get_client()
    if client is None: raise RuntimeError("OPENROUTER_API_KEY missing")
    last=None
    for i in range(max_retries):
        try: return client.chat.completions.create(model=model, messages=messages, temperature=temperature)
        except Exception as e:
            last=e; wait=min(30,2**i); print(f"[WARN] LLM call failed: {e}. Retrying in {wait}s..."); time.sleep(wait)
    raise RuntimeError(f"LLM failed after retries: {last}")
def get_model():
    global EMBED_MODEL
    if EMBED_MODEL is None:
        print(f"Loading local embedding model: {LOCAL_EMBED_MODEL}")
        EMBED_MODEL = SentenceTransformer(LOCAL_EMBED_MODEL)
    return EMBED_MODEL
def embed(q): return get_model().encode([q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")

def load_artifacts():
    index = faiss.read_index(str(FAISS_INDEX_PATH)); chunks = load_json(CHUNKS_PATH)
    with open(BM25_PATH,"rb") as f: bm25 = pickle.load(f)["bm25"]
    report = load_json(BUILD_REPORT_PATH) if BUILD_REPORT_PATH.exists() else {}
    if index.ntotal != len(chunks): raise RuntimeError(f"FAISS vectors={index.ntotal}, chunks={len(chunks)}")
    if report.get("local_embed_model") and report["local_embed_model"] != LOCAL_EMBED_MODEL:
        raise RuntimeError(f"Embedding mismatch: build={report['local_embed_model']}, eval={LOCAL_EMBED_MODEL}")
    return index, chunks, bm25, report

def get_relevance(item):
    if isinstance(item.get("relevance"), dict): return {int(k):int(v) for k,v in item["relevance"].items() if int(v)>0}
    return {int(x):3 for x in item.get("relevant_chunk_ids", [])}
def is_unanswerable(item): return item.get("query_type")=="unanswerable" or item.get("unanswerable") is True or len(get_relevance(item))==0
def flatten(qd):
    rows=[]
    for s,qs in qd.items():
        for item in qs:
            x=dict(item); x["_set_name"]=s; rows.append(x)
    return rows

def validate_benchmark(qd, valid):
    out={"sets":{},"warnings":[]}
    for s,qs in qd.items():
        invalid=[]; missing=[]; nun=0
        for i,item in enumerate(qs):
            bad=[cid for cid in get_relevance(item) if cid not in valid]
            if bad: invalid.append({"index":i,"bad_chunk_ids":bad})
            if is_unanswerable(item): nun+=1
            elif not (item.get("ground_truth_answer") or item.get("answer")): missing.append(i)
        out["sets"][s]={"n_queries":len(qs),"n_answerable":len(qs)-nun,"n_unanswerable":nun,"n_invalid_gold":len(invalid),"n_missing_truth":len(missing),"invalid_examples":invalid[:5],"missing_truth_examples":missing[:5]}
        if invalid: out["warnings"].append(f"{s}: invalid gold IDs")
        if missing: out["warnings"].append(f"{s}: missing truth answers")
    return out

def leakage(qd, chunk_by_id):
    out={}
    for s,qs in qd.items():
        vals=[]; ex=[]
        for item in qs:
            rel=get_relevance(item)
            if not rel: continue
            qtok=set(tokenize(item["query"])); best=0.0
            if not qtok: continue
            for cid in rel:
                if cid in chunk_by_id: best=max(best, len(qtok & set(tokenize(chunk_by_id[cid]["text"]))) / len(qtok))
            vals.append(best)
            if best>0.8: ex.append({"query":item["query"],"overlap":best})
        out[s]={"mean_max_query_token_overlap":float(np.mean(vals)) if vals else None,"median_max_query_token_overlap":float(np.median(vals)) if vals else None,"high_overlap_examples":ex[:10]}
    return out

class DenseRetriever:
    def __init__(self,index,chunks): self.index,self.chunks=index,chunks
    def search(self,q,top_k=SEARCH_TOP_K):
        scores,idxs=self.index.search(embed(q), top_k); out=[]
        for s,idx in zip(scores[0],idxs[0]):
            if 0 <= idx < len(self.chunks):
                r=self.chunks[int(idx)]; out.append(Retrieved(r["chunk_id"],r["source"],r.get("title",""),r["text"],s,"dense"))
        return out
class BM25Retriever:
    def __init__(self,bm25,chunks): self.bm25,self.chunks=bm25,chunks
    def search(self,q,top_k=SEARCH_TOP_K):
        scores=self.bm25.get_scores(tokenize(q)); idxs=np.argsort(scores)[::-1][:top_k]; out=[]
        for idx in idxs:
            r=self.chunks[int(idx)]; out.append(Retrieved(r["chunk_id"],r["source"],r.get("title",""),r["text"],scores[idx],"bm25"))
        return out
class HybridRetriever:
    def __init__(self,dense,bm25,dense_weight=0.9,bm25_weight=0.1): self.dense,self.bm25,self.dw,self.bw=dense,bm25,dense_weight,bm25_weight
    def search(self,q,top_k=FINAL_TOP_K,search_top_k=SEARCH_TOP_K):
        merged={}
        def add(res,ch,w):
            for rank,item in enumerate(res,1):
                row=merged.setdefault(item.chunk_id,{"score":0.0,"item":item,"channels":set()})
                row["score"] += w/(RRF_K+rank); row["channels"].add(ch)
        add(self.dense.search(q,search_top_k),"dense",self.dw); add(self.bm25.search(q,search_top_k),"bm25",self.bw)
        out=[]
        for row in sorted(merged.values(), key=lambda x:x["score"], reverse=True)[:top_k]:
            i=row["item"]; out.append(Retrieved(i.chunk_id,i.source,i.title,i.text,row["score"],"+".join(sorted(row["channels"]))))
        return out
class RandomRetriever:
    def __init__(self,chunks): self.chunks=chunks; self.rng=random.Random(RANDOM_SEED)
    def search(self,q,top_k=FINAL_TOP_K):
        out=[]
        for idx in self.rng.sample(range(len(self.chunks)), min(top_k,len(self.chunks))):
            r=self.chunks[idx]; out.append(Retrieved(r["chunk_id"],r["source"],r.get("title",""),r["text"],0.0,"random"))
        return out

DOMAIN={"higgs":["higgs","scalar","s-channel","coupling"],"multiboson":["multiboson","multi-boson","triboson","tri-boson","diboson","zzz","www","wwz","multi-z"],"vbs":["vbs","vector boson scattering","vector-boson scattering","vector boson fusion","vbf"],"aqgc":["aqgc","anomalous quartic","quartic gauge","atgc","triple gauge"],"detector":["detector","bib","beam-induced","background","timing","granularity","mdi","shielding","nozzle","calorimetry","tracking"],"machine":["power","luminosity","compact","sustainable","energy frontier","machine","accelerator"]}
def tags(q):
    l=q.lower(); t=[k for k,ws in DOMAIN.items() if any(w in l for w in ws)]
    return t or ["general"]
def qtype(q,t):
    l=q.lower()
    if any(w in l for w in ["why","how","explain","connect","compare","affect","influence","complement"]): return "reasoning" if len(t)>=2 or any(w in l for w in ["connect","together","affect","influence"]) else "broad_synthesis"
    if any(w in l for w in ["what","which","exact","specific","cross section"]): return "precise_fact"
    return "broad_synthesis"
def subqueries(q,t,qt):
    out=[q]
    if "multiboson" in t: out += ["multi-boson production at a muon collider","ZZZ WWW WWZ triboson muon collider","multi-Z boson anomalous gauge couplings muon collider"]
    if "vbs" in t: out += ["vector boson scattering at a muon collider","vector boson fusion high energy muon collider","VBS anomalous quartic gauge couplings muon collider"]
    if "aqgc" in t: out += ["anomalous quartic gauge couplings muon collider","aQGC dimension-8 operators muon collider"]
    if "higgs" in t: out += ["Higgs precision measurements at a muon collider","s-channel Higgs production muon collider"]
    if "detector" in t: out += ["beam-induced background muon collider detector","timing cuts asynchronous background muon collider","MDI shielding nozzles muon collider"]
    if "machine" in t: out += ["muon collider power per luminosity","compact footprint sustainability muon collider"]
    if qt=="reasoning": out += [q+" physics motivation", q+" detector limitation"]
    seen=set(); final=[]
    for x in out:
        if x.lower() not in seen: seen.add(x.lower()); final.append(x)
    return final[:10]
def plan(q):
    t=tags(q); qt=qtype(q,t); dw,bw,stk,ftk=0.9,0.1,60,14
    if qt=="precise_fact": dw,bw,stk,ftk=0.65,0.35,40,8
    elif qt=="broad_synthesis": dw,bw,stk,ftk=0.85,0.15,50,12
    if any(x in t for x in ["multiboson","vbs","aqgc","detector"]): bw=max(bw,0.2); dw=1-bw
    return {"query_type":qt,"domain_tags":t,"subqueries":subqueries(q,t,qt),"dense_weight":dw,"bm25_weight":bw,"search_top_k":stk,"final_top_k":ftk}
class AgenticRetriever:
    def __init__(self,dense,bm25): self.dense,self.bm25=dense,bm25
    def search(self,q,top_k=FINAL_TOP_K):
        p=plan(q); merged={}
        for sq in p["subqueries"]:
            h=HybridRetriever(self.dense,self.bm25,p["dense_weight"],p["bm25_weight"])
            for rank,item in enumerate(h.search(sq,p["final_top_k"],p["search_top_k"]),1):
                row=merged.setdefault(item.chunk_id,{"score":0.0,"item":item,"n":0,"channels":set()})
                row["score"]+=1/(RRF_K+rank); row["n"]+=1
                for c in item.channel.split("+"): row["channels"].add(c)
        out=[]
        for row in sorted(merged.values(), key=lambda x:(x["score"],x["n"]), reverse=True)[:top_k]:
            i=row["item"]; out.append(Retrieved(i.chunk_id,i.source,i.title,i.text,row["score"],"agentic:"+"+".join(sorted(row["channels"]))))
        return out
class OracleRetriever:
    def __init__(self,chunk_by_id): self.chunk_by_id=chunk_by_id
    def search_with_gold(self,item,top_k=FINAL_TOP_K):
        out=[]
        for cid,g in sorted(get_relevance(item).items(), key=lambda x:x[1], reverse=True)[:top_k]:
            if cid in self.chunk_by_id:
                r=self.chunk_by_id[cid]; out.append(Retrieved(r["chunk_id"],r["source"],r.get("title",""),r["text"],g,"oracle"))
        return out

def precision(ret,rel,k): return sum(x in rel for x in ret[:k])/k
def recall(ret,rel,k): return sum(x in rel for x in ret[:k])/len(rel) if rel else 0.0
def hit(ret,rel,k): return 1.0 if any(x in rel for x in ret[:k]) else 0.0
def rr(ret,rel):
    for i,x in enumerate(ret,1):
        if x in rel: return 1/i
    return 0.0
def ap(ret,rel,k):
    if not rel: return 0.0
    hits=0; score=0.0
    for i,x in enumerate(ret[:k],1):
        if x in rel: hits+=1; score+=hits/i
    return score/min(len(rel),k)
def ndcg(ret,rel,k):
    if not rel: return 0.0
    dcg=sum(1/math.log2(i+1) for i,x in enumerate(ret[:k],1) if x in rel)
    idcg=sum(1/math.log2(i+1) for i in range(1,min(len(rel),k)+1))
    return dcg/idcg if idcg else 0.0
def gndcg(ret,relevance,k):
    if not relevance: return 0.0
    dcg=0.0
    for i,x in enumerate(ret[:k],1):
        g=relevance.get(x,0); dcg += ((2**g)-1)/math.log2(i+1) if g>0 else 0.0
    ideal=sorted(relevance.values(), reverse=True)[:k]
    idcg=sum(((2**g)-1)/math.log2(i+1) for i,g in enumerate(ideal,1))
    return dcg/idcg if idcg else 0.0
def metrics(retrieved,relevance):
    rel={cid for cid,g in relevance.items() if g>0}; out={}
    for k in [1,3,5,10]:
        out[f"P@{k}"]=precision(retrieved,rel,k); out[f"R@{k}"]=recall(retrieved,rel,k); out[f"Hit@{k}"]=hit(retrieved,rel,k); out[f"MAP@{k}"]=ap(retrieved,rel,k); out[f"NDCG@{k}"]=ndcg(retrieved,rel,k); out[f"gNDCG@{k}"]=gndcg(retrieved,relevance,k)
    out["MRR"]=rr(retrieved,rel); return out
def avg(rows): return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
def boot(rows):
    if not rows: return {}
    rng=np.random.default_rng(RANDOM_SEED); out={}; n=len(rows)
    for k in rows[0]:
        vals=np.array([r[k] for r in rows],float); means=[np.mean(rng.choice(vals,size=n,replace=True)) for _ in range(BOOTSTRAP_N)]
        out[k]={"mean":float(np.mean(vals)),"ci95_low":float(np.percentile(means,2.5)),"ci95_high":float(np.percentile(means,97.5))}
    return out
def source_rel(item,chunk_by_id):
    out={}
    for cid,g in get_relevance(item).items():
        if cid in chunk_by_id:
            src=chunk_by_id[cid]["source"]; out[src]=max(out.get(src,0),g)
    return out
def dedup_sources(res):
    out=[]; seen=set()
    for r in res:
        if r.source not in seen: out.append(r.source); seen.add(r.source)
    return out
def eval_retriever(name,ret,items,chunk_by_id):
    cr=[]; sr=[]; dbg=[]
    for item in items:
        res=ret.search(item["query"], FINAL_TOP_K)
        cm=metrics([r.chunk_id for r in res], get_relevance(item)); sm=metrics(dedup_sources(res), source_rel(item,chunk_by_id))
        cr.append(cm); sr.append(sm)
        dbg.append({"query":item["query"],"set":item.get("_set_name"),"query_type":item.get("query_type"),"difficulty":item.get("difficulty"),"system":name,"gold_relevance":get_relevance(item),"retrieved":[{"rank":i+1,"chunk_id":r.chunk_id,"source":r.source,"title":r.title,"score":r.score,"channel":r.channel,"preview":r.text[:300].replace("\n"," ")} for i,r in enumerate(res)],"chunk_metrics":cm,"source_metrics":sm})
    return {"chunk_level":{"mean":avg(cr),"bootstrap_ci95":boot(cr)},"source_level":{"mean":avg(sr),"bootstrap_ci95":boot(sr)}}, dbg
def summarise_by(debug,key):
    groups={}
    for r in debug:
        g=r.get(key,"unspecified"); groups.setdefault(g,{"chunk":[],"source":[]}); groups[g]["chunk"].append(r["chunk_metrics"]); groups[g]["source"].append(r["source_metrics"])
    return {g:{"n":len(v["chunk"]),"chunk_level_mean":avg(v["chunk"]),"source_level_mean":avg(v["source"])} for g,v in groups.items()}
def paired(a,b):
    a=np.array(a); b=np.array(b)
    if len(a)==0 or len(a)!=len(b): return float("nan")
    diff=a-b; obs=abs(np.mean(diff)); rng=np.random.default_rng(RANDOM_SEED); count=0
    for _ in range(10000):
        if abs(np.mean(diff*rng.choice([-1,1],size=len(diff)))) >= obs: count+=1
    return float((count+1)/10001)
def comparison(debug_by_system, metric="gNDCG@5"):
    systems=list(debug_by_system); out={"metric":metric,"paired_randomisation_p_values":{}}
    for i in range(len(systems)):
        for j in range(i+1,len(systems)):
            a,b=systems[i],systems[j]
            out["paired_randomisation_p_values"][f"{a}_vs_{b}"]=paired([x["chunk_metrics"][metric] for x in debug_by_system[a]],[x["chunk_metrics"][metric] for x in debug_by_system[b]])
    return out

def build_context(res,max_chunks=6,max_chars=2500):
    return "\n"+("\n"+"="*80+"\n").join([f"[Context {i}]\nChunk ID: {r.chunk_id}\nTitle: {r.title}\nSource: {r.source}\nChannel: {r.channel}\nText:\n{r.text[:max_chars]}\n" for i,r in enumerate(res[:max_chunks],1)])
def answer_context(q,res):
    response=call_chat(CHAT_MODEL,[{"role":"system","content":"You are a careful HEP RAG assistant. Answer only using the context. If insufficient, say so."},{"role":"user","content":f"Question:\n{q}\n\nContext:\n{build_context(res)}\n\nGive a concise grounded answer."}],0.0)
    return response.choices[0].message.content.strip()
def token_f1(pred,truth):
    p=tokenize(pred); t=tokenize(truth)
    if not p or not t: return 0.0
    pc={}; tc={}
    for x in p: pc[x]=pc.get(x,0)+1
    for x in t: tc[x]=tc.get(x,0)+1
    common=sum(min(pc.get(x,0),tc.get(x,0)) for x in pc)
    if common==0: return 0.0
    pr=common/len(p); rc=common/len(t); return 2*pr*rc/(pr+rc)
def safe_json(raw):
    raw=raw.strip(); candidates=[raw, re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)]
    s=raw.find("{"); e=raw.rfind("}")
    if s!=-1 and e!=-1: candidates.append(raw[s:e+1])
    for c in candidates:
        try: return json.loads(c)
        except Exception: pass
    return {"grade":"ParseError","key_point_coverage":0.0,"hallucination":True,"unsupported_claims":["Could not parse judge output"],"missing_key_points":[],"abstained_correctly":False,"justification":raw}
def judge(item,ans,res):
    truth=item.get("ground_truth_answer", item.get("answer", "")); kp=item.get("key_points", item.get("answer_points", item.get("reference_points", [])))
    prompt=f'''Query:\n{item["query"]}\n\nGenerated answer:\n{ans}\n\nGround truth answer:\n{truth}\n\nRequired key points:\n{json.dumps(kp,ensure_ascii=False,indent=2)}\n\nForbidden / unsupported content:\n{json.dumps(item.get("must_not_include", []),ensure_ascii=False,indent=2)}\n\nIs query unanswerable?\n{is_unanswerable(item)}\n\nRetrieved context:\n{build_context(res)}\n\nReturn exactly JSON: grade, key_point_coverage, hallucination, unsupported_claims, missing_key_points, abstained_correctly, justification.'''
    response=call_chat(JUDGE_MODEL,[{"role":"system","content":"You are an expert evaluator for HEP RAG answers. Return JSON only."},{"role":"user","content":prompt}],0.0)
    return safe_json(response.choices[0].message.content.strip())
def grade_score(g): return {"Poor":0.0,"Below Average":1/3,"Satisfactory":2/3,"Good":1.0,"ParseError":0.0}.get(g,0.0)
def qa_summary(rows):
    if not rows: return {}
    grades=[r["judge"].get("grade","ParseError") for r in rows]
    un=[r for r in rows if r["is_unanswerable"]]
    return {"Good_rate":float(np.mean([g=="Good" for g in grades])),"Satisfactory_or_Good_rate":float(np.mean([g in {"Satisfactory","Good"} for g in grades])),"Mean_grade_score":float(np.mean([grade_score(g) for g in grades])),"Mean_answer_token_F1":float(np.mean([r["answer_f1"] for r in rows])),"Mean_key_point_coverage":float(np.mean([float(r["judge"].get("key_point_coverage",0) or 0) for r in rows])),"Hallucination_rate":float(np.mean([bool(r["judge"].get("hallucination",True)) for r in rows])),"Correct_abstention_rate":float(np.mean([bool(r["judge"].get("abstained_correctly",False)) for r in un])) if un else None,"ParseError_rate":float(np.mean([g=="ParseError" for g in grades]))}
def eval_qa(name,ret,items,oracle=None):
    rows=[]
    for item in items:
        res=oracle.search_with_gold(item,FINAL_TOP_K) if name=="Oracle" else ret.search(item["query"],FINAL_TOP_K)
        ans=answer_context(item["query"],res); j=judge(item,ans,res); truth=item.get("ground_truth_answer",item.get("answer",""))
        rows.append({"query":item["query"],"set":item.get("_set_name"),"query_type":item.get("query_type"),"difficulty":item.get("difficulty"),"system":name,"is_unanswerable":is_unanswerable(item),"retrieved_chunk_ids":[r.chunk_id for r in res],"generated_answer":ans,"ground_truth_answer":truth,"answer_f1":token_f1(ans,truth),"judge":j})
    return {"scalar_metrics":qa_summary(rows),"examples":rows}
def sweep(dense,bm25,agentic,items,chunk_by_id):
    out={}
    for dw in [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]:
        bw=1-dw; name=f"Hybrid_RRF_D{dw:.1f}_B{bw:.1f}"; summary,_=eval_retriever(name,HybridRetriever(dense,bm25,dw,bw),items,chunk_by_id)
        out[name]={"dense_weight":dw,"bm25_weight":bw,"chunk_gNDCG@5":summary["chunk_level"]["mean"].get("gNDCG@5"),"chunk_Hit@5":summary["chunk_level"]["mean"].get("Hit@5"),"chunk_MRR":summary["chunk_level"]["mean"].get("MRR"),"source_gNDCG@5":summary["source_level"]["mean"].get("gNDCG@5")}
    summary,_=eval_retriever("Agentic",agentic,items,chunk_by_id)
    out["Agentic_policy"]={"dense_weight":None,"bm25_weight":None,"chunk_gNDCG@5":summary["chunk_level"]["mean"].get("gNDCG@5"),"chunk_Hit@5":summary["chunk_level"]["mean"].get("Hit@5"),"chunk_MRR":summary["chunk_level"]["mean"].get("MRR"),"source_gNDCG@5":summary["source_level"]["mean"].get("gNDCG@5")}
    weighted={k:v for k,v in out.items() if v["dense_weight"] is not None}; best=max(weighted.items(), key=lambda kv:(kv[1]["chunk_gNDCG@5"],kv[1]["chunk_Hit@5"]))
    return {"results":out,"best_weighted_rrf":{"name":best[0],**best[1]}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--query_file",default=str(DEFAULT_QUERY_PATH)); ap.add_argument("--output",default=str(DEFAULT_RESULT_PATH)); ap.add_argument("--dense_weight",type=float,default=0.9); ap.add_argument("--bm25_weight",type=float,default=0.1); ap.add_argument("--sweep_weights",action="store_true"); ap.add_argument("--judge_answers",action="store_true"); ap.add_argument("--qa_systems",default="agentic,oracle")
    args=ap.parse_args(); random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    index,chunks,bm25_obj,report=load_artifacts(); qd=load_json(Path(args.query_file)); chunk_by_id={int(x["chunk_id"]):x for x in chunks}; all_items=flatten(qd); answerable=[x for x in all_items if not is_unanswerable(x)]
    dense=DenseRetriever(index,chunks); bm25=BM25Retriever(bm25_obj,chunks); hybrid=HybridRetriever(dense,bm25,args.dense_weight,args.bm25_weight); agentic=AgenticRetriever(dense,bm25); oracle=OracleRetriever(chunk_by_id)
    retrievers={"Random":RandomRetriever(chunks),"BM25":bm25,"Dense":dense,f"Hybrid_RRF_D{args.dense_weight:.2f}_B{args.bm25_weight:.2f}":hybrid,"Agentic_RAG":agentic}
    results={"metadata":{"base_dir":str(BASE_DIR),"query_file":str(args.query_file),"output":str(args.output),"n_chunks":len(chunks),"faiss_vectors":int(index.ntotal),"faiss_dimension":int(index.d),"embed_model_build":report.get("local_embed_model"),"embed_model_eval":LOCAL_EMBED_MODEL,"search_top_k":SEARCH_TOP_K,"final_top_k":FINAL_TOP_K,"hybrid_dense_weight":args.dense_weight,"hybrid_bm25_weight":args.bm25_weight,"note":"Retrieval metrics exclude unanswerable queries. QA handles unanswerable queries."},"benchmark_validation":validate_benchmark(qd,set(chunk_by_id)),"leakage_diagnostics":leakage(qd,chunk_by_id),"retrieval":{}}
    debug_by={}
    for name,ret in retrievers.items():
        print(f"Evaluating retrieval: {name}"); summary,debug=eval_retriever(name,ret,answerable,chunk_by_id); debug_by[name]=debug; results["retrieval"][name]={**summary,"by_set":summarise_by(debug,"set"),"by_query_type":summarise_by(debug,"query_type"),"by_difficulty":summarise_by(debug,"difficulty"),"debug_examples":debug}
    results["retrieval"]["system_comparison"]=comparison(debug_by,"gNDCG@5")
    if args.sweep_weights:
        print("Sweeping weighted RRF..."); results["weighted_rrf_sweep"]=sweep(dense,bm25,agentic,answerable,chunk_by_id)
    if args.judge_answers:
        qs={x.strip().lower() for x in args.qa_systems.split(",") if x.strip()}; results["qa_evaluation"]={}
        if "hybrid" in qs:
            name=f"Hybrid_RRF_D{args.dense_weight:.2f}_B{args.bm25_weight:.2f}"; print(f"Evaluating QA: {name}"); results["qa_evaluation"][name]=eval_qa(name,hybrid,all_items)
        if "agentic" in qs:
            print("Evaluating QA: Agentic_RAG"); results["qa_evaluation"]["Agentic_RAG"]=eval_qa("Agentic_RAG",agentic,all_items)
        if "oracle" in qs:
            print("Evaluating QA: Oracle"); results["qa_evaluation"]["Oracle"]=eval_qa("Oracle",hybrid,all_items,oracle)
    save_json(results,Path(args.output)); print("\n=== Compact retrieval summary, answerable queries only ===")
    for name in retrievers:
        m=results["retrieval"][name]["chunk_level"]["mean"]; print(f"{name:28s} P@1={m.get('P@1',0):.3f} Hit@5={m.get('Hit@5',0):.3f} MRR={m.get('MRR',0):.3f} gNDCG@5={m.get('gNDCG@5',0):.3f}")
    if args.sweep_weights: print("\nBest weighted RRF:\n"+json.dumps(results["weighted_rrf_sweep"]["best_weighted_rrf"],indent=2))
    print(f"\nSaved: {args.output}")
if __name__=="__main__": main()
