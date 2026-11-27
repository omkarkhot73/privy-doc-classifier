"""Cascade: S0 dedup -> S1 extract -> S2 cheap classifier -> S3 'LLM stage' -> S3b deep look -> S4 abstain.

IMPORTANT: no real LLM is called in this prototype. S3 and S3b use local stand-in models that see more
pages (page 1+2, then all pages). LLM cost is computed from the design's token assumptions at the
brief's rates. Swap `StandInLLM` for a real API client to measure real LLM accuracy and tokens.
"""
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from . import config as C

def _text(d, upto): return " \n ".join(d["pages"][:upto])

def _model():
    return make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True, min_df=3)),
        LogisticRegression(C=20, max_iter=300))

class StandInLLM:
    """Local stand-in for the LLM stages: a text classifier that reads `upto` pages."""
    def __init__(self, upto): self.upto=upto; self.m=_model()
    def fit(self, docs): self.m.fit([_text(d,self.upto) for d in docs],[d["label"] for d in docs]); return self
    def proba(self, docs): return self.m.predict_proba([_text(d,self.upto) for d in docs])
    @property
    def classes_(self): return self.m.classes_

def fit_models(train):
    return {"s2":StandInLLM(1).fit(train), "s3":StandInLLM(2).fit(train), "s3b":StandInLLM(3).fit(train)}

def _top(P, classes):
    i=np.argmax(P,axis=1); return [classes[k] for k in i], P[np.arange(len(P)),i]

def _risk(P, classes, top):
    """Critical-risk trigger: a critical class is a close runner-up."""
    out=[]
    for row,t in zip(P,top):
        order=np.argsort(-row); second=classes[order[1]]
        out.append(classes[order[0]] not in C.CRITICAL and second in C.CRITICAL and row[order[1]]>=0.20)
    return np.array(out)

def _calibrate(p, y_true, pred, target, grid=np.arange(0.30,0.995,0.01)):
    """Lowest per-class threshold whose accepted precision >= target (min 5 accepted). 1.01 = never accept."""
    th={}
    for c in C.CLASSES:
        th[c]=1.01
        for t in grid:
            m=(pred==c)&(p>=t)
            if m.sum()>=5 and (y_true[m]==c).mean()>=target: th[c]=float(round(t,2)); break
    return th

def calibrate_thresholds(models, val, targets=None):
    """Flow-based calibration on the validation split. Test data is never used here."""
    tg={**C.STAGE_TARGETS, **(targets or {})}
    y=np.array([d["label"] for d in val]); cls=list(models["s2"].classes_)
    P2=models["s2"].proba(val); P3=models["s3"].proba(val); P4=models["s3b"].proba(val)
    c2,p2=_top(P2,cls); c3,p3=_top(P3,cls); c4,p4=_top(P4,cls)
    c2,c3,c4=map(np.array,(c2,c3,c4)); p2,p3,p4=map(np.array,(p2,p3,p4)); risk=_risk(P2,cls,c2)
    t2=_calibrate(p2,y,c2,tg['s2'])
    acc2=np.array([p2[i]>=t2[c2[i]] and not risk[i] for i in range(len(val))])
    rest=~acc2
    agree=rest&(c3==c2)
    t3a=_calibrate(np.where(agree,p3,0),y,np.where(agree,c3,"-"),tg['s3_agree'])
    ok_agree=np.array([agree[i] and p3[i]>=t3a[c3[i]] and p3[i]>=0.5 for i in range(len(val))])
    dis=rest&~ok_agree&(c3!=c2)&np.array([c2[i] not in C.CRITICAL and c3[i] not in C.CRITICAL for i in range(len(val))])
    t3d=_calibrate(np.where(dis,p3,0),y,np.where(dis,c3,"-"),tg['s3_disagree'])
    left=rest&~ok_agree
    t4=_calibrate(np.where(left,p4,0),y,np.where(left,c4,"-"),tg['s3b'])
    return {"t2":t2,"t3_agree":t3a,"t3_disagree":t3d,"t4":t4}

def run_cascade(models, th, docs, budget_per_doc=None, chunk=250):
    """Classify docs (with duplicates). Returns predictions, stage per doc, and a cost ledger."""
    cls=list(models["s2"].classes_)
    # S0: exact checksum dedup, one representative per cluster
    reps={}
    for d in docs: reps.setdefault(d["checksum"], d)
    rep_list=list(reps.values())
    t0=time.perf_counter(); P2=models["s2"].proba(rep_list); s2_secs=time.perf_counter()-t0
    P3=models["s3"].proba(rep_list); P4=models["s3b"].proba(rep_list)
    c2,p2=_top(P2,cls); c3,p3=_top(P3,cls); c4,p4=_top(P4,cls); risk=_risk(P2,cls,c2)
    A=C.ASSUMED; cpu=C.CPU_PER_HOUR/3600; t4=C.T4_PER_HOUR/3600
    llm=lambda i,o:(i*C.LLM_IN_PER_M+o*C.LLM_OUT_PER_M)/1e6
    ledger={k:0.0 for k in ["reads","parse_ocr","layout_gpu","s2_cpu","s3_llm","s3b_llm","extra_pages"]}
    pred={}; stage={}; lean=False; lean_events=0; spent=0.0
    s2_each=s2_secs/max(len(rep_list),1)
    for n,(d,i) in enumerate(zip(rep_list,range(len(rep_list)))):
        crit_c=lambda c: c in C.CRITICAL
        cost=C.READ_PER_1000/1000
        cost+= (cpu/A["ocr_pages_per_sec"] if d["scanned"] else cpu/A["parse_docs_per_sec"])
        ledger["reads"]+=C.READ_PER_1000/1000
        ledger["parse_ocr"]+=cost-C.READ_PER_1000/1000
        if d["scanned"]: ledger["layout_gpu"]+=t4/A["layout_imgs_per_sec"]; cost+=t4/A["layout_imgs_per_sec"]
        ledger["s2_cpu"]+=s2_each*cpu; cost+=s2_each*cpu
        if budget_per_doc and n and n%chunk==0: lean = (spent/n)>budget_per_doc
        lean_events+=int(lean)
        if p2[i]>=th["t2"][c2[i]] and not risk[i]:
            pred[d["checksum"]]=c2[i]; stage[d["checksum"]]="S2"; spent+=cost; continue
        # S3: extra page + LLM call
        ex=(cpu/A["ocr_pages_per_sec"] if d["scanned"] else cpu/A["parse_docs_per_sec"])
        l3=llm(A["s3_in_tokens"],A["s3_out_tokens"])
        ledger["extra_pages"]+=ex; ledger["s3_llm"]+=l3; cost+=ex+l3
        agree=c3[i]==c2[i]
        if agree and p3[i]>=th["t3_agree"][c3[i]] and p3[i]>=0.5:
            pred[d["checksum"]]=c3[i]; stage[d["checksum"]]="S3"; spent+=cost; continue
        if (not agree) and not crit_c(c2[i]) and not crit_c(c3[i]) and p3[i]>=th["t3_disagree"][c3[i]]:
            pred[d["checksum"]]=c3[i]; stage[d["checksum"]]="S3"; spent+=cost; continue
        if lean and not (crit_c(c2[i]) or crit_c(c3[i])):   # controller: skip optional deep look for non-critical
            pred[d["checksum"]]=C.ABSTAIN; stage[d["checksum"]]="S4"; spent+=cost; continue
        ex2=(cpu/A["ocr_pages_per_sec"] if d["scanned"] else cpu/A["parse_docs_per_sec"])
        l4=llm(A["s3b_in_tokens"],A["s3b_out_tokens"])
        ledger["extra_pages"]+=ex2; ledger["s3b_llm"]+=l4; cost+=ex2+l4
        if p4[i]>=th["t4"][c4[i]]:
            pred[d["checksum"]]=c4[i]; stage[d["checksum"]]="S3b"
        else:
            pred[d["checksum"]]=C.ABSTAIN; stage[d["checksum"]]="S4"
        spent+=cost
    y_pred=[pred[d["checksum"]] for d in docs]; stg=[stage[d["checksum"]] for d in docs]
    return {"y_pred":y_pred,"stage":stg,"ledger":ledger,"n_unique":len(rep_list),"n_total":len(docs),"lean_chunks":lean_events,"rep_cost":spent}
