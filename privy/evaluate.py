import pandas as pd
from . import config as C

def per_class(y_true, y_pred):
    rows=[]
    for c in C.CLASSES:
        tp=sum(1 for a,b in zip(y_true,y_pred) if a==c and b==c)
        pred_c=sum(1 for b in y_pred if b==c); sup=sum(1 for a in y_true if a==c)
        accepted=sum(1 for a,b in zip(y_true,y_pred) if a==c and b!=C.ABSTAIN)
        p=tp/pred_c if pred_c else 0.0; r=tp/sup if sup else 0.0
        f=2*p*r/(p+r) if p+r else 0.0
        rows.append({"class":c,"critical":c in C.CRITICAL,"support":sup,"precision":round(p,3),"recall":round(r,3),"f1":round(f,3),
                     "coverage":round(accepted/sup,3) if sup else 0,"accepted_accuracy":round(tp/accepted,3) if accepted else 0})
    return pd.DataFrame(rows)

def summarise(df, y_true, y_pred):
    crit=df[df.critical]
    return {"macro_f1":round(df.f1.mean(),4),"critical_recall_min":float(crit.recall.min()),
            "critical_recall_mean":round(crit.recall.mean(),4),
            "abstain_rate":round(sum(1 for b in y_pred if b==C.ABSTAIN)/len(y_pred),4),
            "overall_accuracy_abstain_as_error":round(sum(a==b for a,b in zip(y_true,y_pred))/len(y_true),4)}

def project(result, n_test_unique, sens=(0.5,1.0,2.0)):
    """Scale measured per-document costs to the 5M bucket (ASSUMED duplicate rate from config)."""
    L=result["ledger"]; n=result["n_unique"]; U=C.TOTAL_OBJECTS*(1-C.ASSUMED["duplicate_rate"])
    out={}
    per={k:v/n for k,v in L.items()}
    for s in sens:
        # s scales OCR/parse throughput (2.0 = twice as fast => half the parsing/OCR cost)
        cost=U*(per["reads"]+per["s2_cpu"]+per["layout_gpu"]+per["s3_llm"]+per["s3b_llm"]+(per["parse_ocr"]+per["extra_pages"])/s)
        out[f"throughput_x{s}"]=round(cost,0)
    return out, per
