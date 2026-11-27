"""Synthetic document generator.

Each document has up to three 'pages' of text. Identifying cues appear on page 1 only some of the time,
so a cheap page-1 classifier is sometimes unsure and later stages (more pages) genuinely help.
Scanned documents get simulated OCR noise and some are unreadable. This is synthetic data and is
EASIER than real bank documents; real-data results will be lower.
"""
import hashlib, random
from .config import CLASSES

CUES = {
 "Bank Statement": ["statement of account","opening balance","closing balance","debit","credit","ifsc","transaction date","narration","withdrawal","deposit","statement period","account number"],
 "Credit Card Statement": ["credit card statement","total amount due","minimum amount due","payment due date","credit limit","reward points","available credit limit","statement date","finance charges","statement period","transaction date","card number"],
 "Legal Contract": ["agreement","party of the first part","whereas","indemnify","governing law","jurisdiction","witnesseth","terms and conditions","arbitration","executed on"],
 "Proof of Identity": ["aadhaar","permanent account number","income tax department","passport","date of birth","driving licence","unique identification authority","republic of india","father's name","signature"],
 "Proof of Address": ["aadhaar","address","voter id","electors photo identity card","passport address","driving licence address","pin code","residing at","electoral registration officer","utility bill"],
 "Loan Application Form": ["loan application form","loan amount requested","tenure","purpose of loan","applicant details","co-applicant","employment details","monthly income","rate of interest","declaration"],
 "Credit Card Application": ["credit card application form","card type","annual income","employer name","existing credit cards","mother's maiden name","billing address","declaration","applicant details","monthly income"],
 "Salary Slip": ["salary slip","basic pay","hra","provident fund","net pay","gross earnings","deductions","employee code","pay period","professional tax"],
 "ITR": ["income tax return","assessment year","itr-1","total income","verification","acknowledgement number","tax payable","gross total income","section 80c","e-filing"],
 "Property & Collateral Documents": ["sale deed","title deed","valuation report","survey number","market value","vendor","purchaser","registered at sub-registrar","encumbrance","plot area"],
 "Class 10 Marksheet": ["secondary school examination","class x","marks obtained","roll number","board of secondary education","grade","mathematics","science","social science","result pass"],
 "Class 12 Marksheet": ["senior secondary examination","class xii","physics","chemistry","marks obtained","roll number","board of secondary education","grade","english core","result pass"],
 "Company Constitution & Board Resolution": ["memorandum of association","articles of association","certificate of incorporation","board resolution","resolved that","authorised share capital","registrar of companies","directors","cin","limited"],
 "GST Registration / Return": ["gstin","goods and services tax","gstr-3b","registration certificate","taxable value","igst","cgst","sgst","legal name of business","return period"],
 "Audited Financial Statements": ["balance sheet","profit and loss account","auditor's report","total assets","shareholders' funds","independent auditor","notes to accounts","revenue from operations","true and fair view","cash flow statement"],
}
PARTNER = {"Bank Statement":"Credit Card Statement","Credit Card Statement":"Bank Statement",
 "Class 10 Marksheet":"Class 12 Marksheet","Class 12 Marksheet":"Class 10 Marksheet",
 "Proof of Identity":"Proof of Address","Proof of Address":"Proof of Identity",
 "Loan Application Form":"Credit Card Application","Credit Card Application":"Loan Application Form"}
WEIGHTS = {"Bank Statement":14,"Salary Slip":11,"Proof of Identity":10,"Proof of Address":9,"ITR":8,"Loan Application Form":7,
 "Credit Card Statement":7,"Legal Contract":6,"Property & Collateral Documents":5,"Credit Card Application":4,
 "Class 10 Marksheet":4,"Class 12 Marksheet":3,"GST Registration / Return":4,"Company Constitution & Board Resolution":3,
 "Audited Financial Statements":5}
FILLER = ["name","date","amount","number","signature","page","total","address","india","rupees","branch","ref","mumbai","delhi","kumar","sharma","singh","limited","mr","mrs"]
SCAN_P = {"Proof of Identity":.85,"Proof of Address":.8,"Class 10 Marksheet":.8,"Class 12 Marksheet":.8,"Property & Collateral Documents":.6}
P_CUE = (0.50, 0.35, 0.30)    # chance each cue appears on page 1 / 2 / 3

def _noise(t, rate, rng):
    out=[]
    for ch in t:
        if ch.isalpha() and rng.random()<rate: out.append(rng.choice("abcdefghilmnorstu"))
        else: out.append(ch)
    return "".join(out)

def make_doc(i, label, rng):
    cues = CUES[label]; pages=[]
    weak_p1 = rng.random()<0.12
    for p in range(3):
        words=[rng.choice(FILLER) for _ in range(rng.randint(15,40))]
        for c in cues:
            if p==0 and weak_p1: continue
            if rng.random()<P_CUE[p]: words.append(c)
        if label in PARTNER and rng.random()<0.30:
            words += rng.sample(CUES[PARTNER[label]], k=rng.randint(1,3))
        if rng.random()<0.15:
            other=rng.choice(CLASSES); words += rng.sample(CUES[other], k=1)
        words += [str(rng.randint(100,99999)) for _ in range(rng.randint(2,8))]
        rng.shuffle(words); pages.append(" ".join(words))
    scanned = rng.random()<SCAN_P.get(label,.5)
    fmt = rng.choice(["jpg","tiff","png"]) if scanned and rng.random()<.6 else ("pdf" if scanned else rng.choice(["pdf","pdf","docx","eml","xlsx","txt"]))
    if scanned:
        rate=rng.uniform(.02,.08); pages=[_noise(p,rate,rng) for p in pages]
        if rng.random()<.04: pages[0]=""     # unreadable first page
    h=hashlib.md5(f"{i}-{label}-{pages[0][:50]}".encode()).hexdigest()
    return {"id":i,"label":label,"fmt":fmt,"scanned":scanned,"pages":pages,"checksum":h}

def make_split(n, seed, start_id=0):
    rng=random.Random(seed); labels=list(WEIGHTS); wts=[WEIGHTS[l] for l in labels]
    return [make_doc(start_id+k, rng.choices(labels,wts)[0], rng) for k in range(n)]

def add_duplicates(docs, rate, seed):
    rng=random.Random(seed); extra=[]
    for d in rng.sample(docs, int(len(docs)*rate/(1-rate))):
        c=dict(d); c["id"]=100000+len(extra); c["dup_of"]=d["id"]; extra.append(c)
    out=docs+extra; rng.shuffle(out); return out
