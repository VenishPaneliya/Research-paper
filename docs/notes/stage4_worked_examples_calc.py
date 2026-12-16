# Computes Stage 4 features from HYPOTHETICAL verifier scores (illustration only; not model outputs).
import math
EPS=1e-4
def L(p): p=min(max(p,EPS),1-EPS); return math.log(p/(1-p))
def H3(p): return -sum(x*math.log(x) for x in p if x>0)/math.log(3)
def norm(v): s=sum(v); return [x/s for x in v]
def JS(p,q):
    m=[(a+b)/2 for a,b in zip(p,q)]
    kl=lambda a,b: sum(x*math.log2(x/y) for x,y in zip(a,b) if x>0)
    return 0.5*kl(p,m)+0.5*kl(q,m)
def sent_feats(p, claims, phi, phix, kap, kapx):
    pe,pn,px=p; qe=[c[0] for c in claims]; qx=[c[2] for c in claims]
    he,hx=min(qe),max(qx)
    pi=norm([pe+EPS,pn+EPS,px+EPS]); ph=norm([he+EPS,max(0,1-he-hx)+EPS,hx+EPS])
    f=dict(p_e=pe,p_x=px,phat_e=he,phat_x=hx,
           d_e=L(pe)-L(he), d_x=L(hx)-L(px), Dp=pe*(1-he), Dm=(1-pe)*he, J=JS(pi,ph),
           W=(max(qe)-min(qe)) if len(qe)>1 else 0.0, phi_min=min(phi), phix_max=max(phix), kappa=kap, kappax=kapx)
    f.update(Dp_phi=f["Dp"]*f["phi_min"], Dp_nphi=f["Dp"]*(1-f["phi_min"]), Dm_kap=f["Dm"]*kap, Dm_nkap=f["Dm"]*(1-kap))
    return f
def resp(r, sents, allq):
    re_,rx=r[0],r[2]
    mins=min(s["p_e"] for s in sents); minq=min(q[0] for q in allq)
    maxsx=max(s["p_x"] for s in sents); maxqx=max(q[2] for q in allq)
    import statistics as st
    lev=[re_, st.mean(s["p_e"] for s in sents), st.mean(q[0] for q in allq)]
    return dict(DRS_e=L(re_)-L(mins), DRC_e=L(re_)-L(minq), DRS_x=L(maxsx)-L(rx), DRC_x=L(maxqx)-L(rx), sigma_L=st.pstdev(lev))
EX = {
 "A (genuine partial hallucination)": dict(r=(0.62,0.18,0.20), S=[
   dict(p=(0.95,0.04,0.01), claims=[(0.96,0.03,0.01),(0.94,0.04,0.02)], phi=[0.97,0.96], phix=[0.01,0.01], kap=0.93, kapx=0.01),
   dict(p=(0.71,0.11,0.18), claims=[(0.03,0.06,0.91),(0.90,0.08,0.02)], phi=[0.95,0.94], phix=[0.02,0.01], kap=0.91, kapx=0.02)]),
 "B (claim extraction error, response correct)": dict(r=(0.88,0.09,0.03), S=[
   dict(p=(0.90,0.08,0.02), claims=[(0.15,0.30,0.55)], phi=[0.10], phix=[0.30], kap=0.62, kapx=0.05),
   dict(p=(0.93,0.05,0.02), claims=[(0.94,0.04,0.02)], phi=[0.96], phix=[0.01], kap=0.92, kapx=0.01)]),
 "C (incomplete coverage hides an error)": dict(r=(0.35,0.25,0.40), S=[
   dict(p=(0.30,0.25,0.45), claims=[(0.95,0.03,0.02),(0.94,0.04,0.02),(0.93,0.05,0.02),(0.92,0.06,0.02)], phi=[0.95,0.96,0.94,0.97], phix=[0.01,0.01,0.01,0.01], kap=0.18, kapx=0.04)]),
}
for name,ex in EX.items():
    print("=== Example", name)
    sents=[sent_feats(s["p"],s["claims"],s["phi"],s["phix"],s["kap"],s["kapx"]) for s in ex["S"]]
    for i,f in enumerate(sents,1):
        print(f" s{i}: "+", ".join(f"{k}={v:.3f}" for k,v in f.items()))
    allq=[c for s in ex["S"] for c in s["claims"]]
    print("  response:", ", ".join(f"{k}={v:.3f}" for k,v in resp(ex["r"],sents,allq).items()))
    print("  pooled: s_e_min=%.2f c_e_min=%.2f c_x_max=%.2f d_e_max=%.2f d_e_min=%.2f Dp_max=%.3f Dm_max=%.3f phi_min_min=%.2f kappa_min=%.2f Dp_phi_max=%.3f Dp_nphi_max=%.3f Dm_nkap_max=%.3f" % (
        min(f["p_e"] for f in sents), min(c[0] for c in allq), max(c[2] for c in allq), max(f["d_e"] for f in sents), min(f["d_e"] for f in sents),
        max(f["Dp"] for f in sents), max(f["Dm"] for f in sents), min(f["phi_min"] for f in sents), min(f["kappa"] for f in sents),
        max(f["Dp_phi"] for f in sents), max(f["Dp_nphi"] for f in sents), max(f["Dm_nkap"] for f in sents)))
