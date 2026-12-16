# Exact trainable-parameter counts for the Stage 4 fusion architectures (pure arithmetic; no training).
# Pooled feature-group sizes (see tensor_and_feature_specification.md)
G = dict(R=5, S=12, C=13, AL=4, D=19, Q=14, QD=8)
pooled = {
 "A":      G["R"]+G["S"]+G["C"],
 "A-al":   G["R"]+G["S"]+G["C"]+G["AL"],
 "A-rf49": G["R"]+G["S"]+G["C"]+G["D"],            # +19 random features
 "B":      G["R"]+G["S"]+G["C"]+G["D"],
 "B-shuf": G["R"]+G["S"]+G["C"]+G["D"],
 "C-noD":  G["R"]+G["S"]+G["C"]+G["Q"],
 "A-rf71": G["R"]+G["S"]+G["C"]+G["D"]+G["Q"]+G["QD"],# +41 random features
 "C":      G["R"]+G["S"]+G["C"]+G["D"]+G["Q"]+G["QD"],
}
lr  = lambda F: F+1
mlp = lambda F,H: H*(F+2)+1          # Linear(F,H)+Linear(H,1)
P_star = mlp(pooled["C"],32)
def match(F, target):
    best=min(range(1,2000), key=lambda H: abs(mlp(F,H)-target)); return best, mlp(F,best)
print(f"P* (C, H=32) = {P_star}")
print(f"{'model':8} {'F':>3} {'LR':>4} {'H(match)':>8} {'MLP-s':>6} {'dev%':>6} {'H(x4)':>6} {'MLPx4':>6}")
for m,F in pooled.items():
    H,P = match(F,P_star); H4,P4 = match(F,4*P_star)
    print(f"{m:8} {F:>3} {lr(F):>4} {H:>8} {P:>6} {100*(P-P_star)/P_star:>6.2f} {H4:>6} {P4:>6}")
# SET model: per-sentence d_s, global d_g, width H:  H(d_s+4)+d_g+3
setp = lambda ds,dg,H: H*(ds+4)+dg+3
S = dict(raw=9, D=7, Q=9, QD=4); GG=dict(raw=5, D=5)
sets = {"SET-A":(S["raw"],GG["raw"]), "SET-B":(S["raw"]+S["D"],GG["raw"]+GG["D"]),
        "SET-C-noD":(S["raw"]+S["Q"],GG["raw"]), "SET-C":(S["raw"]+S["D"]+S["Q"]+S["QD"],GG["raw"]+GG["D"])}
T = setp(*sets["SET-C"],16)
print(f"SET target (SET-C, H=16) = {T}")
for m,(ds,dg) in sets.items():
    H=min(range(1,500), key=lambda h: abs(setp(ds,dg,h)-T)); P=setp(ds,dg,H)
    print(f"{m:10} d_s={ds:>2} d_g={dg:>2} H={H:>3} params={P:>4} dev={100*(P-T)/T:.2f}%")
# Model D gate: gate inputs 5 -> 1 (6 params) + response LR over pooled [pbar(min,mean), p_x(max), phat_x(max)] + G-R(5) => 9 inputs + bias
print("Model D params =", 6 + (4+5+1))
