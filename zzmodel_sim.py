#!/usr/bin/env python3
"""
zzmodel_sim.py  --  ZZ-frame noise model for IonQ Forte, end to end in simulation.

Claim under test:
  A trapped-ion ZZ(t) gate's first-order error model is a handful of numbers
  (coherent angle shift delta, ZZ-dephasing p_zz, single-qubit Z-dephasing p_z,
  depolarizing p_d), every one of which can be learned from three cheap
  Ramsey-type circuit families with no twirling, and plugging them into the
  closed-form observable correction beats ZNE and readout-only mitigation.

Everything here is exact density-matrix simulation on 5 qubits. Characterization
uses finite shots (500) so the learned parameters carry realistic uncertainty.
"""
import numpy as np, itertools, argparse, json
rng_global = np.random.default_rng(0)

I2 = np.eye(2); X = np.array([[0,1],[1,0]],complex); Y = np.array([[0,-1j],[1j,0]]); Z = np.diag([1.,-1.]).astype(complex)
P1 = {'I':I2,'X':X,'Y':Y,'Z':Z}

def kron(*ops):
    out = np.array([[1.+0j]])
    for o in ops: out = np.kron(out,o)
    return out

def op_on(n, ops):           # ops: {qubit: 2x2}
    return kron(*[ops.get(q,I2) for q in range(n)])

def expm_pauli(P, ang):      # exp(-i ang P) for P^2 = I
    d = P.shape[0]
    return np.cos(ang)*np.eye(d) - 1j*np.sin(ang)*P

def rx(n,q,th): return op_on(n,{q:expm_pauli(X,th/2)})
def rz(n,q,th): return op_on(n,{q:expm_pauli(Z,th/2)})
def zz(n,a,b,t): return expm_pauli(op_on(n,{a:Z,b:Z}), np.pi*t)   # IonQ ZZ(t), t in turns

# noise model
class ZZNoise:
    """Error after each ZZ(t) gate.  Rates defined at reference angle 0.25 and
    scale linearly with |t| (gate time grows with angle).  delta is a fractional
    calibration error: shift = delta * t."""
    def __init__(self, delta=0., p_zz=0., p_z=0., p_d=0., p1=0., ref=0.25, scale_with_angle=True):
        self.delta,self.p_zz,self.p_z,self.p_d,self.p1,self.ref,self.swa = delta,p_zz,p_z,p_d,p1,ref,scale_with_angle
    def rates(self,t):
        s = abs(t)/self.ref if self.swa else 1.
        return dict(shift=self.delta*t, p_zz=self.p_zz*s, p_z=self.p_z*s, p_d=self.p_d*s)

def apply_kraus(rho, ks):
    return sum(k@rho@k.conj().T for k in ks)

def depol2(n,a,b,p):
    ks=[np.sqrt(1-p)*np.eye(2**n)]
    for pa,pb in itertools.product('IXYZ',repeat=2):
        if pa=='I' and pb=='I': continue
        ks.append(np.sqrt(p/15)*op_on(n,{a:P1[pa],b:P1[pb]}))
    return ks
def depol1(n,q,p):
    return [np.sqrt(1-p)*np.eye(2**n)]+[np.sqrt(p/3)*op_on(n,{q:P1[s]}) for s in 'XYZ']
def deph(n,P,p):            # P a full Pauli operator
    return [np.sqrt(1-p)*np.eye(2**n), np.sqrt(p)*P]

def noisy_zz(rho, n, a, b, t, nm: ZZNoise, scale=1):
    """ZZ(t) followed by its error channel.  scale>1 folds the gate ZZ(t)ZZ(-t)ZZ(t)...
    for ZNE: incoherent errors multiply by scale, coherent shift does not."""
    seq = [t] + [(-t),t]*((scale-1)//2)
    for tt in seq:
        r = nm.rates(tt)
        rho = zz(n,a,b,tt+r['shift']) @ rho @ zz(n,a,b,tt+r['shift']).conj().T
        rho = apply_kraus(rho, deph(n, op_on(n,{a:Z,b:Z}), r['p_zz']))
        rho = apply_kraus(rho, deph(n, op_on(n,{a:Z}), r['p_z']))
        rho = apply_kraus(rho, deph(n, op_on(n,{b:Z}), r['p_z']))
        rho = apply_kraus(rho, depol2(n,a,b,r['p_d']))
    return rho

def noisy_1q(rho,n,U,q,nm):
    rho = U@rho@U.conj().T
    return apply_kraus(rho, depol1(n,q,nm.p1)) if nm.p1>0 else rho

# circuits
def tfim_layers(n, L, t, seed):
    """Trotter-like TFIM circuit, random per-layer angles (seeded)."""
    r = np.random.default_rng(seed)
    layers=[]
    for _ in range(L):
        layers.append(dict(rx=r.uniform(0.2,1.2,n), rz=r.uniform(-0.5,0.5,n), t=t))
    return layers

def run(n, layers, nm, scale=1, exact=False):
    rho = np.zeros((2**n,2**n),complex); rho[0,0]=1
    nm0 = ZZNoise() if exact else nm
    for ly in layers:
        for q in range(n):
            rho = noisy_1q(rho,n,rx(n,q,ly['rx'][q]),q,nm0)
            rho = noisy_1q(rho,n,rz(n,q,ly['rz'][q]),q,nm0)
        for a in range(n-1):
            rho = noisy_zz(rho,n,a,a+1,ly['t'],nm0,scale)
    return rho

def unitary_after(n, layers, j_layer, j_edge):
    """Unitary V applied after the ZZ gate (j_layer, j_edge) up to the end (ideal gates)."""
    V = np.eye(2**n,dtype=complex)
    for li,ly in enumerate(layers):
        if li < j_layer: continue
        if li == j_layer:
            for a in range(j_edge+1, n-1): V = zz(n,a,a+1,ly['t']) @ V
            continue
        for q in range(n): V = rz(n,q,ly['rz'][q]) @ rx(n,q,ly['rx'][q]) @ V
        for a in range(n-1): V = zz(n,a,a+1,ly['t']) @ V
    return V

# correction
def adjoint_minus_id(n,a,b,t,params,H):
    """(N† - I)(H) for the learned channel at one ZZ gate, in the gate's own frame."""
    r = ZZNoise(**params).rates(t)
    out = np.zeros_like(H)
    U = zz(n,a,b,r['shift'])                         # coherent part, exact adjoint
    out += U.conj().T@H@U - H
    Pzz = op_on(n,{a:Z,b:Z}); Pa=op_on(n,{a:Z}); Pb=op_on(n,{b:Z})
    out += r['p_zz']*(Pzz@H@Pzz - H) + r['p_z']*(Pa@H@Pa - H) + r['p_z']*(Pb@H@Pb - H)
    # two-qubit depolarizing adjoint: H -> (1-p)H + p/15 sum_P P H P ; sum over nontrivial Paulis
    acc = np.zeros_like(H)
    for pa,pb in itertools.product('IXYZ',repeat=2):
        if pa=='I' and pb=='I': continue
        P = op_on(n,{a:P1[pa],b:P1[pb]}); acc += P@H@P
    out += r['p_d']*(acc/15 - H)
    return out

def H_eff(n, layers, params, H):
    corr = np.zeros_like(H)
    for li,ly in enumerate(layers):
        for a in range(n-1):
            V = unitary_after(n,layers,li,a)
            Hb = V.conj().T@H@V                      # H pulled back to the gate frame
            corr += V @ adjoint_minus_id(n,a,a+1,ly['t'],params,Hb) @ V.conj().T
    return H - corr

def pauli_terms(n, O, thresh):
    cnt=0
    for s in itertools.product('IXYZ',repeat=n):
        c = np.trace(op_on(n,{q:P1[p] for q,p in enumerate(s)})@O).real/2**n
        if abs(c)>thresh: cnt+=1
    return cnt

# readout
def readout_channel(rho_diag, n, pr):
    """Apply symmetric per-qubit bit flip pr to a probability vector."""
    p = rho_diag.copy()
    for q in range(n):
        M = np.array([[1-pr,pr],[pr,1-pr]])
        p = p.reshape([2]*n); p = np.moveaxis(np.tensordot(M,p,axes=([1],[q])),0,q).reshape(-1)
    return p
def readout_invert(p, n, pr):
    for q in range(n):
        M = np.linalg.inv(np.array([[1-pr,pr],[pr,1-pr]]))
        p = p.reshape([2]*n); p = np.moveaxis(np.tensordot(M,p,axes=([1],[q])),0,q).reshape(-1)
    return p

# characterization (3 families)
def charac_counts(theta, ks, nm, pr, shots, rng):
    """Returns dict family -> {k: expectation estimate}.  Two qubits."""
    n=2; out={'ZZ':{}, 'XX':{}, 'XI':{}, 'YI':{}}
    plus = (np.array([1,1])/np.sqrt(2)); zero=np.array([1,0])
    preps = {'ZZ':np.kron(zero,zero), 'XX':np.kron(plus,plus), 'XI':np.kron(plus,zero), 'YI':np.kron(plus,zero)}
    meas = {'ZZ':np.eye(4), 'XX':kron(expm_pauli(Y,-np.pi/4),expm_pauli(Y,-np.pi/4)),
            'XI':kron(expm_pauli(Y,-np.pi/4),I2), 'YI':kron(expm_pauli(X,np.pi/4),I2)}
    sign = {'ZZ':np.array([1,-1,-1,1]), 'XX':np.array([1,-1,-1,1]), 'XI':np.array([1,1,-1,-1]), 'YI':np.array([1,1,-1,-1])}
    for fam in out:
        for k in ks:
            psi = preps[fam]; rho = np.outer(psi,psi.conj())
            for _ in range(k): rho = noisy_zz(rho,2,0,1,theta,nm)
            rho = meas[fam]@rho@meas[fam].conj().T
            p = readout_channel(np.real(np.diag(rho)),2,pr)
            c = rng.multinomial(shots,p/p.sum())
            out[fam][k] = float((c*sign[fam]).sum()/shots)
    return out

def fit_decay(ks, ys):
    """y = A r^k, log-linear LS on positive values."""
    ks=np.array(ks,float); ys=np.array(ys,float); m=ys>0.05
    sl,ic = np.polyfit(ks[m],np.log(ys[m]),1)
    return np.exp(ic), np.exp(sl)

def learn(theta, ks, nm, pr, shots, rng):
    d = charac_counts(theta,ks,nm,pr,shots,rng)
    Az, fz = fit_decay(ks,[d['ZZ'][k] for k in ks])
    Ax, fx = fit_decay(ks,[d['XX'][k] for k in ks])
    c = np.array([d['XI'][k]+1j*d['YI'][k] for k in ks])
    A1, f1 = fit_decay(ks, np.abs(c))
    # phase: arg(c_k) = -2 pi k (theta+shift) (mod 2pi) -> unwrap after removing known theta
    ph = np.unwrap(np.angle(c*np.exp(-1j*2*np.pi*np.array(ks)*theta)))
    sl,_ = np.polyfit(ks,ph,1); shift = sl/(2*np.pi)
    D = fz; oz = np.sqrt(max(fx/D,1e-9)); ozz = f1/(D*oz)
    p_d = (1-D)*15/16; p_z=(1-oz)/2; p_zz=(1-ozz)/2
    pr_est = (1-np.sqrt(max(Az,1e-9)))/2
    return dict(delta=shift/theta, p_zz=p_zz, p_z=p_z, p_d=p_d, ref=theta), pr_est, d

# main study
def hamiltonian(n, kind):
    H=np.zeros((2**n,2**n),complex)
    if kind=='tfim':
        for a in range(n-1): H -= op_on(n,{a:Z,a+1:Z})
        for q in range(n): H -= 1.0*op_on(n,{q:X})
    elif kind=='xxz':
        for a in range(n-1): H += op_on(n,{a:X,a+1:X})+op_on(n,{a:Y,a+1:Y})+0.5*op_on(n,{a:Z,a+1:Z})
    return H

def ev(rho,O): return float(np.real(np.trace(rho@O)))

def measure_with_readout(rho, O, n, pr, mitigate):
    """Exact expectation of O under readout noise.  O is diagonalised per Pauli term; here we
    approximate by applying readout to the eigenbasis of O (exact for commuting-group measurement
    of each term)."""
    # readout acts in the computational basis per measured Pauli string; emulate term by term
    tot=0.
    for s in itertools.product('IXYZ',repeat=n):
        P = op_on(n,{q:P1[p] for q,p in enumerate(s)}); c=np.trace(P@O).real/2**n
        if abs(c)<1e-12: continue
        # rotate to Z basis
        R = kron(*[{'I':I2,'Z':I2,'X':expm_pauli(Y,-np.pi/4),'Y':expm_pauli(X,np.pi/4)}[p] for p in s])
        pz = np.real(np.diag(R@rho@R.conj().T)); pz = readout_channel(pz,n,pr)
        if mitigate: pz = readout_invert(pz,n,pr)
        sgn = np.array([np.prod([(-1)**b for b,p in zip(bits,s) if p!='I']) if any(p!='I' for p in s) else 1
                        for bits in itertools.product([0,1],repeat=n)])
        tot += c*float((pz*sgn).sum())
    return tot

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--n',type=int,default=5); ap.add_argument('--layers',type=int,default=5)
    ap.add_argument('--t',type=float,default=0.1); ap.add_argument('--seeds',type=int,default=12)
    ap.add_argument('--shots',type=int,default=500); ap.add_argument('--pr',type=float,default=0.006)
    ap.add_argument('--delta',type=float,default=0.01)     # 1% fractional angle miscalibration
    args=ap.parse_args()
    n=args.n
    # "true" hardware, rates at ref angle 0.25 ~ 1.3% total two-qubit error (what zzchar saw on forte-1 sim)
    true = ZZNoise(delta=args.delta, p_zz=0.004, p_z=0.002, p_d=0.003, p1=3e-4)
    ks=[0,1,2,4,8,16,32,64]
    print("Characterization: 3 families, %d shots, k = %s"%(args.shots,ks))
    print("   circuits per angle: %d   (XI and YI share a prep, counted separately)"%(4*len(ks)))
    learned={}
    for th in (0.25, args.t):
        est,pr_est,_ = learn(th,ks,true,args.pr,args.shots,rng_global)
        tr = true.rates(th)
        print(f"  theta={th:5.3f}  learned: shift={est['delta']*th:+.5f} (true {tr['shift']:+.5f})  "
              f"p_zz={est['p_zz']:.5f} ({tr['p_zz']:.5f})  p_z={est['p_z']:.5f} ({tr['p_z']:.5f})  "
              f"p_d={est['p_d']:.5f} ({tr['p_d']:.5f})  p_read={pr_est:.4f} ({args.pr})")
        learned[th]=(est,pr_est)
    est,pr_est = learned[args.t]
    est_params = dict(delta=est['delta'], p_zz=est['p_zz'], p_z=est['p_z'], p_d=est['p_d'], ref=args.t)
    true_params = dict(delta=true.delta, p_zz=true.p_zz, p_z=true.p_z, p_d=true.p_d, ref=0.25)

    for kind in ('tfim','xxz'):
        H=hamiltonian(n,kind)
        rows=[]
        for seed in range(args.seeds):
            layers=tfim_layers(n,args.layers,args.t,seed)
            exact = ev(run(n,layers,true,exact=True),H)
            rho1 = run(n,layers,true,1); rho3 = run(n,layers,true,3)
            raw   = measure_with_readout(rho1,H,n,args.pr,False)
            ro    = measure_with_readout(rho1,H,n,args.pr,True)
            e3    = measure_with_readout(rho3,H,n,args.pr,True)
            zne   = ro + (ro-e3)/2                      # linear extrapolation scales 1,3 -> 0
            Hl = H_eff(n,layers,est_params,H); Ht = H_eff(n,layers,true_params,H)
            corr_l = measure_with_readout(rho1,Hl,n,args.pr,True)
            corr_t = measure_with_readout(rho1,Ht,n,args.pr,True)
            rows.append([abs(raw-exact),abs(ro-exact),abs(zne-exact),abs(corr_l-exact),abs(corr_t-exact)])
            if seed==0:
                nt = pauli_terms(n,Hl,1e-3*np.abs(np.linalg.eigvalsh(H)).max())
                print(f"\n{kind.upper()}: n={n} layers={args.layers} ZZ gates={args.layers*(n-1)}  "
                      f"(seed 0: H_eff has {nt} Pauli terms above 0.1% of ||H||)")
        R=np.array(rows); med=np.median(R,0); mx=R.max(0)
        names=['raw','readout-mit','ZNE(1,3)+RO','corrected (learned)','corrected (true rates)']
        print("   %-24s %10s %10s %8s"%("method","median|bias|","worst","vs raw"))
        for nm_,m,w in zip(names,med,mx): print("   %-24s %10.4f %10.4f %7.1fx"%(nm_,m,w,med[0]/m))
        wins=(R[:,3]<R[:,2]).sum(); print(f"   corrected beats ZNE in {wins}/{args.seeds} seeds; beats readout-only in {(R[:,3]<R[:,1]).sum()}/{args.seeds}")

if __name__=='__main__': main()
