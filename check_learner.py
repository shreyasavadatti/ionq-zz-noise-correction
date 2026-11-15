"""Offline check: how precisely does zzchar.learn recover a known ZZ-frame channel at 500 shots?"""
import io, contextlib, numpy as np, zzchar, zzmodel_sim as zm
true = zm.ZZNoise(delta=0.01, p_zz=0.004, p_z=0.002, p_d=0.003)   # rates at theta=0.25
def fake_rows(thetas, ks, rng, pr=0.006, shots=500):
    rows=[]
    for th in thetas:
        for fam in zzchar.FAMILIES:
            for k in ks:
                _, g = zzchar.circuit(fam, th, k)
                rho=np.zeros((4,4),complex); rho[0,0]=1
                for gn,q,p in g:
                    if gn=='zz': rho=zm.noisy_zz(rho,2,0,1,p,true)
                    else:
                        U=np.kron(zzchar.gpi2(p),zzchar.I2) if q==0 else np.kron(zzchar.I2,zzchar.gpi2(p))
                        rho=U@rho@U.conj().T
                pz=zm.readout_channel(np.real(np.diag(rho)),2,pr)
                c=rng.multinomial(shots,pz/pz.sum())
                m,se=zzchar.expectation({format(i,'02b')[::-1]:int(v) for i,v in enumerate(c) if v},fam)
                rows.append(dict(fam=fam,theta=th,k=k,val=m,se=se))
    return rows
for thetas, ks in [((0.1,), [0,2,8,32,64]), ((0.1,0.2), [0,4,16,64])]:
    print(f"thetas={thetas} ks={ks}: {len(thetas)*4*len(ks)} circuits")
    for th in thetas:
        est=[zzchar.learn(fake_rows((th,),ks,np.random.default_rng(s)),th) for s in range(40)]
        r=true.rates(th)
        for key,tv in [('p_d',r['p_d']),('p_z',r['p_z']),('p_zz',r['p_zz']),('shift',r['shift'])]:
            v=np.array([e[key] for e in est])
            print(f"   theta={th} {key:>5}: true {tv:+.5f}   learned {v.mean():+.5f} +/- {v.std():.5f}")
