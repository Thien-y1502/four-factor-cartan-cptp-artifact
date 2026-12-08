"""Evaluate an explicitly stated analytical qubit model; no benchmark is rerun.

Model: L(rho)=gamma/2*(Z rho Z-rho), H=X/2, H0=0.
Boundary pulses and affine interior are given in the manuscript. All coordinates
are dimensionless. CSV files are read directly by the accompanying PGFPlots.
"""
from __future__ import annotations
import csv, json, hashlib, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import expm

ROOT=Path(__file__).resolve().parent
A=np.array([[0.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
G=np.diag([-1.,-1.,0.])
EY=np.array([0.,1.,0.]); EZ=np.array([0.,0.,1.])
X=np.array([[0,1],[1,0]],complex); Z=np.diag([1.,-1.]).astype(complex)
Y=np.array([[0,-1j],[1j,0]],complex); I=np.eye(2,dtype=complex)
PAULI=[X,Y,Z]

def rotation(x:float)->np.ndarray:
    return np.array([[1.,0.,0.],[0.,np.cos(x),-np.sin(x)],[0.,np.sin(x),np.cos(x)]])

def flow(h:float, eta:float, sign:int=1)->np.ndarray:
    if h<=0 or eta<0 or sign not in (-1,1): raise ValueError('Invalid parameters')
    r=rotation(-sign*eta)
    return r@expm(h*G+sign*2*eta*A)@r

def write(name, columns, rows):
    rows=list(rows)
    if not np.isfinite(np.asarray(rows,dtype=float)).all(): raise ValueError('Nonfinite data')
    with (ROOT/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(rows)

h,eta=1.2,.8
fp,fm=flow(h,eta,1),flow(h,eta,-1)
rp,rm=fp@EY,fm@EY
phase=[]
# phi inner loop; PGFPlots mesh/cols=49.
for theta in np.linspace(0,np.pi,25):
    for phi in np.linspace(0,2*np.pi,49):
        n=np.array([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])
        phase.append((phi/np.pi,theta/np.pi,float(n@(rp-rm))))
write('analytical_spin_phase.csv',['phi_over_pi','theta_over_pi','four_pi_delta_Q'],phase)
for name, f in [('plus',fp),('minus',fm),('reference',np.eye(3))]:
    for k in range(3):
        rows=[]
        for t in np.linspace(0,2*np.pi,161):
            r=np.zeros(3);r[k]=np.cos(t);r[(k+1)%3]=np.sin(t)
            rr=f@r; rows.append(tuple(rr))
        write(f'analytical_{name}_circle{k}.csv',['x','y','z'],rows)
write('analytical_output_states.csv',['label','x','y','z'],[(1,*rp),(-1,*rm),(0,*EY)])
surface=[]
for a in np.linspace(.05,1.5,31):
    for dt in np.linspace(.05,1.5,31):
        delta=float(EZ@(flow(dt,a,1)-flow(dt,a,-1))@EY)
        surface.append((dt,a,-delta))
write('analytical_ordered_surface.csv',['h','eta','minus_delta_mz'],surface)
scales=[]
for eps in np.geomspace(.035,1.2,35):
    magnitude=-float(EZ@(flow(eps,eps,1)-flow(eps,eps,-1))@EY)
    leading=eps**3/3
    scales.append((eps,magnitude,leading,abs(magnitude-leading)))
write('analytical_small_scale.csv',['epsilon','exact','leading','residual'],scales)

# Independent representation consistency: complex Liouville matrix vs real Bloch.
LL=.5*(np.kron(Z.conj(),Z)-np.eye(4))
AA=-.5j*(np.kron(I,X)-np.kron(X.T,I))
maxdiff=0.; minchoi=1.; maxsing=0.; tpres=0.
reflection=np.diag([1.,1.,-1.])
reflection_residual=0.; spectrum_residual=0.; zero_noise_residual=0.
for dt,a in [(0.05,.05),(.2,.6),(.6,.2),(1.2,.8),(1.5,1.5)]:
    f_plus, f_minus=flow(dt,a,1),flow(dt,a,-1)
    reflection_residual=max(reflection_residual,float(np.linalg.norm(f_minus-reflection@f_plus@reflection)))
    spectrum_residual=max(spectrum_residual,abs(float(np.linalg.norm(f_plus@EY)-np.linalg.norm(f_minus@EY))))
    for sign in (-1,1):
        no_noise=rotation(-sign*a)@expm(2*sign*a*A)@rotation(-sign*a)
        zero_noise_residual=max(zero_noise_residual,float(np.linalg.norm(no_noise-np.eye(3))))
        B=flow(dt,a,sign)
        S=expm(-sign*a*AA)@expm(dt*LL+2*sign*a*AA)@expm(-sign*a*AA)
        C=np.zeros((4,4),complex)
        for j in range(2):
            for k in range(2):
                E=np.zeros((2,2),complex); E[j,k]=1
                out=(S@E.reshape(-1,order='F')).reshape((2,2),order='F')
                C[2*j:2*j+2,2*k:2*k+2]=out
        minchoi=min(minchoi,float(np.linalg.eigvalsh((C+C.conj().T)/2).min()))
        maxsing=max(maxsing,float(np.linalg.svd(B,compute_uv=False).max()))
        trace=np.array([1.,0.,0.,1.]); tpres=max(tpres,float(np.linalg.norm(trace@S-trace)))
        for idx,sigma in enumerate(PAULI):
            o=(S@sigma.reshape(-1,order='F')).reshape((2,2),order='F')
            col=np.array([np.trace(p@o).real/2 for p in PAULI])
            maxdiff=max(maxdiff,float(np.max(np.abs(col-B[:,idx]))))
assert maxdiff<1e-12 and minchoi>-1e-12 and maxsing<=1+1e-12 and tpres<1e-12
assert np.allclose(fm,fp.T,atol=1e-14)
assert reflection_residual<1e-13 and spectrum_residual<1e-13 and zero_noise_residual<1e-13
# Exact angle integral of Q normalization follows analytically; Gauss-Legendre check.
z,w=np.polynomial.legendre.leggauss(40)
phis=np.arange(80)*2*np.pi/80
q_integrals=[]
for r in [rp,rm]:
    val=0.
    for zz,ww in zip(z,w):
        ns=np.array([np.sqrt(1-zz*zz)*np.cos(phis),np.sqrt(1-zz*zz)*np.sin(phis),np.full_like(phis,zz)]).T
        val+=ww*np.sum((1+ns@r)/(4*np.pi))*2*np.pi/80
    q_integrals.append(float(val))
assert np.allclose(q_integrals,[1,1],atol=1e-13)
meta={
 'evidence_type':'Deterministic evaluation of a displayed analytical specialization; not a benchmark rerun',
 'model':'L(rho)=(Z rho Z-rho)/2, H=X/2, H0=0; gamma=1, hbar=1',
 'fixed_parameters':{'h':h,'eta':eta,'input_r':[0,1,0]},
 'exact_formula':'F_pm=Rx(-/+eta) exp(h G0 +/-2 eta Ax) Rx(-/+eta)',
 'output_r_plus':rp.tolist(),'output_r_minus':rm.tolist(),
 'polarization_difference':float(EZ@(rp-rm)),
 'Q_normalization':q_integrals,'max_Bloch_Liouville_difference':maxdiff,
 'minimum_tested_Choi_eigenvalue':minchoi,'max_tested_singular_value':maxsing,
 'max_trace_preservation_residual':tpres,
 'max_reflection_symmetry_residual':reflection_residual,
 'max_output_Bloch_length_difference':spectrum_residual,
 'max_zero_noise_identity_residual':zero_noise_residual,
 'surface_grid':{'rows':31,'columns':31,'h':[.05,1.5],'eta':[.05,1.5]},
 'phase_grid':{'rows':25,'columns':49,'theta':[0,'pi'],'phi':[0,'2pi']},
 'interpolation':'Straight grid patches for display only; no inferred experimental samples',
 'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},
 'data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('analytical_*.csv')}
}
(ROOT/'analytical_figure_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps({k:meta[k] for k in ['polarization_difference','Q_normalization','max_Bloch_Liouville_difference','minimum_tested_Choi_eigenvalue']},indent=2))
