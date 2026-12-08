"""Exact algebra checks for the revision; not a rerun of the empirical study."""
import json
from pathlib import Path
import sympy as s
h,q,M,d,x,gam,beta=s.symbols('h q M d x gamma beta', real=True)
y=[x,h,-q,M/s.Integer(2),d+h*q/2]
P=lambda v:v[1]**3*v[3]-2*v[1]**2*v[2]**2-6*v[1]*v[2]*v[4]-6*v[4]**2
poly=s.factor(P(y)); target=(h**3*M-h**2*q**2-12*d**2)/2
assert s.expand(poly-target)==0

def prod(u,v):
 a,b,c,e,f=u; A,B,C,E,F=v
 return tuple(map(s.expand,(a+A,b+B,c+C-a*B,e+E-a*C+a*a*B/2,f+F+a*b*B+a*B*B/2-b*C)))
a=s.symbols('a',real=True)
boundary=prod(prod((a,0,0,0,0),(0,h,0,0,0)),(-a,0,0,0,0))
assert s.expand(P(boundary))==0
printed_boundary_constraint=s.factor(2*boundary[1]*boundary[2]+3*boundary[4])
# Linear Bloch action for transverse coherent rotation and dephasing.
G=s.diag(-gam,-gam,0); O=s.Matrix([[0,0,0],[0,0,-1],[0,1,0]])
K=G*O-O*G; J=K*O-O*K; D=K*G-G*K
assert D==-gam**2*O
assert J*O-O*J==-4*K
c=s.symbols('c',real=True)
Q=s.Matrix([[1,0,0],[0,s.cos(c),-s.sin(c)],[0,s.sin(c),s.cos(c)]])
Gc=s.simplify(Q.T*G*Q)
n=s.Matrix([0,s.sin(c),s.cos(c)])
assert s.simplify(Gc-gam*(n*n.T-s.eye(3)))==s.zeros(3)
assert s.simplify(s.diff(Gc,c).subs(c,0)-K)==s.zeros(3)
assert s.simplify(s.diff(Gc,c,2).subs(c,0)-J)==s.zeros(3)
# Difference for matched h,x,q,M and d reversed, r0=e_y, O=sigma_z.
ez=s.Matrix([0,0,1]);ey=s.Matrix([0,1,0])
obs=s.factor((ez.T*(2*d*D)*ey)[0]); assert obs==-2*gam**2*d
# Explicit affine signed controls: c(t)= +/- a(2t/h-1).
t=s.symbols('t', real=True); cp=a*(2*t/h-1)
qp=s.integrate(cp,(t,0,h)); mp=s.integrate(cp**2,(t,0,h));dp=s.integrate((t-h/2)*cp,(t,0,h))
assert s.simplify(qp)==0 and s.simplify(mp-h*a*a/3)==0 and s.simplify(dp-a*h*h/6)==0
out={'polynomial_bridge':str(poly),'polynomial_bridge_verified':True,'paper2021_boundary_test':{'source':'UCL accepted manuscript of Bellettini-Le Donne (2021), equations 5.1-5.5, Proposition 5.7','word':'exp(a X1) exp(h X2) exp(-a X1)','endpoint':list(map(str,boundary)),'P':str(s.factor(P(boundary))),'printed_extra_constraint':str(printed_boundary_constraint),'status':'apparent boundary discrepancy in inspected accepted manuscript; published PDF unavailable; not asserted as a published erratum'},'bloch_dephasing':{'G':str(G),'Omega':str(O),'K':str(K),'J':str(J),'D':str(D),'fourth_commutator':'[J,Omega] = -4 K','conjugation_checked':True,'observable_difference_leading':str(obs),'affine_plus_moments':list(map(str,[h,0,qp,mp,dp]))},'scope':'Exact symbolic calculations, not independent empirical replication and not proof of publication priority.'}
Path(__file__).with_name('mathematical_bridge_checks.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
