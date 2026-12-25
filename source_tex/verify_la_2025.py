import sympy as sp
import numpy as np
import os

print("=== SYMPY VERIFICATION: 2024-2025(1) HUST Linear Algebra ===")

# 1.1
x = sp.Symbol('x')
M1 = sp.Matrix([[3, -1, x], [x, 2, 5], [1, 4, x]])
d1 = sp.expand(M1.det())
print("1.1 det =", d1, "| coeff(x) =", d1.coeff(x, 1))

# 2.1
print("2.1 tr(A + A^-1) =", sp.Rational(1,1)+2+3 + sp.Rational(1,1)+sp.Rational(1,2)+sp.Rational(1,3))

# 2.2
E31 = sp.Matrix([[1,0,0],[0,1,0],[3,0,1]])
print("2.2 AB^-1 = E31^-1 =", E31.inv().tolist())

# 2.3
A23 = sp.Matrix([[0,0,-1],[0,1,0],[2,0,0]])
print("2.3 det(A) =", A23.det(), "| det(B) = -det(A) =", -A23.det())

# 2.4
OA = sp.Matrix([1,0,-1])
OB = sp.Matrix([1,-2,0])
OC = OA + OB
AB = OB - OA
print("2.4 OC =", OC.tolist(), "AB =", AB.tolist(), "|OC|^2 + |AB|^2 =", OC.dot(OC) + AB.dot(AB))

# 2.5
a, b = sp.symbols('a b')
Q1 = sp.Matrix([[1, a/2], [a/2, 4]])
Q2 = sp.Matrix([[4, 2], [2, b]])
sol25 = sp.solve([Q1.trace() - Q2.trace(), Q1.det() - Q2.det()], [a, b])
print("2.5 solutions (a, b) =", sol25)

# 3
A3 = sp.Matrix([[2,0,0],[0,1,-1],[0,0,1]])
A3_inv = A3.inv()
A3_adj = A3.adjugate()
lhs_mat = A3_adj - A3
print("3 det(A) =", A3.det(), "A^-1 =", A3_inv.tolist(), "A* =", A3_adj.tolist(), "A*-A =", lhs_mat.tolist())
print("3 det(A*-A) =", lhs_mat.det())
X3 = lhs_mat.inv() * (A3_inv + sp.eye(3))
print("3 X =", X3.tolist())
assert A3_adj * X3 == A3 * X3 + A3_inv + sp.eye(3)

# 4
a1 = sp.Matrix([1,2,-1,1])
a2 = sp.Matrix([2,3,-2,0])
a3 = sp.Matrix([0,3,1,5])
a4 = sp.Matrix([-1,4,1,11])
M4 = sp.Matrix.hstack(a1, a2, a3, a4)
rref4, pivots4 = M4.rref()
print("4 rank =", M4.rank(), "pivots =", pivots4, "RREF =", rref4.tolist())
# Express a3, a4 in terms of a1, a2
c_vec = sp.Matrix.hstack(a1, a2).solve_least_squares(a3)
print("4 a3 in (a1,a2):", c_vec.tolist(), "check:", (c_vec[0]*a1 + c_vec[1]*a2 - a3).tolist())
d_vec = sp.Matrix.hstack(a1, a2).solve_least_squares(a4)
print("4 a4 in (a1,a2):", d_vec.tolist(), "check:", (d_vec[0]*a1 + d_vec[1]*a2 - a4).tolist())

# 5
k = sp.Symbol('k')
A5 = sp.Matrix([[0,1,1],[1,0,1],[1,1,0]])
A5_inv = A5.inv()
alpha5 = sp.Matrix([2, k, -1])
print("5 A^-1 =", A5_inv.tolist())
print("5 A eigenvals =", A5.eigenvals())
print("5 A^-1 eigenvals =", A5_inv.eigenvals())
lam = sp.Symbol('lam')
eqs5 = list(A5 * alpha5 - lam * alpha5)
sol5 = sp.solve(eqs5, [k, lam])
print("5 (k, eigval of A) =", sol5)
# Orthogonal diagonalization of A^-1
for val, mult, vecs in A5_inv.eigenvects():
    print(f"5 A^-1 eig={val} mult={mult} vecs={[v.tolist() for v in vecs]}")
# Verify orthonormal basis
u1 = sp.Matrix([1,1,1]) / sp.sqrt(3)
u2 = sp.Matrix([1,-1,0]) / sp.sqrt(2)
u3 = sp.Matrix([1,1,-2]) / sp.sqrt(6)
C5 = sp.Matrix.hstack(u1, u2, u3)
assert sp.simplify(C5.T * C5 - sp.eye(3)) == sp.zeros(3)
print("5 C^T A^-1 C =", sp.simplify(C5.T * A5_inv * C5).tolist())

# 6
l = sp.Symbol('l')
A6 = sp.Matrix([[1,1,1],[1,l,-1],[l,1,1]])
Ab6 = sp.Matrix([[1,1,1,1],[1,l,-1,3],[l,1,1,2-l]])
print("6 det(A6) =", sp.factor(A6.det()))
for lv in [1, -1]:
    print(f"6 at lambda={lv}: rank(A)={A6.subs(l,lv).rank()}, rank(Ab)={Ab6.subs(l,lv).rank()}")
    print("  rref(Ab) =", Ab6.subs(l,lv).rref()[0].tolist())
# Test generic line at lambda = 1
x_, y_, z_, t_ = sp.symbols('x y z t')
sol6 = sp.solve([x_+y_+z_-1, x_+y_-z_-3], [x_, y_, z_])
print("6 line at lam=1:", sol6)
# Test lam=0 (unique intersection)
print("6 point at lam=0:", sp.solve([x_+y_+z_-1, x_-z_-3, y_+z_-2], [x_,y_,z_]))

# 8 numerical sanity check for n=4
a_, b_, xs = 2, 5, [1, 3, 7, 11]
def D_func(xv):
    n = len(xs)
    M = sp.zeros(n, n)
    for i in range(n):
        for j in range(n):
            if i == j: M[i,j] = xs[i] + xv
            elif i < j: M[i,j] = a_ + xv
            else: M[i,j] = b_ + xv
    return M.det()
fx = sp.prod([xi - x for xi in xs])
rhs = (a_ * fx.subs(x, b_) - b_ * fx.subs(x, a_)) / (a_ - b_)
print("8 sanity n=4: D(x) =", sp.expand(D_func(x)), "D(0) =", D_func(0), "RHS =", rhs)
assert D_func(0) == rhs
print("ALL ASSERTIONS PASSED!")
