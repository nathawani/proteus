#ifndef PROTEUS_UNFITTED_H
#define PROTEUS_UNFITTED_H
// Unfitted (cut-cell) finite element building blocks that sit on top of the moment fits of
// equivalent_polynomials.h and know nothing of ADR's storage:
//
//   IFEBasis    the two-sided immersed-finite-element basis of one element cut by an interface (with its unit flux-jump
//               lift): coefficient solve, evaluation at quadrature points, gradients. Built from the cut frame of an
//               equivalent_polynomials::Simplex (the permutation of the nodes and the geometry of the cut), it replaces
//               what used to live inside Simplex behind `useIfemBasis`, so the models that include
//               equivalent_polynomials.h (MCorr, VOF, RDLS, RANS*) no longer carry its storage.
//   IFEFunctions  GeneralizedFunctions_mix (moment fits of H, 1-H, D) plus an IFEBasis, calculated and queried together:
//               the object ADR holds per cut element.
//   FaceMesh, pairFacePoints  the mesh data the face terms read, and the matching of the two sides' quadrature
//               points on an interior face, for any model.
//   faceCutWeights, cutFaceWeights  the moment-fit weights of the two branches on a face Gamma_f cuts (2D edge,
//               3D triangle).
//
// Includes equivalent_polynomials.h and UnfittedKernels.h; uses no pyarray or ADR type, plain pointers and sizes.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "index_type.h"
#include "equivalent_polynomials.h"
#include "UnfittedKernels.h"
#include "cutquadric.h"
#include "cutpair.h"

namespace proteus
{
  namespace unfitted
  {
    // ---- small dense solves for the two-sided basis coefficients (2D) ---------------------------------------------
    // (formerly ifemBasisCoefficients_wrapper.h)

    // Solve A*x = b for a small, fixed-size N x N system via Gauss-Jordan
    // elimination with partial pivoting. A is row-major and destroyed.
    template <int N>
    inline void solveSmallLinearSystem(double A[N * N], double b[N], double x[N])
    {
      for (int col = 0; col < N; col++)
      {
        int piv = col;
        double maxval = fabs(A[col * N + col]);
        for (int r = col + 1; r < N; r++)
        {
          if (fabs(A[r * N + col]) > maxval)
          {
            maxval = fabs(A[r * N + col]);
            piv = r;
          }
        }
        if (piv != col)
        {
          for (int j = 0; j < N; j++)
            std::swap(A[col * N + j], A[piv * N + j]);
          std::swap(b[col], b[piv]);
        }
        const double pivval = A[col * N + col];
        assert(fabs(pivval) > 1.0e-14 && "Singular system in solveSmallLinearSystem");
        const double invPiv = 1.0 / pivval;
        for (int j = col; j < N; j++)
          A[col * N + j] *= invPiv;
        b[col] *= invPiv;
        for (int r = 0; r < N; r++)
        {
          if (r == col)
            continue;
          const double factor = A[r * N + col];
          if (factor != 0.0)
          {
            for (int j = col; j < N; j++)
              A[r * N + j] -= factor * A[col * N + j];
            b[r] -= factor * b[col];
          }
        }
      }
      for (int i = 0; i < N; i++)
        x[i] = b[i];
    }

    // P1 linear basis solver (overload for 3 nodal values)
    //
    // Solves the same constraint system as
    // proteus.ifemBasisCoefficients._solveCoefficients_P1 (nodal
    // interpolation + interface continuity + flux jump), but numerically:
    // the constraint matrix depends only on (x0,y0,nx,ny,ma,mb) -- not on
    // nodal_values -- so this is a plain 6x6 linear solve with no symbolic
    // differentiation and no Python round-trip.
    inline std::array<double, 6> solve_ifem_basis_coefficients(
        int basis_order,
        double x0,
        double y0,
        double nx,
        double ny,
        double ma,
        double mb,
        double jf,
        double Jit00,
        double Jit01,
        double Jit10,
        double Jit11,
        const std::array<double, 3> &nodal_values)
    {
      (void)basis_order; // always 1 for this overload
      const double tx = Jit00 * nx + Jit10 * ny;
      const double ty = Jit01 * nx + Jit11 * ny;

      // unknowns: [a1,a2,a3,b1,b2,b3]
      double A[36] = {
          1., 0., 0., 0., 0., 0.,
          0., 0., 0., 1., 1., 0.,
          0., 0., 0., 1., 0., 1.,
          -1., -x0, 0., 1., x0, 0.,
          -1., 0., -y0, 1., 0., y0,
          0., -ma * tx, -ma * ty, 0., mb * tx, mb * ty};
      double rhs[6] = {nodal_values[0], nodal_values[1], nodal_values[2], 0.0, 0.0, jf};

      double coeffs[6];
      solveSmallLinearSystem<6>(A, rhs, coeffs);

      std::array<double, 6> out;
      for (int i = 0; i < 6; ++i)
      {
        out[i] = coeffs[i];
        if (std::isnan(out[i]) || std::isinf(out[i]))
          throw std::runtime_error("solve_ifem_basis_coefficients (P1) returned NaN or Inf");
      }
      return out;
    }

    // P2 quadratic basis solver (overload for 6 nodal values)
    //
    // Solves the same constraint system as
    // proteus.ifemBasisCoefficients._solveCoefficients_P2 numerically. va/vb
    // are full 2D quadratics, so all constraints (nodal interpolation,
    // interface continuity, flux jump, normal-Laplacian jump) reduce to
    // linear equations in the 12 coefficients with coefficients that are
    // plain algebraic functions of (x0,y0,nx,ny,ma,mb) -- the "symbolic
    // differentiation" in the Python version is just picking off constant
    // polynomial coefficients, so it never needed to happen at runtime.
    inline std::array<double, 12> solve_ifem_basis_coefficients(
        int basis_order,
        double x0,
        double y0,
        double nx,
        double ny,
        double ma,
        double mb,
        double jf,
        double Jit00,
        double Jit01,
        double Jit10,
        double Jit11,
        const std::array<double, 6> &nodal_values)
    {
      (void)basis_order; // always 2 for this overload
      assert(!((x0 == 0.0 && y0 == 0.0) || (x0 == 1.0 && y0 == 0.0) || (x0 == 0.0 && y0 == 1.0)) &&
             "Interface passes through a triangle vertex");
      assert(!(x0 > 0.5 && y0 <= 0.5) &&
             "Invalid interface location for quadratic basis functions (should have been flipped upstream)");

      const double tx = Jit00 * nx + Jit10 * ny;
      const double ty = Jit01 * nx + Jit11 * ny;
      const double v1 = nodal_values[0], v2 = nodal_values[1], v3 = nodal_values[2],
                   v4 = nodal_values[3], v5 = nodal_values[4], v6 = nodal_values[5];

      // unknowns: [a1,a2,a3,a4,a5,a6, b1,b2,b3,b4,b5,b6]
      double A[144] = {0.0};
      double rhs[12] = {0.0};

      // c1: va(0,0) = v1
      A[0 * 12 + 0] = 1.0;
      rhs[0] = v1;

      // c2: vb(1,0) = v2  (x^2 term is 1 at x=1, so b5 contributes)
      A[1 * 12 + 6] = 1.0;
      A[1 * 12 + 7] = 1.0;
      A[1 * 12 + 10] = 1.0;
      rhs[1] = v2;

      // c3: vb(0,1) = v3  (y^2 term is 1 at y=1, so b6 contributes)
      A[2 * 12 + 6] = 1.0;
      A[2 * 12 + 8] = 1.0;
      A[2 * 12 + 11] = 1.0;
      rhs[2] = v3;

      // c4: vb(1/2,0) = v4 if x0<=1/2, else va(1/2,0) = v4
      if (x0 <= 0.5)
      {
        A[3 * 12 + 6] = 1.0;
        A[3 * 12 + 7] = 0.5;
        A[3 * 12 + 10] = 0.25;
      }
      else
      {
        A[3 * 12 + 0] = 1.0;
        A[3 * 12 + 1] = 0.5;
        A[3 * 12 + 4] = 0.25;
      }
      rhs[3] = v4;

      // c5: vb(1/2,1/2) = v5
      A[4 * 12 + 6] = 1.0;
      A[4 * 12 + 7] = 0.5;
      A[4 * 12 + 8] = 0.5;
      A[4 * 12 + 9] = 0.25;
      A[4 * 12 + 10] = 0.25;
      A[4 * 12 + 11] = 0.25;
      rhs[4] = v5;

      // c6: vb(0,1/2) = v6 if y0<=1/2, else va(0,1/2) = v6
      if (y0 <= 0.5)
      {
        A[5 * 12 + 6] = 1.0;
        A[5 * 12 + 8] = 0.5;
        A[5 * 12 + 11] = 0.25;
      }
      else
      {
        A[5 * 12 + 0] = 1.0;
        A[5 * 12 + 2] = 0.5;
        A[5 * 12 + 5] = 0.25;
      }
      rhs[5] = v6;

      // c7: vb(x0,0) - va(x0,0) = 0
      A[6 * 12 + 0] = -1.0;
      A[6 * 12 + 1] = -x0;
      A[6 * 12 + 4] = -x0 * x0;
      A[6 * 12 + 6] = 1.0;
      A[6 * 12 + 7] = x0;
      A[6 * 12 + 10] = x0 * x0;

      // c8: vb(0,y0) - va(0,y0) = 0
      A[7 * 12 + 0] = -1.0;
      A[7 * 12 + 2] = -y0;
      A[7 * 12 + 5] = -y0 * y0;
      A[7 * 12 + 6] = 1.0;
      A[7 * 12 + 8] = y0;
      A[7 * 12 + 11] = y0 * y0;

      // c9: vb(x0/2,y0/2) - va(x0/2,y0/2) = 0
      A[8 * 12 + 0] = -1.0;
      A[8 * 12 + 1] = -0.5 * x0;
      A[8 * 12 + 2] = -0.5 * y0;
      A[8 * 12 + 3] = -0.25 * x0 * y0;
      A[8 * 12 + 4] = -0.25 * x0 * x0;
      A[8 * 12 + 5] = -0.25 * y0 * y0;
      A[8 * 12 + 6] = 1.0;
      A[8 * 12 + 7] = 0.5 * x0;
      A[8 * 12 + 8] = 0.5 * y0;
      A[8 * 12 + 9] = 0.25 * x0 * y0;
      A[8 * 12 + 10] = 0.25 * x0 * x0;
      A[8 * 12 + 11] = 0.25 * y0 * y0;

      // c10: mb*flux_b(x0,0) - ma*flux_a(x0,0) = jf
      A[9 * 12 + 1] = -ma * tx;
      A[9 * 12 + 2] = -ma * ty;
      A[9 * 12 + 3] = -ma * x0 * ty;
      A[9 * 12 + 4] = -ma * 2.0 * x0 * tx;
      A[9 * 12 + 7] = mb * tx;
      A[9 * 12 + 8] = mb * ty;
      A[9 * 12 + 9] = mb * x0 * ty;
      A[9 * 12 + 10] = mb * 2.0 * x0 * tx;
      rhs[9] = jf;

      // c11: mb*flux_b(0,y0) - ma*flux_a(0,y0) = jf
      A[10 * 12 + 1] = -ma * tx;
      A[10 * 12 + 2] = -ma * ty;
      A[10 * 12 + 3] = -ma * y0 * tx;
      A[10 * 12 + 5] = -ma * 2.0 * y0 * ty;
      A[10 * 12 + 7] = mb * tx;
      A[10 * 12 + 8] = mb * ty;
      A[10 * 12 + 9] = mb * y0 * tx;
      A[10 * 12 + 11] = mb * 2.0 * y0 * ty;
      rhs[10] = jf;

      // c12: mb*vb_nn(x0/2,y0/2) - ma*va_nn(x0/2,y0/2) = 0
      // (va_nn/vb_nn are constant over the element for a quadratic, so the
      // evaluation point doesn't actually matter)
      A[11 * 12 + 3] = -ma * 2.0 * tx * ty;
      A[11 * 12 + 4] = -ma * 2.0 * tx * tx;
      A[11 * 12 + 5] = -ma * 2.0 * ty * ty;
      A[11 * 12 + 9] = mb * 2.0 * tx * ty;
      A[11 * 12 + 10] = mb * 2.0 * tx * tx;
      A[11 * 12 + 11] = mb * 2.0 * ty * ty;

      double coeffs[12];
      solveSmallLinearSystem<12>(A, rhs, coeffs);

      std::array<double, 12> out;
      for (int i = 0; i < 12; ++i)
      {
        out[i] = coeffs[i];
        if (std::isnan(out[i]) || std::isinf(out[i]))
          throw std::runtime_error("solve_ifem_basis_coefficients (P2) returned NaN or Inf");
      }
      return out;
    }

    // The two-sided P1 IFEM basis on a tetrahedron, in closed form (C44 phase 2; math plan section 2.1).
    //
    // With phi the P1 level set (phi < 0 is branch a, coefficient ma; phi > 0 is branch b, coefficient mb),
    // psi^+ = sum_{phi_j > 0} phi_j lambda_j and psi^- = phi - psi^+, the basis function of node i is
    //     v_i^a = lambda_i - c_i psi^+,      v_i^b = lambda_i + c_i psi^-,
    //     c_i   = (ma - mb) grad(lambda_i).grad(phi) / D,
    //     D     = mb grad(psi^-).grad(phi) + ma grad(psi^+).grad(phi).
    // Both pieces take the value delta_ij at node j (psi^+ vanishes at a negative node, psi^- at a positive
    // one), they differ by c_i phi (so [v] = 0 on the whole planar cut, for the 1-3, 3-1 and 2-2 splits),
    // and mb dv^b/dn - ma dv^a/dn = 0 by construction; sum_i c_i = 0 gives a partition of unity. The unit
    // flux-jump lift (zero nodal values, mb d(l^b)/dn - ma d(l^a)/dn = 1, n = grad(phi)/|grad(phi)|) has
    // the same denominator: l^a = -cJ psi^+, l^b = cJ psi^-, cJ = |grad(phi)| / D.
    //
    // The basis exists iff D != 0. D > 0 whenever every dihedral angle between a positive and a negative
    // vertex's faces is at most 90 degrees; on an obtuse tetrahedron D vanishes at particular contrasts.
    // That case throws (ifem_singular_error); assert() is compiled out and would give garbage. A zero
    // vertex value counts for neither side; the result does not depend on which side it is given.
    struct ifem_singular_error : public std::runtime_error
    {
      ifem_singular_error(const std::string &what) : std::runtime_error(what) {}
    };
    // |D| below this times max(ma, mb) |grad phi|^2 is "singular". On a tetrahedron without obtuse dihedral
    // angles D/|grad phi|^2 >= min(ma, mb), so the test only trips for a contrast above 1e10 there.
    static constexpr double ifem_singular_tol = 1.0e-10;

    template <int nSpace, int nP_ifem, int nQ, int nEBQ>
    class IFEBasis
    {
    public:
      using CutFrame = equivalent_polynomials::CutFrame;

      // Coefficients of the basis and of the lift for the cut described by `fr`; ma, mb are the coefficients of branch
      // a (phi < 0) and b (phi > 0). Cells the interface only touches (fr.corner, fr.edge) get the ordinary basis.
      inline void calculate_coefficients(const CutFrame &fr, const double ma, const double mb)
      {
        if constexpr (nSpace == 3)
          calculate_coefficients_tet(fr, ma, mb);
        else
          calculate_coefficients_2d(fr, ma, mb);
      }

      // Evaluate the basis (and the lift) at the quadrature points of an element (or of its faces) and make point 0
      // current. xi_q holds nPoints permuted reference points (nSpace each, packed).
      inline void evaluate_points(const CutFrame &fr, const double *xi_q, const int nPoints, const bool isBoundary)
      {
        for (int q = 0; q < nPoints; q++)
        {
          const double *xi = &xi_q[q * nSpace];
          double *va = isBoundary ? &_va_ebq[q * nP_ifem] : &_va[q * nP_ifem];
          double *vb = isBoundary ? &_vb_ebq[q * nP_ifem] : &_vb[q * nP_ifem];
          calculate_basis(xi, va, vb);
          if (isBoundary)
            calculate_basis_gradients(fr, xi, &_va_x_ebq[q * nP_ifem], &_va_y_ebq[q * nP_ifem], &_va_z_ebq[q * nP_ifem], &_vb_x_ebq[q * nP_ifem], &_vb_y_ebq[q * nP_ifem], &_vb_z_ebq[q * nP_ifem]);
          else
            calculate_basis_gradients(fr, xi, &_va_x[q * nP_ifem], &_va_y[q * nP_ifem], &_va_z[q * nP_ifem], &_vb_x[q * nP_ifem], &_vb_y[q * nP_ifem], &_vb_z[q * nP_ifem]);
          calculate_lift(fr, xi, isBoundary ? &_psi_ebq[q * 8] : &_psi[q * 8]);
        }
        cut = !(fr.edge == -1 || fr.corner == -1 || fr.edge == 1 || fr.corner == 1);
        if (isBoundary)
          set_boundary_quad(0);
        else
          set_quad(0);
      }

      inline void set_quad(unsigned int q)
      {
        assert(q < nQ);
        // basis functions already adjusted for inside_out
        for (int i = 0; i < nP_ifem; i++)
        {
          _va_q[i] = _va[q * nP_ifem + i];
          _vb_q[i] = _vb[q * nP_ifem + i];
          _va_x_q[i] = _va_x[q * nP_ifem + i];
          _va_y_q[i] = _va_y[q * nP_ifem + i];
          _va_z_q[i] = _va_z[q * nP_ifem + i];
          _vb_x_q[i] = _vb_x[q * nP_ifem + i];
          _vb_y_q[i] = _vb_y[q * nP_ifem + i];
          _vb_z_q[i] = _vb_z[q * nP_ifem + i];
        }
        for (int i = 0; i < 8; i++)
          _psi_q[i] = cut ? _psi[q * 8 + i] : 0.0;
      }

      inline void set_boundary_quad(unsigned int ebq)
      {
        assert(ebq < nEBQ);
        for (int i = 0; i < nP_ifem; i++)
        {
          _va_q[i] = _va_ebq[ebq * nP_ifem + i];
          _vb_q[i] = _vb_ebq[ebq * nP_ifem + i];
          _va_x_q[i] = _va_x_ebq[ebq * nP_ifem + i];
          _va_y_q[i] = _va_y_ebq[ebq * nP_ifem + i];
          _vb_x_q[i] = _vb_x_ebq[ebq * nP_ifem + i];
          _vb_y_q[i] = _vb_y_ebq[ebq * nP_ifem + i];
          _va_z_q[i] = _va_z_ebq[ebq * nP_ifem + i];
          _vb_z_q[i] = _vb_z_ebq[ebq * nP_ifem + i];
        }
        for (int i = 0; i < 8; i++)
          _psi_q[i] = cut ? _psi_ebq[ebq * 8 + i] : 0.0;
      }

      inline double VA(int i) { return _va_q[i]; };
      inline double VA_x(int i) { return _va_x_q[i]; };
      inline double VA_y(int i) { return _va_y_q[i]; };
      inline double VA_z(int i) { return _va_z_q[i]; };
      inline double VB(int i) { return _vb_q[i]; };
      inline double VB_x(int i) { return _vb_x_q[i]; };
      inline double VB_y(int i) { return _vb_y_q[i]; };
      inline double VB_z(int i) { return _vb_z_q[i]; };
      // Unit flux-jump lift psi (branch a / branch b, value and physical gradient) at the current
      // quadrature point: zero at every node, continuous across the interface, and
      // mb*dpsi_b/dn - ma*dpsi_a/dn = 1 with n the interface normal (from branch a to branch b).
      // The basis itself is always built for a homogeneous flux jump; a prescribed jump J_f is
      // represented by adding J_f*psi to the trial function once (like the solution-jump lift).
      inline double PSIA() { return _psi_q[0]; };
      inline double PSIA_x() { return _psi_q[1]; };
      inline double PSIA_y() { return _psi_q[2]; };
      inline double PSIA_z() { return _psi_q[3]; };
      inline double PSIB() { return _psi_q[4]; };
      inline double PSIB_x() { return _psi_q[5]; };
      inline double PSIB_y() { return _psi_q[6]; };
      inline double PSIB_z() { return _psi_q[7]; };

    private:
      // false on a cell the interface only touches (edge/corner): the lift is then zero
      bool cut = true;
      // the arrays VA()/VB()/VA_x()/... hand straight back to the caller
      double _va_q[nP_ifem] = {}, _vb_q[nP_ifem] = {}, _va_x_q[nP_ifem] = {}, _va_y_q[nP_ifem] = {}, _va_z_q[nP_ifem] = {},
             _vb_x_q[nP_ifem] = {}, _vb_y_q[nP_ifem] = {}, _vb_z_q[nP_ifem] = {};
      // coefficients in the monomials 1, xi, eta, xi*eta, xi^2, eta^2 (2D) or 1, xi, eta, zeta (3D P1, the first four)
      double _a1[nP_ifem] = {}, _a2[nP_ifem] = {}, _a3[nP_ifem] = {}, _b1[nP_ifem] = {}, _b2[nP_ifem] = {}, _b3[nP_ifem] = {};
      double _a4[nP_ifem] = {}, _a5[nP_ifem] = {}, _a6[nP_ifem] = {}, _b4[nP_ifem] = {}, _b5[nP_ifem] = {}, _b6[nP_ifem] = {};
      // unit flux-jump lift: coefficients (same monomial order) and values/gradients
      // [psi_a, psi_a_x, psi_a_y, psi_a_z, psi_b, psi_b_x, psi_b_y, psi_b_z] at the quadrature points (z is zero in 2D)
      double _lift_a[6] = {0., 0., 0., 0., 0., 0.}, _lift_b[6] = {0., 0., 0., 0., 0., 0.};
      double _psi[nQ * 8] = {}, _psi_ebq[nEBQ * 8] = {}, _psi_q[8] = {0., 0., 0., 0., 0., 0., 0., 0.};
      double _va[nQ * nP_ifem] = {}, _vb[nQ * nP_ifem] = {};
      double _va_ebq[nEBQ * nP_ifem] = {}, _vb_ebq[nEBQ * nP_ifem] = {};
      double _va_x[nQ * nP_ifem] = {}, _va_y[nQ * nP_ifem] = {}, _va_z[nQ * nP_ifem] = {}, _vb_x[nQ * nP_ifem] = {}, _vb_y[nQ * nP_ifem] = {}, _vb_z[nQ * nP_ifem] = {};
      double _va_x_ebq[nEBQ * nP_ifem] = {}, _va_y_ebq[nEBQ * nP_ifem] = {}, _va_z_ebq[nEBQ * nP_ifem] = {}, _vb_x_ebq[nEBQ * nP_ifem] = {}, _vb_y_ebq[nEBQ * nP_ifem] = {}, _vb_z_ebq[nEBQ * nP_ifem] = {};

      inline void calculate_coefficients_2d(const CutFrame &fr, const double ma, const double mb)
      {
    assert(nSpace == 2);
    assert(nSpace + 1 == 3);
    // fr.normal is the normal after Simplex's inside_out flip; for inside_out the solve below wants the flipped
    // one and for not inside_out the plain one, i.e. exactly fr.normal
    double nx = fr.normal[0], ny = fr.normal[1];
    double Jit00 = fr.inv_Jac[0 * nSpace + 0],
           Jit01 = fr.inv_Jac[1 * nSpace + 0],
           Jit10 = fr.inv_Jac[0 * nSpace + 1],
           Jit11 = fr.inv_Jac[1 * nSpace + 1];
    double x0 = fr.X_0[0],
           y0 = fr.X_0[1];
    const double *vall = nullptr;


    switch (nP_ifem)
    {
    case 3:
    {
      static const double vall_p1[9] = {
          1., 0., 0.,
          0., 1., 0.,
          0., 0., 1.};
      vall = vall_p1;
      for (int j = 0; j < 3; j++)
      {
        int i = fr.permutation[j];
        double v[3] = {0.0, 0.0, 0.0};
        v[0] = vall[j * 3 + 0];
        v[1] = vall[j * 3 + 1];
        v[2] = vall[j * 3 + 2];

        if (fr.corner || fr.edge)
        {
          _a1[i] = v[0];
          _a2[i] = -v[0] + v[1];
          _a3[i] = -v[0] + v[2];
          _b1[i] = v[0];
          _b2[i] = -v[0] + v[1];
          _b3[i] = -v[0] + v[2];
        }
        else
        {
          // nathawani: Implement inside out case directly here.
          const std::array<double, 3> nodal_values = {v[0], v[1], v[2]};
          if (fr.inside_out)
          {
            const std::array<double, 6> coeffs = solve_ifem_basis_coefficients(
              1, x0, y0, nx, ny, mb, ma, 0.0, Jit00, Jit01, Jit10, Jit11, nodal_values);
              
            _b1[i] = coeffs[0];
            _b2[i] = coeffs[1];
            _b3[i] = coeffs[2];
            _a1[i] = coeffs[3];
            _a2[i] = coeffs[4];
            _a3[i] = coeffs[5];
          }
          else
          {

            const std::array<double, 6> coeffs = solve_ifem_basis_coefficients(
              1, x0, y0, nx, ny, ma, mb, 0.0, Jit00, Jit01, Jit10, Jit11, nodal_values);
            
            _a1[i] = coeffs[0];
            _a2[i] = coeffs[1];
            _a3[i] = coeffs[2];
            _b1[i] = coeffs[3];
            _b2[i] = coeffs[4];
            _b3[i] = coeffs[5];
          }
        }
      }
      break;
    }
    case 6:
    {
      static const double vall_p2[36] = {
          1., 0., 0., 0., 0., 0.,
          0., 1., 0., 0., 0., 0.,
          0., 0., 1., 0., 0., 0.,
          0., 0., 0., 1., 0., 0.,
          0., 0., 0., 0., 1., 0.,
          0., 0., 0., 0., 0., 1.};
      vall = vall_p2;
      
      for (int j = 0; j < 6; j++)
      {
        int i = fr.permutation[j];
        double v[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};//, grad_va[2] = {0.0, 0.0}, grad_vb[2] = {0.0, 0.0}, grad_va_ref[2] = {0.0, 0.0}, grad_vb_ref[2] = {0.0, 0.0};

        v[0] = vall[j * 6 + 0];
        v[1] = vall[j * 6 + 1];
        v[2] = vall[j * 6 + 2];
        v[3] = vall[j * 6 + 3];
        v[4] = vall[j * 6 + 4];
        v[5] = vall[j * 6 + 5];

         if (fr.corner || fr.edge)
        {
          _a1[i] = v[0];
            _a2[i] = - 3 * v[0] - v[1] + 4 * v[3];
            _a3[i] = - 3 * v[0] - v[2] + 4 * v[5];
            _a4[i] = 4 * v[0] - 4 * v[3] + 4 * v[4] - 4 * v[5];
            _a5[i] = 2 * v[0] + 2 * v[1] - 4 * v[3];
            _a6[i] = 2 * v[0] + 2 * v[2] - 4 * v[5];
          _b1[i] = v[0];
            _b2[i] = - 3 * v[0] - v[1] + 4 * v[3];
            _b3[i] = - 3 * v[0] - v[2] + 4 * v[5];
            _b4[i] = 4 * v[0] - 4 * v[3] + 4 * v[4] - 4 * v[5];
            _b5[i] = 2 * v[0] + 2 * v[1] - 4 * v[3];
            _b6[i] = 2 * v[0] + 2 * v[2] - 4 * v[5]; 
        }
        else
        {
          if (fr.inside_out)
          {
             const std::array<double, 6> nodal_values = {v[0], v[1], v[2], v[3], v[4], v[5]};
             const std::array<double, 12> coeffs = solve_ifem_basis_coefficients(
              2, x0, y0, nx, ny, mb, ma, 0.0, Jit00, Jit01, Jit10, Jit11, nodal_values);
            
            _b1[i] = coeffs[0];
            _b2[i] = coeffs[1];
            _b3[i] = coeffs[2];
            _b4[i] = coeffs[3];
            _b5[i] = coeffs[4];
            _b6[i] = coeffs[5];
            _a1[i] = coeffs[6];
            _a2[i] = coeffs[7];
            _a3[i] = coeffs[8];
            _a4[i] = coeffs[9];
            _a5[i] = coeffs[10];
            _a6[i] = coeffs[11];
          }
          else
          {
            const std::array<double, 6> nodal_values = {v[0], v[1], v[2], v[3], v[4], v[5]};
            const std::array<double, 12> coeffs = solve_ifem_basis_coefficients(
              2, x0, y0, nx, ny, ma, mb, 0.0, Jit00, Jit01, Jit10, Jit11, nodal_values);

              _a1[i] = coeffs[0];
              _a2[i] = coeffs[1];
              _a3[i] = coeffs[2];
              _a4[i] = coeffs[3];
              _a5[i] = coeffs[4];
              _a6[i] = coeffs[5];
              _b1[i] = coeffs[6];
              _b2[i] = coeffs[7];
              _b3[i] = coeffs[8];
              _b4[i] = coeffs[9];
              _b5[i] = coeffs[10];
              _b6[i] = coeffs[11];
          }
        }
      }
      break;
    }
    default:
      throw std::runtime_error("Simplex::_calculate_coefficients not implemented for order > 2");
    }
    // Unit flux-jump lift: zero nodal values, flux jump 1. The solve is linear in (nodal values,
    // jf), so a basis built with jf != 0 would carry one copy of this function per basis function;
    // it is kept separate and added once by the caller, scaled by the prescribed jump.
    for (int i = 0; i < 6; i++)
    {
      _lift_a[i] = 0.0;
      _lift_b[i] = 0.0;
    }
    if (!(fr.corner || fr.edge))
    {
      // The solver imposes  m_second*dpsi_second/dn_s - m_first*dpsi_first/dn_s = jf  with
      // n_s = +-level_set_normal, and level_set_normal is the cut tangent rotated by 90 degrees: its
      // sign follows the order of the cut points, not the direction of phi. (The homogeneous basis
      // never notices.) In both fr.inside_out branches the physical jump from a (phi<0) to b (phi>0) is
      // jf*sign(level_set_normal . grad phi), so that sign is passed as jf for a unit jump.
      // the cut normal before the inside_out flip (the lift sign is defined against it)
      const double n0[2] = {fr.inside_out ? -fr.normal[0] : fr.normal[0], fr.inside_out ? -fr.normal[1] : fr.normal[1]};
      const double gphi_ref[2] = {fr.phi[1] - fr.phi[0], fr.phi[2] - fr.phi[0]};
      double n_dot_gphi = 0.0;
      for (int I = 0; I < 2; I++)
      {
        double g = 0.0;
        for (int J = 0; J < 2; J++)
          g += fr.inv_Jac[J * nSpace + I] * gphi_ref[J];
        n_dot_gphi += g * n0[I];
      }
      const double jf_unit = (n_dot_gphi >= 0.0) ? 1.0 : -1.0;
      double *first = fr.inside_out ? _lift_b : _lift_a, *second = fr.inside_out ? _lift_a : _lift_b;
      const double m_first = fr.inside_out ? mb : ma, m_second = fr.inside_out ? ma : mb;
      if (nP_ifem == 3)
      {
        const std::array<double, 3> zero = {0., 0., 0.};
        const std::array<double, 6> c = solve_ifem_basis_coefficients(
            1, x0, y0, nx, ny, m_first, m_second, jf_unit, Jit00, Jit01, Jit10, Jit11, zero);
        for (int i = 0; i < 3; i++)
        {
          first[i] = c[i];
          second[i] = c[3 + i];
        }
      }
      else if (nP_ifem == 6)
      {
        const std::array<double, 6> zero = {0., 0., 0., 0., 0., 0.};
        const std::array<double, 12> c = solve_ifem_basis_coefficients(
            2, x0, y0, nx, ny, m_first, m_second, jf_unit, Jit00, Jit01, Jit10, Jit11, zero);
        for (int i = 0; i < 6; i++)
        {
          first[i] = c[i];
          second[i] = c[6 + i];
        }
      }
    }
      }

      inline void calculate_coefficients_tet(const CutFrame &fr, const double ma, const double mb)
      {
    static_assert(nSpace == 3, "the closed-form tetrahedron basis");
    if (nP_ifem != 4)
      throw std::runtime_error("Simplex: the two-sided IFEM basis on tetrahedra is implemented for P1 only");
    for (int i = 0; i < 6; i++)
    {
      _lift_a[i] = 0.0;
      _lift_b[i] = 0.0;
    }
    if (fr.corner || fr.edge)
    {
      // not cut: the interface touches the element only at a vertex, edge or face; both branches are the
      // ordinary linear basis
      for (int j = 0; j < 4; j++)
      {
        const int i = fr.permutation[j];
        const double v[4] = {j == 0 ? 1.0 : 0.0, j == 1 ? 1.0 : 0.0, j == 2 ? 1.0 : 0.0, j == 3 ? 1.0 : 0.0};
        _a1[i] = v[0];
        _a2[i] = v[1] - v[0];
        _a3[i] = v[2] - v[0];
        _a4[i] = v[3] - v[0];
        _b1[i] = _a1[i];
        _b2[i] = _a2[i];
        _b3[i] = _a3[i];
        _b4[i] = _a4[i];
      }
      return;
    }
    // physical gradients of the barycentric coordinates in the permuted ordering: lambda_{k+1} = xi_k
    double g[4][3];
    for (int k = 0; k < 3; k++)
      for (int I = 0; I < 3; I++)
        g[k + 1][I] = fr.inv_Jac[k * 3 + I];
    for (int I = 0; I < 3; I++)
      g[0][I] = -(g[1][I] + g[2][I] + g[3][I]);
    double gphi[3] = {0., 0., 0.}, gpsi[3] = {0., 0., 0.}, psi[4];
    for (int j = 0; j < 4; j++)
    {
      psi[j] = fr.phi[j] > 0.0 ? fr.phi[j] : 0.0;
      for (int I = 0; I < 3; I++)
      {
        gphi[I] += fr.phi[j] * g[j][I];
        gpsi[I] += psi[j] * g[j][I];
      }
    }
    const double gg = gphi[0] * gphi[0] + gphi[1] * gphi[1] + gphi[2] * gphi[2];
    const double s_plus = gpsi[0] * gphi[0] + gpsi[1] * gphi[1] + gpsi[2] * gphi[2]; // grad(psi^+).grad(phi)
    const double D = mb * (gg - s_plus) + ma * s_plus;
    if (!(gg > 0.0) || !(std::fabs(D) >= ifem_singular_tol * std::max(std::fabs(ma), std::fabs(mb)) * gg))
    {
      std::ostringstream msg;
      msg << std::setprecision(6) << "the two-sided P1 IFEM basis does not exist on this tetrahedron: D = mb grad(psi-).grad(phi) + ma "
          << "grad(psi+).grad(phi) = " << D << " (|grad phi|^2 = " << gg << ", s = grad(psi+).grad(phi)/|grad phi|^2 = "
          << (gg > 0.0 ? s_plus / gg : 0.0) << ", ma = " << ma << ", mb = " << mb
          << "). A tetrahedron with a dihedral angle above 90 degrees is singular at the contrast ma/mb = 1 - 1/s; use a mesh without obtuse "
          << "dihedral angles (e.g. structured tetrahedra) or a different contrast.";
      throw ifem_singular_error(msg.str());
    }
    const double cJ = std::sqrt(gg) / D;
    for (int j = 0; j < 4; j++)
    {
      const int i = fr.permutation[j];
      const double c_j = (ma - mb) * (g[j][0] * gphi[0] + g[j][1] * gphi[1] + g[j][2] * gphi[2]) / D;
      // nodal values of the two pieces at the permuted nodes k
      double wa[4], wb[4];
      for (int k = 0; k < 4; k++)
      {
        wa[k] = (k == j ? 1.0 : 0.0) - c_j * psi[k];
        wb[k] = (k == j ? 1.0 : 0.0) + c_j * (fr.phi[k] - psi[k]);
      }
      _a1[i] = wa[0];
      _a2[i] = wa[1] - wa[0];
      _a3[i] = wa[2] - wa[0];
      _a4[i] = wa[3] - wa[0];
      _b1[i] = wb[0];
      _b2[i] = wb[1] - wb[0];
      _b3[i] = wb[2] - wb[0];
      _b4[i] = wb[3] - wb[0];
    }
    // unit flux-jump lift, coefficients in 1, xi, eta, zeta
    double la[4], lb[4];
    for (int k = 0; k < 4; k++)
    {
      la[k] = -cJ * psi[k];
      lb[k] = cJ * (fr.phi[k] - psi[k]);
    }
    _lift_a[0] = la[0];
    _lift_a[1] = la[1] - la[0];
    _lift_a[2] = la[2] - la[0];
    _lift_a[3] = la[3] - la[0];
    _lift_b[0] = lb[0];
    _lift_b[1] = lb[1] - lb[0];
    _lift_b[2] = lb[2] - lb[0];
    _lift_b[3] = lb[3] - lb[0];
      }

      inline void calculate_lift(const CutFrame &fr, const double *xi, double *psi)
      {
    const double *c[2] = {_lift_a, _lift_b};
    for (int s = 0; s < 2; s++)
    {
      const double *a = c[s];
      double val, g_ref[3] = {0.0, 0.0, 0.0};
      if constexpr (nSpace == 3)
      {
        val = a[0] + a[1] * xi[0] + a[2] * xi[1] + a[3] * xi[2];
        g_ref[0] = a[1];
        g_ref[1] = a[2];
        g_ref[2] = a[3];
      }
      else
      {
        val = a[0] + a[1] * xi[0] + a[2] * xi[1] + a[3] * xi[0] * xi[1] + a[4] * xi[0] * xi[0] + a[5] * xi[1] * xi[1];
        g_ref[0] = a[1] + a[3] * xi[1] + 2.0 * a[4] * xi[0];
        g_ref[1] = a[2] + a[3] * xi[0] + 2.0 * a[5] * xi[1];
      }
      double g[3] = {0.0, 0.0, 0.0};
      for (int I = 0; I < nSpace && I < 3; I++)
        for (int J = 0; J < nSpace && J < 3; J++)
          g[I] += fr.inv_Jac[J * nSpace + I] * g_ref[J];
      psi[4 * s + 0] = val;
      psi[4 * s + 1] = g[0];
      psi[4 * s + 2] = g[1];
      psi[4 * s + 3] = g[2];
    }
      }

      inline void calculate_basis(const double *xi, double *va, double *vb)
      {
    // Switch on nP_ifem to compute basis functions at given xi
    if constexpr (nSpace == 3)
    {
      // P1 on a tetrahedron (the only 3D order implemented)
      for (int i = 0; i < nP_ifem; i++)
      {
        va[i] = _a1[i] + _a2[i] * xi[0] + _a3[i] * xi[1] + _a4[i] * xi[2];
        vb[i] = _b1[i] + _b2[i] * xi[0] + _b3[i] * xi[1] + _b4[i] * xi[2];
      }
      return;
    }
    switch (nP_ifem)
    {
    case 3:
      for (int i = 0; i < nP_ifem; i++)
      {
        va[i] = _a1[i] + _a2[i] * xi[0] + _a3[i] * xi[1];
        vb[i] = _b1[i] + _b2[i] * xi[0] + _b3[i] * xi[1];

                 
      }
      break;
    case 6:
      for (int i = 0; i < nP_ifem; i++)
      {
        va[i] = _a1[i] + _a2[i] * xi[0] + _a3[i] * xi[1] + _a4[i] * xi[0] * xi[1] + _a5[i] * xi[0] * xi[0] + _a6[i] * xi[1] * xi[1];
        vb[i] = _b1[i] + _b2[i] * xi[0] + _b3[i] * xi[1] + _b4[i] * xi[0] * xi[1] + _b5[i] * xi[0] * xi[0] + _b6[i] * xi[1] * xi[1];

                 

      }
      break;
    default:
      throw std::runtime_error("Simplex::_calculate_basis not implemented for order > 2");
    }
      }

      inline void calculate_basis_gradients(const CutFrame &fr, const double *xi, double *va_x, double *va_y, double *va_z, double *vb_x, double *vb_y, double *vb_z)
      {
    // Switch on nP_ifem to compute basis functions gradients at given xi
    if constexpr (nSpace == 3)
    {
      // P1 on a tetrahedron: constant reference gradients (a2, a3, a4)
      for (int i = 0; i < nP_ifem; i++)
      {
        const double ga_ref[3] = {_a2[i], _a3[i], _a4[i]}, gb_ref[3] = {_b2[i], _b3[i], _b4[i]};
        double ga[3] = {0.0, 0.0, 0.0}, gb[3] = {0.0, 0.0, 0.0};
        for (int I = 0; I < 3; I++)
          for (int J = 0; J < 3; J++)
          {
            ga[I] += fr.inv_Jac[J * 3 + I] * ga_ref[J];
            gb[I] += fr.inv_Jac[J * 3 + I] * gb_ref[J];
          }
        va_x[i] = ga[0];
        va_y[i] = ga[1];
        va_z[i] = ga[2];
        vb_x[i] = gb[0];
        vb_y[i] = gb[1];
        vb_z[i] = gb[2];
      }
      return;
    }
    switch (nP_ifem)
    {
      case 3:
      for (int i = 0; i < nP_ifem; i++)
      {
        double grad_va[2] = {0.0, 0.0}, grad_vb[2] = {0.0, 0.0}, grad_va_ref[2] = {0.0, 0.0}, grad_vb_ref[2] = {0.0, 0.0};

        grad_va_ref[0] = _a2[i];
        grad_va_ref[1] = _a3[i];
        grad_vb_ref[0] = _b2[i];
        grad_vb_ref[1] = _b3[i];
        for (int I = 0; I < nSpace; I++)
        {
          for (int J = 0; J < nSpace; J++)
          {
            grad_va[I] += fr.inv_Jac[J * nSpace + I] * grad_va_ref[J];
            grad_vb[I] += fr.inv_Jac[J * nSpace + I] * grad_vb_ref[J];
          }
        }
        va_x[i] = grad_va[0];
        va_y[i] = grad_va[1];
        va_z[i] = 0.0;
        vb_x[i] = grad_vb[0];
        vb_y[i] = grad_vb[1];
        vb_z[i] = 0.0;


      }
      break;
    case 6:
      for (int i = 0; i < nP_ifem; i++)
      {
        double grad_va[2] = {0.0, 0.0}, grad_vb[2] = {0.0, 0.0}, grad_va_ref[2] = {0.0, 0.0}, grad_vb_ref[2] = {0.0, 0.0};

        grad_va_ref[0] = _a2[i] + _a4[i] * xi[1] + 2.0 * _a5[i] * xi[0];
        grad_va_ref[1] = _a3[i] + _a4[i] * xi[0] + 2.0 * _a6[i] * xi[1];
        grad_vb_ref[0] = _b2[i] + _b4[i] * xi[1] + 2.0 * _b5[i] * xi[0];
        grad_vb_ref[1] = _b3[i] + _b4[i] * xi[0] + 2.0 * _b6[i] * xi[1];


        for (int I = 0; I < nSpace; I++)
        {
          for (int J = 0; J < nSpace; J++)
          {
            grad_va[I] += fr.inv_Jac[J * nSpace + I] * grad_va_ref[J];
            grad_vb[I] += fr.inv_Jac[J * nSpace + I] * grad_vb_ref[J];
          }
        }
        va_x[i] = grad_va[0];
        va_y[i] = grad_va[1];
        va_z[i] = 0.0;
        vb_x[i] = grad_vb[0];
        vb_y[i] = grad_vb[1];
        vb_z[i] = 0.0;
      }
      break;
    default:
      throw std::runtime_error("Simplex::_calculate_basis_gradients not implemented for order > 2");
    }
      }
    };

    // GeneralizedFunctions_mix (the moment fits of H, 1-H, D of the cut) together with the two-sided IFE basis of the
    // same cut, calculated and queried as one object: calculate() fits and then builds the basis, set_quad() and
    // set_boundary_quad() select a quadrature point for both. This is the object ADR holds per cut element; the models
    // that need only the moment fit use GeneralizedFunctions_mix alone and carry no basis storage.
    template <int nSpace, int nP_ifem, int nP, int nQ, int nEBQ>
    class IFEFunctions : public equivalent_polynomials::GeneralizedFunctions_mix<nSpace, nP_ifem, nP, nQ, nEBQ, true>
    {
    public:
      using Base = equivalent_polynomials::GeneralizedFunctions_mix<nSpace, nP_ifem, nP, nQ, nEBQ, true>;
      IFEBasis<nSpace, nP_ifem, nQ, nEBQ> basis;

      inline int calculate(const double *phi_dof, const double *phi_nodes, const double *xi_r, double ma, double mb, double jf, bool isBoundary, bool scale)
      {
        (void)jf; // the lift is built for a unit jump and scaled by the caller
        // the 2D pressure-basis scaling of ma, mb (scale) is the moment fit's business only; ADR never asks for it
        if (scale)
          throw std::runtime_error("IFEFunctions: the scaled coefficients (scale = true) are not available with the IFE basis");
        const int icase = Base::calculate(phi_dof, phi_nodes, xi_r, ma, mb, 0.0, isBoundary, false);
        if (icase != 0)
          return icase;
        const auto fr = this->exact.cut_frame();
        basis.calculate_coefficients(fr, ma, mb);
        const int n = isBoundary ? nEBQ : nQ;
        double xi[(nQ > nEBQ ? nQ : nEBQ) * nSpace];
        for (int q = 0; q < n; q++)
          this->exact.permuted_reference_point(phi_nodes, &xi_r[q * 3], &xi[q * nSpace]);
        basis.evaluate_points(fr, xi, n, isBoundary);
        // make the moment fit's point 0 current as well (calculate() did; the basis has just done the same)
        return icase;
      }
      inline int calculate(const double *phi_dof, const double *phi_nodes, const double *xi_r, double ma, double mb, bool isBoundary, bool scale)
      {
        return calculate(phi_dof, phi_nodes, xi_r, ma, mb, 0.0, isBoundary, false);
      }
      inline int calculate(const double *phi_dof, const double *phi_nodes, const double *xi_r, bool isBoundary)
      {
        return calculate(phi_dof, phi_nodes, xi_r, 1.0, 1.0, 0.0, isBoundary, false);
      }
      inline void set_quad(unsigned int q)
      {
        Base::set_quad(q);
        basis.set_quad(q);
      }
      inline void set_boundary_quad(unsigned int ebq)
      {
        Base::set_boundary_quad(ebq);
        basis.set_boundary_quad(ebq);
      }
      inline double VA(int i) { return basis.VA(i); }
      inline double VA_x(int i) { return basis.VA_x(i); }
      inline double VA_y(int i) { return basis.VA_y(i); }
      inline double VA_z(int i) { return basis.VA_z(i); }
      inline double VB(int i) { return basis.VB(i); }
      inline double VB_x(int i) { return basis.VB_x(i); }
      inline double VB_y(int i) { return basis.VB_y(i); }
      inline double VB_z(int i) { return basis.VB_z(i); }
      inline double PSIA() { return basis.PSIA(); }
      inline double PSIA_x() { return basis.PSIA_x(); }
      inline double PSIA_y() { return basis.PSIA_y(); }
      inline double PSIA_z() { return basis.PSIA_z(); }
      inline double PSIB() { return basis.PSIB(); }
      inline double PSIB_x() { return basis.PSIB_x(); }
      inline double PSIB_y() { return basis.PSIB_y(); }
      inline double PSIB_z() { return basis.PSIB_z(); }
    };

    // ---- small geometry helpers ---------------------------------------------------------------------------------------
    // The solution-jump lift of one Gamma_f-cut cell (Leveque & Li 1994; Ji et al. 2014). With a prescribed jump
    // [u] = u_b - u_a, the unknowns stay one per node and each branch adds a known nodal field: branch a carries u + JA,
    // branch b carries u + JB, with JA_i = -[u]_i at a node on the + side (phi_f > 0) and JB_i = [u]_i at a node on the -
    // side. The jump is taken at each node's own position, so a varying jump keeps its gradient. Every term that reads
    // a branch field (bulk, Nitsche, ghost penalty, SCIFEM, triply-cut edge) must add this lift, or it is inconsistent
    // as soon as [u] != 0; CutGeometry builds it once per cut cell (jumpA, jumpB) so no term rebuilds it.
    template <int nDOF>
    inline void solutionJumpLift(const double *phi_f, const double *jump, double *JA, double *JB)
    {
      for (int i = 0; i < nDOF; i++)
      {
        if (phi_f[i] > 0.0)
        {
          JA[i] = -jump[i];
          JB[i] = 0.0;
        }
        else
        {
          JA[i] = 0.0;
          JB[i] = jump[i];
        }
      }
    }

    // The unit normal of a fitted cut with its sign fixed. The fit (Simplex::get_normal) gives the normal of the cut
    // only up to the sign the node permutation leaves, so it is turned to agree with a reference normal at the same
    // point: today the model's own level-set normal (ADR's embeddedBoundary_normal_q / immersedBoundary_normal_q).
    template <int nSpace>
    inline void orientedNormal(const double *fit_normal, const double *ref_normal, double *n)
    {
      double sign = 0.0;
      double norm_exact = 0.0, norm_cut = 0.0;
      for (int I = 0; I < nSpace; I++)
      {
        sign += ref_normal[I] * fit_normal[I];
        n[I] = fit_normal[I];
        norm_cut += n[I] * n[I];
        norm_exact += ref_normal[I] * ref_normal[I];
      }
      assert(std::fabs(1.0 - norm_cut) < 1.0e-8);
      assert(std::fabs(1.0 - norm_exact) < 1.0e-8);
      (void)norm_cut;
      (void)norm_exact;
      if (sign < 0.0)
        for (int I = 0; I < nSpace; I++)
          n[I] *= -1.0;
    }

    // The composite weights of a tetrahedron cut by both P1 level sets (the 3D counterpart of the 2D
    // equivalent_polynomials::composite fits), tabulated at nQ reference points x_ref (nQ * 3):
    //   wA, wB    the degree-k fits of the regions A = {phi_s > 0, phi_f < 0} and B = {phi_s > 0, phi_f > 0};
    //   DsA, DsB  the Dirac fits of the two pieces of Gamma_s = {phi_s = 0}: bordering A and bordering B;
    //   Df        the Dirac fit of the part of Gamma_f = {phi_f = 0} inside the fluid {phi_s > 0}.
    // phi_s, phi_f: the values at the four vertices (local nodes 0..3; a P2 element passes its first four dofs, so the
    // cuts are the planes of the vertex values); nodes: the vertex coordinates (3 per vertex, node 0 first). The region
    // fits satisfy int_K c q dxi = int_R q dxi on the reference element, and a Dirac fit
    // int_K c q dxi = int_G q dS / |det J| with dS the physical area (cutpair::PairFit), so that the kernel's
    // |det J| w_q c(x_q) integrates over the physical piece, as for every other fit.
    // Returns the demotion of the element (-1: the fluid in it is all A, +1: all B; nothing is tabulated then) or 0.
    // ok is false when the fit could not be made (a degenerate clip); the caller then keeps the single-cut products.
    template <int nP_fit>
    inline int compositeTet(const double *phi_s, const double *phi_f, const double *nodes, const double *x_ref, const int nQ,
                            double *wA, double *wB, double *DsA, double *DsB, double *Df, bool &ok)
    {
      const cutpair::P1Tet ps{{phi_s[0], phi_s[1], phi_s[2], phi_s[3]}}, pf{{phi_f[0], phi_f[1], phi_f[2], phi_f[3]}};
      // J[I * 3 + i] = d x_I / d xi_i: column i is the edge from node 0 to node i + 1 (affine map)
      double J[9];
      for (int I = 0; I < 3; I++)
        for (int i = 0; i < 3; i++)
          J[I * 3 + i] = nodes[(i + 1) * 3 + I] - nodes[I];
      cutpair::PairFit fit;
      try
      {
        fit.calculate(ps, pf, nP_fit, J);
      }
      catch (const std::exception &)
      {
        ok = false;
        return 0;
      }
      ok = true;
      // Gamma_f crosses the element but lies in the solid, and the fluid is undivided: one region is empty. The tolerance
      // is round-off only (1e-15 of a reference volume of 1/6), not 2D's 1e-9: the 2D equivalent-polynomial fit is unstable
      // on a sliver and must drop it, but these fits are one Gram solve of exact moments, so a sliver just gets a small,
      // correct fit. Dropping slivers up to 1e-9 cost exactness: a piecewise-linear solution in the P1 IFE space was
      // reproduced to 1e-9..1e-8 instead of 1e-14 (sphere solid, mu_b/mu_a = 5, refinement 1 and 2).
      const int demoted = fit.demoted(1.0e-15);
      if (demoted != 0)
        return demoted;
      for (int k = 0; k < nQ; k++)
      {
        const double *x = &x_ref[k * 3];
        wA[k] = fit.eval(fit.cA, x);
        wB[k] = fit.eval(fit.cB, x);
        DsA[k] = fit.eval(fit.cDsA, x);
        DsB[k] = fit.eval(fit.cDsB, x);
        Df[k] = fit.eval(fit.cDfActive, x);
      }
      return 0;
    }

    // Gamma_f lies on face f of a tetrahedron (phi_f = 0 at the three vertices of that face): the fit of the part of
    // the face in the fluid ({phi_s >= 0}), tabulated at the quadrature points like compositeTet's Df, so that
    // sum_k |det J| w_k Df[k] q(x_k) = int_{F cap fluid} q dS for q in P_nP_fit. Neither element next to such a face is
    // cut (both are only touched, and their own D is zero), so this is the only place the face's flux-jump load comes
    // from. phi_s: the four vertex values of the solid (all >= 0 for an element wholly in the fluid). Returns false if the
    // fit could not be made.
    template <int nP_fit>
    inline bool faceOnGfTet(const double *phi_s, const int f, const double *nodes, const double *x_ref, const int nQ, double *Df)
    {
      const cutpair::P1Tet ps{{phi_s[0], phi_s[1], phi_s[2], phi_s[3]}};
      cutpair::P1Tet pf{{0.0, 0.0, 0.0, 0.0}};
      // exactly the plane of face f. Only the plane matters, but the vertex off it goes on the - side: cutclip counts a
      // zero as positive, so (0,0,0,+) would read as uncut and give no surface, while (0,0,0,-) gives the face itself.
      pf[f] = -1.0;
      double J[9];
      for (int I = 0; I < 3; I++)
        for (int i = 0; i < 3; i++)
          J[I * 3 + i] = nodes[(i + 1) * 3 + I] - nodes[I];
      cutpair::PairFit fit;
      try
      {
        fit.calculate(ps, pf, nP_fit, J);
      }
      catch (const std::exception &)
      {
        return false;
      }
      for (int k = 0; k < nQ; k++)
        Df[k] = fit.eval(fit.cDfActive, &x_ref[k * 3]);
      return true;
    }

    // The geometry of the cuts of a mesh, built once by prepare() and read by the residual and the Jacobian alike.
    //
    // For every element: how the solid level set (phi_s, Gamma_s) and the fluid-interface level set (phi_f, Gamma_f) cut
    // it (icase: +1 uncut with phi > 0, -1 uncut with phi < 0, 0 cut), the moment fits of H/1-H/D (and the two-sided
    // IFE basis for Gamma_f, and for the curved solid the quadric fits), the composite weights of an element cut by both
    // (tabulated at the quadrature points), the flux-jump lift amplitude, whether the element carries any fluid, and the interior faces the ghost
    // penalty and the SCIFEM terms are integrated on. None of it depends on the solution.
    //
    // Storage is for cut elements only: an uncut element has only its icase (and a per-element slot index), and reads
    // from two canonical objects per fit type. Before this, two fit objects (8.5 KB each in 2D P1, 16.7 KB in 2D P2,
    // about 80 KB in 3D P2) were allocated for every element, cut or not.
    //
    // prepare() is idempotent and cheap when the geometry is unchanged (it returns at once unless `recompute` is set,
    // the mesh size changed or this is the first call), so the residual and the Jacobian each call it and neither
    // depends on the other having run first.
    template <class GfF, class GfS, int nSpace, int nDOF, int nQ, int nFaces, int nFaceQ, int nP_fit>
    class CutGeometry
    {
    public:
      static constexpr int nCompMon = (nP_fit + 1) * (nP_fit + 2) / 2; // 2D monomials up to degree nP_fit
      static constexpr int pOrder = (nDOF == nSpace + 1) ? 1 : ((nDOF == (nSpace + 1) * (nSpace + 2) / 2) ? 2 : 0);

      // Everything prepare() reads, as plain pointers. Arrays are indexed as in the ADR arguments.
      struct Inputs
      {
        proteus_index_t nElements = 0;
        const proteus_index_t *l2g = nullptr;               // nElements * nDOF
        const double *phi_s_nodes = nullptr;     // per global dof: the solid level set
        const double *phi_f_nodes = nullptr;     // per global dof: the fluid-interface level set
        const double *mesh_dof = nullptr;        // 3 per global dof
        const double *x_ref = nullptr;           // nQ * 3 reference quadrature points
        const double *xB_ref_faces = nullptr;    // nFaces * nFaceQ * 3 reference-element face quadrature points
        const double *dV_ref = nullptr;          // nQ reference weights
        const proteus_index_t *elementBoundaries = nullptr;  // nElements * nFaces
        const proteus_index_t *elementBoundaryElements = nullptr; // 2 per face, -1 if exterior
        const double *fluxJump_element = nullptr; // prescribed flux jump of each cell (the lift amplitude)
        const double *solutionJump_nodes = nullptr; // per global dof
        bool fluxJumpLift = false;
        double mua = 1.0, mub = 1.0, jf = 0.0;
        bool curvedSolid = false;
        int *cut_label = nullptr;                // optional output, nElements: the class of the solid cut (curved solid)
      };

      // Element classification and weights
      inline int icaseS(proteus_index_t eN) const { return icase_s_[eN]; }
      inline int icaseF(proteus_index_t eN) const { return icase_f_[eN]; }
      // -1 / +1: the buried-Gamma_f logic demoted the element to the fluid on one side of Gamma_f (0: not demoted)
      inline int demoted(proteus_index_t eN) const { return demoted_[eN]; }
      inline bool active(proteus_index_t eN) const { return active_[eN] != 0; }
      // (with the curved solid the fits live in cfS(); this object is then only the canonical one the element routines touch)
      inline GfS &gfS(proteus_index_t eN) { return (slot_s_[eN] >= 0 && !curved_) ? gf_s_[slot_s_[eN]] : (icase_s_[eN] > 0 ? gf_s_pos_ : gf_s_neg_); }
      inline GfF &gfF(proteus_index_t eN) { return slot_f_[eN] >= 0 ? gf_f_[slot_f_[eN]] : (icase_f_[eN] > 0 ? gf_f_pos_ : gf_f_neg_); }
      inline cutquadric::SolidFit &cfS(proteus_index_t eN) { return slot_s_[eN] >= 0 ? cf_s_[slot_s_[eN]] : (icase_s_[eN] > 0 ? cf_pos_ : cf_neg_); }
      // The composite weights of an element cut by both level sets, at its quadrature points: the fits of the regions
      // A = {phi_s > 0, phi_f < 0} and B = {phi_s > 0, phi_f > 0}, of the two pieces of Gamma_s (bordering A, bordering
      // B), and of the part of Gamma_f in the fluid. They are polynomials fitted once per element by composite_setup and
      // tabulated there, so the element loop reads numbers and never evaluates a fit. compRegions(eN)[k] holds the first
      // four at point k, compDf(eN)[k] the last; null where the element is not cut by both or the fit failed.
      struct CompositeQ
      {
        double wA, wB, DsA, DsB;
      };
      inline const CompositeQ *compRegions(proteus_index_t eN) const { return comp_valid_[eN] ? &comp_q_[(std::size_t)comp_slot_[eN] * nQ] : nullptr; }
      inline const double *compDf(proteus_index_t eN) const { return comp_DF_valid_[eN] ? &comp_df_q_[(std::size_t)comp_slot_[eN] * nQ] : nullptr; }
      // A face of this element lies on Gamma_f and separates A (the neighbour) from B (this element): the fit of that
      // face's fluid part at the quadrature points (faceOnGfTet), for the face's flux-jump load, which this element
      // alone carries. Null elsewhere. 3D P1 only.
      inline const double *faceDf(proteus_index_t eN) const { return face_slot_[eN] >= 0 ? &face_df_q_[(std::size_t)face_slot_[eN] * nQ] : nullptr; }
      // amplitude of the flux-jump lift J*psi on a Gamma_f-cut cell: the per-cell J_f minus the flux jump the
      // solution-jump lift already carries (nonzero only when the solution jump varies over the cell); 0 elsewhere
      inline double fluxLift(proteus_index_t eN) const { return slot_f_[eN] >= 0 ? flux_lift_[slot_f_[eN]] : 0.0; }
      // the solution-jump lift of a Gamma_f-cut cell: nodal coefficients JA, JB such that branch a carries u + JA and
      // branch b carries u + JB (see solutionJumpLift); all zero on every other cell. Built once, like the fits.
      inline const double *jumpA(proteus_index_t eN) const { return slot_f_[eN] >= 0 ? &jump_a_[(std::size_t)slot_f_[eN] * nDOF] : zeros_; }
      inline const double *jumpB(proteus_index_t eN) const { return slot_f_[eN] >= 0 ? &jump_b_[(std::size_t)slot_f_[eN] * nDOF] : zeros_; }
      // interior faces, ascending, both elements carrying fluid: the faces of Gamma_s-cut elements (ghost penalty)
      // and the faces Gamma_f cuts (SCIFEM)
      inline const std::vector<proteus_index_t> &cutfemFaces() const { return cutfem_faces_; }
      inline const std::vector<proteus_index_t> &ifemFaces() const { return ifem_faces_; }
      inline int nCutS() const { return (int)gf_s_.size() + (int)cf_s_.size(); }
      inline int nCutF() const { return (int)gf_f_.size(); }
      inline bool valid() const { return valid_; }

      inline void prepare(const Inputs &in, const bool recompute)
      {
        if (valid_ && !recompute && in.nElements == nElements_ && in.curvedSolid == curved_)
          return;
        nElements_ = in.nElements;
        curved_ = in.curvedSolid;
        const proteus_index_t nE = in.nElements;
        icase_s_.assign(nE, 0);
        icase_f_.assign(nE, 0);
        demoted_.assign(nE, 0);
        active_.assign(nE, 0);
        slot_s_.assign(nE, -1);
        slot_f_.assign(nE, -1);
        comp_slot_.assign(nE, -1);
        comp_valid_.assign(nE, 0);
        comp_DF_valid_.assign(nE, 0);
        face_slot_.assign(nE, -1);
        face_df_q_.clear();
        gf_s_.clear();
        cf_s_.clear();
        gf_f_.clear();
        flux_lift_.clear();
        jump_a_.clear();
        jump_b_.clear();
        comp_q_.clear();
        comp_df_q_.clear();
        std::vector<proteus_index_t> cutfem, ifem;
        // canonical objects an uncut element reads (an uncut cell's fits are the constants 1 or 0; D and the normal
        // are never used there)
        init_canonical(in);
        GfS gfs_scratch;
        gfs_scratch.useExact = true;
        GfF gff_scratch;
        gff_scratch.useExact = true;
        cutquadric::SolidFit cf_scratch;
        for (proteus_index_t eN = 0; eN < nE; eN++)
        {
          double phi_s[nDOF], phi_f[nDOF], nodes[nDOF * 3];
          for (int j = 0; j < nDOF; j++)
          {
            const proteus_index_t dof = in.l2g[eN * nDOF + j];
            phi_s[j] = in.phi_s_nodes[dof];
            phi_f[j] = in.phi_f_nodes[dof];
            for (int I = 0; I < 3; I++)
              nodes[j * 3 + I] = in.mesh_dof[dof * 3 + I];
          }
          // --- the solid
          if (curved_)
          {
            icase_s_[eN] = cf_scratch.calculate(phi_s, nodes, in.x_ref, nQ, nP_fit);
            if (in.cut_label)
              in.cut_label[eN] = static_cast<int>(cf_scratch.label);
            if (icase_s_[eN] == 0)
            {
              slot_s_[eN] = (int)cf_s_.size();
              cf_s_.push_back(cf_scratch);
            }
          }
          else
          {
            gfs_scratch.useExact = true;
            icase_s_[eN] = gfs_scratch.calculate(phi_s, nodes, in.x_ref, false);
            if (icase_s_[eN] == 0)
            {
              slot_s_[eN] = (int)gf_s_.size();
              gf_s_.push_back(gfs_scratch);
            }
          }
          const int icase_s = icase_s_[eN];
          if (icase_s == 0)
          {
            // every interior face of a Gamma_s-cut element, owned or not (the residual is assembled with full overlap, so a
            // face term is summed on every rank that has both of its elements)
            for (int f = 0; f < nFaces; f++)
            {
              const proteus_index_t ebN = in.elementBoundaries[eN * nFaces + f];
              if (in.elementBoundaryElements[ebN * 2 + 1] != -1)
                cutfem.push_back(ebN);
            }
          }
          // --- the fluid interface
          gff_scratch.useExact = true;
          icase_f_[eN] = fluid_calculate(eN, gff_scratch, phi_f, nodes, in.x_ref, in.mua, in.mub, in.jf);
          const int icase_f = icase_f_[eN];
          if (icase_f == 0)
          {
            // the same fit at the quadrature points of every face (two-sided basis on the faces, for the face terms)
            fluid_calculate_faces(eN, gff_scratch, phi_f, nodes, in.xB_ref_faces, in.mua, in.mub, in.jf);
            slot_f_[eN] = (int)gf_f_.size();
            gf_f_.push_back(gff_scratch);
            flux_lift_.push_back(0.0);
            double jump[nDOF], JA[nDOF], JB[nDOF];
            for (int j = 0; j < nDOF; j++)
              jump[j] = in.solutionJump_nodes[in.l2g[eN * nDOF + j]];
            solutionJumpLift<nDOF>(phi_f, jump, JA, JB);
            jump_a_.insert(jump_a_.end(), JA, JA + nDOF);
            jump_b_.insert(jump_b_.end(), JB, JB + nDOF);
          }
          // --- an element cut by both: composite fits per intersected region
          int demoted = 0;
          if (icase_s == 0 && icase_f == 0)
            demoted = composite_setup(eN, phi_s, phi_f, nodes, in.x_ref);
          demoted_[eN] = (signed char)demoted;
          if (icase_f == 0)
          {
            // faces Gamma_f cuts. Interior faces only: the SCIFEM facet term needs the trace from both elements.
            for (int f = 0; f < nFaces; f++)
            {
              const proteus_index_t ebN = in.elementBoundaries[eN * nFaces + f];
              if (in.elementBoundaryElements[ebN * 2 + 1] == -1)
                continue;
              if (nSpace == 2)
              {
                // indexing convention for P1/P2 triangles: the face opposite vertex f joins vertices (f+1)%3 and (f+2)%3
                if (phi_f[(f + 1) % 3] * phi_f[(f + 2) % 3] < 0.0)
                  ifem.push_back(ebN);
              }
              else
              {
                // a triangular face Gamma_f cuts: its three vertices (all but the opposite node) carry both signs. Decided
                // from the face's own vertex values, so both elements, and both ranks, agree.
                double fmin = 1.0e300, fmax = -1.0e300;
                for (int m = 0; m < 4; m++)
                  if (m != f)
                  {
                    fmin = std::min(fmin, phi_f[m]);
                    fmax = std::max(fmax, phi_f[m]);
                  }
                if (fmin < 0.0 && fmax > 0.0)
                  ifem.push_back(ebN);
              }
            }
            flux_lift_[slot_f_[eN]] = fluxLiftAmplitude(eN, in, phi_f, nodes);
          }
          // --- a face on Gamma_f (3D P1): phi_f = 0 at the three vertices of face f, > 0 at vertex f (this element is B,
          // GfF's edge == +1) and < 0 at the neighbour's vertex off the face. The face's flux-jump load goes here.
          if constexpr (nSpace == 3 && pOrder == 1)
          {
            if (icase_f == 0 && gfF(eN).exact.edge == 1 && icase_s != -1)
            {
              int f = -1;
              for (int j = 0; j < 4; j++)
                if (phi_f[j] > 1.0e-8)
                  f = j;
              const proteus_index_t ebN = in.elementBoundaries[eN * nFaces + f];
              const proteus_index_t e0 = in.elementBoundaryElements[ebN * 2 + 0], e1 = in.elementBoundaryElements[ebN * 2 + 1];
              const proteus_index_t nb = (e0 == eN) ? e1 : e0;
              bool separates = false;
              if (nb >= 0)
                for (int j = 0; j < 4; j++)
                {
                  const proteus_index_t dof = in.l2g[nb * nDOF + j];
                  bool onFace = false;
                  for (int m = 0; m < 4; m++)
                    if (m != f && in.l2g[eN * nDOF + m] == dof)
                      onFace = true;
                  if (!onFace)
                    separates = in.phi_f_nodes[dof] < -1.0e-8;
                }
              if (separates)
              {
                double ps[4], Df[nQ];
                for (int j = 0; j < 4; j++)
                  ps[j] = (icase_s == 0) ? phi_s[j] : 1.0;
                if (faceOnGfTet<nP_fit>(ps, f, nodes, in.x_ref, nQ, Df))
                {
                  face_slot_[eN] = (int)(face_df_q_.size() / nQ);
                  face_df_q_.insert(face_df_q_.end(), Df, Df + nQ);
                }
              }
            }
          }
          // --- does the element carry any fluid? (H_s, D_s or D_f nonzero at a quadrature point)
          bool act = false;
          {
            GfS &gs = gfS(eN);
            GfF &gf = gfF(eN);
            for (int k = 0; k < nQ && !act; k++)
            {
              double H_s, D_s;
              if (curved_)
              {
                H_s = cfS(eN).H(k);
                D_s = cfS(eN).D(k);
              }
              else
              {
                gs.set_quad(k);
                H_s = gs.H(0., 0.);
                D_s = gs.D(0., 0.);
              }
              gf.set_quad(k);
              double D_f = gf.D(0., 0.);
              if (compDf(eN) != nullptr)
                D_f = compDf(eN)[k];
              if (demoted != 0)
                D_f = 0.0;
              act = (H_s != 0.0 || D_s != 0.0 || D_f != 0.0);
            }
          }
          active_[eN] = act ? 1 : 0;
        }
        // the face sets: ascending, unique, and only faces whose two elements both carry fluid
        for (auto *list : {&cutfem, &ifem})
        {
          std::sort(list->begin(), list->end());
          list->erase(std::unique(list->begin(), list->end()), list->end());
        }
        auto filter = [&](const std::vector<proteus_index_t> &in_list, std::vector<proteus_index_t> &out)
        {
          out.clear();
          for (proteus_index_t ebN : in_list)
            if (active_[in.elementBoundaryElements[ebN * 2 + 0]] && active_[in.elementBoundaryElements[ebN * 2 + 1]])
              out.push_back(ebN);
        };
        filter(cutfem, cutfem_faces_);
        filter(ifem, ifem_faces_);
        valid_ = true;
      }

    private:
      bool valid_ = false, curved_ = false;
      proteus_index_t nElements_ = -1;
      std::vector<int> icase_s_, icase_f_, slot_s_, slot_f_, comp_slot_;
      std::vector<signed char> demoted_;
      std::vector<char> active_, comp_valid_, comp_DF_valid_;
      std::vector<GfS> gf_s_;
      std::vector<cutquadric::SolidFit> cf_s_;
      std::vector<GfF> gf_f_;
      std::vector<double> flux_lift_;
      std::vector<double> jump_a_, jump_b_; // nDOF per Gamma_f-cut cell, in slot_f_ order
      const double zeros_[nDOF] = {};
      std::vector<CompositeQ> comp_q_; // nQ per element cut by both, in comp_slot_ order
      std::vector<double> comp_df_q_;  // nQ per element cut by both
      std::vector<int> face_slot_;     // per element: slot in face_df_q_, or -1
      std::vector<double> face_df_q_;  // nQ per element with a face on Gamma_f (faceDf)
      GfS gf_s_pos_, gf_s_neg_;
      GfF gf_f_pos_, gf_f_neg_;
      cutquadric::SolidFit cf_pos_, cf_neg_;
      std::vector<proteus_index_t> cutfem_faces_, ifem_faces_;

      // The reference element's own geometry, with the level set all positive or all negative: calculate() takes its
      // early exit and leaves the constants H = 1 / 0, D = 0
      inline void init_canonical(const Inputs &in)
      {
        double nodes[nDOF * 3] = {};
        for (int i = 0; i < nSpace + 1 && i < nDOF; i++)
          if (i > 0)
            nodes[i * 3 + (i - 1)] = 1.0;
        double phi[nDOF];
        for (int sgn = 1; sgn >= -1; sgn -= 2)
        {
          for (int j = 0; j < nDOF; j++)
            phi[j] = sgn;
          GfS &gs = sgn > 0 ? gf_s_pos_ : gf_s_neg_;
          gs = GfS();
          gs.useExact = true;
          gs.calculate(phi, nodes, in.x_ref, false);
          GfF &gf = sgn > 0 ? gf_f_pos_ : gf_f_neg_;
          gf = GfF();
          gf.useExact = true;
          gf.calculate(phi, nodes, in.x_ref, 1.0, 1.0, 0.0, false, false);
          if (pOrder == 2 && nSpace == 3)
          {
            double u10[10];
            for (int j = 0; j < 10; j++)
              u10[j] = sgn;
            (sgn > 0 ? cf_pos_ : cf_neg_).calculate(u10, nodes, in.x_ref, nQ, nP_fit);
          }
        }
      }

      // gf_f.calculate() for the interior quadrature points, naming the element if the two-sided P1 basis on a
      // tetrahedron does not exist there (obtuse tetrahedron at a particular contrast, C44 decision C4). Only that error
      // is rethrown; the rank that throws stops, so run such a mesh in serial to read it.
      inline int fluid_calculate(proteus_index_t eN, GfF &gf, const double *phi_f, const double *nodes, const double *x_ref, double mua, double mub, double jf)
      {
        try
        {
          const int icase = gf.calculate(phi_f, nodes, x_ref, mua, mub, jf, false, false);
          return icase;
        }
        catch (const ifem_singular_error &e)
        {
          double c[3] = {0.0, 0.0, 0.0};
          for (int j = 0; j < nSpace + 1; j++)
            for (int I = 0; I < nSpace; I++)
              c[I] += nodes[j * 3 + I] / (nSpace + 1.0);
          throw std::runtime_error("ADR immersedBoundary: element " + std::to_string(eN) + " (local number, centroid " +
                                   std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + "): " + e.what());
        }
      }

      inline void fluid_calculate_faces(proteus_index_t eN, GfF &gf, const double *phi_f, const double *nodes, const double *xB_ref_faces, double mua, double mub, double jf)
      {
        try
        {
          gf.calculate(phi_f, nodes, xB_ref_faces, mua, mub, jf, true, false);
        }
        catch (const ifem_singular_error &e)
        {
          throw std::runtime_error("ADR immersedBoundary: element " + std::to_string(eN) + ": " + e.what());
        }
      }

      // Both level sets genuinely cut this element: the product weight ImH_f*H_s is not moment-exact here, so fit one
      // polynomial per intersected region instead. Returns the demotion (-1/+1) when the fluid interface lies entirely
      // inside the solid and the fluid is undivided (the empty region then gets exactly zero), else 0 with the
      // composite fits stored.
      inline int composite_setup(proteus_index_t eN, const double *phi_s, const double *phi_f, const double *nodes, const double *x_ref)
      {
        static_assert(nSpace == 2 || nSpace == 3, "composite fits: triangles and tetrahedra");
        if constexpr (nSpace == 2)
        {
          const double phi_s3[3] = {phi_s[0], phi_s[1], phi_s[2]};
          const double phi_f3[3] = {phi_f[0], phi_f[1], phi_f[2]};
          // The fluid interface can cross this element and still lie entirely inside the solid, leaving the fluid
          // undivided. There is then no fluid-fluid interface to resolve *in the fluid*, so the two-sided IFEM
          // reconstruction has nothing to do. NOTE: icase_f is deliberately NOT changed: switching this element to the
          // standard basis would make it disagree with its neighbours about what their shared DOFs mean (one DOF cannot
          // be both a pointwise nodal value and a continued branch value). What is fixed are the weights: the empty
          // region gets exactly zero rather than whatever a fit over an empty region would produce.
          //
          // Tolerance, not exact equality: a genuine tangency between Gamma_f and Gamma_s makes one region's true area a
          // single point, but roundoff in the clip lands a few ULPs away (observed: ~1e-33 against a reference-triangle
          // scale of 0.5); fitting a degree-4 polynomial to such a sliver is unstable (off by 64x on its own area).
          // areaTol is far above that floor and far below any physically meaningful sub-area.
          double areaA = 0.0, areaB = 0.0;
          equivalent_polynomials::composite::fluid_region_areas(phi_s3, phi_f3, areaA, areaB);
          const double areaTol = 1.0e-9;
          if (areaB <= areaTol && areaA > areaTol)
            return -1; // fluid is all Omega^- (mua side)
          if (areaA <= areaTol && areaB > areaTol)
            return 1; // fluid is all Omega^+ (mub side)
          double cA[nCompMon] = {}, cB[nCompMon] = {}, cDA[nCompMon] = {}, cDB[nCompMon] = {}, cDFm[nCompMon] = {}, cDFa[nCompMon] = {};
          const double nodes2[6] = {nodes[0], nodes[1], nodes[3], nodes[4], nodes[6], nodes[7]};
          const bool regionsOk = equivalent_polynomials::composite::weights<nP_fit>(phi_s3, phi_f3, cA, cB) &&
                                 equivalent_polynomials::composite::dirac_weights<nP_fit>(phi_s3, phi_f3, nodes2, cDA, cDB);
          // Gamma_f's own Dirac measure, split by Gamma_s's sign: cDFa is the part of Gamma_f's chord still inside the
          // active fluid, the only part any Gamma_f Dirac-delta term (the prescribed flux jump) should see here.
          const bool dfOk = equivalent_polynomials::composite::edge_weights<nP_fit>(phi_f3, phi_s3, nodes2, cDFm, cDFa);
          auto at = [&](const double *c, int k) { return equivalent_polynomials::composite::evaluate<nP_fit>(c, x_ref[k * 3 + 0], x_ref[k * 3 + 1]); };
          store_composite(eN, regionsOk, dfOk, [&](int k) { return CompositeQ{at(cA, k), at(cB, k), at(cDA, k), at(cDB, k)}; },
                          [&](int k) { return at(cDFa, k); });
        }
        else
        {
          // a tetrahedron: exact clipping by both planes and moment fits (cutpair), the demotion by reference volume
          double wA[nQ], wB[nQ], DsA[nQ], DsB[nQ], Df[nQ];
          bool ok = false;
          const int demoted = compositeTet<nP_fit>(phi_s, phi_f, nodes, x_ref, nQ, wA, wB, DsA, DsB, Df, ok);
          if (demoted != 0)
            return demoted;
          store_composite(eN, ok, ok, [&](int k) { return CompositeQ{wA[k], wB[k], DsA[k], DsB[k]}; }, [&](int k) { return Df[k]; });
        }
        return 0;
      }

      // Give element eN a composite slot and tabulate its weights at the nQ quadrature points: regions(k) -> CompositeQ,
      // df(k) -> the Gamma_f-in-fluid Dirac. A part whose fit failed is marked invalid (its accessor returns null and the
      // element falls back to the single-cut products).
      template <class Regions, class Df>
      inline void store_composite(proteus_index_t eN, const bool regionsOk, const bool dfOk, Regions regions, Df df)
      {
        const int slot = (int)(comp_q_.size() / nQ);
        comp_slot_[eN] = slot;
        comp_valid_[eN] = regionsOk ? 1 : 0;
        comp_DF_valid_[eN] = dfOk ? 1 : 0;
        for (int k = 0; k < nQ; k++)
        {
          comp_q_.push_back(regionsOk ? regions(k) : CompositeQ{0., 0., 0., 0.});
          comp_df_q_.push_back(dfOk ? df(k) : 0.0);
        }
      }

      // Amplitude of the flux-jump lift of a Gamma_f-cut cell. j_h carries the flux jump
      // [mu dj_h/dn] = sum_i (mub JB_i grad phi_i^b - mua JA_i grad phi_i^a).n, which vanishes when J_s is the same at
      // every node of the cell (partition of unity) but not when J_s varies. The lift supplies only the rest,
      // J_f - [mu dj_h/dn], so that the trial function has the prescribed flux jump either way. n is the normal of the
      // cell's Gamma_f chord from phi_f < 0 to phi_f > 0. Cells with a constant J_s are untouched; only cells ADR.py
      // gives a lift (both signs at the vertices, none exactly zero) are corrected.
      inline double fluxLiftAmplitude(proteus_index_t eN, const Inputs &in, const double *phi_f, const double *nodes)
      {
        double fluxLiftJ = in.fluxJump_element[eN];
        bool liftCell = false;
        {
          int nneg = 0, npos = 0, nzero = 0;
          for (int i = 0; i < nSpace + 1; i++)
          {
            if (phi_f[i] < 0.0) nneg++;
            else if (phi_f[i] > 0.0) npos++;
            else nzero++;
          }
          liftCell = (nneg > 0 && npos > 0 && nzero == 0);
        }
        if (!(in.fluxJumpLift && liftCell))
          return fluxLiftJ;
        // the solution-jump lift of this cell, stored by prepare() just before: branch a is u + JA, branch b is u + JB
        const double *JA = jumpA(eN), *JB = jumpB(eN);
        bool jumpVaries = false;
        const double jump0 = in.solutionJump_nodes[in.l2g[eN * nDOF]];
        for (int i = 1; i < nDOF; i++)
          if (in.solutionJump_nodes[in.l2g[eN * nDOF + i]] != jump0)
            jumpVaries = true;
        if (!jumpVaries)
          return fluxLiftJ;
        // unit normal of Gamma_f in the cell, from phi_f < 0 to phi_f > 0: grad of the linear interpolant
        double nf[3] = {0.0, 0.0, 0.0};
        if constexpr (nSpace == 2)
        {
          const double ex0 = nodes[3] - nodes[0], ey0 = nodes[4] - nodes[1];
          const double ex1 = nodes[6] - nodes[0], ey1 = nodes[7] - nodes[1];
          const double dp0 = phi_f[1] - phi_f[0], dp1 = phi_f[2] - phi_f[0];
          const double det = ex0 * ey1 - ex1 * ey0;
          nf[0] = (dp0 * ey1 - dp1 * ey0) / det;
          nf[1] = (ex0 * dp1 - ex1 * dp0) / det;
        }
        else
        {
          // E g = dp with E's rows the edge vectors from node 0: g = E^{-1} dp by cofactors
          double E[3][3], dp[3];
          for (int k = 0; k < 3; k++)
          {
            dp[k] = phi_f[k + 1] - phi_f[0];
            for (int I = 0; I < 3; I++)
              E[k][I] = nodes[(k + 1) * 3 + I] - nodes[I];
          }
          const double det = E[0][0] * (E[1][1] * E[2][2] - E[1][2] * E[2][1]) -
                             E[0][1] * (E[1][0] * E[2][2] - E[1][2] * E[2][0]) +
                             E[0][2] * (E[1][0] * E[2][1] - E[1][1] * E[2][0]);
          for (int I = 0; I < 3; I++)
          {
            // Cramer: replace column I of E by dp
            double M[3][3];
            for (int k = 0; k < 3; k++)
              for (int J = 0; J < 3; J++)
                M[k][J] = (J == I) ? dp[k] : E[k][J];
            nf[I] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
                     M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                     M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
          }
        }
        const double nnorm = std::sqrt(nf[0] * nf[0] + nf[1] * nf[1] + nf[2] * nf[2]);
        nf[0] /= nnorm;
        nf[1] /= nnorm;
        nf[2] /= nnorm;
        GfF &gfj = gfF(eN);
        auto jhFluxJump = [&](int k)
        {
          gfj.set_quad(k);
          double s = 0.0;
          for (int i = 0; i < nDOF; i++)
            s += in.mub * JB[i] * (gfj.VB_x(i) * nf[0] + gfj.VB_y(i) * nf[1] + gfj.VB_z(i) * nf[2]) -
                 in.mua * JA[i] * (gfj.VA_x(i) * nf[0] + gfj.VA_y(i) * nf[1] + gfj.VA_z(i) * nf[2]);
          return s;
        };
        double Fj = 0.0;
        if (pOrder == 1)
          Fj = jhFluxJump(0); // P1: the branch gradients are constant on the cell
        else
        {
          // P2: average along Gamma_f, weighted by the Dirac fit
          double wsum = 0.0, fsum = 0.0, usum = 0.0;
          for (int k = 0; k < nQ; k++)
          {
            const double Fk = jhFluxJump(k);
            const double wk = gfj.D(0., 0.) * in.dV_ref[k];
            wsum += wk;
            fsum += wk * Fk;
            usum += Fk;
          }
          Fj = (std::fabs(wsum) > 1.0e-14) ? fsum / wsum : usum / nQ;
        }
        fluxLiftJ -= Fj;
        return fluxLiftJ;
      }
    };

    // The two-sided basis of a Gamma_f-cut element at the current quadrature point (after gf.set_quad): the branch
    // functions a (phi_f < 0) and b (phi_f > 0), their physical gradients and the unit flux-jump lift. It carries the
    // solution on each branch and the jump lift in one place, for the residual and the Jacobian alike.
    template <int nSpace, int nDOF>
    struct BranchBasis
    {
      double va[nDOF], vb[nDOF], va_grad[nDOF * nSpace], vb_grad[nDOF * nSpace];
      double psi_a = 0.0, psi_b = 0.0, psi_a_grad[nSpace] = {}, psi_b_grad[nSpace] = {};

      template <class GfF>
      inline void load(GfF &gf)
      {
        for (int i = 0; i < nDOF; i++)
        {
          va[i] = gf.VA(i);
          va_grad[i * nSpace + 0] = gf.VA_x(i);
          va_grad[i * nSpace + 1] = gf.VA_y(i);
          vb[i] = gf.VB(i);
          vb_grad[i * nSpace + 0] = gf.VB_x(i);
          vb_grad[i * nSpace + 1] = gf.VB_y(i);
          if constexpr (nSpace == 3)
          {
            va_grad[i * nSpace + 2] = gf.VA_z(i);
            vb_grad[i * nSpace + 2] = gf.VB_z(i);
          }
        }
        psi_a = gf.PSIA();
        psi_b = gf.PSIB();
        psi_a_grad[0] = gf.PSIA_x();
        psi_a_grad[1] = gf.PSIA_y();
        psi_b_grad[0] = gf.PSIB_x();
        psi_b_grad[1] = gf.PSIB_y();
        if constexpr (nSpace == 3)
        {
          psi_a_grad[2] = gf.PSIA_z();
          psi_b_grad[2] = gf.PSIB_z();
        }
      }
      // value and gradient of the field with nodal coefficients c on branch a / branch b
      inline void fieldA(const double *c, double &val, double *grad) const { field(c, va, va_grad, val, grad); }
      inline void fieldB(const double *c, double &val, double *grad) const { field(c, vb, vb_grad, val, grad); }
      // the solution-jump lift (nodal jumps JA on branch a, JB on branch b) and the flux-jump lift fluxLift*psi,
      // added once as known data (zero unless Gamma_f cuts the cell and a flux jump is prescribed)
      inline void lift(const double *JA, const double *JB, const double fluxLift,
                       double &uja, double *grad_uja, double &ujb, double *grad_ujb) const
      {
        fieldA(JA, uja, grad_uja);
        fieldB(JB, ujb, grad_ujb);
        uja += fluxLift * psi_a;
        ujb += fluxLift * psi_b;
        for (int I = 0; I < nSpace; I++)
        {
          grad_uja[I] += fluxLift * psi_a_grad[I];
          grad_ujb[I] += fluxLift * psi_b_grad[I];
        }
      }
      // The branch fields WITH both lifts, summed over the combined nodal coefficients u_i + JA_i (u_i + JB_i) in one pass,
      // then the flux-jump lift fluxLift*psi added: the face terms (SCIFEM) form their branch fields this way.
      // Mathematically fieldA + lift, but the sum is taken in a different order, so the two are not bit for bit equal.
      inline void liftedFieldA(const double *u, const double *JA, const double fluxLift, double &val, double *grad) const
      {
        liftedField(u, JA, fluxLift, va, va_grad, psi_a, psi_a_grad, val, grad);
      }
      inline void liftedFieldB(const double *u, const double *JB, const double fluxLift, double &val, double *grad) const
      {
        liftedField(u, JB, fluxLift, vb, vb_grad, psi_b, psi_b_grad, val, grad);
      }
      // test functions times the quadrature weight dV
      inline void weight(const double dV, double *ua_test_dV, double *ub_test_dV, double *ua_grad_test_dV, double *ub_grad_test_dV) const
      {
        for (int i = 0; i < nDOF; i++)
        {
          ua_test_dV[i] = va[i] * dV;
          ub_test_dV[i] = vb[i] * dV;
          for (int I = 0; I < nSpace; I++)
          {
            ua_grad_test_dV[i * nSpace + I] = va_grad[i * nSpace + I] * dV;
            ub_grad_test_dV[i * nSpace + I] = vb_grad[i * nSpace + I] * dV;
          }
        }
      }

    private:
      static inline void liftedField(const double *u, const double *J, const double fluxLift, const double *v, const double *gv,
                                     const double psi, const double *psi_grad, double &val, double *grad)
      {
        double c[nDOF];
        for (int j = 0; j < nDOF; j++)
          c[j] = u[j] + J[j];
        field(c, v, gv, val, grad);
        val += fluxLift * psi;
        for (int I = 0; I < nSpace; I++)
          grad[I] += fluxLift * psi_grad[I];
      }
      static inline void field(const double *c, const double *v, const double *gv, double &val, double *grad)
      {
        val = 0.0;
        for (int j = 0; j < nDOF; j++)
          val += c[j] * v[j];
        for (int I = 0; I < nSpace; I++)
          grad[I] = 0.0;
        for (int j = 0; j < nDOF; j++)
          for (int I = 0; I < nSpace; I++)
            grad[I] += c[j] * gv[j * nSpace + I];
      }
    };

    // The weights of the regions at one quadrature point of one element, from the geometry: the solid's Heaviside H_s,
    // Dirac D_s (and the normal-weighted Dirac Dn_s of the curved fit); the weights wA, wB of the two fluid regions
    // (Omega^- and Omega^+) for the bulk terms; the Dirac measures of Gamma_s on each side (D_s_a, D_s_b) and of Gamma_f in
    // the fluid (D_f). On an element cut by both level sets these come from the composite fit (the product ImH_f*H_s is
    // not moment-exact there), on a demoted element (Gamma_f buried in the solid, the fluid undivided) the empty region
    // gets exactly zero, and otherwise they are the usual products, unchanged. `branches` says which branch of the
    // two-sided basis a Gamma_f-cut element has (0 both, -1 only a, +1 only b: the interface touches it at a vertex or
    // an edge, or an invalid classification, +2).
    template <int nSpace, int nP_fit>
    struct RegionWeights
    {
      double H_s = 0.0, D_s = 0.0, Dn_s[nSpace] = {}, D_s_a = 0.0, D_s_b = 0.0;
      double ImH_f = 0.0, H_f = 0.0, D_f = 0.0, wA = 0.0, wB = 0.0;
      int branches = 0;

      template <class Geom>
      inline void evaluate(Geom &geom, const proteus_index_t eN, const int k, const bool curvedSolid)
      {
        auto &gf_s = geom.gfS(eN);
        auto &gf_f = geom.gfF(eN);
        gf_s.set_quad(k);
        gf_f.set_quad(k);
        H_s = curvedSolid ? geom.cfS(eN).H(k) : gf_s.H(0., 0.);
        D_s = curvedSolid ? geom.cfS(eN).D(k) : gf_s.D(0., 0.);
        for (int I = 0; I < nSpace; I++)
          Dn_s[I] = curvedSolid ? geom.cfS(eN).Dn(k, I) : 0.0;
        const int demoted_f = geom.demoted(eN);
        // Per-side Dirac for the solid surface. Weighting the single-cut D_s by a region fit (ImH_f * D_s) is the
        // product-of-two-fits error again, and a large one -- about 31% on the segment length. Defaults to D_s, so
        // elements cut by only one level set are untouched.
        D_s_a = D_s;
        D_s_b = D_s;
        if (demoted_f != 0)
        {
          // The whole solid surface in this element borders the one surviving fluid region.
          D_s_a = (demoted_f < 0) ? D_s : 0.0;
          D_s_b = (demoted_f < 0) ? 0.0 : D_s;
        }
        else if (const auto *c = geom.compRegions(eN))
        {
          D_s_a = c[k].DsA;
          D_s_b = c[k].DsB;
        }
        ImH_f = gf_f.ImH(0., 0.);
        H_f = gf_f.H(0., 0.);
        // Region weights for the bulk terms. On an element cut by both level sets these come from the composite fit;
        // otherwise they are the usual products, unchanged.
        wA = ImH_f * H_s;
        wB = H_f * H_s;
        if (demoted_f != 0)
        {
          // Only one fluid region exists here; give it the whole fluid weight and the other none.
          wA = (demoted_f < 0) ? H_s : 0.0;
          wB = (demoted_f < 0) ? 0.0 : H_s;
        }
        else if (const auto *c = geom.compRegions(eN))
        {
          wA = c[k].wA;
          wB = c[k].wB;
        }
        D_f = gf_f.D(0., 0.);
        if (const double *df = geom.compDf(eN))
        {
          // Gamma_f's own Dirac measure, restricted to the part still inside the active fluid domain -- the plain,
          // single-curve gf_f.D(0.,0.) double-counts whatever part of Gamma_f's chord falls inside Gamma_s's masked-out
          // solid on a triply-cut element.
          D_f = df[k];
        }
        // A demoted element's Gamma_f lies entirely inside the solid: no part of it borders fluid, so the flux-jump
        // load must vanish exactly there (any fit would leave a spurious source).
        if (demoted_f != 0)
          D_f = 0.0;
        if (geom.icaseF(eN) == 0)
        {
          if (!gf_f.exact.edge && !gf_f.exact.corner) // full cut or cut on boundary of negative cell
            branches = 0;
          else if (gf_f.exact.edge == -1 || gf_f.exact.corner == -1)
            branches = -1;
          else if (gf_f.exact.edge == 1 || gf_f.exact.corner == 1)
            branches = 1;
          else
            branches = 2; // invalid: neither branch contributes
        }
        else
          branches = 0;
      }
    };
    // ---- face setup shared by the face terms (ghost penalty, SCIFEM, triply-cut edge) ---------------------------------

    // What the face terms read about the mesh, as plain pointers. The model fills it from its own arguments. (The
    // solution-jump lift is not here: the face terms read it from CutGeometry, like every other term.)
    struct FaceMesh
    {
      double *mesh_dof, *mesh_trial_trace_ref, *mesh_grad_trial_trace_ref, *boundaryJac_ref, *normal_ref, *dS_ref,
        *u_grad_trial_trace_ref, *u_dof, *phi_f_nodes, *phi_s_nodes;
      proteus_index_t *mesh_l2g, *u_l2g, *eb_elements;
      int *eb_local;
      bool immersed, embedded;
    };

    // The two elements sharing an interior face do NOT necessarily parametrize it in the same direction, so
    // quadrature index kb can denote DIFFERENT physical points on the two sides (measured: 4 of 14 cut edges at
    // test=8.0/refinement=1, with exactly the mirror offsets |1-2t_k|*L of the Gauss rule). Pairing the sides by raw kb
    // then differences u at two different points, so [[u]] and {{beta grad u}} pick up u's variation ALONG the face
    // instead of the genuine inter-element jump. kmap[s][k] is side s's index for the physical point that side 0 calls
    // k, matched by position (no assumption about the rule being symmetric or ascending); xq are the physical points
    // of both sides. Match over nSpace components only: a component the mapping does not define contributes nothing
    // but noise to the distance. With strict, the pairing is verified (the winning distance is 0 and the runner-up is
    // a full quadrature spacing away) and a failure throws: a mis-pick silently differences u at two different points,
    // and assert() is compiled out by the -DNDEBUG that reaches these translation units. Without it the nearest point
    // is taken (the ghost penalty's pairing). CK is the model's mapping kernel (CompKernel); only its
    // calculateMapping_elementBoundary is used. nFaceQ is the number of quadrature points on one face.
    template <int nSpace, int nFaceQ, class CK>
    inline void pairFacePoints(CK &ck, const FaceMesh &c, const proteus_index_t ebN, int kmap[2][nFaceQ],
                               double xq[2][nFaceQ][3], const double h_edge, const bool strict)
    {
      for (int s = 0; s < 2; s++)
      {
        const proteus_index_t eN_g = c.eb_elements[ebN * 2 + s];
        const int ebN_local_g = c.eb_local[ebN * 2 + s];
        for (int kb = 0; kb < nFaceQ; kb++)
        {
          double jac_g[nSpace * nSpace], jacDet_g, jacInv_g[nSpace * nSpace],
            bJac_g[nSpace * (nSpace - 1)], mT_g[(nSpace - 1) * (nSpace - 1)], mTDS_g, nrm_g[3], xt = 0.0, yt = 0.0, zt = 0.0;
          ck.calculateMapping_elementBoundary(eN_g, ebN_local_g, kb, ebN_local_g * nFaceQ + kb,
                                              c.mesh_dof, c.mesh_l2g, c.mesh_trial_trace_ref, c.mesh_grad_trial_trace_ref,
                                              c.boundaryJac_ref, jac_g, jacDet_g, jacInv_g, bJac_g, mT_g, mTDS_g, c.normal_ref, nrm_g,
                                              xt, yt, zt);
          xq[s][kb][0] = xt;
          xq[s][kb][1] = yt;
          xq[s][kb][2] = zt;
        }
      }
      bool used[nFaceQ] = {};
      for (int k = 0; k < nFaceQ; k++)
      {
        kmap[0][k] = k;
        int best = strict ? -1 : 0;
        double bestd = 1.0e300, nextd = 1.0e300;
        for (int j = 0; j < nFaceQ; j++)
        {
          double d = 0.0;
          for (int I = 0; I < nSpace; I++)
            d += std::fabs(xq[1][j][I] - xq[0][k][I]);
          if (d < bestd)
          {
            nextd = bestd;
            bestd = d;
            best = j;
          }
          else if (d < nextd)
            nextd = d;
        }
        if (strict && (best < 0 || used[best] || bestd >= 1.0e-8 * h_edge || nextd <= 2.0 * bestd))
        {
          std::ostringstream msg;
          msg << "unfitted::pairFacePoints: quadrature points on face " << ebN
              << " between elements " << c.eb_elements[ebN * 2 + 0] << " and " << c.eb_elements[ebN * 2 + 1]
              << " do not pair up (k=" << k << ", best=" << best
              << ", d=" << bestd << ", runner-up=" << nextd
              << ", h=" << h_edge << "); the mesh is non-conforming or the"
              << " boundary mapping is inconsistent.";
          throw std::runtime_error(msg.str());
        }
        used[best] = true;
        kmap[1][k] = best;
      }
    }

    // The parameters (s, t) of the points x[k] (nPts of them, 3 coordinates each) of the triangle P0 P1 P2 in 3D:
    // x = P0 + s (P1 - P0) + t (P2 - P0). Solved in the least-squares sense (the normal equations of the 3x2 system),
    // which is exact for points on the face. st receives s, t per point (stride `stride`).
    inline void faceParams(const double P[3][3], const double (*x)[3], const int nPts, double *st, const int stride)
    {
      double v0[3], v1[3];
      for (int I = 0; I < 3; I++)
      {
        v0[I] = P[1][I] - P[0][I];
        v1[I] = P[2][I] - P[0][I];
      }
      const double d00 = v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2], d01 = v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2],
                   d11 = v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2];
      const double den = d00 * d11 - d01 * d01;
      for (int k = 0; k < nPts; k++)
      {
        double v2[3];
        for (int I = 0; I < 3; I++)
          v2[I] = x[k][I] - P[0][I];
        const double d20 = v2[0] * v0[0] + v2[1] * v0[1] + v2[2] * v0[2], d21 = v2[0] * v1[0] + v2[1] * v1[1] + v2[2] * v1[2];
        st[k * stride + 0] = (d11 * d20 - d01 * d21) / den;
        st[k * stride + 1] = (d00 * d21 - d01 * d20) / den;
      }
    }

    // The weights of the two branches on a triangular face cut by both level sets, at nPts points (s, t) of the face's
    // own parameters (vertices v0 < v1 < v2, as faceParams): Wa = the fit of {phi_s > 0, phi_f < 0}, Wb = the fit of
    // {phi_s > 0, phi_f > 0}, each of degree nP_edge with int_F W q = int_{region} q for every q of degree <= nP_edge
    // (cutpair::FacePair: exact clipping of the face by both lines, then a Gram solve). phi_s3, phi_f3: the three vertex
    // values. To restrict to the solid side instead, pass -phi_s.
    template <int nP_edge>
    inline void faceTwoCutWeights(const double *phi_s3, const double *phi_f3, const double *st, const int nPts, const int stride,
                                  double *Wa, double *Wb)
    {
      cutpair::FacePair fp;
      fp.calculate(cutpair::P1Tri{{phi_s3[0], phi_s3[1], phi_s3[2]}}, cutpair::P1Tri{{phi_f3[0], phi_f3[1], phi_f3[2]}}, nP_edge);
      for (int k = 0; k < nPts; k++)
      {
        Wa[k] = fp.eval(fp.cA, st[k * stride], st[k * stride + 1]);
        Wb[k] = fp.eval(fp.cB, st[k * stride], st[k * stride + 1]);
      }
    }

    // 3D SCIFEM: moment-fit weights of the two branches on a triangular face that Gamma_f cuts.
    // H = weight of branch b (phi_f > 0), ImH = weight of branch a (phi_f < 0), at the face quadrature points
    // of side 0 (physical positions xq0), exact for polynomials of degree <= nP_edge. The fit is the 2D
    // equivalent polynomial on the reference triangle: the face's three vertex values of phi_f and the
    // barycentric coordinates of each quadrature point in the face (side 0's vertex order) are all it needs,
    // because the map from the reference triangle to the face is affine and the physical weights carry the
    // face area through dS. Face k of a tetrahedron is opposite local node k; its vertices are the other three.
    // face_gf is the caller's 2D fit object (a Simplex on the reference triangle), reused face after face.
    // With an embedded solid (phi_s_nodes not null) each branch is also restricted to the fluid {phi_s > 0}, as the 2D
    // edge weights are: the fits of the face regions A and B (faceTwoCutWeights) replace the single-cut fit.
    template <int nSpace, int nDOF, int nFaceQ, int nP_edge, class FaceGf>
    inline void cutFaceWeights(FaceGf &face_gf, const proteus_index_t eN0, const int ebN_local0, const double (*xq0)[3],
                   const proteus_index_t *u_l2g, const double *mesh_dof, const double *phi_nodes, const double *phi_s_nodes,
                   double *H, double *ImH)
    {
      if constexpr (nSpace == 3)
      {
        double P[3][3], phi3[3], phis3[3];
        for (int m = 0; m < 3; m++)
        {
          const int ln = (m < ebN_local0) ? m : m + 1;
          const proteus_index_t dof = u_l2g[eN0 * nDOF + ln];
          phi3[m] = phi_nodes[dof];
          phis3[m] = phi_s_nodes ? phi_s_nodes[dof] : 1.0;
          for (int I = 0; I < 3; I++)
            P[m][I] = mesh_dof[dof * 3 + I];
        }
        double xi[nFaceQ * 3];
        faceParams(P, xq0, nFaceQ, xi, 3);
        if (phi_s_nodes)
        {
          faceTwoCutWeights<nP_edge>(phis3, phi3, xi, nFaceQ, 3, ImH, H);
          return;
        }
        for (int k = 0; k < nFaceQ; k++)
          xi[k * 3 + 2] = 0.0;
        static const double ref_nodes[9] = {0., 0., 0., 1., 0., 0., 0., 1., 0.};
        const int icase = face_gf.calculate(phi3, ref_nodes, xi, false);
        for (int k = 0; k < nFaceQ; k++)
        {
          if (icase == 1)
          {
            H[k] = 1.0;
            ImH[k] = 0.0;
          }
          else if (icase == -1)
          {
            H[k] = 0.0;
            ImH[k] = 1.0;
          }
          else
          {
            face_gf.set_quad(k);
            H[k] = face_gf.H(0., 0.);
            ImH[k] = face_gf.ImH(0., 0.);
          }
        }
      }
    }

    // The weights of the two branches on the cut face of a SCIFEM face, at side 0's quadrature points xq0: H = branch b
    // (phi_f > 0), ImH = branch a. The facet integrand is DISCONTINUOUS at the interface crossing, so a fixed whole-face
    // Gauss rule cannot integrate it directly: the two one-sided integrands are weighted by a moment-fit Heaviside
    // instead, exact for any polynomial integrand of degree <= nP_edge (P1: <= 1, P2: <= 3 for the consistency terms,
    // 2p for the penalty) -- no linearity assumption, unlike a split-quadrature scheme. ONE fit per face, in side 0's
    // parametrization: the two sides' fits are mirror images, moment-equivalent but not pointwise equal, so they must not
    // be mixed. Each branch is intersected with the fluid side {phi_s > 0} (phi_s is 1 without an embedded solid, so this
    // is then exactly the single Gamma_f fit and its complement). 2D: the edge fit along the edge; 3D: the 2D Heaviside
    // fit on the cut triangle, or with a solid the fits of the face regions (cutFaceWeights).
    // face_gf is passed on to cutFaceWeights (3D); nP_edge is the degree of the 2D edge fit.
    template <int nSpace, int nDOF, int nFaceQ, int nP_edge, class FaceGf>
    inline void faceCutWeights(FaceGf &face_gf, const FaceMesh &c, const proteus_index_t ebN, const double (*xq0)[3], double *ImH_e, double *H_e)
    {
      const proteus_index_t eN0 = c.eb_elements[ebN * 2];
      const int ebN_local0 = c.eb_local[ebN * 2];
      if constexpr (nSpace == 2)
      {
        const int n0l = (ebN_local0 + 1) % 3, n1l = (ebN_local0 + 2) % 3;
        const int ln[2] = {n0l, n1l};
        double edge_nodes[2][3] = {}, phi_edge[2] = {}, phi_s_edge[2] = {};
        for (int e = 0; e < 2; e++)
        {
          const proteus_index_t dof = c.u_l2g[eN0 * nDOF + ln[e]];
          phi_edge[e] = c.phi_f_nodes[dof];
          phi_s_edge[e] = c.embedded ? c.phi_s_nodes[dof] : 1.0;
          for (int I = 0; I < 3; I++)
            edge_nodes[e][I] = c.mesh_dof[dof * 3 + I];
        }
        double edge_vec[3];
        double edge_len2 = 0.0;
        for (int I = 0; I < 3; I++)
        {
          edge_vec[I] = edge_nodes[1][I] - edge_nodes[0][I];
          edge_len2 += edge_vec[I] * edge_vec[I];
        }
        double C_a_edge[nP_edge + 1], C_b_edge[nP_edge + 1];
        equivalent_polynomials::calculate_edge_interval_H<nP_edge>(-phi_edge[0], -phi_edge[1], phi_s_edge[0], phi_s_edge[1], C_a_edge);
        equivalent_polynomials::calculate_edge_interval_H<nP_edge>(phi_edge[0], phi_edge[1], phi_s_edge[0], phi_s_edge[1], C_b_edge);
        for (int k = 0; k < nFaceQ; k++)
        {
          // t of this physical point along side 0's edge direction, then H_hat(t)
          double proj = 0.0;
          for (int I = 0; I < 3; I++)
            proj += (xq0[k][I] - edge_nodes[0][I]) * edge_vec[I];
          const double t_edge = (edge_len2 > 1.0e-24) ? (proj / edge_len2) : 0.0;
          H_e[k] = equivalent_polynomials::evaluate_edge_poly<nP_edge>(C_b_edge, t_edge);
          ImH_e[k] = equivalent_polynomials::evaluate_edge_poly<nP_edge>(C_a_edge, t_edge);
        }
      }
      else
        cutFaceWeights<nSpace, nDOF, nFaceQ, nP_edge>(face_gf, eN0, ebN_local0, xq0, c.u_l2g, c.mesh_dof, c.phi_f_nodes,
                                                     c.embedded ? c.phi_s_nodes : nullptr, H_e, ImH_e);
    }
  } // namespace unfitted
} // namespace proteus
#endif
