// Standalone test of the small geometry helpers of proteus/Unfitted.h that the model kernels (ADR) call instead of
// writing the same lines themselves: solutionJumpLift, orientedNormal, and BranchBasis's two ways
// of forming a lifted branch field (fieldA + lift, liftedFieldA). Needs only a C++ compiler (no proteus build, no
// Python). Prints one line per check, "FAIL ..." and a non-zero exit if any check fails.
#include <cmath>
#include <cstdio>
#include <random>
#include "Unfitted.h"

using namespace proteus::unfitted;
static int failures = 0;
static void check(const char *what, double err, double tol)
{
	std::printf("%s %-64s %.3e (tol %.1e)\n", err <= tol ? "ok  " : "FAIL", what, err, tol);
	if (!(err <= tol))
		failures++;
}

// solutionJumpLift: branch b minus branch a is the prescribed jump at every node, each node carries the jump on the
// branch of the side it does NOT lie on (a node with phi > 0 is on side b, so its branch-a value needs the lift), and
// the other branch is untouched (exactly zero).
template <int nDOF>
static void test_solution_jump_lift(std::mt19937 &gen)
{
	std::uniform_real_distribution<double> U(-1.0, 1.0);
	double worst_jump = 0.0, worst_zero = 0.0;
	for (int trial = 0; trial < 200; trial++)
	{
		double phi[nDOF], jump[nDOF], JA[nDOF], JB[nDOF];
		for (int i = 0; i < nDOF; i++)
		{
			phi[i] = U(gen);
			jump[i] = U(gen);
		}
		if (trial == 0)
			phi[0] = 0.0; // a node on Gamma_f belongs to side a (phi <= 0)
		solutionJumpLift<nDOF>(phi, jump, JA, JB);
		for (int i = 0; i < nDOF; i++)
		{
			worst_jump = std::max(worst_jump, std::fabs((JB[i] - JA[i]) - jump[i]));
			worst_zero = std::max(worst_zero, std::fabs(phi[i] > 0.0 ? JB[i] : JA[i]));
		}
	}
	char what[128];
	std::snprintf(what, sizeof what, "solutionJumpLift<%d>: JB - JA = [u] at every node", nDOF);
	check(what, worst_jump, 0.0);
	std::snprintf(what, sizeof what, "solutionJumpLift<%d>: the node's own side is not lifted", nDOF);
	check(what, worst_zero, 0.0);
}

// orientedNormal: the result is the fit normal or its negative, has unit length and points along the reference.
template <int nSpace>
static void test_oriented_normal(std::mt19937 &gen)
{
	std::normal_distribution<double> N(0.0, 1.0);
	double worst_len = 0.0, worst_sign = 0.0, worst_par = 0.0;
	for (int trial = 0; trial < 500; trial++)
	{
		double fit[nSpace], ref[nSpace], n[nSpace], nf = 0.0, nr = 0.0;
		for (int I = 0; I < nSpace; I++)
		{
			fit[I] = N(gen);
			ref[I] = N(gen);
			nf += fit[I] * fit[I];
			nr += ref[I] * ref[I];
		}
		for (int I = 0; I < nSpace; I++)
		{
			fit[I] /= std::sqrt(nf);
			ref[I] /= std::sqrt(nr);
		}
		orientedNormal<nSpace>(fit, ref, n);
		double len = 0.0, dot = 0.0, cross = 0.0;
		for (int I = 0; I < nSpace; I++)
		{
			len += n[I] * n[I];
			dot += n[I] * ref[I];
			cross = std::max(cross, std::min(std::fabs(n[I] - fit[I]), std::fabs(n[I] + fit[I])));
		}
		worst_len = std::max(worst_len, std::fabs(len - 1.0));
		worst_sign = std::max(worst_sign, dot < 0.0 ? -dot : 0.0);
		worst_par = std::max(worst_par, cross);
	}
	char what[128];
	std::snprintf(what, sizeof what, "orientedNormal<%d>: unit length", nSpace);
	check(what, worst_len, 1.0e-14);
	std::snprintf(what, sizeof what, "orientedNormal<%d>: n . ref >= 0", nSpace);
	check(what, worst_sign, 0.0);
	std::snprintf(what, sizeof what, "orientedNormal<%d>: n = +/- the fit normal, exactly", nSpace);
	check(what, worst_par, 0.0);
}

// A stand-in for IFEFunctions at one point: what BranchBasis::load reads.
template <int nDOF>
struct FakeBranches
{
	double va[nDOF], vb[nDOF], ga[nDOF][3], gb[nDOF][3], psi[8];
	double VA(int i) { return va[i]; }
	double VA_x(int i) { return ga[i][0]; }
	double VA_y(int i) { return ga[i][1]; }
	double VA_z(int i) { return ga[i][2]; }
	double VB(int i) { return vb[i]; }
	double VB_x(int i) { return gb[i][0]; }
	double VB_y(int i) { return gb[i][1]; }
	double VB_z(int i) { return gb[i][2]; }
	double PSIA() { return psi[0]; }
	double PSIA_x() { return psi[1]; }
	double PSIA_y() { return psi[2]; }
	double PSIA_z() { return psi[3]; }
	double PSIB() { return psi[4]; }
	double PSIB_x() { return psi[5]; }
	double PSIB_y() { return psi[6]; }
	double PSIB_z() { return psi[7]; }
};

// BranchBasis: liftedFieldA/B (one pass over u + J, the SCIFEM form) equals fieldA/B + lift (the element form) to
// round-off, every gradient component carries the flux lift (including z in 3D), and with no lift the two are the same
// numbers bit for bit.
template <int nSpace, int nDOF>
static void test_branch_basis(std::mt19937 &gen)
{
	std::uniform_real_distribution<double> U(-1.0, 1.0);
	double worst = 0.0, worst_nolift = 0.0, worst_psi = 0.0;
	for (int trial = 0; trial < 200; trial++)
	{
		FakeBranches<nDOF> g;
		for (int i = 0; i < nDOF; i++)
		{
			g.va[i] = U(gen);
			g.vb[i] = U(gen);
			for (int I = 0; I < 3; I++)
			{
				g.ga[i][I] = U(gen);
				g.gb[i][I] = U(gen);
			}
		}
		for (int i = 0; i < 8; i++)
			g.psi[i] = U(gen);
		BranchBasis<nSpace, nDOF> bb;
		bb.load(g);
		double u[nDOF], JA[nDOF], JB[nDOF], zero[nDOF] = {};
		for (int i = 0; i < nDOF; i++)
		{
			u[i] = U(gen);
			JA[i] = U(gen);
			JB[i] = U(gen);
		}
		const double J = U(gen);
		for (int side = 0; side < 2; side++)
		{
			const double *Js = side == 0 ? JA : JB;
			double v1, g1[nSpace], vj, gj[nSpace], vj_b, gj_b[nSpace], v2, g2[nSpace];
			if (side == 0)
			{
				bb.fieldA(u, v1, g1);
				bb.lift(JA, JB, J, vj, gj, vj_b, gj_b);
				bb.liftedFieldA(u, Js, J, v2, g2);
			}
			else
			{
				bb.fieldB(u, v1, g1);
				bb.lift(JA, JB, J, vj_b, gj_b, vj, gj);
				bb.liftedFieldB(u, Js, J, v2, g2);
			}
			const double scale = 1.0 + std::fabs(v1) + std::fabs(vj);
			worst = std::max(worst, std::fabs(v1 + vj - v2) / scale);
			for (int I = 0; I < nSpace; I++)
				worst = std::max(worst, std::fabs(g1[I] + gj[I] - g2[I]) / scale);
			// the flux lift alone (zero solution jump): every gradient component is J * grad psi
			double vp, gp[nSpace], vq, gq[nSpace];
			if (side == 0)
				bb.lift(zero, zero, J, vp, gp, vq, gq);
			else
				bb.lift(zero, zero, J, vq, gq, vp, gp);
			for (int I = 0; I < nSpace; I++)
				worst_psi = std::max(worst_psi, std::fabs(gp[I] - J * g.psi[side * 4 + 1 + I]));
			// no lift at all: liftedField and field are the same numbers
			double v3, g3[nSpace];
			if (side == 0)
				bb.liftedFieldA(u, zero, 0.0, v3, g3);
			else
				bb.liftedFieldB(u, zero, 0.0, v3, g3);
			worst_nolift = std::max(worst_nolift, std::fabs(v3 - v1));
			for (int I = 0; I < nSpace; I++)
				worst_nolift = std::max(worst_nolift, std::fabs(g3[I] - g1[I]));
		}
	}
	char what[128];
	std::snprintf(what, sizeof what, "BranchBasis<%dD, %d>: liftedField = field + lift (relative)", nSpace, nDOF);
	check(what, worst, 1.0e-14);
	std::snprintf(what, sizeof what, "BranchBasis<%dD, %d>: lift adds J grad psi to every component", nSpace, nDOF);
	check(what, worst_psi, 1.0e-15);
	std::snprintf(what, sizeof what, "BranchBasis<%dD, %d>: no lift, liftedField = field exactly", nSpace, nDOF);
	check(what, worst_nolift, 0.0);
}

int main()
{
	std::mt19937 gen(20261202);
	test_solution_jump_lift<3>(gen);  // P1 triangle
	test_solution_jump_lift<4>(gen);  // P1 tetrahedron
	test_solution_jump_lift<6>(gen);  // P2 triangle
	test_solution_jump_lift<10>(gen); // P2 tetrahedron
	test_oriented_normal<2>(gen);
	test_oriented_normal<3>(gen);
	test_branch_basis<2, 3>(gen);
	test_branch_basis<2, 6>(gen);
	test_branch_basis<3, 4>(gen);
	test_branch_basis<3, 10>(gen);
	if (failures)
	{
		std::printf("%d FAILED\n", failures);
		return 1;
	}
	std::printf("ALL PASSED\n");
	return 0;
}
