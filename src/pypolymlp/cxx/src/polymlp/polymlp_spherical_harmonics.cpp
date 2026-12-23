/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

        Ref. Associated Legendre Polynomials and Spherical Harmonics
             Computation for Chemistry Applications (2014).
        Taweetham Limpanuparb and Josh Milthorpe.
        arXiv: 1410.1748 [physics.chem-ph]

        The current implementation is modified from the original algorithm.
        Derivative calculations in mlipkk_spherical_harmonics.cpp are revised.

*****************************************************************************/

#include "polymlp_spherical_harmonics.h"

namespace {

constexpr double kP00       = 0.39894228040143267794; // sqrt(0.5 / M_PI)
constexpr double kInvSqrt2  = 0.70710678118654752440; // 0.5 * M_SQRT2
constexpr double kSqrt3     = 1.7320508075688772935;
constexpr double kSqrt3Div2 = 1.2247448713915890491;
constexpr double kQ11       = -kSqrt3Div2 * kP00;     // -sqrt(3 / (4 * M_PI))
constexpr int    kStackMaxL = 32;

struct PrecomputedTables {
    int max_l = -1;
    std::vector<double> A;     // alm
    std::vector<double> AB;    // alm * blm
    std::vector<double> c_der; // sqrt((l - m) * (l + m + 1))
    std::vector<double> c_lm1; // sqrt(2 * l + 1)
    std::vector<double> c_ll;  // -sqrt(1 + 0.5 / l)
    std::vector<double> c_m0;  // sqrt(0.5 * l * (l + 1))

    void ensure(const int lmax) {
        if (lmax <= max_l) return;
        max_l = lmax;

        const int n_half = (lmax + 1) * (lmax + 2) / 2;
        A.assign(n_half, 0.0);
        AB.assign(n_half, 0.0);
        c_der.assign(n_half, 0.0);
        c_lm1.assign(lmax + 1, 0.0);
        c_ll.assign(lmax + 1, 0.0);
        c_m0.assign(lmax + 1, 0.0);

        for (int l = 0; l <= lmax; ++l) {
            const double ld = static_cast<double>(l);
            c_m0[l] = std::sqrt(0.5 * ld * (ld + 1.0));
        }

        for (int l = 1; l <= lmax; ++l) {
            const int row = l * (l + 1) / 2;
            for (int m = 1; m < l; ++m) {
                c_der[row + m] = std::sqrt(
                    static_cast<double>(l - m) * static_cast<double>(l + m + 1));
            }
        }

        for (int l = 2; l <= lmax; ++l) {
            const double ld   = static_cast<double>(l);
            const double ls   = ld * ld;
            const double lm1s = (ld - 1.0) * (ld - 1.0);
            c_lm1[l] = std::sqrt(2.0 * ld + 1.0);
            c_ll[l]  = -std::sqrt(1.0 + 0.5 / ld);

            const int row = l * (l + 1) / 2;
            for (int m = 0; m <= l - 2; ++m) {
                const double ms = static_cast<double>(m) * static_cast<double>(m);
                const double a  = std::sqrt((4.0 * ls - 1.0) / (ls - ms));
                const double b  = -std::sqrt((lm1s - ms) / (4.0 * lm1s - 1.0));
                A[row + m]  = a;
                AB[row + m] = a * b;
            }
        }
    }
};

inline const PrecomputedTables& get_tables(const int lmax) {
    thread_local PrecomputedTables tbl;
    if (lmax > tbl.max_l) {
        tbl.ensure(lmax);
    }
    return tbl;
}

} // namespace


SphericalHarmonics::SphericalHarmonics(const int lmax) : lmax_(lmax) {
    n_lm_half_ = (lmax + 1) * (lmax + 2) / 2;
    get_tables(lmax);
}

SphericalHarmonics::~SphericalHarmonics(){}


void SphericalHarmonics::compute_ylm(
    const double costheta,
    const double cos_azimuthal,
    const double sin_azimuthal,
    vector1dc& ylm) const
{
    /// List Spherical harmonics with m <= 0.
    /// The order of (l, m) is (0, 0), (1, -1), (1, 0), (2, -2), ...

    if (ylm.size() != n_lm_half_) ylm.resize(n_lm_half_);

    ylm[lm2i_negm(0, 0)] = dc(kP00 * kInvSqrt2, 0.0);
    if (lmax_ == 0) return;

    const auto& tbl = get_tables(lmax_);
    const double st2 = 1.0 - costheta * costheta;
    const double sintheta = (st2 > 0.0) ? std::sqrt(st2) : 0.0;

    double stack_work[5 * (kStackMaxL + 1)];
    thread_local std::vector<double> heap_work;
    double* work = stack_work;
    if (lmax_ > kStackMaxL) {
        const size_t need = static_cast<size_t>(5 * (lmax_ + 1));
        if (heap_work.size() < need) heap_work.resize(need);
        work = heap_work.data();
    }

    const int stride = lmax_ + 1;
    double* __restrict p_prev2 = work;
    double* __restrict p_prev1 = work + stride;
    double* __restrict p_curr  = work + 2 * stride;
    double* __restrict cs      = work + 3 * stride; //  (-1)^mp * kInvSqrt2 * cos(mp * phi)
    double* __restrict ss_neg  = work + 4 * stride; // -(-1)^mp * kInvSqrt2 * sin(mp * phi)

    {
        const double ntc = -2.0 * cos_azimuthal;
        double c2 = kInvSqrt2;
        double c1 = -kInvSqrt2 * cos_azimuthal;
        double s2 = 0.0;
        double s1 = kInvSqrt2 * sin_azimuthal;
        cs[1] = c1;
        ss_neg[1] = s1;
        for (int mp = 2; mp <= lmax_; ++mp) {
            const double c = ntc * c1 - c2;
            const double s = ntc * s1 - s2;
            c2 = c1; c1 = c;
            s2 = s1; s1 = s;
            cs[mp] = c;
            ss_neg[mp] = s;
        }
    }

    // l = 0, 1
    p_prev2[0] = kP00;
    const double p10 = costheta * kSqrt3 * kP00;
    double tmp = sintheta * kQ11;
    p_prev1[0] = p10;
    p_prev1[1] = tmp;

    ylm[lm2i_negm(1, 0)]  = dc(p10 * kInvSqrt2, 0.0);
    ylm[lm2i_negm(1, -1)] = dc(tmp * cs[1], tmp * ss_neg[1]);

    const double* __restrict A_all     = tbl.A.data();
    const double* __restrict AB_all    = tbl.AB.data();
    const double* __restrict c_lm1_all = tbl.c_lm1.data();
    const double* __restrict c_ll_all  = tbl.c_ll.data();

    for (int l = 2; l <= lmax_; ++l) {
        const int row = l * (l + 1) / 2;
        const double* __restrict A_row  = A_all + row;
        const double* __restrict AB_row = AB_all + row;

        // m = 0
        const double p0 = (A_row[0] * costheta) * p_prev1[0] + AB_row[0] * p_prev2[0];
        p_curr[0] = p0;
        ylm[lm2i_negm(l, 0)] = dc(p0 * kInvSqrt2, 0.0);

        // m = 1 .. l - 2
        for (int m = 1; m <= l - 2; ++m) {
            const double pm = (A_row[m] * costheta) * p_prev1[m] + AB_row[m] * p_prev2[m];
            p_curr[m] = pm;
            ylm[lm2i_negm(l, -m)] = dc(pm * cs[m], pm * ss_neg[m]);
        }

        // m = l - 1
        const double plm1 = costheta * c_lm1_all[l] * tmp;
        p_curr[l - 1] = plm1;
        ylm[lm2i_negm(l, -(l - 1))] = dc(plm1 * cs[l - 1], plm1 * ss_neg[l - 1]);

        // m = l
        tmp *= c_ll_all[l] * sintheta;
        p_curr[l] = tmp;
        ylm[lm2i_negm(l, -l)] = dc(tmp * cs[l], tmp * ss_neg[l]);

        double* old = p_prev2;
        p_prev2 = p_prev1;
        p_prev1 = p_curr;
        p_curr  = old;
    }
}

void SphericalHarmonics::compute_ylm_der(
    const double costheta,
    const double cosphi,
    const double sinphi,
    const double r,
    vector1dc& ylm,
    vector1dc& ylm_dx,
    vector1dc& ylm_dy,
    vector1dc& ylm_dz) const
{
    if (ylm.size() != n_lm_half_) ylm.resize(n_lm_half_);
    if (ylm_dx.size() != n_lm_half_) ylm_dx.resize(n_lm_half_);
    if (ylm_dy.size() != n_lm_half_) ylm_dy.resize(n_lm_half_);
    if (ylm_dz.size() != n_lm_half_) ylm_dz.resize(n_lm_half_);

    // l = 0
    const int idx00 = lm2i_negm(0, 0);
    ylm[idx00]    = dc(kP00 * kInvSqrt2, 0.0);
    ylm_dx[idx00] = dc(0.0, 0.0);
    ylm_dy[idx00] = dc(0.0, 0.0);
    ylm_dz[idx00] = dc(0.0, 0.0);
    if (lmax_ == 0) return;

    const auto& tbl = get_tables(lmax_);
    const double st2 = 1.0 - costheta * costheta;
    const double sintheta = (st2 > 0.0) ? std::sqrt(st2) : 0.0;
    const double invr  = 1.0 / r;
    const double ct_cp = costheta * cosphi;
    const double ct_sp = costheta * sinphi;

    double stack_work[7 * (kStackMaxL + 1)];
    thread_local std::vector<double> heap_work;
    double* work = stack_work;
    if (lmax_ > kStackMaxL) {
        const size_t need = static_cast<size_t>(7 * (lmax_ + 1));
        if (heap_work.size() < need) heap_work.resize(need);
        work = heap_work.data();
    }

    const int stride = lmax_ + 1;
    double* __restrict q_prev2 = work;
    double* __restrict q_prev1 = work + stride;
    double* __restrict q_curr  = work + 2 * stride;
    double* __restrict cs_y    = work + 3 * stride; // (-1)^mp * kInvSqrt2 * cos(mp * phi)
    double* __restrict ss_y    = work + 4 * stride; // (-1)^mp * kInvSqrt2 * sin(mp * phi)
    double* __restrict cs_d    = work + 5 * stride; // cs_y * invr
    double* __restrict ss_d    = work + 6 * stride; // ss_y * invr

    {
        const double ntc = -2.0 * cosphi;
        double c2 = kInvSqrt2;
        double c1 = -kInvSqrt2 * cosphi;
        double s2 = 0.0;
        double s1 = -kInvSqrt2 * sinphi;
        cs_y[1] = c1;
        ss_y[1] = s1;
        cs_d[1] = c1 * invr;
        ss_d[1] = s1 * invr;
        for (int mp = 2; mp <= lmax_; ++mp) {
            const double c = ntc * c1 - c2;
            const double s = ntc * s1 - s2;
            c2 = c1; c1 = c;
            s2 = s1; s1 = s;
            cs_y[mp] = c;
            ss_y[mp] = s;
            cs_d[mp] = c * invr;
            ss_d[mp] = s * invr;
        }
    }

    const double* __restrict A_all     = tbl.A.data();
    const double* __restrict AB_all    = tbl.AB.data();
    const double* __restrict c_der_all = tbl.c_der.data();
    const double* __restrict c_lm1_all = tbl.c_lm1.data();
    const double* __restrict c_ll_all  = tbl.c_ll.data();
    const double* __restrict c_m0_all  = tbl.c_m0.data();

    // l = 1
    double p0_prev2 = kP00;
    double p0_prev1 = costheta * kSqrt3 * kP00;
    double q_ll = kQ11;
    q_prev1[1] = q_ll;

    {
        const double p11 = q_ll * sintheta;

        // (l = 1, m = 0)
        const double common = p11 * invr * c_m0_all[1];
        const int idx10 = lm2i_negm(1, 0);
        ylm[idx10]    = dc(p0_prev1 * kInvSqrt2, 0.0);
        ylm_dx[idx10] = dc(common * ct_cp, 0.0);
        ylm_dy[idx10] = dc(common * ct_sp, 0.0);
        ylm_dz[idx10] = dc(-common * sintheta, 0.0);

        // (l = 1, m = -1)
        const double dp     = q_ll;
        const double dtheta = dp * costheta;
        const double C      = cs_d[1];
        const double S      = ss_d[1];
        const double dt_c   = dtheta * C;
        const double dt_s   = dtheta * S;
        const double dp_c   = dp * C;
        const double dp_s   = dp * S;

        const int idx1m1 = lm2i_negm(1, -1);
        ylm[idx1m1]    = dc(p11 * cs_y[1], -p11 * ss_y[1]);
        ylm_dx[idx1m1] = dc(dt_c * ct_cp + dp_s * sinphi,
                           -dt_s * ct_cp + dp_c * sinphi);
        ylm_dy[idx1m1] = dc(dt_c * ct_sp - dp_s * cosphi,
                           -dt_s * ct_sp - dp_c * cosphi);
        ylm_dz[idx1m1] = dc(-dt_c * sintheta,
                             dt_s * sintheta);
    }

    for (int l = 2; l <= lmax_; ++l) {
        const int row = l * (l + 1) / 2;
        const double* __restrict A_row     = A_all + row;
        const double* __restrict AB_row    = AB_all + row;
        const double* __restrict c_der_row = c_der_all + row;

        // m = 0 の P(l, 0)
        const double p0_curr = (A_row[0] * costheta) * p0_prev1 + AB_row[0] * p0_prev2;
        p0_prev2 = p0_prev1;
        p0_prev1 = p0_curr;

        // m = 1 .. l の Q(l, m) = P(l, m) / sintheta
        for (int m = 1; m <= l - 2; ++m) {
            q_curr[m] = (A_row[m] * costheta) * q_prev1[m] + AB_row[m] * q_prev2[m];
        }
        q_curr[l - 1] = costheta * c_lm1_all[l] * q_ll;
        q_ll *= c_ll_all[l] * sintheta;
        q_curr[l] = q_ll;

        double p_m = q_curr[1] * sintheta;

        // (l, m = 0)
        {
            const double common = p_m * invr * c_m0_all[l];
            const int idx0 = lm2i_negm(l, 0);
            ylm[idx0]    = dc(p0_curr * kInvSqrt2, 0.0);
            ylm_dx[idx0] = dc(common * ct_cp, 0.0);
            ylm_dy[idx0] = dc(common * ct_sp, 0.0);
            ylm_dz[idx0] = dc(-common * sintheta, 0.0);
        }

        // (l, mp = 1 .. l - 1)
        for (int mp = 1; mp < l; ++mp) {
            const double p_next = q_curr[mp + 1] * sintheta;
            const double dp     = static_cast<double>(mp) * q_curr[mp];
            const double dtheta = dp * costheta + c_der_row[mp] * p_next;
            const double C      = cs_d[mp];
            const double S      = ss_d[mp];
            const double dt_c   = dtheta * C;
            const double dt_s   = dtheta * S;
            const double dp_c   = dp * C;
            const double dp_s   = dp * S;

            const int idx = lm2i_negm(l, -mp);
            ylm[idx]    = dc(p_m * cs_y[mp], -p_m * ss_y[mp]);
            ylm_dx[idx] = dc(dt_c * ct_cp + dp_s * sinphi,
                            -dt_s * ct_cp + dp_c * sinphi);
            ylm_dy[idx] = dc(dt_c * ct_sp - dp_s * cosphi,
                            -dt_s * ct_sp - dp_c * cosphi);
            ylm_dz[idx] = dc(-dt_c * sintheta,
                              dt_s * sintheta);

            p_m = p_next;
        }

        // (l, mp = l)
        {
            const double dp     = static_cast<double>(l) * q_curr[l];
            const double dtheta = dp * costheta;
            const double C      = cs_d[l];
            const double S      = ss_d[l];
            const double dt_c   = dtheta * C;
            const double dt_s   = dtheta * S;
            const double dp_c   = dp * C;
            const double dp_s   = dp * S;

            const int idx = lm2i_negm(l, -l);
            ylm[idx]    = dc(p_m * cs_y[l], -p_m * ss_y[l]);
            ylm_dx[idx] = dc(dt_c * ct_cp + dp_s * sinphi,
                            -dt_s * ct_cp + dp_c * sinphi);
            ylm_dy[idx] = dc(dt_c * ct_sp - dp_s * cosphi,
                            -dt_s * ct_sp - dp_c * cosphi);
            ylm_dz[idx] = dc(-dt_c * sintheta,
                              dt_s * sintheta);
        }

        double* old = q_prev2;
        q_prev2 = q_prev1;
        q_prev1 = q_curr;
        q_curr  = old;
    }
}


void SphericalHarmonics::normalized_associated_legendre(
    const double costheta, vector1d& p) const
{
    p.resize(n_lm_half_);

    p[lm2i(0, 0)] = kP00;
    if (lmax_ == 0) return;

    const auto& tbl = get_tables(lmax_);
    const double st2 = 1.0 - costheta * costheta;
    const double sintheta = (st2 > 0.0) ? std::sqrt(st2) : 0.0;

    p[lm2i(1, 0)] = costheta * kSqrt3 * kP00;
    double p_ll = sintheta * kQ11;
    p[lm2i(1, 1)] = p_ll;

    const double* __restrict A_all     = tbl.A.data();
    const double* __restrict AB_all    = tbl.AB.data();
    const double* __restrict c_lm1_all = tbl.c_lm1.data();
    const double* __restrict c_ll_all  = tbl.c_ll.data();

    for (int l = 2; l <= lmax_; ++l) {
        const int row = l * (l + 1) / 2;
        const double* __restrict A_row  = A_all + row;
        const double* __restrict AB_row = AB_all + row;

        for (int m = 0; m <= l - 2; ++m) {
            p[lm2i(l, m)] = (A_row[m] * costheta) * p[lm2i(l - 1, m)]
                          + AB_row[m] * p[lm2i(l - 2, m)];
        }
        p[lm2i(l, l - 1)] = costheta * c_lm1_all[l] * p_ll;
        p_ll *= c_ll_all[l] * sintheta;
        p[lm2i(l, l)] = p_ll;
    }
}


void SphericalHarmonics::normalized_associated_legendre(
    const double costheta,
    vector1d& p,
    vector1d& q) const
{
    /// normalized associated Legendre polynomial P_{l}^{m} and P_{l}^{m} / sin_theta
    /// For m >= 0, Y_{l}^{m} = P_{l}^{m} exp^{im phi} / sqrt(2)
    p.resize(n_lm_half_);
    q.resize(n_lm_half_);

    p[lm2i(0, 0)] = kP00;
    q[lm2i(0, 0)] = 0.0;
    if (lmax_ == 0) return;

    const auto& tbl = get_tables(lmax_);
    const double st2 = 1.0 - costheta * costheta;
    const double sintheta = (st2 > 0.0) ? std::sqrt(st2) : 0.0;

    p[lm2i(1, 0)] = costheta * kSqrt3 * kP00;
    q[lm2i(1, 0)] = 0.0;

    double q_ll = kQ11;
    q[lm2i(1, 1)] = q_ll;
    p[lm2i(1, 1)] = q_ll * sintheta;

    const double* __restrict A_all     = tbl.A.data();
    const double* __restrict AB_all    = tbl.AB.data();
    const double* __restrict c_lm1_all = tbl.c_lm1.data();
    const double* __restrict c_ll_all  = tbl.c_ll.data();

    for (int l = 2; l <= lmax_; ++l) {
        const int row = l * (l + 1) / 2;
        const double* __restrict A_row  = A_all + row;
        const double* __restrict AB_row = AB_all + row;

        // m = 0 (q は常に 0)
        q[lm2i(l, 0)] = 0.0;
        p[lm2i(l, 0)] = (A_row[0] * costheta) * p[lm2i(l - 1, 0)]
                      + AB_row[0] * p[lm2i(l - 2, 0)];

        // m = 1 .. l - 2 (p = q * sintheta)
        for (int m = 1; m <= l - 2; ++m) {
            const double qm = (A_row[m] * costheta) * q[lm2i(l - 1, m)]
                            + AB_row[m] * q[lm2i(l - 2, m)];
            q[lm2i(l, m)] = qm;
            p[lm2i(l, m)] = qm * sintheta;
        }

        // m = l - 1
        const double qlm1 = costheta * c_lm1_all[l] * q_ll;
        q[lm2i(l, l - 1)] = qlm1;
        p[lm2i(l, l - 1)] = qlm1 * sintheta;

        // m = l
        q_ll *= c_ll_all[l] * sintheta;
        q[lm2i(l, l)] = q_ll;
        p[lm2i(l, l)] = q_ll * sintheta;
    }
}
