/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_eval.h"

PolymlpEval::PolymlpEval(){}

PolymlpEval::PolymlpEval(const feature_params& fp, const vector1d& coeffs){

    use_openmp = true;

    vector1d coeffs_rev(coeffs.size());
    for (size_t i = 0; i < coeffs.size(); ++i) coeffs_rev[i] = 2.0 * coeffs[i];
    polymlp_api.set_potential_model(fp, coeffs_rev);

}

PolymlpEval::~PolymlpEval(){}

void PolymlpEval::eval(
    const vector1i& types,
    NeighborHalf& neigh,
    const bool use_openmp_,
    double& energy,
    vector2d& forces,
    vector1d& stress
){
    use_openmp = use_openmp_;
    n_atom = types.size();
    const auto& fp = polymlp_api.get_fp();

    if (fp.feature_type == "pair"){
        eval_pair(types, neigh, energy, forces, stress);
    }
    else if (fp.feature_type == "gtinv"){
        eval_gtinv(types, neigh, energy, forces, stress);
    }
}

/*--- feature_type = pair ----------------------------------------------*/

void PolymlpEval::eval_pair(
    const vector1i& types,
    NeighborHalf& neigh,
    double& energy,
    vector2d& forces,
    vector1d& stress
){
    const auto& fp = polymlp_api.get_fp();
    const auto& maps = polymlp_api.get_maps();
    const auto& type_pairs = maps.type_pairs;
    const auto& tp_to_params = maps.tp_to_params;

    vector2d prod_sum_e, prod_sum_f;
    compute_sum(types, neigh, prod_sum_e, prod_sum_f);

    energy = 0.0;
    forces.resize(n_atom);
    for (int i = 0; i < n_atom; ++i) forces[i] = vector1d(3, 0.0);
    stress = vector1d(6, 0.0);

    //vector2d e_array(n_atom),fx_array(n_atom),fy_array(n_atom),fz_array(n_atom);
    //for (int i = 0; i < n_atom; ++i) {
    //    int jsize = neigh.size(i);
    //    e_array[i].resize(jsize);
    //    fx_array[i].resize(jsize);
    //    fy_array[i].resize(jsize);
    //    fz_array[i].resize(jsize);
    //}

    //#ifdef _OPENMP
    //#pragma omp parallel for schedule(guided) if (use_openmp)
    //#endif
    for (int i = 0; i < n_atom; ++i) {
        int type1, type2, tp;
        double dx, dy, dz, dis, e_ij, f_ij, fx, fy, fz;
        vector1d fn(fp.params.size());
        vector1d fn_d(fp.params.size());

        type1 = types[i];
        const auto& maps_type = maps.maps_type[type1];
        const auto& ntp_attrs1 = maps_type.ntp_attrs_tp;

        auto [begin, end] = neigh.range(i);
        for (int k = begin; k < end; ++k) {
            int jj = k - begin;
            int j = neigh.neighbor_atom(k);
            neigh.diff_ij(k, dx, dy, dz);
            dis = sqrt(dx*dx + dy*dy + dz*dz);
            if (dis >= fp.cutoff)
                continue;

            type2 = types[j];
            tp = type_pairs[type1][type2];
            const auto& params = tp_to_params[tp];
            get_fn_(dis, fp, params, fn, fn_d);

            e_ij = 0.0, f_ij = 0.0;
            const auto& attrs = ntp_attrs1[tp];
            for (const auto& ntp: attrs){
                const int idx_i = ntp.ilocal_id;
                const int idx_j = ntp.jlocal_id;
                const auto& prod_ei = prod_sum_e[i][idx_i];
                const auto& prod_ej = prod_sum_e[j][idx_j];
                const auto& prod_fi = prod_sum_f[i][idx_i];
                const auto& prod_fj = prod_sum_f[j][idx_j];
                e_ij += fn[ntp.n_id] * (prod_ei + prod_ej);
                f_ij += fn_d[ntp.n_id] * (prod_fi + prod_fj);
            }
            f_ij *= - 1.0 / dis;
            fx = f_ij * dx;
            fy = f_ij * dy;
            fz = f_ij * dz;

            //e_array[i][jj] = e_ij;
            //fx_array[i][jj] = fx;
            //fy_array[i][jj] = fy;
            //fz_array[i][jj] = fz;
            energy += e_ij;
            forces[i][0] += fx, forces[i][1] += fy, forces[i][2] += fz;
            forces[j][0] -= fx, forces[j][1] -= fy, forces[j][2] -= fz;
            stress[0] += dx * fx;
            stress[1] += dy * fy;
            stress[2] += dz * fz;
            stress[3] += dx * fy;
            stress[4] += dy * fz;
            stress[5] += dz * fx;
        }
    }
    //collect_properties(
    //    e_array, fx_array, fy_array, fz_array, neigh,
    //    energy, forces, stress
    //);
}

void PolymlpEval::compute_sum(
    const vector1i& types,
    NeighborHalf& neigh,
    vector2d& prod_sum_e,
    vector2d& prod_sum_f)
{
    prod_sum_e = vector2d(n_atom);
    prod_sum_f = vector2d(n_atom);

    const auto& fp = polymlp_api.get_fp();
    const auto& maps = polymlp_api.get_maps();
    const auto& type_pairs = maps.type_pairs;
    const auto& tp_to_params = maps.tp_to_params;

    vector1i offset_full, neighbor_full;
    vector1d dx_full, dy_full, dz_full;
    neigh.get_full_list(neighbor_full, dx_full, dy_full, dz_full, offset_full);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(guided) if (use_openmp)
    #endif
    for (int i = 0; i < n_atom; ++i) {
        const int type1 = types[i];
        const auto& maps_type = maps.maps_type[type1];
        const auto& ntp_attrs = maps_type.ntp_attrs;
        const auto& ntp_attrs1 = maps_type.ntp_attrs_tp;

        vector1d fn(fp.params.size());
        vector1d antp(ntp_attrs.size(), 0.0);
        for (int k = offset_full[i]; k < offset_full[i + 1]; ++k){
            const int j = neighbor_full[k];
            double dx = - dx_full[k];
            double dy = - dy_full[k];
            double dz = - dz_full[k];
            double dis = sqrt(dx*dx + dy*dy + dz*dz);
            if (dis >= fp.cutoff)
                continue;

            const int type2 = types[j];
            const int tp = type_pairs[type1][type2];
            const auto& params = tp_to_params[tp];
            get_fn_(dis, fp, params, fn);
            const auto& attrs = ntp_attrs1[tp];
            for (const auto& ntp: attrs){
                const int idx_i = ntp.ilocal_id;
                antp[idx_i] += fn[ntp.n_id];
            }
        }
        polymlp_api.compute_sum(antp, types[i], prod_sum_e[i], prod_sum_f[i]);
    }
}
/*******************************************************************************
  Feature_type = gtinv
********************************************************************************/

void PolymlpEval::eval_gtinv(
    const vector1i& types,
    NeighborHalf& neigh,
    double& energy,
    vector2d& forces,
    vector1d& stress){

    vector2dc prod_sum_e, prod_sum_f;
    auto t1 = std::chrono::high_resolution_clock::now();
    compute_sum_of_prod_anlmtp(types, neigh, prod_sum_e, prod_sum_f);
    auto t2 = std::chrono::high_resolution_clock::now();

    const auto& fp = polymlp_api.get_fp();
    const auto& maps = polymlp_api.get_maps();
    const auto& type_pairs = maps.type_pairs;
    const auto& tp_to_params = maps.tp_to_params;
    const int n_fn = fp.params.size();
    const int n_lm_half_ = (fp.maxl + 1) * (fp.maxl + 2) / 2;

    vector2d e_array(n_atom),fx_array(n_atom),fy_array(n_atom),fz_array(n_atom);
    for (int i = 0; i < n_atom; ++i) {
        int jsize = neigh.size(i);
        e_array[i].resize(jsize);
        fx_array[i].resize(jsize);
        fy_array[i].resize(jsize);
        fz_array[i].resize(jsize);
    }

    auto t3 = std::chrono::high_resolution_clock::now();

    #ifdef _OPENMP
    #pragma omp parallel for schedule(guided) if (use_openmp)
    #endif
    for (int i = 0; i < n_atom; ++i) {
        int type1, type2, tp;
        double dx, dy, dz, dis;
        double e_ij, fx, fy, fz;
        dc val, valx, valy, valz, d1;
        vector1d fn(n_fn), fn_d(n_fn);
        vector1dc ylm(n_lm_half_), ylm_dx(n_lm_half_),
                  ylm_dy(n_lm_half_), ylm_dz(n_lm_half_);

        type1 = types[i];
        const auto& maps_type = maps.maps_type[type1];

        auto [begin, end] = neigh.range(i);
        for (int k = begin; k < end; ++k) {
            int jj = k - begin;
            int j = neigh.neighbor_atom(k);
            // (dx, dy, dz) = pos[i] - pos[j]
            neigh.diff_ij(k, dx, dy, dz);
            dis = sqrt(dx*dx + dy*dy + dz*dz);
            if (dis >= fp.cutoff)
                continue;

            type2 = types[j];
            tp = type_pairs[type1][type2];
            const auto& params = tp_to_params[tp];
            get_fn_(dis, fp, params, fn, fn_d);
            get_ylm_(dis, dx, dy, dz, fp.maxl, ylm, ylm_dx, ylm_dy, ylm_dz);

            /* Original code.
            const auto& ylm_groups = maps_type.ylm_groups[tp];
            const auto& grp_terms  = maps_type.nlmtp_grp_terms[tp];

            const auto& pe_i = prod_sum_e[i];
            const auto& pe_j = prod_sum_e[j];
            const auto& pf_i = prod_sum_f[i];
            const auto& pf_j = prod_sum_f[j];

            double e_ij  = 0.0;
            double r_acc = 0.0;
            double fx    = 0.0;
            double fy    = 0.0;
            double fz    = 0.0;

            for (const auto& grp : ylm_groups) {
                const double sign_j = grp.is_l_even ? 1.0 : -1.0;

                dc sum_e(0.0, 0.0);
                dc sum_f(0.0, 0.0);
                dc sum_fd(0.0, 0.0);

                for (int gid = grp.begin; gid < grp.end; ++gid) {
                    const auto& t = grp_terms[gid];
                    const double fn_val = fn[t.n_id];
                    if (fn_val < 1e-20) continue;

                    const dc pair_e = pe_i[t.idx_i] + sign_j * pe_j[t.idx_j];
                    const dc pair_f = pf_i[t.idx_i] + sign_j * pf_j[t.idx_j];

                    sum_e  += fn_val       * pair_e;
                    sum_f  += fn_val       * pair_f;
                    sum_fd += fn_d[t.n_id] * pair_f;
                }

                if (grp.is_m_zero) {
                    sum_e  *= 0.5;
                    sum_f  *= 0.5;
                    sum_fd *= 0.5;
                }

                const int ylmkey = grp.ylm_key;
                const dc& y = ylm[ylmkey];

                e_ij  += prod_real(y,              sum_e);
                r_acc += prod_real(y,              sum_fd);
                fx    += prod_real(ylm_dx[ylmkey], sum_f);
                fy    += prod_real(ylm_dy[ylmkey], sum_f);
                fz    += prod_real(ylm_dz[ylmkey], sum_f);
            }

            if (r_acc != 0.0) {
                const double r_coeff = r_acc / dis;
                fx += r_coeff * dx;
                fy += r_coeff * dy;
                fz += r_coeff * dz;
            }
            */
            const auto& ylm_groups = maps_type.ylm_groups[tp];
            const auto& grp_terms = maps_type.nlmtp_grp_terms[tp];

            const auto& pe_i = prod_sum_e[i];
            const auto& pe_j = prod_sum_e[j];
            const auto& pf_i = prod_sum_f[i];
            const auto& pf_j = prod_sum_f[j];

            double e_ij = 0.0;
            double r_acc = 0.0;
            double fx    = 0.0;
            double fy    = 0.0;
            double fz    = 0.0;

            for (const auto& grp : ylm_groups) {
                double ae_r  = 0.0, ae_i  = 0.0;
                double af_r  = 0.0, af_i  = 0.0;
                double afd_r = 0.0, afd_i = 0.0;

                if (grp.is_l_even) {
                    for (int gid = grp.begin; gid < grp.end; ++gid) {
                        const auto& t = grp_terms[gid];
                        const double fn_val = fn[t.n_id];
                        if (fn_val < 1e-20) continue;
                        const double fn_d_val = fn_d[t.n_id];

                        const dc& pei = pe_i[t.idx_i];
                        const dc& pej = pe_j[t.idx_j];
                        const dc& pfi = pf_i[t.idx_i];
                        const dc& pfj = pf_j[t.idx_j];

                        const double se_r = pei.real() + pej.real();
                        const double se_i = pei.imag() + pej.imag();
                        const double sf_r = pfi.real() + pfj.real();
                        const double sf_i = pfi.imag() + pfj.imag();

                        ae_r  += fn_val   * se_r;
                        ae_i  += fn_val   * se_i;
                        af_r  += fn_val   * sf_r;
                        af_i  += fn_val   * sf_i;
                        afd_r += fn_d_val * sf_r;
                        afd_i += fn_d_val * sf_i;
                    }
                } else {
                    for (int gid = grp.begin; gid < grp.end; ++gid) {
                        const auto& t = grp_terms[gid];
                        const double fn_val = fn[t.n_id];
                        if (fn_val < 1e-20) continue;
                        const double fn_d_val = fn_d[t.n_id];

                        const dc& pei = pe_i[t.idx_i];
                        const dc& pej = pe_j[t.idx_j];
                        const dc& pfi = pf_i[t.idx_i];
                        const dc& pfj = pf_j[t.idx_j];

                        const double se_r = pei.real() - pej.real();
                        const double se_i = pei.imag() - pej.imag();
                        const double sf_r = pfi.real() - pfj.real();
                        const double sf_i = pfi.imag() - pfj.imag();

                        ae_r  += fn_val   * se_r;
                        ae_i  += fn_val   * se_i;
                        af_r  += fn_val   * sf_r;
                        af_i  += fn_val   * sf_i;
                        afd_r += fn_d_val * sf_r;
                        afd_i += fn_d_val * sf_i;
                    }
                }

                const int ylmkey = grp.ylm_key;
                const double c = grp.is_m_zero ? 0.5 : 1.0;
                const dc ae(ae_r, ae_i);
                const dc af(af_r, af_i);
                const dc afd(afd_r, afd_i);
                const dc& y = ylm[ylmkey];

                e_ij  += c * prod_real(y,              ae);
                r_acc += c * prod_real(y,              afd);
                fx    += c * prod_real(ylm_dx[ylmkey], af);
                fy    += c * prod_real(ylm_dy[ylmkey], af);
                fz    += c * prod_real(ylm_dz[ylmkey], af);
            }

            if (fabs(r_acc) > 1e-20) {
                const double r_coeff = r_acc / dis;
                fx += r_coeff * dx;
                fy += r_coeff * dy;
                fz += r_coeff * dz;
            }

            e_array[i][jj] = e_ij;
            fx_array[i][jj] = - fx;
            fy_array[i][jj] = - fy;
            fz_array[i][jj] = - fz;
        }
    }
    auto t4 = std::chrono::high_resolution_clock::now();
    collect_properties(
        e_array, fx_array, fy_array, fz_array, neigh,
        energy, forces, stress
    );
    auto t5 = std::chrono::high_resolution_clock::now();
    auto dur1 = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1);
    auto dur2 = std::chrono::duration_cast<std::chrono::nanoseconds>(t4 - t3);
    auto dur3 = std::chrono::duration_cast<std::chrono::nanoseconds>(t5 - t4);
    std::cout << dur1.count() << " " << dur2.count() << " "
        << dur3.count() << std::endl;
}


void PolymlpEval::collect_properties(
    const vector2d& e_array,
    const vector2d& fx_array,
    const vector2d& fy_array,
    const vector2d& fz_array,
    NeighborHalf& neigh,
    double& energy,
    vector2d& forces,
    vector1d& stress
){
    const auto& fp = polymlp_api.get_fp();

    energy = 0.0;
    forces.resize(n_atom);
    for (int i = 0; i < n_atom; ++i) forces[i] = vector1d(3, 0.0);
    stress = vector1d(6, 0.0);

    double dx, dy, dz, dis, fx, fy, fz;
    for (int i = 0; i < n_atom; ++i) {
        auto [begin, end] = neigh.range(i);
        for (int k = begin; k < end; ++k) {
            int jj = k - begin;
            int j = neigh.neighbor_atom(k);
            neigh.diff_ij(k, dx, dy, dz);
            dis = sqrt(dx*dx + dy*dy + dz*dz);
            if (dis >= fp.cutoff)
                continue;

            energy += e_array[i][jj];
            fx = fx_array[i][jj];
            fy = fy_array[i][jj];
            fz = fz_array[i][jj];
            forces[i][0] += fx, forces[i][1] += fy, forces[i][2] += fz;
            forces[j][0] -= fx, forces[j][1] -= fy, forces[j][2] -= fz;
            stress[0] += dx * fx;
            stress[1] += dy * fy;
            stress[2] += dz * fz;
            stress[3] += dx * fy;
            stress[4] += dy * fz;
            stress[5] += dz * fx;
        }
    }
}

void PolymlpEval::compute_sum_of_prod_anlmtp(
    const vector1i& types,
    NeighborHalf& neigh,
    vector2dc& prod_sum_e,
    vector2dc& prod_sum_f)
{
    prod_sum_e = vector2dc(n_atom);
    prod_sum_f = vector2dc(n_atom);

    const auto& fp = polymlp_api.get_fp();
    const auto& maps = polymlp_api.get_maps();
    const auto& type_pairs = maps.type_pairs;
    const auto& tp_to_params = maps.tp_to_params;
    const int n_lm_half_ = (fp.maxl + 1) * (fp.maxl + 2) / 2;

    vector1i offset_full, neighbor_full;
    vector1d dx_full, dy_full, dz_full;
    neigh.get_full_list(neighbor_full, dx_full, dy_full, dz_full, offset_full);

    #ifdef _OPENMP
    #pragma omp parallel for schedule(guided) if (use_openmp)
    #endif
    for (int i = 0; i < n_atom; ++i) {
        auto t1 = std::chrono::high_resolution_clock::now();
        int type1, type2, tp;
        vector1d fn(fp.params.size());
        vector1dc ylm(n_lm_half_);

        type1 = types[i];
        const auto& maps_type = maps.maps_type[type1];

        const auto& n_groups1 = maps_type.n_groups;
        const auto& nlmtp_attrs1 = maps_type.nlmtp_attrs_calc_a;
        const int nlmtp_noconj_size = maps_type.nlmtp_noconj_size;

        vector1d anlmtp_r(nlmtp_noconj_size, 0.0);
        vector1d anlmtp_i(nlmtp_noconj_size, 0.0);
        for (int k = offset_full[i]; k < offset_full[i + 1]; ++k){
            const int j = neighbor_full[k];
            const double dx = - dx_full[k];
            const double dy = - dy_full[k];
            const double dz = - dz_full[k];
            const double dis = sqrt(dx*dx + dy*dy + dz*dz);
            if (dis >= fp.cutoff)
                continue;

            type2 = types[j];
            tp = type_pairs[type1][type2];
            const auto& params = tp_to_params[tp];
            get_fn_(dis, fp, params, fn);
            get_ylm_(dx, dy, dz, fp.maxl, ylm);

            const auto& grps = n_groups1[tp];
            const auto& attrs = nlmtp_attrs1[tp];
            for (const auto& g : grps){
                const double val_fn = fn[g.n_id];
                if (val_fn < 1e-20) continue;

                for (int nlmtp_id = g.begin; nlmtp_id < g.end; ++nlmtp_id){
                    const auto& nlmtp = attrs[nlmtp_id];
                    const int idx_i = nlmtp.idx_i;
                    const dc& val_ylm = ylm[nlmtp.ylm_key];
                    const double val_r = val_fn * val_ylm.real();
                    const double val_i = val_fn * val_ylm.imag();
                    anlmtp_r[idx_i] += val_r;
                    anlmtp_i[idx_i] += val_i;
                }
            }
        }
        auto t2 = std::chrono::high_resolution_clock::now();
        vector1dc anlmtp;
        polymlp_api.compute_anlmtp_conjugate(anlmtp_r, anlmtp_i, types[i], anlmtp);
        auto t3 = std::chrono::high_resolution_clock::now();
        polymlp_api.compute_sum_of_prod_anlmtp(
            anlmtp, types[i], prod_sum_e[i], prod_sum_f[i]
        );
        auto t4 = std::chrono::high_resolution_clock::now();
        auto dur1 = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1);
        auto dur2 = std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2);
        auto dur3 = std::chrono::duration_cast<std::chrono::nanoseconds>(t4 - t3);
        std::cout << dur1.count() << " " << dur2.count() << " "
            << dur3.count() << std::endl;
    }
}
