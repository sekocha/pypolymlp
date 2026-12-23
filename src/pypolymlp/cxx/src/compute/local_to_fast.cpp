/****************************************************************************

        Copyright (C) 2024 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

#include "compute/local.h"

const double tol = 1e-20;

Local::Local(){}
Local::Local(const int n_atom_i) : n_atom(n_atom_i) {}

Local::~Local(){}

void Local::gtinv(
    PolymlpAPI& polymlp,
    NeighborFull& neigh,
    const vector1i& types,
    const int atom1,
    vector1d& dn
){

    vector1dc anlmtp;
    compute_anlmtp(polymlp, neigh, types, atom1, anlmtp);

    const int type1 = types[atom1];
    polymlp.compute_features(anlmtp, type1, dn);
}


void Local::gtinv_d(
    PolymlpAPI& polymlp,
    NeighborFull& neigh,
    const vector1i& types,
    const int atom1,
    vector1d& dn,
    vector2d& dn_dfx,
    vector2d& dn_dfy,
    vector2d& dn_dfz,
    vector2d& dn_ds
){

    vector1dc anlmtp;
    vector2dc anlmtp_dfx, anlmtp_dfy, anlmtp_dfz, anlmtp_ds;
    compute_anlmtp_d(
        polymlp, neigh, types, atom1,
        anlmtp, anlmtp_dfx, anlmtp_dfy, anlmtp_dfz, anlmtp_ds
    );

    const int type1 = types[atom1];
    polymlp.compute_features(anlmtp, type1, dn);
    polymlp.compute_features_deriv(
        anlmtp, anlmtp_dfx, anlmtp_dfy, anlmtp_dfz, anlmtp_ds,
        type1, dn_dfx, dn_dfy, dn_dfz, dn_ds
    );
}


void Local::compute_anlmtp(
    PolymlpAPI& polymlp,
    NeighborFull& neigh,
    const vector1i& types,
    const int atom1,
    vector1dc& anlmtp
){

    const int type1 = types[atom1];
    const auto& fp = polymlp.get_fp();
    const auto& maps = polymlp.get_maps();
    const auto& type_pairs = maps.type_pairs;
    const auto& tp_to_params = maps.tp_to_params;
    const int n_lm_half_ = (fp.maxl + 1) * (fp.maxl + 2) / 2;

    const auto& maps_type = maps.maps_type[type1];
    const auto& n_groups1 = maps_type.n_groups;
    const auto& nlmtp_attrs1 = maps_type.nlmtp_attrs_calc_a;
    const int nlmtp_noconj_size = maps_type.nlmtp_noconj_size;

    vector1d anlmtp_r(nlmtp_noconj_size, 0.0);
    vector1d anlmtp_i(nlmtp_noconj_size, 0.0);

    int ylmkey;
    double dis, dx, dy, dz;
    dc val;
    vector1d fn(fp.params.size());
    vector1dc ylm(n_lm_half_);

    auto [begin, end] = neigh.range(atom1);
    for (int k = begin; k < end; ++k) {
        int atom2 = neigh.neighbor_atom(k);
        // (dx, dy, dz) = pos[j] - pos[i]
        neigh.diff_ji(k, dx, dy, dz);
        dis = sqrt(dx*dx + dy*dy + dz*dz);
        if (dis >= fp.cutoff)
            continue;

        const int type2 = types[atom2];
        const int tp = type_pairs[type1][type2];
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
                const dc val = val_fn * val_ylm;
                anlmtp_r[idx_i] += val.real();
                anlmtp_i[idx_i] += val.imag();
            }
        }
    }
    polymlp.compute_anlmtp_conjugate(anlmtp_r, anlmtp_i, type1, anlmtp);
}


void Local::compute_anlmtp_d(
    PolymlpAPI& polymlp,
    NeighborFull& neigh,
    const vector1i& types,
    const int atom1,
    vector1dc& anlmtp,
    vector2dc& anlmtp_dfx,
    vector2dc& anlmtp_dfy,
    vector2dc& anlmtp_dfz,
    vector2dc& anlmtp_ds
){
    const int type1 = types[atom1];
    const auto& fp = polymlp.get_fp();
    auto& maps = polymlp.get_maps();
    const auto& type_pairs = maps.type_pairs;
    const auto& tp_to_params = maps.tp_to_params;
    const int n_lm_half_ = (fp.maxl + 1) * (fp.maxl + 2) / 2;

    auto& maps_type = maps.maps_type[type1];
    const auto& n_groups1 = maps_type.n_groups;
    const auto& nlmtp_attrs1 = maps_type.nlmtp_attrs_calc_a;
    const int nlmtp_size = maps_type.nlmtp_size;

    anlmtp     = vector1dc(nlmtp_size, 0.0);
    anlmtp_dfx = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_dfy = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_dfz = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_ds  = vector2dc(nlmtp_size, vector1dc(6, 0.0));

    int atom2;
    double dx,dy,dz,dis;
    dc d1,val,valx,valy,valz;
    vector1d fn(fp.params.size()), fn_d(fp.params.size());
    vector1dc ylm(n_lm_half_), ylm_dx(n_lm_half_),
              ylm_dy(n_lm_half_), ylm_dz(n_lm_half_);

    auto [begin, end] = neigh.range(atom1);
    for (int k = begin; k < end; ++k) {
        int atom2 = neigh.neighbor_atom(k);
        // (dx, dy, dz) = pos[j] - pos[i]
        neigh.diff_ji(k, dx, dy, dz);
        dis = sqrt(dx*dx + dy*dy + dz*dz);
        if (dis >= fp.cutoff)
            continue;

        const int type2 = types[atom2];
        const int tp = type_pairs[type1][type2];
        const auto& params = tp_to_params[tp];
        get_fn_(dis, fp, params, fn, fn_d);
        get_ylm_(dis, dx, dy, dz, fp.maxl, ylm, ylm_dx, ylm_dy, ylm_dz);

        const auto& grps = n_groups1[tp];
        const auto& attrs = nlmtp_attrs1[tp];
        /*
        for (const auto& g : grps){
            const int n_id = g.n_id;
            const double val_fn = fn[n_id];
            const double val_fn_d = fn_d[n_id];

            for (int nlmtp_id = g.begin; nlmtp_id < g.end; ++nlmtp_id){
                const auto& nlmtp = attrs[nlmtp_id];
                const int ylmkey = nlmtp.ylm_key;
                const int idx_full_i = nlmtp.idx_full_i;
                val = val_fn * ylm[ylmkey];
                anlmtp[idx_full_i] += val;

                d1 = val_fn_d * ylm[ylmkey] / dis;
                valx = (d1 * dx + val_fn * ylm_dx[ylmkey]);
                valy = (d1 * dy + val_fn * ylm_dy[ylmkey]);
                valz = (d1 * dz + val_fn * ylm_dz[ylmkey]);

                auto& dx_i = anlmtp_dfx[idx_full_i];
                auto& dy_i = anlmtp_dfy[idx_full_i];
                auto& dz_i = anlmtp_dfz[idx_full_i];
                auto& ds_i = anlmtp_ds[idx_full_i];

                dx_i[atom1] += valx;
                dy_i[atom1] += valy;
                dz_i[atom1] += valz;
                dx_i[atom2] -= valx;
                dy_i[atom2] -= valy;
                dz_i[atom2] -= valz;
                ds_i[0] -= valx * dx;
                ds_i[1] -= valy * dy;
                ds_i[2] -= valz * dz;
                ds_i[3] -= valx * dy;
                ds_i[4] -= valy * dz;
                ds_i[5] -= valz * dx;
            }
        }
        */
        // grps ループの外（ペア (atom1, atom2) ごとに1回だけ計算）
        const double inv_dis = 1.0 / dis;
        const double ux = dx * inv_dis;
        const double uy = dy * inv_dis;
        const double uz = dz * inv_dis;
        const bool diff_atom = (atom1 != atom2);

        dc* __restrict__ anlmtp_ptr       = anlmtp.data();
        const dc* __restrict__ ylm_ptr    = ylm.data();
        const dc* __restrict__ ylm_dx_ptr = ylm_dx.data();
        const dc* __restrict__ ylm_dy_ptr = ylm_dy.data();
        const dc* __restrict__ ylm_dz_ptr = ylm_dz.data();

        for (const auto& g : grps) {
            const int n_id = g.n_id;
            const double val_fn   = fn[n_id];
            const double val_fn_d = fn_d[n_id];

            // カットオフ近傍で val_fn_d が残るケースを取りこぼさないよう両方チェック
            if (std::abs(val_fn) < tol && std::abs(val_fn_d) < tol) continue;

            const double fdx = val_fn_d * ux;
            const double fdy = val_fn_d * uy;
            const double fdz = val_fn_d * uz;

            for (int nlmtp_id = g.begin; nlmtp_id < g.end; ++nlmtp_id) {
                const auto& nlmtp    = attrs[nlmtp_id];
                const int ylmkey     = nlmtp.ylm_key;
                const int idx_full_i = nlmtp.idx_full_i;

                const dc& y  = ylm_ptr[ylmkey];
                const dc& yx = ylm_dx_ptr[ylmkey];
                const dc& yy = ylm_dy_ptr[ylmkey];
                const dc& yz = ylm_dz_ptr[ylmkey];

                const double yr = y.real(), yi = y.imag();
                anlmtp_ptr[idx_full_i] += dc(val_fn * yr, val_fn * yi);

                const double vxr = fdx * yr + val_fn * yx.real();
                const double vxi = fdx * yi + val_fn * yx.imag();
                const double vyr = fdy * yr + val_fn * yy.real();
                const double vyi = fdy * yi + val_fn * yy.imag();
                const double vzr = fdz * yr + val_fn * yz.real();
                const double vzi = fdz * yi + val_fn * yz.imag();

                if (diff_atom) {
                    const dc vx(vxr, vxi);
                    const dc vy(vyr, vyi);
                    const dc vz(vzr, vzi);
                    dc* __restrict__ dx_p = anlmtp_dfx[idx_full_i].data();
                    dc* __restrict__ dy_p = anlmtp_dfy[idx_full_i].data();
                    dc* __restrict__ dz_p = anlmtp_dfz[idx_full_i].data();
                    dx_p[atom1] += vx; dx_p[atom2] -= vx;
                    dy_p[atom1] += vy; dy_p[atom2] -= vy;
                    dz_p[atom1] += vz; dz_p[atom2] -= vz;
                }

                dc* __restrict__ ds_p = anlmtp_ds[idx_full_i].data();
                ds_p[0] -= dc(vxr * dx, vxi * dx);
                ds_p[1] -= dc(vyr * dy, vyi * dy);
                ds_p[2] -= dc(vzr * dz, vzi * dz);
                ds_p[3] -= dc(vxr * dy, vxi * dy);
                ds_p[4] -= dc(vyr * dz, vyi * dz);
                ds_p[5] -= dc(vzr * dx, vzi * dx);
            }
        }
    }
    const auto& nlmtp_attrs_noconj = maps_type.nlmtp_attrs_noconj;

    for (const auto& nlmtp: nlmtp_attrs_noconj){
        const auto& cc_coeff = nlmtp.lm.cc_coeff();
        const int id1 = nlmtp.ilocal_id;
        const int id2 = nlmtp.ilocal_conj_id;
        anlmtp[id2] = cc_coeff * std::conj(anlmtp[id1]);
        for (size_t k = 0; k < n_atom; ++k){
            anlmtp_dfx[id2][k] = cc_coeff * std::conj(anlmtp_dfx[id1][k]);
        }
        for (size_t k = 0; k < n_atom; ++k){
            anlmtp_dfy[id2][k] = cc_coeff * std::conj(anlmtp_dfy[id1][k]);
        }
        for (size_t k = 0; k < n_atom; ++k){
            anlmtp_dfz[id2][k] = cc_coeff * std::conj(anlmtp_dfz[id1][k]);
        }
        for (size_t k = 0; k < 6; ++k){
            anlmtp_ds[id2][k] = cc_coeff * std::conj(anlmtp_ds[id1][k]);
        }
    }
}
