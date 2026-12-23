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
            if (val_fn < tol) continue;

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
    const auto& nlmtp_attrs1 = maps_type.nlmtp_attrs_calc_ad;

    const auto& nlmtp_attrs_noconj = maps_type.nlmtp_attrs_noconj;
    const int nlmtp_size = maps_type.nlmtp_size;

    anlmtp = vector1dc(nlmtp_size, 0.0);
    anlmtp_dfx = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_dfy = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_dfz = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_ds = vector2dc(nlmtp_size, vector1dc(6, 0.0));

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

        const double inv_dis = 1.0 / dis;
        const double dx_inv = dx * inv_dis;
        const double dy_inv = dy * inv_dis;
        const double dz_inv = dz * inv_dis;

        const auto& grps = n_groups1[tp];
        const auto& attrs = nlmtp_attrs1[tp];
        for (const auto& g : grps){
            const int n_id = g.n_id;
            const double fn_n = fn[n_id];
            if (fn_n < tol) continue;

            const double fnd_dx = fn_d[n_id] * dx_inv;
            const double fnd_dy = fn_d[n_id] * dy_inv;
            const double fnd_dz = fn_d[n_id] * dz_inv;

            for (int nlmtp_id = g.begin; nlmtp_id < g.end; ++nlmtp_id){
                const auto& nlmtp = attrs[nlmtp_id];
                const int ylmkey = nlmtp.ylm_key;
                const int idx_i = nlmtp.idx_i;
                const auto y = ylm[ylmkey];
                anlmtp[idx_i] += fn_n * y;

                const auto valx = fnd_dx * y + fn_n * ylm_dx[ylmkey];
                const auto valy = fnd_dy * y + fn_n * ylm_dy[ylmkey];
                const auto valz = fnd_dz * y + fn_n * ylm_dz[ylmkey];

                auto& ax = anlmtp_dfx[idx_i];
                ax[atom1] += valx;
                ax[atom2] -= valx;
                auto& ay = anlmtp_dfy[idx_i];
                ay[atom1] += valy;
                ay[atom2] -= valy;
                auto& az = anlmtp_dfz[idx_i];
                az[atom1] += valz;
                az[atom2] -= valz;
                auto& as = anlmtp_ds[idx_i];
                as[0] -= valx * dx;
                as[1] -= valy * dy;
                as[2] -= valz * dz;
                as[3] -= valx * dy;
                as[4] -= valy * dz;
                as[5] -= valz * dx;
            }
        }
    }
    for (auto& nlmtp: nlmtp_attrs_noconj){
        const int id1 = nlmtp.ilocal_id;
        const int id2 = nlmtp.ilocal_conj_id;
        if (id1 == id2) continue;
        const double cc_coeff = nlmtp.lm.cc_coeff();
        anlmtp[id2] = cc_coeff * std::conj(anlmtp[id1]);

        auto& ax1 = anlmtp_dfx[id1];
        auto& ax2 = anlmtp_dfx[id2];
        for (size_t k = 0; k < n_atom; ++k)
            ax2[k] = cc_coeff * std::conj(ax1[k]);

        auto& ay1 = anlmtp_dfy[id1];
        auto& ay2 = anlmtp_dfy[id2];
        for (size_t k = 0; k < n_atom; ++k)
            ay2[k] = cc_coeff * std::conj(ay1[k]);

        auto& az1 = anlmtp_dfz[id1];
        auto& az2 = anlmtp_dfz[id2];
        for (size_t k = 0; k < n_atom; ++k)
            az2[k] = cc_coeff * std::conj(az1[k]);

        auto& as1 = anlmtp_ds[id1];
        auto& as2 = anlmtp_ds[id2];
        for (size_t k = 0; k < 6; ++k)
            as2[k] = cc_coeff * std::conj(as1[k]);
    }
}

/*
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
    const auto& nlmtp_attrs_noconj = maps_type.nlmtp_attrs_noconj;
    const int nlmtp_size = maps_type.nlmtp_size;

    anlmtp = vector1dc(nlmtp_size, 0.0);
    anlmtp_dfx = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_dfy = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_dfz = vector2dc(nlmtp_size, vector1dc(n_atom, 0.0));
    anlmtp_ds = vector2dc(nlmtp_size, vector1dc(6, 0.0));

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

        for (const auto& nlmtp: nlmtp_attrs_noconj){
            if (tp != nlmtp.tp or fn[nlmtp.n_id] < tol)
                continue;

            const auto& lm_attr = nlmtp.lm;
            const int ylmkey = lm_attr.ylm_key;
            const int idx_i = nlmtp.ilocal_id;
            const int n_id = nlmtp.n_id;

            val = fn[n_id] * ylm[ylmkey];
            anlmtp[idx_i] += val;

            d1 = fn_d[n_id] * ylm[ylmkey] / dis;
            valx = (d1 * dx + fn[n_id] * ylm_dx[ylmkey]);
            valy = (d1 * dy + fn[n_id] * ylm_dy[ylmkey]);
            valz = (d1 * dz + fn[n_id] * ylm_dz[ylmkey]);

            auto& dx_i = anlmtp_dfx[idx_i];
            auto& dy_i = anlmtp_dfy[idx_i];
            auto& dz_i = anlmtp_dfz[idx_i];
            auto& ds_i = anlmtp_ds[idx_i];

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

    for (auto& nlmtp: nlmtp_attrs_noconj){
        const int id1 = nlmtp.ilocal_id;
        const int id2 = nlmtp.ilocal_conj_id;
        auto& ax1 = anlmtp_dfx[id1];
        auto& ax2 = anlmtp_dfx[id2];
        auto& ay1 = anlmtp_dfy[id1];
        auto& ay2 = anlmtp_dfy[id2];
        auto& az1 = anlmtp_dfz[id1];
        auto& az2 = anlmtp_dfz[id2];
        auto& as1 = anlmtp_ds[id1];
        auto& as2 = anlmtp_ds[id2];

        const double cc_coeff = nlmtp.lm.cc_coeff();
        anlmtp[id2] = cc_coeff * std::conj(anlmtp[id1]);
        for (size_t k = 0; k < n_atom; ++k)
            ax2[k] = cc_coeff * std::conj(ax1[k]);
        for (size_t k = 0; k < n_atom; ++k)
            ay2[k] = cc_coeff * std::conj(ay1[k]);
        for (size_t k = 0; k < n_atom; ++k)
            az2[k] = cc_coeff * std::conj(az1[k]);
        for (size_t k = 0; k < 6; ++k)
            as2[k] = cc_coeff * std::conj(as1[k]);
    }
}
*/
