/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products3.h"


ComputeProd3::ComputeProd3(){}
ComputeProd3::ComputeProd3(const SingleFeature& feature){
    set_maps(feature);
}

ComputeProd3::~ComputeProd3(){}

void ComputeProd3::set_maps(const SingleFeature& feature){

    std::set<vector1i> uniq_i;
    std::set<int> uniq_j;
    for (const auto& feat : feature.terms) {
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());
        uniq_i.insert(tmp);

        uniq_j.insert(ids[2]);
    }
    comb_i = vector2i(uniq_i.begin(), uniq_i.end());
    comb_j = vector1i(uniq_j.begin(), uniq_j.end());

    MapFromVec map_i;
    std::unordered_map<int, int> map_j;
    make_index_map_vec1i(uniq_i, map_i);
    make_index_map<int>(uniq_j, map_j);

    std::vector<Triplet> triplets;
    for (const auto& feat : feature.terms) {
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());
        int i = map_i[tmp];

        int j = map_j[ids[2]];
        triplets.emplace_back(i, j, feat.coeff);
    }

    coeff = SpMat(comb_i.size(), comb_j.size());
    coeff.setFromTriplets(triplets.begin(), triplets.end());
    coeff.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-10;
    });
    coeff.makeCompressed();
}

double ComputeProd3::compute_real(const vector1dc& anlmtp){

    double val = 0.0;
    for (int r = 0; r < coeff.outerSize(); ++r) {
        const auto& p = comb_i[r];
        const dc pi = anlmtp[p[0]] * anlmtp[p[1]];
        for (SpMat::InnerIterator it(coeff, r); it; ++it) {
            const dc pj = anlmtp[comb_j[it.col()]];
            val += it.value() * pi.real() * pj.real();
            val -= it.value() * pi.imag() * pj.imag();
        }
    }
    return val;
}

dc ComputeProd3::compute(const vector1dc& anlmtp){

    Eigen::VectorXcd tmp_i(comb_i.size());
    Eigen::VectorXcd tmp_j(comb_j.size());

    for (int i = 0; i < comb_i.size(); ++i) {
        const auto& p = comb_i[i];
        tmp_i[i] = anlmtp[p[0]] * anlmtp[p[1]];
    }

    for (int j = 0; j < comb_j.size(); ++j) {
        tmp_j[j] = anlmtp[comb_j[j]];
    }

    return tmp_i.transpose() * (coeff * tmp_j);
}


DComputeProd3::DComputeProd3(){}
DComputeProd3::DComputeProd3(const DSingleFeature& feature){
    set_maps(feature);
}

DComputeProd3::~DComputeProd3(){}

void DComputeProd3::set_maps(const DSingleFeature& feature){

    std::set<int> uniq_i;
    std::set<vector1i> uniq_j;
    for (const auto& feat : feature.terms) {
        const int head_id = feat.head_id;
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());

        uniq_i.insert(head_id);
        uniq_j.insert(tmp);
    }
    comb_i = vector1i(uniq_i.begin(), uniq_i.end());
    comb_j = vector2i(uniq_j.begin(), uniq_j.end());

    std::unordered_map<int, int> map_i;
    MapFromVec map_j;
    make_index_map<int>(uniq_i, map_i);
    make_index_map_vec1i(uniq_j, map_j);

    std::vector<Triplet> triplets;
    for (const auto& feat : feature.terms) {
        const int head_id = feat.head_id;
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());
        int i = map_i[head_id];
        int j = map_j[tmp];
        triplets.emplace_back(i, j, feat.coeff);
    }

    coeff = SpMat(comb_i.size(), comb_j.size());
    coeff.setFromTriplets(triplets.begin(), triplets.end());
    coeff.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-15;
    });
    coeff.makeCompressed();
}

void DComputeProd3::compute_real(
    const vector1dc& anlmtp,
    const vector2dc& anlmtp_dfx,
    const vector2dc& anlmtp_dfy,
    const vector2dc& anlmtp_dfz,
    const vector2dc& anlmtp_ds,
    vector1d& res_x,
    vector1d& res_y,
    vector1d& res_z,
    vector1d& res_s)
{

    vector1dc tmp;
    for (const auto& p: comb_j){
        const dc pj = anlmtp[p[0]] * anlmtp[p[1]];
        tmp.emplace_back(pj);
    }

    const int n_col = anlmtp_dfx[0].size();
    const int ns_col = anlmtp_ds[0].size();
    res_x = vector1d(n_col, 0.0);
    res_y = vector1d(n_col, 0.0);
    res_z = vector1d(n_col, 0.0);
    res_s = vector1d(ns_col, 0.0);
    for (int k = 0; k < coeff.outerSize(); ++k) {
        for (SpMat::InnerIterator it(coeff, k); it; ++it) {
            int i = it.row();
            int j = it.col();
            dc prod = tmp[j];
            int ai = comb_i[i];
            double coeff = it.value();
            const auto& ax = anlmtp_dfx[ai];
            const auto& ay = anlmtp_dfy[ai];
            const auto& az = anlmtp_dfz[ai];
            const auto& as = anlmtp_ds[ai];
            for (int c = 0; c < n_col; ++c){
                res_x[c] += coeff * prod_real(ax[c], prod);
                res_y[c] += coeff * prod_real(ay[c], prod);
                res_z[c] += coeff * prod_real(az[c], prod);
            }
            for (int c = 0; c < ns_col; ++c){
                res_s[c] += coeff * prod_real(as[c], prod);
            }
        }
    }
}
