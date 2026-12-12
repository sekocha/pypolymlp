/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products4.h"


ComputeProd4::ComputeProd4(){}
ComputeProd4::ComputeProd4(const SingleFeature& feature){
    set_maps(feature);
}

ComputeProd4::~ComputeProd4(){}

void ComputeProd4::set_maps(const SingleFeature& feature){

    std::set<vector1i> uniq_i, uniq_j;
    for (const auto& feat : feature.terms) {
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());
        uniq_i.insert(tmp);

        tmp = {ids[2], ids[3]};
        std::sort(tmp.begin(), tmp.end());
        uniq_j.insert(tmp);
    }
    comb_i = vector2i(uniq_i.begin(), uniq_i.end());
    comb_j = vector2i(uniq_j.begin(), uniq_j.end());

    MapFromVec map_i, map_j;
    make_index_map_vec1i(uniq_i, map_i);
    make_index_map_vec1i(uniq_j, map_j);

    std::vector<Triplet> triplets;
    for (const auto& feat : feature.terms) {
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());
        int i = map_i[tmp];

        tmp = {ids[2], ids[3]};
        std::sort(tmp.begin(), tmp.end());
        int j = map_j[tmp];
        triplets.emplace_back(i, j, feat.coeff);
    }

    coeff = SpMat(comb_i.size(), comb_j.size());
    coeff.setFromTriplets(triplets.begin(), triplets.end());
    coeff.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-10;
    });
    coeff.makeCompressed();
}


double ComputeProd4::compute_real(const vector1dc& anlmtp){

    Eigen::VectorXd tmp_ri(comb_i.size());
    Eigen::VectorXd tmp_ii(comb_i.size());
    Eigen::VectorXd tmp_rj(comb_j.size());
    Eigen::VectorXd tmp_ij(comb_j.size());

    for (int i = 0; i < comb_i.size(); ++i) {
        const auto& p = comb_i[i];
        const dc val = anlmtp[p[0]] * anlmtp[p[1]];
        tmp_ri[i] = val.real();
        tmp_ii[i] = val.imag();
    }

    for (int j = 0; j < comb_j.size(); ++j) {
        const auto& p = comb_j[j];
        const dc val = anlmtp[p[0]] * anlmtp[p[1]];
        tmp_rj[j] = val.real();
        tmp_ij[j] = val.imag();
    }
    double res1 = sandwich_real(coeff, tmp_ri, tmp_rj);
    double res2 = sandwich_real(coeff, tmp_ii, tmp_ij);
    return res1 - res2;
}

dc ComputeProd4::compute(const vector1dc& anlmtp){

    Eigen::VectorXcd tmp_i(comb_i.size());
    Eigen::VectorXcd tmp_j(comb_j.size());

    for (int i = 0; i < comb_i.size(); ++i) {
        const auto& p = comb_i[i];
        tmp_i[i] = anlmtp[p[0]] * anlmtp[p[1]];
    }

    for (int j = 0; j < comb_j.size(); ++j) {
        const auto& p = comb_j[j];
        tmp_j[j] = anlmtp[p[0]] * anlmtp[p[1]];
    }

    return tmp_i.transpose() * (coeff * tmp_j);
}


DComputeProd4::DComputeProd4(){}
DComputeProd4::DComputeProd4(const DSingleFeature& feature){
    set_maps(feature);
}

DComputeProd4::~DComputeProd4(){}

void DComputeProd4::set_maps(const DSingleFeature& feature){

    std::set<int> uniq_i, uniq_j;
    std::set<vector1i> uniq_k;
    for (const auto& feat : feature.terms) {
        const int head_id = feat.head_id;
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[1], ids[2]};
        std::sort(tmp.begin(), tmp.end());

        uniq_i.insert(head_id);
        uniq_j.insert(ids[0]);
        uniq_k.insert(tmp);
    }
    comb_i = vector1i(uniq_i.begin(), uniq_i.end());
    comb_j = vector1i(uniq_j.begin(), uniq_j.end());
    comb_k = vector2i(uniq_k.begin(), uniq_k.end());

    std::unordered_map<int, int> map_i, map_j;
    MapFromVec map_k;
    make_index_map<int>(uniq_i, map_i);
    make_index_map<int>(uniq_j, map_j);
    make_index_map_vec1i(uniq_k, map_k);

    std::vector<std::vector<Triplet> > triplets(comb_i.size());
    for (const auto& feat : feature.terms) {
        const int head_id = feat.head_id;
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[1], ids[2]};
        std::sort(tmp.begin(), tmp.end());
        int i = map_i[head_id];
        int j = map_j[ids[0]];
        int k = map_k[tmp];
        triplets[i].emplace_back(j, k, feat.coeff);
    }

    for (const auto& tri: triplets){
        coeff = SpMat(comb_j.size(), comb_k.size());
        coeff.setFromTriplets(tri.begin(), tri.end());
        coeff.prune([](int row, int col, double value) {
            return std::abs(value) > 1e-10;
        });
        coeff.makeCompressed();
        coeff_array.emplace_back(coeff);
    }
}

void DComputeProd4::compute_real(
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
    const size_t nlmtp_size = anlmtp_dfx.size();
    const int n_col = static_cast<int>(anlmtp_dfx[0].size());
    const int ns_col = static_cast<int>(anlmtp_ds[0].size());

    Eigen::VectorXcd tmp_j(comb_j.size());
    for (size_t j = 0; j < comb_j.size(); ++j) {
        tmp_j[static_cast<Eigen::Index>(j)] = anlmtp[comb_j[j]];
    }

    Eigen::VectorXcd tmp_k(comb_k.size());
    for (size_t k = 0; k < comb_k.size(); ++k) {
        const auto& p = comb_k[k];
        tmp_k[static_cast<Eigen::Index>(k)] = anlmtp[p[0]] * anlmtp[p[1]];
    }

    res_x.assign(n_col, 0.0);
    res_y.assign(n_col, 0.0);
    res_z.assign(n_col, 0.0);
    res_s.assign(ns_col, 0.0);

    double* __restrict__ rx = res_x.data();
    double* __restrict__ ry = res_y.data();
    double* __restrict__ rz = res_z.data();
    double* __restrict__ rs = res_s.data();

    const size_t n_coeff = coeff_array.size();
    for (size_t i = 0; i < n_coeff; ++i) {
        const auto& coeff = coeff_array[i];
        dc val = sandwich(coeff, tmp_j, tmp_k);
        if (std::abs(val.real()) < 1e-20 && std::abs(val.imag()) < 1e-20) {
            continue;
        }

        const int nlmtp = comb_i[i];
        const auto* __restrict__ ax = anlmtp_dfx[nlmtp].data();
        const auto* __restrict__ ay = anlmtp_dfy[nlmtp].data();
        const auto* __restrict__ az = anlmtp_dfz[nlmtp].data();
        const auto* __restrict__ as = anlmtp_ds[nlmtp].data();

        for (int c = 0; c < n_col; ++c) rx[c] += prod_real(ax[c], val);
        for (int c = 0; c < n_col; ++c) ry[c] += prod_real(ay[c], val);
        for (int c = 0; c < n_col; ++c) rz[c] += prod_real(az[c], val);
        for (int c = 0; c < ns_col; ++c) rs[c] += prod_real(as[c], val);
    }
}
