/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products8.h"


ComputeProd8::ComputeProd8(){}
ComputeProd8::ComputeProd8(const SingleFeature& feature){
    set_maps(feature);
}

ComputeProd8::~ComputeProd8(){}

void ComputeProd8::set_maps(const SingleFeature& feature){

    std::set<vector1i> uniq_i, uniq_j;
    for (const auto& feat : feature.terms) {
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1], ids[2], ids[3]};
        std::sort(tmp.begin(), tmp.end());
        uniq_i.insert(tmp);

        tmp = {ids[4], ids[5], ids[6], ids[7]};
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
        vector1i tmp = {ids[0], ids[1], ids[2], ids[3]};
        std::sort(tmp.begin(), tmp.end());
        int i = map_i[tmp];

        tmp = {ids[4], ids[5], ids[6], ids[7]};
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

double ComputeProd8::compute_real(const vector1dc& anlmtp){

    Eigen::VectorXd tmp_ri(comb_i.size());
    Eigen::VectorXd tmp_ii(comb_i.size());
    Eigen::VectorXd tmp_rj(comb_j.size());
    Eigen::VectorXd tmp_ij(comb_j.size());

    for (int i = 0; i < comb_i.size(); ++i) {
        const auto& p = comb_i[i];
        const dc val = anlmtp[p[0]] * anlmtp[p[1]] * anlmtp[p[2]] * anlmtp[p[3]];
        tmp_ri[i] = val.real();
        tmp_ii[i] = val.imag();
    }

    for (int j = 0; j < comb_j.size(); ++j) {
        const auto& p = comb_j[j];
        const dc val = anlmtp[p[0]] * anlmtp[p[1]] * anlmtp[p[2]] * anlmtp[p[3]];
        tmp_rj[j] = val.real();
        tmp_ij[j] = val.imag();
    }
    //double res1 = tmp_ri.transpose() * (coeff * tmp_rj);
    //double res2 = tmp_ii.transpose() * (coeff * tmp_ij);
    double res1 = sandwich_real(coeff, tmp_ri, tmp_rj);
    double res2 = sandwich_real(coeff, tmp_ii, tmp_ij);
    return res1 - res2;
}

dc ComputeProd8::compute(const vector1dc& anlmtp){

    Eigen::VectorXcd tmp_i(comb_i.size());
    Eigen::VectorXcd tmp_j(comb_j.size());

    for (int i = 0; i < comb_i.size(); ++i) {
        const auto& p = comb_i[i];
        tmp_i[i] = anlmtp[p[0]] * anlmtp[p[1]] * anlmtp[p[2]] * anlmtp[p[3]];
    }

    for (int j = 0; j < comb_j.size(); ++j) {
        const auto& p = comb_j[j];
        tmp_j[j] = anlmtp[p[0]] * anlmtp[p[1]] * anlmtp[p[2]] * anlmtp[p[3]];
    }

    return tmp_i.transpose() * (coeff * tmp_j);
}
