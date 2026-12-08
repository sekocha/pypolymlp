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

    std::set<vector1i> unique_ids;
    for (const auto& feat : feature.terms) {
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());
        unique_ids.insert(tmp);
        tmp = {ids[2], ids[3]};
        std::sort(tmp.begin(), tmp.end());
        unique_ids.insert(tmp);
    }
    comb2 = vector2i(unique_ids.begin(), unique_ids.end());
    MapFromVec map2;
    int seq = 0;
    for (const auto& ids: unique_ids) {
        map2[ids] = seq;
        ++seq;
    }

    std::vector<Triplet> triplets;
    for (const auto& feat : feature.terms) {
        const auto& ids = feat.nlmtp_ids;
        vector1i tmp = {ids[0], ids[1]};
        std::sort(tmp.begin(), tmp.end());
        int i = map2[tmp];
        tmp = {ids[2], ids[3]};
        std::sort(tmp.begin(), tmp.end());
        int j = map2[tmp];
        triplets.emplace_back(i, j, feat.coeff);
    }

    coeff_mat = SpMat(comb2.size(), comb2.size());
    coeff_mat.setFromTriplets(triplets.begin(), triplets.end());
    coeff_mat.makeCompressed();
}

//dc ComputeProd4::compute(const vector1dc& anlmtp){
///*
//    vector1dc tmp;
//    compute_products(nlmtp_ids_prod, anlmtp, tmp);
//
//    res.resize(prod_ids1.size());
//    for (size_t i = 0; i < prod_ids1.size(); ++i){
//        res[i] = tmp[prod_ids1[i]] * tmp[prod_ids2[i]];
//    }
//*/
//}

double ComputeProd4::compute_real(const vector1dc& anlmtp){

    Eigen::VectorXd tmp_r(comb2.size());
    Eigen::VectorXd tmp_i(comb2.size());
    int i = 0;
    for (auto& pair: comb2){
        dc val = anlmtp[pair[0]] * anlmtp[pair[1]];
        tmp_r[i] = val.real();
        tmp_i[i] = val.imag();
        ++i;
    }
    double res1 = tmp_r.transpose() * coeff_mat * tmp_r;
    double res2 = tmp_i.transpose() * coeff_mat * tmp_i;
    return res1 - res2;
}
