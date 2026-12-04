/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_potential_products.h"


ComputePotentialProd::ComputePotentialProd(){}
ComputePotentialProd::ComputePotentialProd(
    const SingleFeature& feature,
    const vector1d& pot)
{
    set_maps(feature, pot);
}

ComputePotentialProd::~ComputePotentialProd(){}

void ComputePotentialProd::_switch(
    const vector1i& ids,
    std::set<vector1i>& unique_ids
){
    vector1i tmp;
    switch(ids.size()){
        case 0:
            unique_ids.insert(vector1i{});
            break;
        case 1:
            tmp = {ids[0]};
            unique_ids.insert(tmp);
            unique_ids.insert(vector1i{});
            break;
        case 2:
            tmp = {ids[0]};
            unique_ids.insert(tmp);

            tmp = {ids[1]};
            unique_ids.insert(tmp);
            break;
        case 3:
            tmp = {ids[0], ids[1]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[2]};
            unique_ids.insert(tmp);
            break;
        case 4:
            tmp = {ids[0], ids[1]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[2], ids[3]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);
            break;
        case 5:
            tmp = {ids[0], ids[1], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[3], ids[4]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);
            break;
        case 6:
            tmp = {ids[0], ids[1], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[3], ids[4], ids[5]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);
            break;
        case 7:
            tmp = {ids[0], ids[1], ids[2], ids[3]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[4], ids[5], ids[6]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);
            break;
        case 8:
            tmp = {ids[0], ids[1], ids[2], ids[3]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[4], ids[5], ids[6], ids[7]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);
            break;
    }
}

void ComputePotentialProd::_switch(
    const vector1i& ids, MapFromVec& map, int& i, int& j)
{

    vector1i tmp;
    switch(ids.size()){
        case 0:
            tmp = {};
            i = map[tmp];
            j = map[tmp];
            break;
        case 1:
            tmp = {ids[0]};
            i = map[tmp];
            tmp = {};
            j = map[tmp];
            break;
        case 2:
            tmp = {ids[0]};
            i = map[tmp];
            tmp = {ids[1]};
            j = map[tmp];
            break;
        case 3:
            tmp = {ids[0], ids[1]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[2]};
            j = map[tmp];
            break;
        case 4:
            tmp = {ids[0], ids[1]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[2], ids[3]};
            std::sort(tmp.begin(), tmp.end());
            j = map[tmp];
            break;
        case 5:
            tmp = {ids[0], ids[1], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[3], ids[4]};
            std::sort(tmp.begin(), tmp.end());
            j = map[tmp];
            break;
        case 6:
            tmp = {ids[0], ids[1], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[3], ids[4], ids[5]};
            std::sort(tmp.begin(), tmp.end());
            j = map[tmp];
            break;
        case 7:
            tmp = {ids[0], ids[1], ids[2], ids[3]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[4], ids[5], ids[6]};
            std::sort(tmp.begin(), tmp.end());
            j = map[tmp];
            break;
        case 8:
            tmp = {ids[0], ids[1], ids[2], ids[3]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[4], ids[5], ids[6], ids[7]};
            std::sort(tmp.begin(), tmp.end());
            j = map[tmp];
            break;
    }
}


void ComputePotentialProd::set_maps(
    const SingleFeature& feature,
    const vector1d& pot)
{

    std::set<vector1i> unique_ids;
    for (const auto& feat : feature) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());
        _switch(ids, unique_ids);
    }

    comb = vector2i(unique_ids.begin(), unique_ids.end());
    MapFromVec map;
    int seq = 0;
    for (const auto& ids: unique_ids) {
        map[ids] = seq;
        ++seq;
    }

    std::vector<Triplet> triplets;
    for (const auto& feat : feature) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());
        int i, j;
        _switch(ids, map, i, j);
        triplets.emplace_back(i, j, feat.coeff);
    }

    coeff_mat = SpMat(comb.size(), comb.size());
    coeff_mat.setFromTriplets(triplets.begin(), triplets.end());
    coeff_mat.makeCompressed();
}

dc ComputePotentialProd::compute(const vector1dc& anlmtp){

    Eigen::VectorXcd tmp(comb.size());
    int i = 0;
    for (auto& map1: comb){
        tmp[i] = compute_product<dc>(map1, anlmtp);
        ++i;
    }
    dc res1 = tmp.transpose() * coeff_mat * tmp;
    return res1;
}

double ComputePotentialProd::compute_real(const vector1dc& anlmtp){

    Eigen::VectorXd tmp_r(comb.size());
    Eigen::VectorXd tmp_i(comb.size());
    int i = 0;
    for (auto& map1: comb){
        dc val = compute_product<dc>(map1, anlmtp);
        tmp_r[i] = val.real();
        tmp_i[i] = val.imag();
        ++i;
    }
    double res1 = tmp_r.transpose() * coeff_mat * tmp_r;
    double res2 = tmp_i.transpose() * coeff_mat * tmp_i;
    return res1 - res2;
}
