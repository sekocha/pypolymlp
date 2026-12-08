/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_potential_products.h"
#include <chrono>


ComputePotentialProd::ComputePotentialProd(){}
ComputePotentialProd::ComputePotentialProd(const SingleFeature& feature){
    set_maps_separate(feature);
}

ComputePotentialProd::~ComputePotentialProd(){}

void ComputePotentialProd::_switch(
    const vector1i& ids,
    std::set<vector1i>& unique_ids
){
    vector1i tmp1, tmp2;
    _divide_product(ids, tmp1, tmp2);
    unique_ids.insert(tmp1);
    unique_ids.insert(tmp2);
}

void ComputePotentialProd::_switch(
    const vector1i& ids, MapFromVec& map, int& i, int& j)
{
    vector1i tmp1, tmp2;
    _divide_product(ids, tmp1, tmp2);
    i = map[tmp1];
    j = map[tmp2];
}

void ComputePotentialProd::_divide_product(
    const vector1i& ids, vector1i& tmp1, vector1i& tmp2)
{
    switch(ids.size()){
        case 0:
            tmp1 = {};
            tmp2 = {};
            break;
        case 1:
            tmp1 = {ids[0]};
            tmp2 = {};
            break;
        case 2:
            tmp1 = {ids[0]};
            tmp2 = {ids[1]};
            break;
        case 3:
            tmp1 = {ids[0], ids[1]};
            tmp2 = {ids[2]};
            break;
        case 4:
            tmp1 = {ids[0], ids[1]};
            tmp2 = {ids[2], ids[3]};
            break;
        case 5:
            tmp1 = {ids[0], ids[1], ids[2]};
            tmp2 = {ids[3], ids[4]};
            break;
        case 6:
            tmp1 = {ids[0], ids[1], ids[2]};
            tmp2 = {ids[3], ids[4], ids[5]};
            break;
        case 7:
            tmp1 = {ids[0], ids[1], ids[2], ids[3]};
            tmp2 = {ids[4], ids[5], ids[6]};
            break;
        case 8:
            tmp1 = {ids[0], ids[1], ids[2], ids[3]};
            tmp2 = {ids[4], ids[5], ids[6], ids[7]};
            break;
    }
}


void ComputePotentialProd::set_maps(const SingleFeature& feature){

    std::set<vector1i> unique_ids;
    for (const auto& feat : feature.terms) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());
        _switch(ids, unique_ids);
    }
    comb = vector2i(unique_ids.begin(), unique_ids.end());

    MapFromVec map;
    make_index_map_vec1i(unique_ids, map);

    std::vector<Triplet> triplets;
    for (const auto& feat : feature.terms) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());
        int i, j;
        _switch(ids, map, i, j);
        triplets.emplace_back(i, j, feat.coeff);
    }

    coeff_mat = SpMat(comb.size(), comb.size());
    coeff_mat.setFromTriplets(triplets.begin(), triplets.end());
    coeff_mat.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-10;
    });
    coeff_mat.makeCompressed();
}


void ComputePotentialProd::set_maps_separate(const SingleFeature& feature){

    coeff0 = 0.0;
    std::set<int> unique_ids1, unique_ids2;
    std::set<vector1i> unique_ids3;

    for (const auto& feat : feature.terms) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());

        vector1i tmp1, tmp2;
        switch(ids.size()){
            case 0:
                coeff0 += feat.coeff;
                break;
            case 1:
                unique_ids1.insert(ids[0]);
                break;
            case 2:
                unique_ids2.insert(ids[0]);
                unique_ids2.insert(ids[1]);
                break;
            case 3:
                tmp1 = {ids[0], ids[1]};
                tmp2 = {ids[2]};
                unique_ids3.insert(tmp1);
                unique_ids3.insert(tmp2);
        }
    }
    comb1 = vector1i(unique_ids1.begin(), unique_ids1.end());
    comb2 = vector1i(unique_ids2.begin(), unique_ids2.end());
    comb3 = vector2i(unique_ids3.begin(), unique_ids3.end());

    std::unordered_map<int, int> map1, map2;
    MapFromVec map3;
    make_index_map<int>(unique_ids1, map1);
    make_index_map<int>(unique_ids2, map2);
    make_index_map_vec1i(unique_ids3, map3);

    coeff1 = Eigen::VectorXd::Zero(comb1.size());
    std::vector<Triplet> triplets2, triplets3;
    for (const auto& feat : feature.terms) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());

        int i, j;
        vector1i tmp1, tmp2;
        switch(ids.size()){
            case 1:
                i = map1[ids[0]];
                coeff1[i] += feat.coeff;
//                coeff1.insert(map1[ids[0]], feat.coeff);
                break;
            case 2:
                i = map2[ids[0]];
                j = map2[ids[1]];
                triplets2.emplace_back(i, j, feat.coeff);
                break;
            case 3:
                tmp1 = {ids[0], ids[1]};
                tmp2 = {ids[2]};
                i = map3[tmp1];
                j = map3[tmp2];
                triplets3.emplace_back(i, j, feat.coeff);
                break;
        }
    }
    coeff2 = SpMat(comb2.size(), comb2.size());
    coeff2.setFromTriplets(triplets2.begin(), triplets2.end());
    //coeff2.prune([](int row, int col, double value) {
    //    return std::abs(value) > 1e-10;
    //});
    coeff2.makeCompressed();

    coeff3 = SpMat(comb3.size(), comb3.size());
    coeff3.setFromTriplets(triplets3.begin(), triplets3.end());
    coeff3.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-10;
    });
    coeff3.makeCompressed();
}

void ComputePotentialProd::compute(
    const Eigen::VectorXcd& prod1,
    const Eigen::VectorXcd& prod2,
    const Eigen::VectorXcd& prod3,
    dc& res_e,
    dc& res_f)
{
    Eigen::VectorXcd tmp;

    res_e = coeff0;
    res_f = coeff0;

    dc val = coeff1.dot(prod1);
    res_f += val;
    res_e += val / 2.0;

    if (comb2.size() > 0){
        tmp = coeff2 * prod2;
        dc val = prod2.transpose() * tmp;
        res_f += val;
        res_e += val / 3.0;
    }
    if (comb3.size() > 0){
        tmp = coeff3 * prod3;
        dc val = prod3.transpose() * tmp;
        res_f += val;
        res_e += val / 4.0;
    }
}


dc ComputePotentialProd::compute(const Eigen::VectorXcd& prod){
    Eigen::VectorXcd tmp = coeff_mat * prod;
    dc res = prod.transpose() * tmp;
    return res;
}

dc ComputePotentialProd::compute(const vector1dc& anlmtp){

    Eigen::VectorXcd tmp(comb.size());
    for (int i = 0; i < comb.size(); ++i) {
        tmp[i] = compute_product<dc>(comb[i], anlmtp);
    }
    dc res = tmp.transpose() * (coeff_mat * tmp);
    return res;
}

const vector2i& ComputePotentialProd::get_anlmtp_combs() const {
    return comb;
}
const vector1i& ComputePotentialProd::get_anlmtp_combs1() const {
    return comb1;
}
const vector1i& ComputePotentialProd::get_anlmtp_combs2() const {
    return comb2;
}
const vector2i& ComputePotentialProd::get_anlmtp_combs3() const {
    return comb3;
}



/***************************************************************************/

PotentialProd::PotentialProd(){}
PotentialProd::PotentialProd(const MultipleFeatures& features){
    set_maps_separate(features);
}
PotentialProd::~PotentialProd(){}

void PotentialProd::set_maps(const MultipleFeatures& features){

    std::set<vector1i> unique;
    for (const auto& acc: features){
        ComputePotentialProd comp(acc);
        compute_prod.emplace_back(comp);

        const auto& anlmtp_combs = comp.get_anlmtp_combs();
        for (const auto& c: anlmtp_combs){
            unique.insert(c);
        }
    }
    comb = vector2i(unique.begin(), unique.end());

    MapFromVec map;
    make_index_map_vec1i(unique, map);

    for (auto& comp: compute_prod){
        const auto& anlmtp_combs = comp.get_anlmtp_combs();
        vector1i tmp;
        for (const auto& c: anlmtp_combs){
            tmp.emplace_back(map[c]);
        }
        map_to_each_prod.emplace_back(tmp);
    }
}

void PotentialProd::set_maps_separate(const MultipleFeatures& features){

    std::set<vector1i> unique;
    for (const auto& acc: features){
        ComputePotentialProd comp(acc);
        compute_prod.emplace_back(comp);

        const auto& anlmtp_combs3 = comp.get_anlmtp_combs3();
        for (const auto& c: anlmtp_combs3){
            unique.insert(c);
        }
    }
    comb = vector2i(unique.begin(), unique.end());

    MapFromVec map;
    make_index_map_vec1i(unique, map);

    for (auto& comp: compute_prod){
        const auto& anlmtp_combs3 = comp.get_anlmtp_combs3();
        vector1i tmp;
        for (const auto& c: anlmtp_combs3){
            tmp.emplace_back(map[c]);
        }
        map_to_each_prod3.emplace_back(tmp);
    }
}

void PotentialProd::compute_full(const vector1dc& anlmtp, vector1dc& res){
    Eigen::VectorXcd tmp(comb.size());
    int i = 0;
    for (auto& map1: comb){
        tmp[i] = compute_product<dc>(map1, anlmtp);
        ++i;
    }

    res.resize(compute_prod.size());
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        const auto& map = map_to_each_prod[i];
        auto& comp_obj = compute_prod[i];
        Eigen::VectorXcd prod(map.size());
        for (size_t j = 0; j < map.size(); ++j) {
            prod[j] = tmp[map[j]];
        }
        res[i] = comp_obj.compute(prod);
    }
}

void PotentialProd::compute(
    const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f)
{
    Eigen::VectorXcd tmp(comb.size());
    int i = 0;
    for (auto& map1: comb){
        tmp[i] = compute_product<dc>(map1, anlmtp);
        ++i;
    }

    res_e.resize(compute_prod.size());
    res_f.resize(compute_prod.size());
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        auto& comp_obj = compute_prod[i];

        const auto& map1 = comp_obj.get_anlmtp_combs1();
        const auto& map2 = comp_obj.get_anlmtp_combs2();
        const auto& map3 = map_to_each_prod3[i];

        Eigen::VectorXcd prod1(map1.size()), prod2(map2.size()), prod3(map3.size());
        for (size_t j = 0; j < map1.size(); ++j) {
            prod1[j] = anlmtp[map1[j]];
        }
        for (size_t j = 0; j < map2.size(); ++j) {
            prod2[j] = anlmtp[map2[j]];
        }
        for (size_t j = 0; j < map3.size(); ++j) {
            prod3[j] = tmp[map3[j]];
        }
        dc re, rf;
        comp_obj.compute(prod1, prod2, prod3, re, rf);
        res_e[i] = re;
        res_f[i] = rf;
    }
}
