/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_potential_products.h"
#include <chrono>

ComputePotentialProd::ComputePotentialProd(){}
ComputePotentialProd::ComputePotentialProd(const SingleFeature& feature){
    set_maps(feature);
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
    int seq = 0;
    for (const auto& ids: unique_ids) {
        map[ids] = seq;
        ++seq;
    }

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
    coeff_mat.makeCompressed();
    //coeff_mat.prune([](int row, int col, double value) {
    //    return std::abs(value) > 1e-12;
    //});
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


/***************************************************************************/

PotentialProd::PotentialProd(){}
PotentialProd::PotentialProd(const MultipleFeatures& features){
    set_maps(features);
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
    int seq = 0;
    for (const auto& ids: unique) {
        map[ids] = seq;
        ++seq;
    }

    for (auto& comp: compute_prod){
        const auto& anlmtp_combs = comp.get_anlmtp_combs();
        vector1i tmp;
        for (const auto& c: anlmtp_combs){
            tmp.emplace_back(map[c]);
        }
        map_to_each_prod.emplace_back(tmp);
    }
}

void PotentialProd::compute(const vector1dc& anlmtp, vector1dc& res){

    Eigen::VectorXcd tmp(comb.size());
    int i = 0;
    for (auto& map1: comb){
        tmp[i] = compute_product<dc>(map1, anlmtp);
        ++i;
    }

    res.resize(compute_prod.size());

    //#ifdef _OPENMP
    //#pragma omp parallel for schedule(guided)
    //#endif
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        auto t1 = std::chrono::high_resolution_clock::now();
        const auto& map = map_to_each_prod[i];
        Eigen::VectorXcd prod(map.size());
        for (size_t j = 0; j < map.size(); ++j) {
            prod[j] = tmp[map[j]];
        }
        auto t2 = std::chrono::high_resolution_clock::now();
        res[i] = compute_prod[i].compute(prod);
        auto t3 = std::chrono::high_resolution_clock::now();

        auto dur1 = std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1);
        auto dur2 = std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2);
//        std::cout << dur1.count() << " " << dur2.count() << std::endl;
    }

}
