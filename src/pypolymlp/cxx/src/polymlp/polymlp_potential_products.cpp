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
            tmp = {ids[0], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[1]};
            unique_ids.insert(tmp);
            break;
        case 4:
            tmp = {ids[0], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            unique_ids.insert(tmp);

            tmp = {ids[1], ids[3]};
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
            tmp = {ids[0], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[1]};
            j = map[tmp];
            break;
        case 4:
            tmp = {ids[0], ids[2]};
            std::sort(tmp.begin(), tmp.end());
            i = map[tmp];

            tmp = {ids[1], ids[3]};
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
    coeff_mat.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-15;
    });
}

dc ComputePotentialProd::compute(
    const Eigen::VectorXd& x, const Eigen::VectorXd& y){

    //Eigen::VectorXd x = tmp.real();
    //Eigen::VectorXd y = tmp.imag();

    Eigen::VectorXd Ax = coeff_mat * x;
    Eigen::VectorXd Ay = coeff_mat * y;

    double re = x.dot(Ax) - y.dot(Ay);
    double im = x.dot(Ay) + y.dot(Ax);

    dc res(re, im);
    return res;
}


dc ComputePotentialProd::compute(const Eigen::VectorXcd& tmp){

    Eigen::VectorXcd tmp2 = coeff_mat * tmp;
    dc res = tmp.transpose() * tmp2;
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

    auto t1 = std::chrono::high_resolution_clock::now();
    Eigen::VectorXcd tmp(comb.size());
    int i = 0;
    for (auto& map1: comb){
        tmp[i] = compute_product<dc>(map1, anlmtp);
        ++i;
    }
    auto t2 = std::chrono::high_resolution_clock::now();

    res.resize(compute_prod.size());
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        const auto& map = map_to_each_prod[i];
        Eigen::VectorXcd prod(map.size());

        for (size_t j = 0; j < map.size(); ++j) {
            prod[j] = tmp[map[j]];
        }
        res[i] = compute_prod[i].compute(prod);
    }
    auto t3 = std::chrono::high_resolution_clock::now();

//    auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);
//    auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2);
//    std::cout << duration1.count() << " " << duration2.count() << std::endl;

}
