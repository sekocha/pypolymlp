/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_potential_products.h"


ComputePotentialProd::ComputePotentialProd(){}
ComputePotentialProd::ComputePotentialProd(const SingleFeature& feature){
    set_coeff_mats(feature);
}

ComputePotentialProd::~ComputePotentialProd(){}


void ComputePotentialProd::set_coeff_mats(const SingleFeature& feature){

    coeff0 = 0.0;
    std::set<int> unique_ids1, unique_ids2, unique_ids3;
    std::set<vector1i>
        unique_ids4, unique_ids5, unique_ids6, unique_ids7;
        //unique_ids3, unique_ids4, unique_ids5, unique_ids6, unique_ids7;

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
                unique_ids3.insert(ids[0]);
                unique_ids3.insert(ids[1]);
                unique_ids3.insert(ids[2]);
                //tmp1 = {ids[0], ids[1]};
                //tmp2 = {ids[2]};
                //unique_ids3.insert(tmp1);
                //unique_ids3.insert(tmp2);
                break;
            case 4:
                tmp1 = {ids[0], ids[1]};
                tmp2 = {ids[2], ids[3]};
                unique_ids4.insert(tmp1);
                unique_ids4.insert(tmp2);
                break;
            case 5:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4]};
                unique_ids5.insert(tmp1);
                unique_ids5.insert(tmp2);
                break;
            case 6:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4], ids[5]};
                unique_ids6.insert(tmp1);
                unique_ids6.insert(tmp2);
                break;
            case 7:
                tmp1 = {ids[0], ids[1], ids[2], ids[3]};
                tmp2 = {ids[4], ids[5], ids[6]};
                unique_ids7.insert(tmp1);
                unique_ids7.insert(tmp2);
                break;
        }
    }
    comb1 = vector1i(unique_ids1.begin(), unique_ids1.end());
    comb2 = vector1i(unique_ids2.begin(), unique_ids2.end());
    //comb3 = vector2i(unique_ids3.begin(), unique_ids3.end());
    comb3 = vector1i(unique_ids3.begin(), unique_ids3.end());
    comb4 = vector2i(unique_ids4.begin(), unique_ids4.end());
    comb5 = vector2i(unique_ids5.begin(), unique_ids5.end());
    comb6 = vector2i(unique_ids6.begin(), unique_ids6.end());
    comb7 = vector2i(unique_ids7.begin(), unique_ids7.end());


    std::unordered_map<int, int> map1, map2, map3;
    MapFromVec map4, map5, map6, map7;
    make_index_map<int>(unique_ids1, map1);
    make_index_map<int>(unique_ids2, map2);
    make_index_map<int>(unique_ids3, map3);
    make_index_map_vec1i(unique_ids4, map4);
    make_index_map_vec1i(unique_ids5, map5);
    make_index_map_vec1i(unique_ids6, map6);
    make_index_map_vec1i(unique_ids7, map7);

    coeff1 = Eigen::VectorXd::Zero(comb1.size());
    std::vector<Triplet>
        triplets2, triplets4, triplets5, triplets6, triplets7;

    std::vector<std::vector<Triplet> > triplets3(comb3.size());

    for (const auto& feat : feature.terms) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());

        int i, j, k;
        vector1i tmp1, tmp2;
        switch(ids.size()){
            case 1:
                i = map1[ids[0]];
                coeff1[i] += feat.coeff;
                break;
            case 2:
                i = map2[ids[0]];
                j = map2[ids[1]];
                triplets2.emplace_back(i, j, feat.coeff);
                break;
            case 3:
                i = map3[ids[0]];
                j = map3[ids[1]];
                k = map3[ids[2]];
                //tmp1 = {ids[0], ids[1]};
                //tmp2 = {ids[2]};
                //i = map3[tmp1];
                //j = map3[tmp2];
                triplets3[i].emplace_back(j, k, feat.coeff);
                break;
            case 4:
                tmp1 = {ids[0], ids[1]};
                tmp2 = {ids[2], ids[3]};
                i = map4[tmp1];
                j = map4[tmp2];
                triplets4.emplace_back(i, j, feat.coeff);
                break;
            case 5:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4]};
                i = map5[tmp1];
                j = map5[tmp2];
                triplets5.emplace_back(i, j, feat.coeff);
                break;
            case 6:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4], ids[5]};
                i = map6[tmp1];
                j = map6[tmp2];
                triplets6.emplace_back(i, j, feat.coeff);
                break;
            case 7:
                tmp1 = {ids[0], ids[1], ids[2], ids[3]};
                tmp2 = {ids[4], ids[5], ids[6]};
                i = map7[tmp1];
                j = map7[tmp2];
                triplets7.emplace_back(i, j, feat.coeff);
                break;
        }
    }
    set_spmat_from_triplets(triplets2, comb2.size(), coeff2);

    if (comb3.size() == 0)
        return;

    for (const auto& triplets: triplets3){
        SpMat coeff(comb3.size(), comb3.size());
        coeff.setFromTriplets(triplets.begin(), triplets.end());
        coeff.prune([](int row, int col, double value) {
            return std::abs(value) > 1e-10;
        });
        coeff.makeCompressed();
        coeff3.emplace_back(coeff);
    }
    //set_spmat_from_triplets(triplets3, comb3.size(), coeff3);

    if (comb4.size() == 0)
        return;
    set_spmat_from_triplets(triplets4, comb4.size(), coeff4);

    if (comb5.size() == 0)
        return;
    set_spmat_from_triplets(triplets5, comb5.size(), coeff5);

    if (comb6.size() == 0)
        return;
    set_spmat_from_triplets(triplets6, comb6.size(), coeff6);

    if (comb7.size() == 0)
        return;
    set_spmat_from_triplets(triplets7, comb7.size(), coeff7);
}

void ComputePotentialProd::set_spmat_from_triplets(
    const std::vector<Triplet>& triplets,
    const int size,
    SpMat& coeff)
{
    coeff = SpMat(size, size);
    coeff.setFromTriplets(triplets.begin(), triplets.end());
    coeff.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-10;
    });
    coeff.makeCompressed();
}

void ComputePotentialProd::compute(
    const Eigen::VectorXcd& prod1,
    const Eigen::VectorXcd& prod2,
    const Eigen::VectorXcd& prod3,
    const Eigen::VectorXcd& prod4,
    const Eigen::VectorXcd& prod5,
    const Eigen::VectorXcd& prod6,
    const Eigen::VectorXcd& prod7,
    dc& res_e,
    dc& res_f)
{
    dc val = coeff1.dot(prod1);
    res_f = coeff0 + val;
    res_e = coeff0 + val / 2.0;

    if (comb2.size() == 0)
        return;
    val = (prod2.transpose() * coeff2 * prod2).value();
    res_f += val;
    res_e += val / 3.0;

    if (comb3.size() == 0)
        return;
    val = 0.0;

    for (int k = 0; k < prod3.size(); ++k) {
        val += prod3[k] * (prod3.transpose() * coeff3[k] * prod3)(0, 0);
    }
    //val = (prod3.transpose() * coeff3 * prod3).value();
    res_f += val;
    res_e += val / 4.0;

    if (comb4.size() == 0)
        return;
    val = (prod4.transpose() * coeff4 * prod4).value();
    res_f += val;
    res_e += val / 5.0;

    if (comb5.size() == 0)
        return;
    val = (prod5.transpose() * coeff5 * prod5).value();
    res_f += val;
    res_e += val / 6.0;

    if (comb6.size() == 0)
        return;
    val = (prod6.transpose() * coeff6 * prod6).value();
    res_f += val;
    res_e += val / 7.0;

    if (comb7.size() == 0)
        return;
    val = (prod7.transpose() * coeff7 * prod7).value();
    res_f += val;
    res_e += val / 8.0;
}

const vector1i& ComputePotentialProd::get_anlmtp_combs1() const {
    return comb1;
}
const vector1i& ComputePotentialProd::get_anlmtp_combs2() const {
    return comb2;
}
const vector1i& ComputePotentialProd::get_anlmtp_combs3() const {
    return comb3;
}
const vector2i& ComputePotentialProd::get_anlmtp_combs4() const {
    return comb4;
}
const vector2i& ComputePotentialProd::get_anlmtp_combs5() const {
    return comb5;
}
const vector2i& ComputePotentialProd::get_anlmtp_combs6() const {
    return comb6;
}
const vector2i& ComputePotentialProd::get_anlmtp_combs7() const {
    return comb7;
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

        //const auto& anlmtp_combs3 = comp.get_anlmtp_combs3();
        //for (const auto& c: anlmtp_combs3){
        //    unique.insert(c);
        //}
        const auto& anlmtp_combs4 = comp.get_anlmtp_combs4();
        for (const auto& c: anlmtp_combs4){
            unique.insert(c);
        }
        const auto& anlmtp_combs5 = comp.get_anlmtp_combs5();
        for (const auto& c: anlmtp_combs5){
            unique.insert(c);
        }
        const auto& anlmtp_combs6 = comp.get_anlmtp_combs6();
        for (const auto& c: anlmtp_combs6){
            unique.insert(c);
        }
        const auto& anlmtp_combs7 = comp.get_anlmtp_combs7();
        for (const auto& c: anlmtp_combs7){
            unique.insert(c);
        }
    }
    comb = vector2i(unique.begin(), unique.end());

    MapFromVec map;
    make_index_map_vec1i(unique, map);

    for (auto& comp: compute_prod){
        vector1i tmp;
        //const auto& anlmtp_combs3 = comp.get_anlmtp_combs3();
        //for (const auto& c: anlmtp_combs3) tmp.emplace_back(map[c]);
        //map_to_each_prod3.emplace_back(tmp);

        tmp = {};
        const auto& anlmtp_combs4 = comp.get_anlmtp_combs4();
        for (const auto& c: anlmtp_combs4) tmp.emplace_back(map[c]);
        map_to_each_prod4.emplace_back(tmp);

        tmp = {};
        const auto& anlmtp_combs5 = comp.get_anlmtp_combs5();
        for (const auto& c: anlmtp_combs5) tmp.emplace_back(map[c]);
        map_to_each_prod5.emplace_back(tmp);

        tmp = {};
        const auto& anlmtp_combs6 = comp.get_anlmtp_combs6();
        for (const auto& c: anlmtp_combs6) tmp.emplace_back(map[c]);
        map_to_each_prod6.emplace_back(tmp);

        tmp = {};
        const auto& anlmtp_combs7 = comp.get_anlmtp_combs7();
        for (const auto& c: anlmtp_combs7) tmp.emplace_back(map[c]);
        map_to_each_prod7.emplace_back(tmp);
    }
}

void PotentialProd::compute(
    const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f)
{
    res_e.resize(compute_prod.size());
    res_f.resize(compute_prod.size());

    Eigen::VectorXcd tmp(comb.size());
    int i = 0;
    for (auto& map1: comb){
        tmp[i] = compute_product<dc>(map1, anlmtp);
        ++i;
    }

    Eigen::VectorXcd prod1, prod2, prod3, prod4, prod5, prod6, prod7;
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        auto& comp_obj = compute_prod[i];

        const auto& map1 = comp_obj.get_anlmtp_combs1();
        const auto& map2 = comp_obj.get_anlmtp_combs2();
        const auto& map3 = comp_obj.get_anlmtp_combs3();
        //const auto& map3 = map_to_each_prod3[i];
        const auto& map4 = map_to_each_prod4[i];
        const auto& map5 = map_to_each_prod5[i];
        const auto& map6 = map_to_each_prod6[i];
        const auto& map7 = map_to_each_prod7[i];

        prod1 = Eigen::VectorXcd(map1.size());
        for (size_t j = 0; j < map1.size(); ++j) {
            prod1[j] = anlmtp[map1[j]];
        }

        if (map2.size() > 0){
            prod2 = Eigen::VectorXcd(map2.size());
            for (size_t j = 0; j < map2.size(); ++j) {
                prod2[j] = anlmtp[map2[j]];
            }
        } else goto skip;
        if (map3.size() > 0){
            prod3 = Eigen::VectorXcd(map3.size());
            for (size_t j = 0; j < map3.size(); ++j) {
                prod3[j] = anlmtp[map3[j]];
            }
        } else goto skip;

        //if (map3.size() > 0){
        //    prod3 = Eigen::VectorXcd(map3.size());
        //    for (size_t j = 0; j < map3.size(); ++j) {
        //        prod3[j] = tmp[map3[j]];
        //    }
        //} else goto skip;
        if (map4.size() > 0) {
            prod4 = Eigen::VectorXcd(map4.size());
            for (size_t j = 0; j < map4.size(); ++j) {
                prod4[j] = tmp[map4[j]];
            }
        } else goto skip;
        if (map5.size() > 0) {
            prod5 = Eigen::VectorXcd(map5.size());
            for (size_t j = 0; j < map5.size(); ++j) {
                prod5[j] = tmp[map5[j]];
            }
        } else goto skip;
        if (map6.size() > 0) {
            prod6 = Eigen::VectorXcd(map6.size());
            for (size_t j = 0; j < map6.size(); ++j) {
                prod6[j] = tmp[map6[j]];
            }
        } else goto skip;
        if (map7.size() > 0) {
            prod7 = Eigen::VectorXcd(map7.size());
            for (size_t j = 0; j < map7.size(); ++j) {
                prod7[j] = tmp[map7[j]];
            }
        } else goto skip;

        skip:
            dc re, rf;
            comp_obj.compute(prod1, prod2, prod3, prod4, prod5, prod6, prod7, re, rf);
            res_e[i] = re;
            res_f[i] = rf;
    }
}
