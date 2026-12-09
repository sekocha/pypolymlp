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
    std::set<int> unique_ids1, unique_ids2_i, unique_ids2_j, unique_ids3_j;
    std::set<vector1i> unique_ids3_i,
        unique_ids4_i, unique_ids4_j,
        unique_ids5_i, unique_ids5_j,
        unique_ids6_i, unique_ids6_j,
        unique_ids7_i, unique_ids7_j;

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
                unique_ids2_i.insert(ids[0]);
                unique_ids2_j.insert(ids[1]);
                break;
            case 3:
                unique_ids3_i.insert({ids[0], ids[1]});
                unique_ids3_j.insert(ids[2]);
                break;
            case 4:
                tmp1 = {ids[0], ids[1]};
                tmp2 = {ids[2], ids[3]};
                unique_ids4_i.insert(tmp1);
                unique_ids4_j.insert(tmp2);
                break;
            case 5:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4]};
                unique_ids5_i.insert(tmp1);
                unique_ids5_j.insert(tmp2);
                break;
            case 6:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4], ids[5]};
                unique_ids6_i.insert(tmp1);
                unique_ids6_j.insert(tmp2);
                break;
            case 7:
                tmp1 = {ids[0], ids[1], ids[2], ids[3]};
                tmp2 = {ids[4], ids[5], ids[6]};
                unique_ids7_i.insert(tmp1);
                unique_ids7_j.insert(tmp2);
                break;
        }
    }
    indices.combs1 = vector1i(unique_ids1.begin(), unique_ids1.end());
    indices.combs2_i = vector1i(unique_ids2_i.begin(), unique_ids2_i.end());
    indices.combs3_i = vector2i(unique_ids3_i.begin(), unique_ids3_i.end());
    indices.combs4_i = vector2i(unique_ids4_i.begin(), unique_ids4_i.end());
    indices.combs5_i = vector2i(unique_ids5_i.begin(), unique_ids5_i.end());
    indices.combs6_i = vector2i(unique_ids6_i.begin(), unique_ids6_i.end());
    indices.combs7_i = vector2i(unique_ids7_i.begin(), unique_ids7_i.end());

    indices.combs2_j = vector1i(unique_ids2_j.begin(), unique_ids2_j.end());
    indices.combs3_j = vector1i(unique_ids3_j.begin(), unique_ids3_j.end());
    indices.combs4_j = vector2i(unique_ids4_j.begin(), unique_ids4_j.end());
    indices.combs5_j = vector2i(unique_ids5_j.begin(), unique_ids5_j.end());
    indices.combs6_j = vector2i(unique_ids6_j.begin(), unique_ids6_j.end());
    indices.combs7_j = vector2i(unique_ids7_j.begin(), unique_ids7_j.end());

    std::unordered_map<int, int> map1, map2_i, map2_j, map3_j;
    MapFromVec map3_i, map4_i, map4_j, map5_i, map5_j, map6_i, map6_j, map7_i, map7_j;

    make_index_map<int>(unique_ids1, map1);
    make_index_map<int>(unique_ids2_i, map2_i);
    make_index_map_vec1i(unique_ids3_i, map3_i);
    make_index_map_vec1i(unique_ids4_i, map4_i);
    make_index_map_vec1i(unique_ids5_i, map5_i);
    make_index_map_vec1i(unique_ids6_i, map6_i);
    make_index_map_vec1i(unique_ids7_i, map7_i);

    make_index_map<int>(unique_ids2_j, map2_j);
    make_index_map<int>(unique_ids3_j, map3_j);
    make_index_map_vec1i(unique_ids4_j, map4_j);
    make_index_map_vec1i(unique_ids5_j, map5_j);
    make_index_map_vec1i(unique_ids6_j, map6_j);
    make_index_map_vec1i(unique_ids7_j, map7_j);

    coeff1 = Eigen::VectorXd::Zero(indices.size1());
    std::vector<Triplet>
        triplets2, triplets3, triplets4, triplets5, triplets6, triplets7;

    for (const auto& feat : feature.terms) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());

        int i, j;
        vector1i tmp1, tmp2;
        switch(ids.size()){
            case 1:
                i = map1[ids[0]];
                coeff1[i] += feat.coeff;
                break;
            case 2:
                i = map2_i[ids[0]];
                j = map2_j[ids[1]];
                triplets2.emplace_back(i, j, feat.coeff);
                break;
            case 3:
                i = map3_i[{ids[0], ids[1]}];
                j = map3_j[ids[2]];
                triplets3.emplace_back(i, j, feat.coeff);
                break;
            case 4:
                tmp1 = {ids[0], ids[1]};
                tmp2 = {ids[2], ids[3]};
                i = map4_i[tmp1];
                j = map4_j[tmp2];
                triplets4.emplace_back(i, j, feat.coeff);
                break;
            case 5:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4]};
                i = map5_i[tmp1];
                j = map5_j[tmp2];
                triplets5.emplace_back(i, j, feat.coeff);
                break;
            case 6:
                tmp1 = {ids[0], ids[1], ids[2]};
                tmp2 = {ids[3], ids[4], ids[5]};
                i = map6_i[tmp1];
                j = map6_j[tmp2];
                triplets6.emplace_back(i, j, feat.coeff);
                break;
            case 7:
                tmp1 = {ids[0], ids[1], ids[2], ids[3]};
                tmp2 = {ids[4], ids[5], ids[6]};
                i = map7_i[tmp1];
                j = map7_j[tmp2];
                triplets7.emplace_back(i, j, feat.coeff);
                break;
        }
    }

    if (indices.size2() == 0)
        return;
    set_spmat_from_triplets(triplets2, indices.size2(), indices.size_j2(), coeff2);

    if (indices.size3() == 0)
        return;
    set_spmat_from_triplets(triplets3, indices.size3(), indices.size_j3(), coeff3);

    if (indices.size4() == 0)
        return;
    set_spmat_from_triplets(triplets4, indices.size4(), indices.size_j4(), coeff4);

    if (indices.size5() == 0)
        return;
    set_spmat_from_triplets(triplets5, indices.size5(), indices.size_j5(), coeff5);

    if (indices.size6() == 0)
        return;
    set_spmat_from_triplets(triplets6, indices.size6(), indices.size_j6(), coeff6);

    if (indices.size7() == 0)
        return;
    set_spmat_from_triplets(triplets7, indices.size7(), indices.size_j7(), coeff7);

}

void ComputePotentialProd::set_spmat_from_triplets(
    const std::vector<Triplet>& triplets,
    const int size1,
    const int size2,
    SpMat& coeff)
{
    coeff = SpMat(size1, size2);
    coeff.setFromTriplets(triplets.begin(), triplets.end());
    coeff.prune([](int row, int col, double value) {
        return std::abs(value) > 1e-10;
    });
    coeff.makeCompressed();
}

void ComputePotentialProd::compute(const ProdValues& prod, dc& res_e, dc& res_f)
{
    dc val = coeff1.dot(prod.prod1);
    res_f = coeff0 + val;
    res_e = coeff0 + val / 2.0;

    if (indices.size2() == 0)
        return;
    const auto& p2_i = prod.prod2_i;
    const auto& p2_j = prod.prod2_j;
    val = (p2_i.transpose() * (coeff2 * p2_j)).value();
    res_f += val;
    res_e += val / 3.0;

    if (indices.size3() == 0)
        return;
    const auto& p3_i = prod.prod3_i;
    const auto& p3_j = prod.prod3_j;
    val = (p3_i.transpose() * (coeff3 * p3_j)).value();
    res_f += val;
    res_e += val / 4.0;

    if (indices.size4() == 0)
        return;
    const auto& p4_i = prod.prod4_i;
    const auto& p4_j = prod.prod4_j;
    val = (p4_i.transpose() * (coeff4 * p4_j)).value();
    res_f += val;
    res_e += val / 5.0;

    if (indices.size5() == 0)
        return;
    const auto& p5_i = prod.prod5_i;
    const auto& p5_j = prod.prod5_j;
    val = (p5_i.transpose() * (coeff5 * p5_j)).value();
    res_f += val;
    res_e += val / 6.0;

    if (indices.size6() == 0)
        return;
    const auto& p6_i = prod.prod6_i;
    const auto& p6_j = prod.prod6_j;
    val = (p6_i.transpose() * (coeff6 * p6_j)).value();
    res_f += val;
    res_e += val / 7.0;

    if (indices.size7() == 0)
        return;
    const auto& p7_i = prod.prod7_i;
    const auto& p7_j = prod.prod7_j;
    val = (p7_i.transpose() * (coeff7 * p7_j)).value();
    res_f += val;
    res_e += val / 8.0;
}
const Indices& ComputePotentialProd::get_indices() const {
    return indices;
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

        const auto& indices = comp.get_indices();
        for (const auto& c: indices.combs3_i) unique.insert(c);
        for (const auto& c: indices.combs4_i) unique.insert(c);
        for (const auto& c: indices.combs4_j) unique.insert(c);
        for (const auto& c: indices.combs5_i) unique.insert(c);
        for (const auto& c: indices.combs5_j) unique.insert(c);
        for (const auto& c: indices.combs6_i) unique.insert(c);
        for (const auto& c: indices.combs6_j) unique.insert(c);
        for (const auto& c: indices.combs7_i) unique.insert(c);
        for (const auto& c: indices.combs7_j) unique.insert(c);
    }
    comb = vector2i(unique.begin(), unique.end());

    MapFromVec map;
    make_index_map_vec1i(unique, map);

    for (auto& comp: compute_prod){
        const auto& indices = comp.get_indices();
        vector1i tmp;
        for (const auto& c: indices.combs3_i) tmp.emplace_back(map[c]);
        map_to_each_prod3.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs4_i) tmp.emplace_back(map[c]);
        map_to_each_prod4.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs5_i) tmp.emplace_back(map[c]);
        map_to_each_prod5.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs6_i) tmp.emplace_back(map[c]);
        map_to_each_prod6.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs7_i) tmp.emplace_back(map[c]);
        map_to_each_prod7.emplace_back(tmp);
    }
}

void PotentialProd::compute(
    const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f)
{
    res_e.resize(compute_prod.size());
    res_f.resize(compute_prod.size());

    vector1dc tmp(comb.size());
    int i = 0;
    for (auto& map1: comb){
        tmp[i] = compute_product<dc>(map1, anlmtp);
        ++i;
    }

    ProdValues prod;
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        auto& comp_obj = compute_prod[i];
        const auto& indices = comp_obj.get_indices();
        const auto& map3 = map_to_each_prod3[i];

        set_anlmtp(indices.combs1, anlmtp, prod.prod1);

        if (indices.combs2_i.size() == 0) goto skip;
        set_anlmtp(indices.combs2_i, anlmtp, prod.prod2_i);
        set_anlmtp(indices.combs2_j, anlmtp, prod.prod2_j);

        if (indices.combs3_i.size() == 0) goto skip;
        set_prod(map3, tmp, prod.prod3_i);
        set_anlmtp(indices.combs3_j, anlmtp, prod.prod3_j);

        //if (indices.combs4_i.size() == 0) goto skip;
        //const auto& map4 = map_to_each_prod4[i];
        //set_prod(map4, tmp, prod.prod4_i);
        //set_prod(map4, tmp, prod.prod4_j);

        skip:
            dc re, rf;
            comp_obj.compute(prod, re, rf);
            res_e[i] = re;
            res_f[i] = rf;
    }
}

void PotentialProd::set_anlmtp(
    const vector1i& map, const vector1dc& anlmtp, Eigen::VectorXcd& prod)
{
    prod = Eigen::VectorXcd(map.size());
    for (size_t j = 0; j < map.size(); ++j){
        prod[j] = anlmtp[map[j]];
    }
}

void PotentialProd::set_prod(
    const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod)
{
    prod = Eigen::VectorXcd(map.size());
    for (size_t j = 0; j < map.size(); ++j){
        prod[j] = tmp[map[j]];
    }
}
