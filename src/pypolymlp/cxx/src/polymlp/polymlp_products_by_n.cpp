/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products.h"


ComputeProdSingleFeature::ComputeProdSingleFeature(){}
ComputeProdSingleFeature::ComputeProdSingleFeature(const SingleFeature& feature){

    coeff0 = 0.0;
    if (feature.terms.size() > 0)
        set_coeff_mats(feature);
    n_id = feature.n_id;

}

ComputeProdSingleFeature::~ComputeProdSingleFeature(){}


void ComputeProdSingleFeature::set_coeff_mats(const SingleFeature& feature){

    std::set<int> unique_ids1, unique_ids2_i, unique_ids2_j, unique_ids3_j;
    std::set<vector1i> unique_ids3_i,
        unique_ids4_i, unique_ids4_j,
        unique_ids5_i, unique_ids5_j,
        unique_ids6_i, unique_ids6_j,
        unique_ids7_i, unique_ids7_j,
        unique_ids8_i, unique_ids8_j;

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
            case 8:
                tmp1 = {ids[0], ids[1], ids[2], ids[3]};
                tmp2 = {ids[4], ids[5], ids[6], ids[7]};
                unique_ids8_i.insert(tmp1);
                unique_ids8_j.insert(tmp2);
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
    indices.combs8_i = vector2i(unique_ids8_i.begin(), unique_ids8_i.end());

    indices.combs2_j = vector1i(unique_ids2_j.begin(), unique_ids2_j.end());
    indices.combs3_j = vector1i(unique_ids3_j.begin(), unique_ids3_j.end());
    indices.combs4_j = vector2i(unique_ids4_j.begin(), unique_ids4_j.end());
    indices.combs5_j = vector2i(unique_ids5_j.begin(), unique_ids5_j.end());
    indices.combs6_j = vector2i(unique_ids6_j.begin(), unique_ids6_j.end());
    indices.combs7_j = vector2i(unique_ids7_j.begin(), unique_ids7_j.end());
    indices.combs8_j = vector2i(unique_ids8_j.begin(), unique_ids8_j.end());

    std::unordered_map<int, int> map1, map2_i, map2_j, map3_j;
    MapFromVec map3_i, map4_i, map4_j, map5_i, map5_j,
        map6_i, map6_j, map7_i, map7_j, map8_i, map8_j;

    make_index_map<int>(unique_ids1, map1);
    make_index_map<int>(unique_ids2_i, map2_i);
    make_index_map_vec1i(unique_ids3_i, map3_i);
    make_index_map_vec1i(unique_ids4_i, map4_i);
    make_index_map_vec1i(unique_ids5_i, map5_i);
    make_index_map_vec1i(unique_ids6_i, map6_i);
    make_index_map_vec1i(unique_ids7_i, map7_i);
    make_index_map_vec1i(unique_ids8_i, map8_i);

    make_index_map<int>(unique_ids2_j, map2_j);
    make_index_map<int>(unique_ids3_j, map3_j);
    make_index_map_vec1i(unique_ids4_j, map4_j);
    make_index_map_vec1i(unique_ids5_j, map5_j);
    make_index_map_vec1i(unique_ids6_j, map6_j);
    make_index_map_vec1i(unique_ids7_j, map7_j);
    make_index_map_vec1i(unique_ids8_j, map8_j);

    coeff1 = Eigen::VectorXd::Zero(indices.size1());
    std::vector<Triplet>
        triplets2, triplets3, triplets4, triplets5, triplets6, triplets7, triplets8;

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
            case 8:
                tmp1 = {ids[0], ids[1], ids[2], ids[3]};
                tmp2 = {ids[4], ids[5], ids[6], ids[7]};
                i = map8_i[tmp1];
                j = map8_j[tmp2];
                triplets8.emplace_back(i, j, feat.coeff);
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

    if (indices.size8() == 0)
        return;
    set_spmat_from_triplets(triplets8, indices.size8(), indices.size_j8(), coeff8);

}

void ComputeProdSingleFeature::set_spmat_from_triplets(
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

void ComputeProdSingleFeature::compute0(dc& val_e, dc& val_f){
    val_f = coeff0;
    val_e = coeff0;
}

void ComputeProdSingleFeature::compute1(
    const Eigen::VectorXcd& prod,
    dc& val_e, dc& val_f)
{
    val_f = coeff1.dot(prod);
    val_e = val_f / 2.0;
}

void ComputeProdSingleFeature::compute2(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff2, prod_i, prod_j);
    val_e = val_f / 3.0;
}

void ComputeProdSingleFeature::compute3(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff3, prod_i, prod_j);
    val_e = val_f / 4.0;
}

void ComputeProdSingleFeature::compute4(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff4, prod_i, prod_j);
    val_e = val_f / 5.0;
}

void ComputeProdSingleFeature::compute5(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff5, prod_i, prod_j);
    val_e = val_f / 6.0;
}

void ComputeProdSingleFeature::compute6(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff6, prod_i, prod_j);
    val_e = val_f / 7.0;
}

void ComputeProdSingleFeature::compute7(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff7, prod_i, prod_j);
    val_e = val_f / 8.0;
}

void ComputeProdSingleFeature::compute8(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff8, prod_i, prod_j);
    val_e = val_f / 9.0;
}

Indices& ComputeProdSingleFeature::get_indices() {
    return indices;
}

const int ComputeProdSingleFeature::get_n_id() const {
    return n_id;
};

/***************************************************************************/


ComputeProd::ComputeProd(){}
ComputeProd::ComputeProd(const MultipleFeatures& features){
    set_maps(features);
}
ComputeProd::~ComputeProd(){}

void ComputeProd::set_maps(const MultipleFeatures& features){

    std::set<int> uniq_n;
    for (const auto& acc: features) uniq_n.insert(acc.n_id);
    n_size = uniq_n.size();

    std::vector<std::set<vector1i>> uniq2(n_size), uniq3(n_size), uniq4(n_size);
    for (const auto& acc: features){
        ComputeProdSingleFeature comp(acc);
        compute_prod.emplace_back(comp);

        if (acc.terms.size() == 0)
            continue;

        const int n = acc.n_id;
        const auto& indices = comp.get_indices();
        for (const auto& c: indices.combs3_i) uniq2[n].insert(c);
        for (const auto& c: indices.combs4_i) uniq2[n].insert(c);
        for (const auto& c: indices.combs5_i) uniq3[n].insert(c);
        for (const auto& c: indices.combs6_i) uniq3[n].insert(c);
        for (const auto& c: indices.combs7_i) uniq4[n].insert(c);
        for (const auto& c: indices.combs8_i) uniq4[n].insert(c);

        for (const auto& c: indices.combs4_j) uniq2[n].insert(c);
        for (const auto& c: indices.combs5_j) uniq2[n].insert(c);
        for (const auto& c: indices.combs6_j) uniq3[n].insert(c);
        for (const auto& c: indices.combs7_j) uniq3[n].insert(c);
        for (const auto& c: indices.combs8_j) uniq4[n].insert(c);
    }

    comb2.resize(n_size);
    comb3.resize(n_size);
    comb4.resize(n_size);
    for (int n = 0; n < n_size; ++n){
        comb2[n] = vector2i(uniq2[n].begin(), uniq2[n].end());
        comb3[n] = vector2i(uniq3[n].begin(), uniq3[n].end());
        comb4[n] = vector2i(uniq4[n].begin(), uniq4[n].end());
    }

    std::vector<MapFromVec> map2(n_size), map3(n_size), map4(n_size);
    for (int n = 0; n < n_size; ++n){
        make_index_map_vec1i(uniq2[n], map2[n]);
        make_index_map_vec1i(uniq3[n], map3[n]);
        make_index_map_vec1i(uniq4[n], map4[n]);
    }

    for (auto& comp: compute_prod){
        const auto& indices = comp.get_indices();
        const int n = comp.get_n_id();
        vector1i tmp;
        for (const auto& c: indices.combs3_i) tmp.emplace_back(map2[n][c]);
        map_to_each_prod3_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs4_i) tmp.emplace_back(map2[n][c]);
        map_to_each_prod4_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs5_i) tmp.emplace_back(map3[n][c]);
        map_to_each_prod5_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs6_i) tmp.emplace_back(map3[n][c]);
        map_to_each_prod6_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs7_i) tmp.emplace_back(map4[n][c]);
        map_to_each_prod7_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs8_i) tmp.emplace_back(map4[n][c]);
        map_to_each_prod8_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs4_j) tmp.emplace_back(map2[n][c]);
        map_to_each_prod4_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs5_j) tmp.emplace_back(map2[n][c]);
        map_to_each_prod5_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs6_j) tmp.emplace_back(map3[n][c]);
        map_to_each_prod6_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs7_j) tmp.emplace_back(map3[n][c]);
        map_to_each_prod7_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs8_j) tmp.emplace_back(map4[n][c]);
        map_to_each_prod8_j.emplace_back(tmp);
    }
}

void ComputeProd::compute(
    const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f)
{
    res_e.resize(compute_prod.size());
    res_f.resize(compute_prod.size());

    vector2dc tmp2(n_size), tmp3(n_size), tmp4(n_size);
    int n = 0;
    for (auto& map1: comb2) {
        for (auto& map: map1) {
            tmp2[n].emplace_back(compute_product<dc>(map, anlmtp));
        }
        ++n;
    }
    n = 0;
    for (auto& map1: comb3) {
        for (auto& map: map1) {
            tmp3[n].emplace_back(compute_product<dc>(map, anlmtp));
        }
        ++n;
    }
    n = 0;
    for (auto& map1: comb4) {
        for (auto& map: map1) {
            tmp4[n].emplace_back(compute_product<dc>(map, anlmtp));
        }
        ++n;
    }

    Eigen::VectorXcd prod_i, prod_j;
    dc val_e, val_f;
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        auto& comp_obj = compute_prod[i];
        auto& indices = comp_obj.get_indices();
        int n = comp_obj.get_n_id();
        const auto& tmp2_n = tmp2[n];
        const auto& tmp3_n = tmp3[n];
        const auto& tmp4_n = tmp4[n];

        dc sum_e, sum_f;
        comp_obj.compute0(sum_e, sum_f);

        if (indices.size1() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        set_prod(indices.combs1, anlmtp, prod_i);
        comp_obj.compute1(prod_i, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;

        if (indices.size2() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        set_prod(indices.combs2_i, anlmtp, prod_i);
        set_prod(indices.combs2_j, anlmtp, prod_j);
        comp_obj.compute2(prod_i, prod_j, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;

        if (indices.size3() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        const auto& map3_i = map_to_each_prod3_i[i];
        set_prod(map3_i, tmp2_n, prod_i);
        set_prod(indices.combs3_j, anlmtp, prod_j);
        comp_obj.compute3(prod_i, prod_j, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;

        if (indices.size4() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        const auto& map4_i = map_to_each_prod4_i[i];
        const auto& map4_j = map_to_each_prod4_j[i];
        set_prod(map4_i, tmp2_n, prod_i);
        set_prod(map4_j, tmp2_n, prod_j);
        comp_obj.compute4(prod_i, prod_j, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;

        if (indices.size5() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        const auto& map5_i = map_to_each_prod5_i[i];
        const auto& map5_j = map_to_each_prod5_j[i];
        set_prod(map5_i, tmp3_n, prod_i);
        set_prod(map5_j, tmp2_n, prod_j);
        comp_obj.compute5(prod_i, prod_j, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;

        if (indices.size6() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        const auto& map6_i = map_to_each_prod6_i[i];
        const auto& map6_j = map_to_each_prod6_j[i];
        set_prod(map6_i, tmp3_n, prod_i);
        set_prod(map6_j, tmp3_n, prod_j);
        comp_obj.compute6(prod_i, prod_j, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;

        if (indices.size7() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        const auto& map7_i = map_to_each_prod7_i[i];
        const auto& map7_j = map_to_each_prod7_j[i];
        set_prod(map7_i, tmp4_n, prod_i);
        set_prod(map7_j, tmp3_n, prod_j);
        comp_obj.compute7(prod_i, prod_j, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;

        if (indices.size8() == 0) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        const auto& map8_i = map_to_each_prod8_i[i];
        const auto& map8_j = map_to_each_prod8_j[i];
        set_prod(map8_i, tmp4_n, prod_i);
        set_prod(map8_j, tmp4_n, prod_j);
        comp_obj.compute8(prod_i, prod_j, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;
    }
}

void ComputeProd::set_prod(
    const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod)
{
    /**********************************************
    // Orinigal simple code.
    prod = Eigen::VectorXcd(map.size());
    for (size_t j = 0; j < map.size(); ++j){
        prod[j] = tmp[map[j]];
    }
    **********************************************/

    const Eigen::Index n = static_cast<Eigen::Index>(map.size());
    if (prod.size() != n) {
        prod.resize(n);
    }

    const int* __restrict m = map.data();
    const dc*  __restrict t = tmp.data();
    dc*        __restrict p = prod.data();

    for (Eigen::Index j = 0; j < n; ++j) {
        p[j] = t[m[j]];
    }
}
