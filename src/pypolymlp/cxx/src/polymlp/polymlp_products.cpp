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

void ComputeProdSingleFeature::compute(const ProdValues& prod, dc& res_e, dc& res_f)
{
    res_f = coeff0;
    res_e = coeff0;
    if (indices.size1() == 0)
        return;

    dc val = coeff1.dot(prod.prod1);
    res_f += val;
    res_e += val / 2.0;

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


double ComputeProdSingleFeature::prod_real(
    const SpMat& coeff,
    const Eigen::VectorXcd& vec_i,
    const Eigen::VectorXcd& vec_j)
{
    const auto tmp = coeff * vec_j;
    double val_r = (vec_i.real()).transpose() * tmp.real();
    double val_i = (vec_i.imag()).transpose() * tmp.imag();
    return val_r - val_i;
}

double ComputeProdSingleFeature::compute_real(const ProdValues& prod)
{
    double res = coeff0;
    if (indices.size1() == 0)
        return res;
    res += coeff1.dot(prod.prod1).real();

    if (indices.size2() == 0)
        return res;
    const auto& p2_i = prod.prod2_i;
    const auto& p2_j = prod.prod2_j;
    res += prod_real(coeff2, p2_i, p2_j);

    if (indices.size3() == 0)
        return res;
    const auto& p3_i = prod.prod3_i;
    const auto& p3_j = prod.prod3_j;
    res += prod_real(coeff3, p3_i, p3_j);

    if (indices.size4() == 0)
        return res;
    const auto& p4_i = prod.prod4_i;
    const auto& p4_j = prod.prod4_j;
    res += prod_real(coeff4, p4_i, p4_j);

    if (indices.size5() == 0)
        return res;
    const auto& p5_i = prod.prod5_i;
    const auto& p5_j = prod.prod5_j;
    res += prod_real(coeff5, p5_i, p5_j);

    if (indices.size6() == 0)
        return res;
    const auto& p6_i = prod.prod6_i;
    const auto& p6_j = prod.prod6_j;
    res += prod_real(coeff6, p6_i, p6_j);

    if (indices.size7() == 0)
        return res;
    const auto& p7_i = prod.prod7_i;
    const auto& p7_j = prod.prod7_j;
    res += prod_real(coeff7, p7_i, p7_j);

    if (indices.size8() == 0)
        return res;
    const auto& p8_i = prod.prod8_i;
    const auto& p8_j = prod.prod8_j;
    res += prod_real(coeff8, p8_i, p8_j);

    return res;
}

Indices& ComputeProdSingleFeature::get_indices() {
    return indices;
}


/***************************************************************************/


ComputeProd::ComputeProd(){}
ComputeProd::ComputeProd(const MultipleFeatures& features){
    set_maps(features);
}
ComputeProd::~ComputeProd(){}

void ComputeProd::set_maps(const MultipleFeatures& features){

    std::set<vector1i> uniq2, uniq3, uniq4;
    for (const auto& acc: features){
        ComputeProdSingleFeature comp(acc);
        compute_prod.emplace_back(comp);

        if (acc.terms.size() == 0)
            continue;

        const auto& indices = comp.get_indices();
        for (const auto& c: indices.combs3_i) uniq2.insert(c);
        for (const auto& c: indices.combs4_i) uniq2.insert(c);
        for (const auto& c: indices.combs5_i) uniq3.insert(c);
        for (const auto& c: indices.combs6_i) uniq3.insert(c);
        for (const auto& c: indices.combs7_i) uniq4.insert(c);
        for (const auto& c: indices.combs8_i) uniq4.insert(c);

        for (const auto& c: indices.combs4_j) uniq2.insert(c);
        for (const auto& c: indices.combs5_j) uniq2.insert(c);
        for (const auto& c: indices.combs6_j) uniq3.insert(c);
        for (const auto& c: indices.combs7_j) uniq3.insert(c);
        for (const auto& c: indices.combs8_j) uniq4.insert(c);
    }
    comb2 = vector2i(uniq2.begin(), uniq2.end());
    comb3 = vector2i(uniq3.begin(), uniq3.end());
    comb4 = vector2i(uniq4.begin(), uniq4.end());

    MapFromVec map2, map3, map4;
    make_index_map_vec1i(uniq2, map2);
    make_index_map_vec1i(uniq3, map3);
    make_index_map_vec1i(uniq4, map4);

    for (auto& comp: compute_prod){
        const auto& indices = comp.get_indices();
        vector1i tmp;
        for (const auto& c: indices.combs3_i) tmp.emplace_back(map2[c]);
        map_to_each_prod3_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs4_i) tmp.emplace_back(map2[c]);
        map_to_each_prod4_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs5_i) tmp.emplace_back(map3[c]);
        map_to_each_prod5_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs6_i) tmp.emplace_back(map3[c]);
        map_to_each_prod6_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs7_i) tmp.emplace_back(map4[c]);
        map_to_each_prod7_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs8_i) tmp.emplace_back(map4[c]);
        map_to_each_prod8_i.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs4_j) tmp.emplace_back(map2[c]);
        map_to_each_prod4_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs5_j) tmp.emplace_back(map2[c]);
        map_to_each_prod5_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs6_j) tmp.emplace_back(map3[c]);
        map_to_each_prod6_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs7_j) tmp.emplace_back(map3[c]);
        map_to_each_prod7_j.emplace_back(tmp);

        tmp = {};
        for (const auto& c: indices.combs8_j) tmp.emplace_back(map4[c]);
        map_to_each_prod8_j.emplace_back(tmp);
    }
}

void ComputeProd::compute(
    const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f)
{
    res_e.resize(compute_prod.size());
    res_f.resize(compute_prod.size());

    vector1dc tmp2, tmp3, tmp4;
    for (auto& map: comb2) tmp2.emplace_back(compute_product<dc>(map, anlmtp));
    for (auto& map: comb3) tmp3.emplace_back(compute_product<dc>(map, anlmtp));
    for (auto& map: comb4) tmp4.emplace_back(compute_product<dc>(map, anlmtp));

    ProdValues prod;
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        auto& comp_obj = compute_prod[i];
        auto& indices = comp_obj.get_indices();

        if (indices.size1() > 0){
            set_prod(indices.combs1, anlmtp, prod.prod1);
        }
        else goto skip;

        if (indices.size2() > 0){
            set_prod(indices.combs2_i, anlmtp, prod.prod2_i);
            set_prod(indices.combs2_j, anlmtp, prod.prod2_j);
        }
        else goto skip;

        if (indices.size3() > 0){
            const auto& map3_i = map_to_each_prod3_i[i];
            set_prod(map3_i, tmp2, prod.prod3_i);
            set_prod(indices.combs3_j, anlmtp, prod.prod3_j);
        }
        else goto skip;

        if (indices.size4() > 0){
            const auto& map4_i = map_to_each_prod4_i[i];
            const auto& map4_j = map_to_each_prod4_j[i];
            set_prod(map4_i, tmp2, prod.prod4_i);
            set_prod(map4_j, tmp2, prod.prod4_j);
        }
        else goto skip;

        if (indices.size5() > 0){
            const auto& map5_i = map_to_each_prod5_i[i];
            const auto& map5_j = map_to_each_prod5_j[i];
            set_prod(map5_i, tmp3, prod.prod5_i);
            set_prod(map5_j, tmp2, prod.prod5_j);
        }
        else goto skip;

        if (indices.size6() > 0) {
            const auto& map6_i = map_to_each_prod6_i[i];
            const auto& map6_j = map_to_each_prod6_j[i];
            set_prod(map6_i, tmp3, prod.prod6_i);
            set_prod(map6_j, tmp3, prod.prod6_j);
        }
        else goto skip;

        if (indices.size7() > 0) {
            const auto& map7_i = map_to_each_prod7_i[i];
            const auto& map7_j = map_to_each_prod7_j[i];
            set_prod(map7_i, tmp4, prod.prod7_i);
            set_prod(map7_j, tmp3, prod.prod7_j);
        }
        else goto skip;

        if (indices.size8() > 0) {
            const auto& map8_i = map_to_each_prod8_i[i];
            const auto& map8_j = map_to_each_prod8_j[i];
            set_prod(map8_i, tmp4, prod.prod8_i);
            set_prod(map8_j, tmp4, prod.prod8_j);
        }
        else goto skip;

        skip:
            dc re, rf;
            comp_obj.compute(prod, re, rf);
            res_e[i] = re;
            res_f[i] = rf;
    }
}

void ComputeProd::compute_real(const vector1dc& anlmtp, vector1d& res){

    res.resize(compute_prod.size());

    vector1dc tmp2, tmp3, tmp4;
    for (auto& map: comb2) tmp2.emplace_back(compute_product<dc>(map, anlmtp));
    for (auto& map: comb3) tmp3.emplace_back(compute_product<dc>(map, anlmtp));
    for (auto& map: comb4) tmp4.emplace_back(compute_product<dc>(map, anlmtp));

    ProdValues prod;
    for (size_t i = 0; i < compute_prod.size(); ++i) {
        auto& comp_obj = compute_prod[i];
        auto& indices = comp_obj.get_indices();

        if (indices.size1() > 0){
            set_prod(indices.combs1, anlmtp, prod.prod1);
        }
        else goto skip;

        if (indices.size2() > 0){
            set_prod(indices.combs2_i, anlmtp, prod.prod2_i);
            set_prod(indices.combs2_j, anlmtp, prod.prod2_j);
        }
        else goto skip;

        if (indices.size3() > 0){
            const auto& map3_i = map_to_each_prod3_i[i];
            set_prod(map3_i, tmp2, prod.prod3_i);
            set_prod(indices.combs3_j, anlmtp, prod.prod3_j);
        }
        else goto skip;

        if (indices.size4() > 0){
            const auto& map4_i = map_to_each_prod4_i[i];
            const auto& map4_j = map_to_each_prod4_j[i];
            set_prod(map4_i, tmp2, prod.prod4_i);
            set_prod(map4_j, tmp2, prod.prod4_j);
        }
        else goto skip;

        if (indices.size5() > 0){
            const auto& map5_i = map_to_each_prod5_i[i];
            const auto& map5_j = map_to_each_prod5_j[i];
            set_prod(map5_i, tmp3, prod.prod5_i);
            set_prod(map5_j, tmp2, prod.prod5_j);
        }
        else goto skip;

        if (indices.size6() > 0) {
            const auto& map6_i = map_to_each_prod6_i[i];
            const auto& map6_j = map_to_each_prod6_j[i];
            set_prod(map6_i, tmp3, prod.prod6_i);
            set_prod(map6_j, tmp3, prod.prod6_j);
        }
        else goto skip;

        if (indices.size7() > 0) {
            const auto& map7_i = map_to_each_prod7_i[i];
            const auto& map7_j = map_to_each_prod7_j[i];
            set_prod(map7_i, tmp4, prod.prod7_i);
            set_prod(map7_j, tmp3, prod.prod7_j);
        }
        else goto skip;

        if (indices.size8() > 0) {
            const auto& map8_i = map_to_each_prod8_i[i];
            const auto& map8_j = map_to_each_prod8_j[i];
            set_prod(map8_i, tmp4, prod.prod8_i);
            set_prod(map8_j, tmp4, prod.prod8_j);
        }
        else goto skip;

        skip:
            dc res_e, res_f;
            comp_obj.compute(prod, res_e, res_f);
            res[i] = res_f.real();
    }
}

void ComputeProd::set_prod(
    const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod)
{
    prod = Eigen::VectorXcd(map.size());
    for (size_t j = 0; j < map.size(); ++j){
        prod[j] = tmp[map[j]];
    }
}
