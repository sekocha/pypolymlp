/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products.h"

ComputeProdSingleFeature::ComputeProdSingleFeature(){}
ComputeProdSingleFeature::ComputeProdSingleFeature(
    const SingleFeature& feature, MapsType& maps_type){

    is_m_zero = maps_type.m_noconj(feature.local_id) == 0;
    set_coeff_mats(feature);
}

ComputeProdSingleFeature::~ComputeProdSingleFeature(){}


void ComputeProdSingleFeature::set_coeff_mats(const SingleFeature& feature){

    std::set<int> unique_ids2_i, unique_ids2_j, unique_ids3_i;
    std::set<vector1i>
        unique_ids3_j, unique_ids4_i, unique_ids4_j, unique_ids5_i, unique_ids5_j;
    // std::set<vector1i>
    //     unique_ids6_i, unique_ids6_j,
    //     unique_ids7_i, unique_ids7_j,
    //     unique_ids8_i, unique_ids8_j;

    vector2i terms;
    for (const auto& feat : feature.terms) {
        auto ids = feat.nlmtp_ids;
        std::sort(ids.begin(), ids.end());

        switch(ids.size()){
            case 0:
                coeff0 += feat.coeff;
                terms.emplace_back(vector1i{});
                break;
            case 1: {
                coeff1.emplace_back(ElementCOO{ids[0], feat.coeff});
                terms.emplace_back(ids);
                break;
            }
            case 2:
                if (unique_ids2_j.find(ids[0]) != unique_ids2_j.end()){
                    unique_ids2_i.insert(ids[1]);
                    terms.emplace_back(vector1i{ids[1], ids[0]});
                }
                else if (unique_ids2_j.find(ids[1]) != unique_ids2_j.end()) {
                    unique_ids2_i.insert(ids[0]);
                    terms.emplace_back(ids);
                }
                else if (unique_ids2_i.find(ids[1]) != unique_ids2_i.end()){
                    unique_ids2_j.insert(ids[0]);
                    terms.emplace_back(vector1i{ids[1], ids[0]});
                }
                else {
                    unique_ids2_i.insert(ids[0]);
                    unique_ids2_j.insert(ids[1]);
                    terms.emplace_back(ids);
                }
                break;
            case 3:
                if (unique_ids3_j.find({ids[0], ids[1]}) != unique_ids3_j.end()){
                    unique_ids3_i.insert(ids[2]);
                    terms.emplace_back(vector1i{ids[2], ids[0], ids[1]});
                }
                else if (unique_ids3_j.find({ids[0], ids[2]}) != unique_ids3_j.end()){
                    unique_ids3_i.insert(ids[1]);
                    terms.emplace_back(vector1i{ids[1], ids[0], ids[2]});
                }
                else if (unique_ids3_j.find({ids[1], ids[2]}) != unique_ids3_j.end()){
                    unique_ids3_i.insert(ids[0]);
                    terms.emplace_back(ids);
                }
                else {
                    unique_ids3_i.insert(ids[0]);
                    unique_ids3_j.insert({ids[1], ids[2]});
                    terms.emplace_back(ids);
                }
                break;
            case 4:
                if (unique_ids4_j.find({ids[0], ids[1]}) != unique_ids4_j.end()){
                    unique_ids4_i.insert({ids[2], ids[3]});
                    terms.emplace_back(vector1i{ids[2], ids[3], ids[0], ids[1]});
                }
                else if (unique_ids4_j.find({ids[0], ids[2]}) != unique_ids4_j.end()){
                    unique_ids4_i.insert({ids[1], ids[3]});
                    terms.emplace_back(vector1i{ids[1], ids[3], ids[0], ids[2]});
                }
                else if (unique_ids4_j.find({ids[0], ids[3]}) != unique_ids4_j.end()){
                    unique_ids4_i.insert({ids[1], ids[2]});
                    terms.emplace_back(vector1i{ids[1], ids[2], ids[0], ids[3]});
                }
                else if (unique_ids4_j.find({ids[1], ids[2]}) != unique_ids4_j.end()){
                    unique_ids4_i.insert({ids[0], ids[3]});
                    terms.emplace_back(vector1i{ids[0], ids[3], ids[1], ids[2]});
                }
                else if (unique_ids4_j.find({ids[1], ids[3]}) != unique_ids4_j.end()){
                    unique_ids4_i.insert({ids[0], ids[2]});
                    terms.emplace_back(vector1i{ids[0], ids[2], ids[1], ids[3]});
                }
                else if (unique_ids4_j.find({ids[2], ids[3]}) != unique_ids4_j.end()){
                    unique_ids4_i.insert({ids[0], ids[1]});
                    terms.emplace_back(vector1i{ids[0], ids[1], ids[2], ids[3]});
                }
                else {
                    unique_ids4_i.insert({ids[0], ids[1]});
                    unique_ids4_j.insert({ids[2], ids[3]});
                    terms.emplace_back(ids);
                }
                break;
            case 5:
                if (unique_ids5_j.find({ids[0], ids[1], ids[2]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[3], ids[4]});
                    terms.emplace_back(
                        vector1i{ids[3], ids[4], ids[0], ids[1], ids[2]});
                }
                else if (unique_ids5_j.find({ids[0], ids[1], ids[3]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[2], ids[4]});
                    terms.emplace_back(
                        vector1i{ids[2], ids[4], ids[0], ids[1], ids[3]});
                }
                else if (unique_ids5_j.find({ids[0], ids[1], ids[4]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[2], ids[3]});
                    terms.emplace_back(
                        vector1i{ids[2], ids[3], ids[0], ids[1], ids[4]});
                }
                else if (unique_ids5_j.find({ids[0], ids[2], ids[3]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[1], ids[4]});
                    terms.emplace_back(
                        vector1i{ids[1], ids[4], ids[0], ids[2], ids[3]});
                }
                else if (unique_ids5_j.find({ids[0], ids[2], ids[4]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[1], ids[3]});
                    terms.emplace_back(
                        vector1i{ids[1], ids[3], ids[0], ids[2], ids[4]});
                }
                else if (unique_ids5_j.find({ids[0], ids[3], ids[4]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[1], ids[2]});
                    terms.emplace_back(
                        vector1i{ids[1], ids[2], ids[0], ids[3], ids[4]});
                }
                else if (unique_ids5_j.find({ids[1], ids[2], ids[3]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[0], ids[4]});
                    terms.emplace_back(
                        vector1i{ids[0], ids[4], ids[1], ids[2], ids[3]});
                }
                else if (unique_ids5_j.find({ids[1], ids[2], ids[4]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[0], ids[3]});
                    terms.emplace_back(
                        vector1i{ids[0], ids[3], ids[1], ids[2], ids[4]});
                }
                else if (unique_ids5_j.find({ids[1], ids[3], ids[4]})
                    != unique_ids5_j.end()){
                    unique_ids5_i.insert({ids[0], ids[2]});
                    terms.emplace_back(
                        vector1i{ids[0], ids[2], ids[1], ids[3], ids[4]});
                }
                else {
                    unique_ids5_i.insert({ids[0], ids[1]});
                    unique_ids5_j.insert({ids[2], ids[3], ids[4]});
                    terms.emplace_back(ids);
                }
                break;
            // case 6:
            //     tmp1 = {ids[0], ids[1], ids[2]};
            //     tmp2 = {ids[3], ids[4], ids[5]};
            //     unique_ids6_i.insert(tmp1);
            //     unique_ids6_j.insert(tmp2);
            //     terms.emplace_back(ids);
            //     break;
            // case 7:
            //     tmp1 = {ids[0], ids[1], ids[2], ids[3]};
            //     tmp2 = {ids[4], ids[5], ids[6]};
            //     unique_ids7_i.insert(tmp1);
            //     unique_ids7_j.insert(tmp2);
            //     terms.emplace_back(ids);
            //     break;
            // case 8:
            //     tmp1 = {ids[0], ids[1], ids[2], ids[3]};
            //     tmp2 = {ids[4], ids[5], ids[6], ids[7]};
            //     unique_ids8_i.insert(tmp1);
            //     unique_ids8_j.insert(tmp2);
            //     terms.emplace_back(ids);
            //     break;
        }
    }
    std::sort(coeff1.begin(), coeff1.end(),
          [](const auto& a, const auto& b) {
              return a.id < b.id;
          });

    indices.combs2_i = vector1i(unique_ids2_i.begin(), unique_ids2_i.end());
    indices.combs3_i = vector1i(unique_ids3_i.begin(), unique_ids3_i.end());
    indices.combs4_i = vector2i(unique_ids4_i.begin(), unique_ids4_i.end());
    indices.combs5_i = vector2i(unique_ids5_i.begin(), unique_ids5_i.end());
    // indices.combs6_i = vector2i(unique_ids6_i.begin(), unique_ids6_i.end());
    // indices.combs7_i = vector2i(unique_ids7_i.begin(), unique_ids7_i.end());
    // indices.combs8_i = vector2i(unique_ids8_i.begin(), unique_ids8_i.end());

    indices.combs2_j = vector1i(unique_ids2_j.begin(), unique_ids2_j.end());
    indices.combs3_j = vector2i(unique_ids3_j.begin(), unique_ids3_j.end());
    indices.combs4_j = vector2i(unique_ids4_j.begin(), unique_ids4_j.end());
    indices.combs5_j = vector2i(unique_ids5_j.begin(), unique_ids5_j.end());
    // indices.combs6_j = vector2i(unique_ids6_j.begin(), unique_ids6_j.end());
    // indices.combs7_j = vector2i(unique_ids7_j.begin(), unique_ids7_j.end());
    // indices.combs8_j = vector2i(unique_ids8_j.begin(), unique_ids8_j.end());

    std::unordered_map<int, int> map2_i, map2_j, map3_i;
    MapFromVec map3_j, map4_i, map4_j, map5_i, map5_j;
    // MapFromVec map6_i, map6_j, map7_i, map7_j, map8_i, map8_j;

    make_index_map<int>(unique_ids2_i, map2_i);
    make_index_map<int>(unique_ids3_i, map3_i);
    make_index_map_vec1i(unique_ids4_i, map4_i);
    make_index_map_vec1i(unique_ids5_i, map5_i);
    // make_index_map_vec1i(unique_ids6_i, map6_i);
    // make_index_map_vec1i(unique_ids7_i, map7_i);
    // make_index_map_vec1i(unique_ids8_i, map8_i);

    make_index_map<int>(unique_ids2_j, map2_j);
    make_index_map_vec1i(unique_ids3_j, map3_j);
    make_index_map_vec1i(unique_ids4_j, map4_j);
    make_index_map_vec1i(unique_ids5_j, map5_j);
    // make_index_map_vec1i(unique_ids6_j, map6_j);
    // make_index_map_vec1i(unique_ids7_j, map7_j);
    // make_index_map_vec1i(unique_ids8_j, map8_j);

    std::vector<Triplet> triplets2, triplets3, triplets4, triplets5;
    // std::vector<Triplet> triplets6, triplets7, triplets8;

    for (int f_id = 0; f_id < terms.size(); ++f_id){
        const auto& feat = feature.terms[f_id];
        auto& ids = terms[f_id];
        int i, j;
        vector1i tmp1, tmp2;
        switch(ids.size()){
            case 2:
                i = map2_i[ids[0]];
                j = map2_j[ids[1]];
                triplets2.emplace_back(i, j, feat.coeff);
                break;
            case 3:
                i = map3_i[ids[0]];
                j = map3_j[{ids[1], ids[2]}];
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
                tmp1 = {ids[0], ids[1]};
                tmp2 = {ids[2], ids[3], ids[4]};
                i = map5_i[tmp1];
                j = map5_j[tmp2];
                triplets5.emplace_back(i, j, feat.coeff);
                break;
            // case 6:
            //     tmp1 = {ids[0], ids[1], ids[2]};
            //     tmp2 = {ids[3], ids[4], ids[5]};
            //     i = map6_i[tmp1];
            //     j = map6_j[tmp2];
            //     triplets6.emplace_back(i, j, feat.coeff);
            //     break;
            // case 7:
            //     tmp1 = {ids[0], ids[1], ids[2], ids[3]};
            //     tmp2 = {ids[4], ids[5], ids[6]};
            //     i = map7_i[tmp1];
            //     j = map7_j[tmp2];
            //     triplets7.emplace_back(i, j, feat.coeff);
            //     break;
            // case 8:
            //     tmp1 = {ids[0], ids[1], ids[2], ids[3]};
            //     tmp2 = {ids[4], ids[5], ids[6], ids[7]};
            //     i = map8_i[tmp1];
            //     j = map8_j[tmp2];
            //     triplets8.emplace_back(i, j, feat.coeff);
            //     break;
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

    // if (indices.size6() == 0)
    //     return;
    // set_spmat_from_triplets(triplets6, indices.size6(), indices.size_j6(), coeff6);

    // if (indices.size7() == 0)
    //     return;
    // set_spmat_from_triplets(triplets7, indices.size7(), indices.size_j7(), coeff7);

    // if (indices.size8() == 0)
    //     return;
    // set_spmat_from_triplets(triplets8, indices.size8(), indices.size_j8(), coeff8);

}

void ComputeProdSingleFeature::set_spmat_from_triplets(
    const std::vector<Triplet>& triplets,
    const int size1,
    const int size2,
    SpMat& coeff)
{
    coeff.resize(size1, size2);
    coeff.setFromTriplets(triplets.begin(), triplets.end());
    coeff.prune([](int, int, double value) {
        return std::abs(value) > 1e-15;
    });
    coeff.makeCompressed();
}

inline void ComputeProdSingleFeature::compute0(dc& val_e, dc& val_f){
    val_f = coeff0;
    val_e = coeff0;
}

inline void ComputeProdSingleFeature::compute1(
    const vector1dc& anlmtp, dc& val_e, dc& val_f)
{
    val_f = 0.0;
    for (const auto& c: coeff1) val_f += c.value * anlmtp[c.id];
    val_e = 0.5 * val_f;
}

inline void ComputeProdSingleFeature::compute2(
    const vector1dc& anlmtp,
    dc& val_e, dc& val_f)
{
    const auto& combs_i = indices.combs2_i;
    const auto& combs_j = indices.combs2_j;
    constexpr double kInv3 = 1.0 / 3.0;
    if (is_m_zero){
        val_f = sandwich_m_zero(coeff2, combs_i, combs_j, anlmtp, anlmtp);
        val_e = dc(val_f.real() * kInv3, 0.0);
    }
    else {
        val_f = sandwich(coeff2, combs_i, combs_j, anlmtp, anlmtp);
        val_e = dc(val_f.real() * kInv3, val_f.imag() * kInv3);
    }
}

inline void ComputeProdSingleFeature::compute3(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff3, prod_i, prod_j);
    val_e = dc(val_f.real() * 0.25, val_f.imag() * 0.25);
}

inline void ComputeProdSingleFeature::compute3(
    const Eigen::VectorXcd& prod_i,
    const vector1i& map3_j,
    const vector1dc& tmp_prod_j,
    dc& val_e, dc& val_f)
{
    if (is_m_zero){
        val_f = sandwich_m_zero(coeff3, prod_i, map3_j, tmp_prod_j);
        val_e = dc(val_f.real() * 0.25, 0.0);
    }
    else {
        val_f = sandwich(coeff3, prod_i, map3_j, tmp_prod_j);
        val_e = dc(val_f.real() * 0.25, val_f.imag() * 0.25);
    }
}

inline void ComputeProdSingleFeature::compute4(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    val_f = sandwich(coeff4, prod_i, prod_j);
    val_e = dc(val_f.real() * 0.2, val_f.imag() * 0.2);
}

inline void ComputeProdSingleFeature::compute4(
    const Eigen::VectorXcd& prod_i,
    const vector1i& map4_j,
    const vector1dc& tmp_prod_j,
    dc& val_e, dc& val_f)
{
    if (is_m_zero){
        val_f = sandwich_m_zero(coeff4, prod_i, map4_j, tmp_prod_j);
        val_e = dc(val_f.real() * 0.2, 0.0);
    }
    else {
        val_f = sandwich(coeff4, prod_i, map4_j, tmp_prod_j);
        val_e = dc(val_f.real() * 0.2, val_f.imag() * 0.2);
    }
}


inline void ComputeProdSingleFeature::compute5(
    const Eigen::VectorXcd& prod_i,
    const Eigen::VectorXcd& prod_j,
    dc& val_e, dc& val_f)
{
    constexpr double kInv6 = 1.0 / 6.0;
    val_f = sandwich(coeff5, prod_i, prod_j);
    val_e = dc(val_f.real() * kInv6, val_f.imag() * kInv6);
}

inline void ComputeProdSingleFeature::compute5(
    const Eigen::VectorXcd& prod_i,
    const vector1i& map5_j,
    const vector1dc& tmp_prod_j,
    dc& val_e, dc& val_f)
{
    constexpr double kInv6 = 1.0 / 6.0;
    if (is_m_zero){
        val_f = sandwich_m_zero(coeff5, prod_i, map5_j, tmp_prod_j);
        val_e = dc(val_f.real() * kInv6, 0.0);
    }
    else {
        val_f = sandwich(coeff5, prod_i, map5_j, tmp_prod_j);
        val_e = dc(val_f.real() * kInv6, val_f.imag() * kInv6);
    }
}

// void ComputeProdSingleFeature::compute6(
//     const Eigen::VectorXcd& prod_i,
//     const Eigen::VectorXcd& prod_j,
//     dc& val_e, dc& val_f)
// {
//     constexpr double kInv7 = 1.0 / 7.0;
//     val_f = sandwich(coeff6, prod_i, prod_j);
//     val_e = dc(val_f.real() * kInv7, val_f.imag() * kInv7);
// }
//
// void ComputeProdSingleFeature::compute6(
//     const Eigen::VectorXcd& prod_i,
//     const vector1i& map6_j,
//     const vector1dc& tmp_prod_j,
//     dc& val_e, dc& val_f)
// {
//     constexpr double kInv7 = 1.0 / 7.0;
//     if (is_m_zero){
//         val_f = sandwich_m_zero(coeff6, prod_i, map6_j, tmp_prod_j);
//         val_e = dc(val_f.real() * kInv7, 0.0);
//     }
//     else {
//         val_f = sandwich(coeff6, prod_i, map6_j, tmp_prod_j);
//         val_e = dc(val_f.real() * kInv7, val_f.imag() * kInv7);
//     }
// }
//
//
// void ComputeProdSingleFeature::compute7(
//     const Eigen::VectorXcd& prod_i,
//     const Eigen::VectorXcd& prod_j,
//     dc& val_e, dc& val_f)
// {
//     val_f = sandwich(coeff7, prod_i, prod_j);
//     val_e = dc(val_f.real() * 0.125, val_f.imag() * 0.125);
// }
//
// void ComputeProdSingleFeature::compute7(
//     const Eigen::VectorXcd& prod_i,
//     const vector1i& map7_j,
//     const vector1dc& tmp_prod_j,
//     dc& val_e, dc& val_f)
// {
//     if (is_m_zero){
//         val_f = sandwich_m_zero(coeff7, prod_i, map7_j, tmp_prod_j);
//         val_e = dc(val_f.real() * 0.125, 0.0);
//     }
//     else {
//         val_f = sandwich(coeff7, prod_i, map7_j, tmp_prod_j);
//         val_e = dc(val_f.real() * 0.125, val_f.imag() * 0.125);
//     }
// }
//
// void ComputeProdSingleFeature::compute8(
//     const Eigen::VectorXcd& prod_i,
//     const Eigen::VectorXcd& prod_j,
//     dc& val_e, dc& val_f)
// {
//     constexpr double kInv9 = 1.0 / 9.0;
//     val_f = sandwich(coeff8, prod_i, prod_j);
//     val_e = dc(val_f.real() * kInv9, val_f.imag() * kInv9);
// }
//
// void ComputeProdSingleFeature::compute8(
//     const Eigen::VectorXcd& prod_i,
//     const vector1i& map8_j,
//     const vector1dc& tmp_prod_j,
//     dc& val_e, dc& val_f)
// {
//     constexpr double kInv9 = 1.0 / 9.0;
//     if (is_m_zero){
//         val_f = sandwich_m_zero(coeff8, prod_i, map8_j, tmp_prod_j);
//         val_e = dc(val_f.real() * kInv9, 0.0);
//     }
//     else {
//         val_f = sandwich(coeff8, prod_i, map8_j, tmp_prod_j);
//         val_e = dc(val_f.real() * kInv9, val_f.imag() * kInv9);
//     }
// }


Indices& ComputeProdSingleFeature::get_indices() {
    return indices;
}


/***************************************************************************/


ComputeProd::ComputeProd(){}
ComputeProd::ComputeProd(const MultipleFeatures& features, MapsType& maps_type){
    set_maps(features, maps_type);
}
ComputeProd::~ComputeProd(){}

void ComputeProd::set_maps(const MultipleFeatures& features, MapsType& maps_type){

    std::set<vector1i> uniq2, uniq3, uniq4;
    for (const auto& acc: features){
        ComputeProdSingleFeature comp(acc, maps_type);
        compute_prod.emplace_back(comp);

        const auto& indices = comp.get_indices();
        for (const auto& c: indices.combs4_i) uniq2.insert(c);
        for (const auto& c: indices.combs5_i) uniq2.insert(c);
        // for (const auto& c: indices.combs6_i) uniq3.insert(c);
        // for (const auto& c: indices.combs7_i) uniq4.insert(c);
        // for (const auto& c: indices.combs8_i) uniq4.insert(c);

        for (const auto& c: indices.combs3_j) uniq2.insert(c);
        for (const auto& c: indices.combs4_j) uniq2.insert(c);
        for (const auto& c: indices.combs5_j) uniq3.insert(c);
        // for (const auto& c: indices.combs6_j) uniq3.insert(c);
        // for (const auto& c: indices.combs7_j) uniq3.insert(c);
        // for (const auto& c: indices.combs8_j) uniq4.insert(c);
    }
    comb2 = vector2i(uniq2.begin(), uniq2.end());
    comb3 = vector2i(uniq3.begin(), uniq3.end());
    // comb4 = vector2i(uniq4.begin(), uniq4.end());

    MapFromVec map2, map3, map4;
    make_index_map_vec1i(uniq2, map2);
    make_index_map_vec1i(uniq3, map3);
    // make_index_map_vec1i(uniq4, map4);

    auto& comp_obj = compute_prod[0];
    auto& indices = comp_obj.get_indices();
    der_order = 1;
    if (indices.size2() > 0) ++der_order;
    if (indices.size3() > 0) ++der_order;
    if (indices.size4() > 0) ++der_order;
    if (indices.size5() > 0) ++der_order;
    // if (indices.size6() > 0) ++der_order;
    // if (indices.size7() > 0) ++der_order;
    // if (indices.size8() > 0) ++der_order;

    vector1i tmp;
    for (auto& comp: compute_prod){
        auto& indices = comp.get_indices();
        tmp = {};
        for (const auto& c: indices.combs3_j) tmp.emplace_back(map2[c]);
        map_to_each_prod3_j.emplace_back(tmp);
        indices.combs3_j = {};

        tmp = {};
        for (const auto& c: indices.combs4_i) tmp.emplace_back(map2[c]);
        map_to_each_prod4_i.emplace_back(tmp);
        indices.combs4_i = {};

        tmp = {};
        for (const auto& c: indices.combs4_j) tmp.emplace_back(map2[c]);
        map_to_each_prod4_j.emplace_back(tmp);
        indices.combs4_j = {};

        tmp = {};
        for (const auto& c: indices.combs5_i) tmp.emplace_back(map2[c]);
        map_to_each_prod5_i.emplace_back(tmp);
        indices.combs5_i = {};

        tmp = {};
        for (const auto& c: indices.combs5_j) tmp.emplace_back(map3[c]);
        map_to_each_prod5_j.emplace_back(tmp);
        indices.combs5_j = {};

        // tmp = {};
        // for (const auto& c: indices.combs6_i) tmp.emplace_back(map3[c]);
        // map_to_each_prod6_i.emplace_back(tmp);

        // tmp = {};
        // for (const auto& c: indices.combs7_i) tmp.emplace_back(map4[c]);
        // map_to_each_prod7_i.emplace_back(tmp);

        // tmp = {};
        // for (const auto& c: indices.combs8_i) tmp.emplace_back(map4[c]);
        // map_to_each_prod8_i.emplace_back(tmp);

        // tmp = {};
        // for (const auto& c: indices.combs6_j) tmp.emplace_back(map3[c]);
        // map_to_each_prod6_j.emplace_back(tmp);

        // tmp = {};
        // for (const auto& c: indices.combs7_j) tmp.emplace_back(map3[c]);
        // map_to_each_prod7_j.emplace_back(tmp);

        // tmp = {};
        // for (const auto& c: indices.combs8_j) tmp.emplace_back(map4[c]);
        // map_to_each_prod8_j.emplace_back(tmp);
    }
}

void ComputeProd::compute(
    const vector1dc& anlmtp, vector1dc& res_e, vector1dc& res_f)
{
    thread_local std::vector<Eigen::VectorXcd> pool_i, pool_j;
    thread_local Eigen::VectorXcd fallback_i, fallback_j;
    constexpr size_t kMaxPoolLen = 4096;

    auto get_buf = [](std::vector<Eigen::VectorXcd>& pool,
                      Eigen::VectorXcd& fallback,
                      size_t n) -> Eigen::VectorXcd& {
        if (n < kMaxPoolLen) {
            if (pool.size() <= n) {
                pool.resize(n + 1);
            }
            return pool[n];
        }
        return fallback;
    };

    const size_t n_prod = compute_prod.size();
    res_e.resize(n_prod);
    res_f.resize(n_prod);

    thread_local vector1dc tmp2, tmp3, tmp4;
    compute_comb2(anlmtp, tmp2);
    compute_comb3(anlmtp, tmp3);
    // compute_comb4(anlmtp, tmp4);

    // using Clock = std::chrono::steady_clock;
    // std::chrono::duration<double, std::nano> total_time1{0};
    // std::chrono::duration<double, std::nano> total_time2{0};
    // std::chrono::duration<double, std::nano> total_time_gather3{0};
    // std::chrono::duration<double, std::nano> total_time_comp3{0};
    // std::chrono::duration<double, std::nano> total_time_gather4{0};
    // std::chrono::duration<double, std::nano> total_time_comp4{0};
    // std::chrono::duration<double, std::nano> total_time5{0};

    dc val_e, val_f;
    for (size_t i = 0; i < n_prod; ++i) {
        auto& comp_obj = compute_prod[i];
        auto& indices = comp_obj.get_indices();
        dc sum_e, sum_f;
        comp_obj.compute0(sum_e, sum_f);

        //auto t1 = Clock::now();
        comp_obj.compute1(anlmtp, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;
        //auto t2 = Clock::now();
        //total_time1 += std::chrono::duration<double, std::nano>(t2 - t1);

        if (der_order < 2) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        //auto t1 = Clock::now();
        comp_obj.compute2(anlmtp, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;
        //auto t2 = Clock::now();
        //total_time2 += std::chrono::duration<double, std::nano>(t2 - t1);

        if (der_order < 3) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        //auto t1 = Clock::now();
        auto& anlmtp_i = get_buf(pool_i, fallback_i, indices.size3());
        gather_prod(indices.combs3_i, anlmtp, anlmtp_i);
        //auto t2 = Clock::now();
        const auto& map3_j = map_to_each_prod3_j[i];
        comp_obj.compute3(anlmtp_i, map3_j, tmp2, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;
        //auto t3 = Clock::now();
        //total_time_gather3 += std::chrono::duration<double, std::nano>(t2 - t1);
        //total_time_comp3 += std::chrono::duration<double, std::nano>(t3 - t2);

        if (der_order < 4) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        //auto t1 = Clock::now();
        const auto& map4_i = map_to_each_prod4_i[i];
        auto& prod4_i = get_buf(pool_i, fallback_i, map4_i.size());
        gather_prod(map4_i, tmp2, prod4_i);
        //auto t2 = Clock::now();
        const auto& map4_j = map_to_each_prod4_j[i];
        comp_obj.compute4(prod4_i, map4_j, tmp2, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;
        //auto t3 = Clock::now();
        //total_time_gather4 += std::chrono::duration<double, std::nano>(t2 - t1);
        //total_time_comp4 += std::chrono::duration<double, std::nano>(t3 - t2);

        if (der_order < 5) {
            res_e[i] = sum_e;
            res_f[i] = sum_f;
            continue;
        }
        //auto t1 = Clock::now();
        const auto& map5_i = map_to_each_prod5_i[i];
        auto& prod5_i = get_buf(pool_i, fallback_i, map5_i.size());
        gather_prod(map5_i, tmp2, prod5_i);
        const auto& map5_j = map_to_each_prod5_j[i];
        comp_obj.compute5(prod5_i, map5_j, tmp3, val_e, val_f);
        sum_e += val_e;
        sum_f += val_f;
        //auto t2 = Clock::now();
        //total_time5 += std::chrono::duration<double, std::nano>(t2 - t1);

            // if (indices.size6() == 0) break;
            // {
            //     const auto& map6_i = map_to_each_prod6_i[i];
            //     const auto& map6_j = map_to_each_prod6_j[i];
            //     auto& prod_i = get_buf(pool_i, fallback_i, map6_i.size());
            //     auto& prod_j = get_buf(pool_j, fallback_j, map6_j.size());
            //     gather_prod(map6_i, tmp3, prod_i);
            //     gather_prod(map6_j, tmp3, prod_j);
            //     comp_obj.compute6(prod_i, prod_j, val_e, val_f);
            //     sum_e += val_e;
            //     sum_f += val_f;
            // }

            // if (indices.size7() == 0) break;
            // {
            //     const auto& map7_i = map_to_each_prod7_i[i];
            //     const auto& map7_j = map_to_each_prod7_j[i];
            //     auto& prod_i = get_buf(pool_i, fallback_i, map7_i.size());
            //     auto& prod_j = get_buf(pool_j, fallback_j, map7_j.size());
            //     gather_prod(map7_i, tmp4, prod_i);
            //     gather_prod(map7_j, tmp3, prod_j);
            //     comp_obj.compute7(prod_i, prod_j, val_e, val_f);
            //     sum_e += val_e;
            //     sum_f += val_f;
            // }

            // if (indices.size8() == 0) break;
            // {
            //     const auto& map8_i = map_to_each_prod8_i[i];
            //     const auto& map8_j = map_to_each_prod8_j[i];
            //     auto& prod_i = get_buf(pool_i, fallback_i, map8_i.size());
            //     auto& prod_j = get_buf(pool_j, fallback_j, map8_j.size());
            //     gather_prod(map8_i, tmp4, prod_i);
            //     gather_prod(map8_j, tmp4, prod_j);
            //     comp_obj.compute8(prod_i, prod_j, val_e, val_f);
            //     sum_e += val_e;
            //     sum_f += val_f;
            // }
        res_e[i] = sum_e;
        res_f[i] = sum_f;
    }
    //std::cout << "Order 1: " << total_time1.count() << " ns" << std::endl;
    //std::cout << "Order 2: " << total_time2.count() << " ns" << std::endl;
    //std::cout << "Order 3: " << total_time_gather3.count() << " ns" << std::endl;
    //std::cout << "Order 3: " << total_time_comp3.count() << " ns" << std::endl;
    //std::cout << "Order 4: " << total_time_gather4.count() << " ns" << std::endl;
    //std::cout << "Order 4: " << total_time_comp4.count() << " ns" << std::endl;
    //std::cout << "Order 5: " << total_time5.count() << " ns" << std::endl;
}

void ComputeProd::gather_prod(
    const vector1i& map, const vector1dc& tmp, Eigen::VectorXcd& prod)
{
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

inline void ComputeProd::compute_comb2(const vector1dc& anlmtp, vector1dc& out) {

    const dc* __restrict a = anlmtp.data();
    const size_t n2 = comb2.size();
    out.resize(n2);
    dc* __restrict t2 = out.data();

    for (size_t k = 0; k < n2; ++k) {
        const int* m = comb2[k].data();
        const dc& a0 = a[m[0]];
        const dc& a1 = a[m[1]];
        t2[k] = dc(a0.real() * a1.real() - a0.imag() * a1.imag(),
                   a0.real() * a1.imag() + a0.imag() * a1.real());
    }
}

inline void ComputeProd::compute_comb3(const vector1dc& anlmtp, vector1dc& out) {

    const dc* __restrict a = anlmtp.data();
    const size_t n3 = comb3.size();
    out.resize(n3);
    dc* __restrict t3 = out.data();

    for (size_t k = 0; k < n3; ++k) {
        const int* m = comb3[k].data();
        const dc& a0 = a[m[0]];
        const dc& a1 = a[m[1]];
        const dc& a2 = a[m[2]];
        const double r01 = a0.real() * a1.real() - a0.imag() * a1.imag();
        const double i01 = a0.real() * a1.imag() + a0.imag() * a1.real();
        t3[k] = dc(r01 * a2.real() - i01 * a2.imag(),
                   r01 * a2.imag() + i01 * a2.real());
    }
}

inline void ComputeProd::compute_comb4(const vector1dc& anlmtp, vector1dc& out) {

    const dc* __restrict a = anlmtp.data();
    const size_t n4 = comb4.size();
    out.resize(n4);
    dc* __restrict t4 = out.data();

    for (size_t k = 0; k < n4; ++k) {
        const int* m = comb4[k].data();
        const dc& a0 = a[m[0]];
        const dc& a1 = a[m[1]];
        const dc& a2 = a[m[2]];
        const dc& a3 = a[m[3]];
        const double r01 = a0.real() * a1.real() - a0.imag() * a1.imag();
        const double i01 = a0.real() * a1.imag() + a0.imag() * a1.real();
        const double r23 = a2.real() * a3.real() - a2.imag() * a3.imag();
        const double i23 = a2.real() * a3.imag() + a2.imag() * a3.real();
        t4[k] = dc(r01 * r23 - i01 * i23, r01 * i23 + i01 * r23);
    }
}
