/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_products4.h"


ComputeProd4::ComputeProd4(){}
ComputeProd4::ComputeProd4(const vector2i& nlmtp_ids){
    set_maps(nlmtp_ids);
}

ComputeProd4::~ComputeProd4(){}

void ComputeProd4::set_maps(const vector2i& nlmtp_ids){

    std::set<vector1i> set2;
    for (auto& ids: nlmtp_ids){
        vector1i tmp = {ids[0], ids[1]};
        set2.insert(tmp);
        tmp = {ids[2], ids[3]};
        set2.insert(tmp);
    }
    MapFromVec prod_map_from_keys2;
    convert_set_to_mappings(set2, prod_map_from_keys2, nlmtp_ids_prod);

    for (auto& ids: nlmtp_ids){
        vector1i tmp = {ids[0], ids[1]};
        int prod_id1 = prod_map_from_keys2[tmp];
        prod_ids1.emplace_back(prod_id1);

        tmp = {ids[2], ids[3]};
        int prod_id2 = prod_map_from_keys2[tmp];
        prod_ids2.emplace_back(prod_id2);
    }
}

void ComputeProd4::compute(const vector1dc& anlmtp, vector1dc& res){
    vector1dc tmp;
    compute_products(nlmtp_ids_prod, anlmtp, tmp);

    res.resize(prod_ids1.size());
    for (size_t i = 0; i < prod_ids1.size(); ++i){
        res[i] = tmp[prod_ids1[i]] * tmp[prod_ids2[i]];
    }
}

void ComputeProd4::compute_real(const vector1dc& anlmtp, vector1d& res){
    vector1dc tmp;
    compute_products(nlmtp_ids_prod, anlmtp, tmp);

    res.resize(prod_ids1.size());
    for (size_t i = 0; i < prod_ids1.size(); ++i){
        res[i] = prod_real(tmp[prod_ids1[i]], tmp[prod_ids2[i]]);
    }
}
