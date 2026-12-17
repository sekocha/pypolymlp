/****************************************************************************

        Copyright (C) 2025 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

/*****************************************************************************

        SingleTerm: [coeff,[(n1,l1,m1,tp1), (n2,l2,m2,tp2), ...]]
            (n1,l1,m1,tp1) is represented with nlmtp_key.

        SingleFeature: [SingleTerm1, SingleTerm2, ...]

        MultipleFeatures: [SingleFeature1, SingleFeature2, ...]

*****************************************************************************/


#ifndef __POLYMLP_STRUCTS
#define __POLYMLP_STRUCTS

#include "polymlp_mlpcpp.h"


struct ntpAttr {
    int n;
    int n_id;
    int tp;
    int global_id;

    int ilocal_id;
    int jlocal_id;
};

struct ntpAttrCompact {
    int n_id;
    int ilocal_id;
    int jlocal_id;
};


struct lmAttr {
    int l;
    int m;
    int ylm_key;

    bool is_conj() const {
        return m > 0;
    }
    double cc_coeff() const {
        if (m % 2 == 0) return 1.0;
        return -1.0;
    }
    double sign_j() const {
        if (l % 2 == 0) return 1.0;
        return -1.0;
    }
};

struct nlmtpAttr {
    int n;
    int n_id;
    lmAttr lm;
    //int ylm_key;
    int tp;

//    int global_id;
//    int global_noconj_id;
//    int global_conj_id;

    int ilocal_id;
    int ilocal_noconj_id;
    int jlocal_noconj_id;
    int ilocal_conj_id;

};

struct nlmtpAttrCompact {
    int n_id;
    int ylm_key;
    int m;
    double sign_j;
    int ilocal_noconj_id;
    int jlocal_noconj_id;
};

struct LinearTerm {
    int n;
    int lm_comb_id;
    int tp_comb_id;
    int order;
    vector1i type1;
};

typedef std::vector<ntpAttr> ntpAttrArray;
typedef std::vector<nlmtpAttr> nlmtpAttrArray;
typedef std::vector<lmAttr> lmAttrArray;
typedef std::unordered_map<vector1i,int,HashVI> MapFromVec;


struct SingleTerm {
    double coeff;
    vector1i nlmtp_ids;
};

struct DSingleTerm {
    double coeff;
    int head_id;
    vector1i nlmtp_ids;
};


struct SingleFeature {
    std::vector<SingleTerm> terms;
    int order;
    int global_id;
    bool use_polynomial = false;
    int local_id = 0;
    int n_id = 0;
};

struct DSingleFeature {
    std::vector<DSingleTerm> terms;
    int order;
    int global_id;
    bool use_polynomial = false;
    int local_id = 0;
    int n_id = 0;
};

typedef std::vector<SingleFeature> MultipleFeatures;
typedef std::vector<DSingleFeature> DMultipleFeatures;


struct PolynomialTerm {
    int global_id;
    vector1i local_ids;
};
typedef std::vector<PolynomialTerm> PolynomialModel;


struct Term1 {
    double coeff;
};

struct Term2 {
    double coeff;
    int local_id1;
};

struct Term3 {
    double coeff;
    int local_id1;
    int local_id2;
};


struct MapsType {
    ntpAttrArray ntp_attrs;
    nlmtpAttrArray nlmtp_attrs;
    nlmtpAttrArray nlmtp_attrs_noconj;

    std::vector<std::vector<ntpAttrCompact>> ntp_attrs_tp;
    std::vector<std::vector<nlmtpAttrCompact>> nlmtp_attrs_noconj_tp;

    vector1i features_pair;

    MultipleFeatures features;
    MultipleFeatures features_for_calc;

    DMultipleFeatures d_features;
    DMultipleFeatures d_features_noconj;

    PolynomialModel polynomial;

    bool is_conj(const int local_id){
        return nlmtp_attrs[local_id].lm.is_conj();
    }

    int get_noconj_id(const int local_id){
        return nlmtp_attrs[local_id].ilocal_noconj_id;
    }

    int get_n_features(){
        if (features.size() > 0) return features.size();
        return features_pair.size();
    }

    void clear(){
        features = {};
    }
};


struct Maps {
    vector2i type_pairs;           // (type1, type2) --> type_pairs
    vector2i tp_to_types;          // type_pair --> (type1, type2)
    vector2i tp_to_n;              // type_pair --> conditional n values
    vector3d tp_to_params;         // type_pair -> params

    ntpAttrArray ntp_attrs;
    MapFromVec ntp_to_global;      // (n, tp) --> ntp_global key
    MapFromVec ntp_global_to_iloc; // (ntp_global, type1) -> ntp_local

    // nlmtpAttrArray nlmtp_attrs;
    // MapFromVec nlmtp_to_global;      // (n, lm, tp) --> nlmtp_global key
    // MapFromVec nlmtp_global_to_iloc; // (nlmtp_global, type1) -> nlmtp_local

    MapFromVec nlmtp_to_iloc;   // (n, lm, tp, type1) -> nlmtp_local

    // nlmtpAttrArray nlmtp_attrs_noconj;
    // vector1i global_to_global_conj;  // nlmtp_global -> nlmtp_global_conj

    std::vector<MapsType> maps_type;

    int get_n_type(){ return type_pairs.size(); }
    int get_n_type_pairs(){ return tp_to_types.size(); }

    vector1i nlmtp_vec_to_iloc(
        const int n, const vector1i& lms, const vector1i& tps, const int t)
    {
        vector1i local_keys;
        local_keys.reserve(lms.size());

        vector1i key(4);
        key[0] = n;
        key[3] = t;
        for (size_t i = 0; i < lms.size(); ++i) {
            key[1] = lms[i];
            key[2] = tps[i];
            local_keys.emplace_back(nlmtp_to_iloc[key]);
        }
        return local_keys;
    }

    /*
    vector1i nlmtp_vec_to_global(const int n, const vector1i& lms, const vector1i& tps){
        vector1i global_keys;
        for (size_t i = 0; i < lms.size(); ++i){
            global_keys.emplace_back(nlmtp_to_global[vector1i({n, lms[i], tps[i]})]);
        }
        return global_keys;
    }

    vector1i nlmtp_global_vec_to_iloc(const vector1i& global_keys, const int& type1){
        vector1i local_keys;
        for (const int global: global_keys){
            vector1i key = {global, type1};
            local_keys.emplace_back(nlmtp_global_to_iloc[key]);
        }
        return local_keys;
    }
    */

    void clear(){
        for (auto& mt1: maps_type) mt1.clear();
        ntp_to_global = {};
        ntp_global_to_iloc = {};
        nlmtp_to_iloc = {};
        // nlmtp_to_global = {};
        // nlmtp_global_to_iloc = {};
        // global_to_global_conj = {};
    }
};

inline void convert_set_to_mappings(
    const std::set<vector1i>& uniq_keys,
    MapFromVec& map_from_keys,
    vector2i& map
){

    map = vector2i(uniq_keys.begin(), uniq_keys.end());
    std::sort(map.begin(), map.end());

    int i(0);
    for (const auto& keys: map){
        map_from_keys[keys] = i;
        ++i;
    }
}

inline vector1i erase_a_key(const vector1i& original, const int idx){
    vector1i keys = original;
    keys.erase(keys.begin() + idx);
    std::sort(keys.begin(), keys.end());
    return keys;
}

#endif
