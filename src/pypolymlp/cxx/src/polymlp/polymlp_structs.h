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
    int ilocal_id;
    int jlocal_id;
};

struct ntpAttrCalcA {
    int n_id;
    int ilocal_id;
};

struct ntpAttrPairLoop {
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
    int tp;

    int ilocal_id;
    int ilocal_noconj_id;
    int jlocal_noconj_id;
    int ilocal_conj_id;

};

struct nGroup {
    int n_id;
    int begin;
    int end;
};

struct nlmtpAttrCalcA {
    int ylm_key;
    int idx_i;
};

struct YlmGroup {
    int ylm_key;
    bool is_m_zero;
    bool is_l_even;
    int begin;
    int end;
};

struct nlmtpAttrPairLoop {
    int n_id;
    int idx_i;
    int idx_j;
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

    // For pair calculation.
    int ntp_size;
    ntpAttrArray ntp_attrs;
    std::vector<std::vector<ntpAttrPairLoop>> ntp_attrs_tp;
    std::vector<std::vector<ntpAttrCalcA>> ntp_attrs_calc_a;

    // For polynomial invariant calculations
    int nlmtp_size;
    int nlmtp_noconj_size;
    nlmtpAttrArray nlmtp_attrs;
    nlmtpAttrArray nlmtp_attrs_noconj;

    // For polynomial invariant calculations (For order parameter calculations)
    std::vector<std::vector<nGroup>> n_groups;
    std::vector<std::vector<nlmtpAttrCalcA>> nlmtp_attrs_calc_a;
    std::vector<std::vector<nlmtpAttrCalcA>> nlmtp_attrs_calc_a_der;

    // For polynomial invariant calculations (pair loop)
    std::vector<std::vector<YlmGroup>> ylm_groups;
    std::vector<std::vector<nlmtpAttrPairLoop>> nlmtp_grp_terms;

    vector1i features_pair;

    MultipleFeatures features;
    MultipleFeatures features_for_calc;

    DMultipleFeatures d_features;
    DMultipleFeatures d_features_noconj;

    PolynomialModel polynomial;

    bool m(const int local_id){
        return nlmtp_attrs[local_id].lm.m;
    }

    bool m_noconj(const int local_noconj_id){
        return nlmtp_attrs_noconj[local_noconj_id].lm.m;
    }

    bool is_conj(const int local_id){
        return nlmtp_attrs[local_id].lm.is_conj();
    }

    int get_noconj_id(const int local_id){
        return nlmtp_attrs[local_id].ilocal_noconj_id;
    }

    int get_conj_id(const int local_id){
        return nlmtp_attrs[local_id].ilocal_conj_id;
    }

    bool is_rep(const int local_id){
        return !is_conj(local_id);
    }

    int get_rep_id(const int local_id){
        if (is_conj(local_id))
            return get_conj_id(local_id);
        return local_id;
    }

    int get_n_features(){
        if (features.size() > 0) return features.size();
        return features_pair.size();
    }

    void clear(){
        ntp_attrs.clear();
        ntp_attrs.shrink_to_fit();
    }
};


struct Maps {
    vector2i type_pairs;           // (type1, type2) --> type_pairs
    vector2i tp_to_types;          // type_pair --> (type1, type2)
    vector2i tp_to_n;              // type_pair --> conditional n values
    vector3d tp_to_params;         // type_pair -> params

    ntpAttrArray ntp_attrs;        // Used for setting linear terms.
    MapFromVec ntp_to_iloc;        // (n, tp, type1) -> ntp_local
    MapFromVec nlmtp_to_iloc;      // (n, lm, tp, type1) -> nlmtp_local

    std::vector<MapsType> maps_type;

    int get_n_type(){ return type_pairs.size(); }
    int get_n_type_pairs(){ return tp_to_types.size(); }

    void nlmtp_vec_to_iloc(
        const int n, const vector1i& lms, const vector1i& tps,
        const int t, vector1i& local_keys)
    {
        vector1i key(4);
        key[0] = n;
        key[3] = t;
        for (size_t i = 0; i < lms.size(); ++i) {
            key[1] = lms[i];
            key[2] = tps[i];
            local_keys.emplace_back(nlmtp_to_iloc[key]);
        }
        std::sort(local_keys.begin(), local_keys.end());
    }

    void clear(){
        for (auto& mt1: maps_type) mt1.clear();
        ntp_to_iloc = {};
        nlmtp_to_iloc = {};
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
