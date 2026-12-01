/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

#include "polymlp_potential_pair.h"

PotentialPair::PotentialPair(){}

PotentialPair::PotentialPair(const feature_params& fp, const vector1d& pot){

    f_obj = FeaturesPair(fp);
    n_type = fp.n_type;

    set_force_terms(pot);
}

PotentialPair::~PotentialPair(){}

int PotentialPair::set_force_terms(const vector1d& pot){

    auto& maps = f_obj.get_maps();
    set_force_terms_(force_terms1, force_terms2, force_terms3, maps, n_type, pot);
    return 0;
}

void PotentialPair::compute_sum(
    const vector1d& antp,
    const int type1,
    vector1d& prod_sum_e,
    vector1d& prod_sum_f
){
    const auto& features = antp;
    //vector1d features;
    //f_obj.compute_features(antp, type1, features);

    // ntp_size = n_features
    int ntp_size = force_terms1[type1].size();
    prod_sum_e.resize(ntp_size);
    prod_sum_f.resize(ntp_size);

    const auto& fterms1 = force_terms1[type1];
    const auto& fterms2 = force_terms2[type1];
    const auto& fterms3 = force_terms3[type1];
    for (size_t i = 0; i < ntp_size; ++i) {
        const auto& t1 = fterms1[i];
        const auto& t2 = fterms2[i];
        const auto& t3 = fterms3[i];
        double sum_e, sum_f;
        compute_polynomial_sum(t1, t2, t3, features, sum_e, sum_f);
        prod_sum_e[i] = 0.5 * sum_e;
        prod_sum_f[i] = 0.5 * sum_f;
    }
}

int PotentialPair::convert_unit(const double energy_conv){
    convert_unit_(force_terms1, force_terms2, force_terms3, energy_conv);
    return 0;
}

Maps& PotentialPair::get_maps() { return f_obj.get_maps(); }
