/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

*****************************************************************************/

#ifndef __POLYMLP_POTENTIAL_UTILS
#define __POLYMLP_POTENTIAL_UTILS

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"


int set_force_terms_(
    std::vector<std::vector<std::vector<Term1>>>& force_terms1,
    std::vector<std::vector<std::vector<Term2>>>& force_terms2,
    std::vector<std::vector<std::vector<Term3>>>& force_terms3,
    Maps& maps,
    const int n_type,
    const vector1d& pot);

void compute_polynomial_sum(
    const std::vector<Term1>& t1,
    const std::vector<Term2>& t2,
    const std::vector<Term3>& t3,
    const vector1d& features,
    double& sum_e,
    double& sum_f);

int convert_unit_(
    std::vector<std::vector<std::vector<Term1>>>& force_terms1,
    std::vector<std::vector<std::vector<Term2>>>& force_terms2,
    std::vector<std::vector<std::vector<Term3>>>& force_terms3,
    const double energy_conv
);

#endif
