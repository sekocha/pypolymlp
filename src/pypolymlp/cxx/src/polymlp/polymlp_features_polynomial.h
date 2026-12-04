/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_FEATURES_POLYNOMIAL
#define __POLYMLP_FEATURES_POLYNOMIAL

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"
#include "polymlp_model_params.h"

int set_polynomial(
    Maps& maps,
    ModelParams& modelp,
    const bool include_linear_term);

#endif
