/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#ifndef __POLYMLP_GRAPH
#define __POLYMLP_GRAPH

#include "polymlp_mlpcpp.h"
#include "polymlp_structs.h"

#include <Eigen/Sparse>
#include <Eigen/Dense>

using SpMat = Eigen::SparseMatrix<double>;


//#include <stack>
//#include <cmath>
//#include <stdexcept>

void _get_rows(const SpMat& p, int node, vector1i& rows);

void dfs_tree_stack(
    const SpMat& p,
    vector1b& visited,
    vector1i& visited_nodes,
    int initial_node);

void connected_components(const SpMat & p, vector2i& groups);


#endif
