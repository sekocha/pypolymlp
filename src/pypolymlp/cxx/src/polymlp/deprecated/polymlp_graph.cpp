/****************************************************************************

        Copyright (C) 2026 Atsuto Seko
                seko@cms.mtl.kyoto-u.ac.jp

****************************************************************************/

#include "polymlp_graph.h"

void _get_rows(const SpMat& p, int node, vector1i& rows){
    for (SpMat::InnerIterator it(p, node); it; ++it){
        if (fabs(it.value()) > 1e-13){
            rows.push_back(it.row());
        }
    }
    std::reverse(rows.begin(), rows.end());
}

void dfs_tree_stack(
    const SpMat& p,
    vector1b& visited,
    vector1i& visited_nodes,
    int initial_node = 0)
{
    vector1i stack;
    stack.push_back(initial_node);

    while (!stack.empty()) {
        int node = stack.back();
        stack.pop_back();

        if (!visited[node]) {
            visited[node] = true;
            visited_nodes.push_back(node);

            vector1i rows;
            _get_rows(p, node, rows);

            for (int row : rows) {
                if (!visited[row]) {
                    stack.push_back(row);
                }
            }
        }
    }
    std::sort(visited_nodes.begin(), visited_nodes.end());
}


void connected_components(const SpMat& p, vector2i& groups){

    if (p.rows() != p.cols()) {
        throw std::runtime_error("Matrix must be square.");
    }

    int n = p.rows();
    vector1b visited(n, false);

    int label = 0;
    for (int node = 0; node < n; ++node) {
        if (visited[node])
            continue;

        vector1i visited_nodes;
        dfs_tree_stack(p, visited, visited_nodes, node);
        groups.push_back(std::move(visited_nodes));
        ++label;
    }
}
