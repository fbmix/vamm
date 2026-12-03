/* Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg  */
/* and Artificial Intelligence Lab of the University of Innsbruck.         */
/* Licensed under the Academic Free License version 3.0                    */

#include <gtest/gtest.h>

#include <random>
#include <set>

#include "Diagonal.h"
#include "Variational.h"
#include "mock_model.hpp"
#include "omp_helper.h"

namespace {

void set_single_thread() {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
}

Matrix<> make_data(size_t N, size_t D, size_t seed) {
    Matrix<> X(N, D);
    std::mt19937_64 rng(seed);
    std::normal_distribution<precision_t> normal(0.0, 1.0);
    for (size_t n = 0; n < N; ++n) {
        for (size_t d = 0; d < D; ++d) {
            X(n, d) = normal(rng);
        }
    }
    return X;
}

}  // namespace

class VariationalEMTest : public ::testing::Test {
   protected:
    void SetUp() override { set_single_thread(); }
};

TEST_F(VariationalEMTest, EStepWithMockModelReturnsFiniteObjective) {
    const size_t N = 12;
    const size_t C = 4;
    const size_t D = 2;
    Variational var(N, C, 3, C, 1, 42, false);
    MockModel model(C, D);
    const Matrix<> X = make_data(N, D, 7);

    const precision_t obj = var.E_step(X, model, true, 1.0);
    EXPECT_TRUE(std::isfinite(obj));
    EXPECT_GT(var.number_ljs, 0u);

    for (size_t n = 0; n < N; ++n) {
        precision_t sum = 0;
        for (const auto& [c, p] : var.qs[n]) {
            (void)c;
            sum += p;
            EXPECT_GE(p, 0.0);
        }
        EXPECT_NEAR(sum, 1.0, 1e-10);
    }

    for (size_t c = 0; c < C; ++c) {
        EXPECT_GE(var.gc_set[c].size(), 1u);
        EXPECT_LE(var.gc_set[c].size(), var.G);
        EXPECT_NE(std::find(var.gc_set[c].begin(), var.gc_set[c].end(), c),
                  var.gc_set[c].end());
        EXPECT_EQ(std::set<size_t>(var.gc_set[c].begin(), var.gc_set[c].end()).size(),
                  var.gc_set[c].size());
    }
}

TEST_F(VariationalEMTest, EMStepWithMockModelRunsEAndM) {
    const size_t N = 10;
    const size_t C = 3;
    const size_t D = 2;
    Variational var(N, C, 2, C, 1, 11, false);
    MockModel model(C, D);
    const Matrix<> X = make_data(N, D, 3);

    const precision_t obj = var.EM_step(X, model, true, true, 1.0);
    EXPECT_TRUE(std::isfinite(obj));
}

TEST_F(VariationalEMTest, EStepWithoutVarParamUpdate) {
    const size_t N = 8;
    const size_t C = 5;
    const size_t C_prime = 2;
    const size_t G = 3;
    Variational var(N, C, C_prime, G, 1, 99, false);
    MockModel model(C, 2);
    const Matrix<> X = make_data(N, 2, 1);

    const auto qs_before = var.qs;
    const auto gc_set_before = var.gc_set;
    const precision_t obj = var.E_step(X, model, false, 1.0);
    EXPECT_TRUE(std::isfinite(obj));

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C_prime; ++c) {
            EXPECT_EQ(var.qs[n][c].first, qs_before[n][c].first);
        }
    }
    for (size_t c = 0; c < C; ++c) {
        for (size_t g = 0; g < G; ++g) {
            EXPECT_EQ(var.gc_set[c][g], gc_set_before[c][g]);
        }
    }
}

TEST_F(VariationalEMTest, EMStepWithDiagonalModel) {
    const size_t N = 15;
    const size_t C = 4;
    const size_t D = 3;
    Variational var(N, C, 2, C, 1, 21, false);
    Diagonal model(C, D, false, "diagonal", false, 1e-3);
    const Matrix<> X = make_data(N, D, 5);

    const precision_t obj = var.EM_step(X, model, true, true, 1.0);
    EXPECT_TRUE(std::isfinite(obj));
    EXPECT_EQ(model.C, C);
}

TEST_F(VariationalEMTest, SoftMStepUsesPosteriorWeights) {
    const size_t N = 6;
    const size_t C = 3;
    Variational var(N, C, 2, 2, 1, 5, false, false);
    MockModel model(C, 2);
    Matrix<> X = Matrix<>::Zero(N, 2);

    for (size_t n = 0; n < N; ++n) {
        var.qs[n] = {{0, 0.25}, {1, 0.75}};
    }

    var.M_step(X, model);

    EXPECT_NEAR(model.P[0], 0.25, 1e-12);
    EXPECT_NEAR(model.P[1], 0.75, 1e-12);
    EXPECT_NEAR(model.P[2], 0.0, 1e-12);
    EXPECT_EQ(model.C_active, 2u);
}

TEST_F(VariationalEMTest, HardMStepUsesMaximumPosteriorComponent) {
    const size_t N = 6;
    const size_t C = 3;
    Variational var(N, C, 2, 2, 1, 5, false, true);
    MockModel model(C, 2);
    Matrix<> X = Matrix<>::Zero(N, 2);

    for (size_t n = 0; n < N; ++n) {
        var.qs[n] = {{0, 0.25}, {1, 0.75}};
    }

    var.get_partition_hard();
    var.M_step(X, model);

    EXPECT_NEAR(model.P[0], 0.0, 1e-12);
    EXPECT_NEAR(model.P[1], 1.0, 1e-12);
    EXPECT_NEAR(model.P[2], 0.0, 1e-12);
    EXPECT_EQ(model.C_active, 1u);
}

TEST_F(VariationalEMTest, GetPartitionHardAssignsSingleComponent) {
    const size_t N = 5;
    const size_t C = 4;
    Variational var(N, C, 2, C, 1, 0, false);
    var.qs[0] = {{0, 0.1}, {2, 0.9}, {3, 0.2}};

    var.get_partition_hard();

    std::vector<size_t> assignment_count(N, 0);
    for (const auto& thread_part : var.partition) {
        for (const auto& component_part : thread_part) {
            for (const auto& [n, value] : component_part) {
                (void)value;
                ++assignment_count[n];
            }
        }
    }
    for (size_t n = 0; n < N; ++n) {
        EXPECT_EQ(assignment_count[n], 1u);
    }
}

TEST_F(VariationalEMTest, RelocatesDiscardedComponentsAndRestoresActiveCount) {
    const size_t C = 4;
    Variational var(10, C, 2, 3, 1, 0, true);
    MockModel model(C, 2);
    model.Mask[1] = false;
    model.C_active -= 1;
    model.P[1] = 0.0;
    model.P_log[1] = -std::numeric_limits<precision_t>::infinity();

    var.relocate_discarded_components(model);

    EXPECT_EQ(var.C_relocate, 1u);
    EXPECT_EQ(model.C_active, C);
    EXPECT_TRUE(model.Mask.all());
    EXPECT_NEAR(model.P.sum(), 1.0, 1e-12);
    EXPECT_EQ(var.relocate_from, (std::vector<size_t>{1}));
    EXPECT_EQ(var.relocate_to.size(), 1u);
    EXPECT_NE(var.relocate_to[0], 1u);
    EXPECT_NE(std::find(var.gc_set[var.relocate_to[0]].begin(),
                        var.gc_set[var.relocate_to[0]].end(), 1),
              var.gc_set[var.relocate_to[0]].end());
}
