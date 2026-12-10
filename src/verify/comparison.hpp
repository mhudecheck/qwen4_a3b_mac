#pragma once
#include "qwen4/engine.hpp"
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <source_location>
namespace qwen4::verify_detail {
struct Comparison {
    VerifyCase &result;
    const VerifyOptions &options;

    const bool metrics = std::getenv("QWEN4_VERIFY_METRICS") != nullptr;
    float max_bound_ratio{}, max_near_zero_abs{};

    template <class T>
    void compare(std::span<const float> expected, const T *actual, float factor = 1,
                 std::source_location site = std::source_location::current()) {
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const auto got = static_cast<float>(actual[i]);
            if (!std::isfinite(got) || !std::isfinite(expected[i])) {
                result.status = VerifyStatus::failed;
                result.max_abs_error = result.max_rel_error = std::numeric_limits<float>::infinity();
                max_bound_ratio = std::numeric_limits<float>::infinity();
                if (result.detail.empty())
                    result.detail = "non-finite at element " + std::to_string(i);
                continue;
            }
            const auto error = std::abs(got - expected[i]);
            const auto scale = std::max(std::abs(expected[i]), 1e-6f);
            result.max_abs_error = std::max(result.max_abs_error, error);
            result.max_rel_error = std::max(result.max_rel_error, error / scale);
            const float bound = factor * (options.abs_tolerance + options.rel_tolerance * std::abs(expected[i]));
            if (metrics) {
                if (bound > 0)
                    max_bound_ratio = std::max(max_bound_ratio, error / bound);
                else if (error > 0)
                    max_bound_ratio = std::numeric_limits<float>::infinity();
                if (std::abs(expected[i]) <= options.abs_tolerance)
                    max_near_zero_abs = std::max(max_near_zero_abs, error);
            }
            if (error > bound) {
                result.status = VerifyStatus::failed;
                if (result.detail.empty())
                    result.detail = "element " + std::to_string(i) + " expected=" + std::to_string(expected[i]) +
                                    " actual=" + std::to_string(got) + " at " + site.file_name() + ":" +
                                    std::to_string(site.line());
            }
        }
    }
    void require(bool condition, std::string message) {
        if (!condition) {
            result.status = VerifyStatus::failed;
            if (result.detail.empty())
                result.detail = std::move(message);
        }
    }
};

struct VerifyRun {
    VerifyReport report;
    const VerifyOptions &options;
    template <class F> void test(std::string_view name, F function) {
        VerifyCase result{std::string(name), VerifyStatus::passed, 0, 0, {}};
        Comparison cmp{result, options};
        try {
            function(cmp);
        } catch (const std::exception &e) {
            result.status = VerifyStatus::failed;
            result.detail = e.what();
        }
        if (cmp.metrics)
            std::cerr << "seed=" << options.seed << " case=" << name << " max_bound_ratio=" << cmp.max_bound_ratio
                      << " near_zero_abs=" << cmp.max_near_zero_abs << '\n';
        report.cases.push_back(std::move(result));
    }
    void skip(std::string_view name, std::string detail) {
        report.cases.push_back({std::string(name), VerifyStatus::skipped, 0, 0, std::move(detail)});
    }
};

} // namespace qwen4::verify_detail
