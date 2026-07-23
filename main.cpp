#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

enum class ExperimentRegime {
    ordinary,
    synthetic_window,
};

struct RunConfiguration {
    ExperimentRegime regime;
    int number_of_paths;
};

// Change this block to select a run.
// Ordinary smoke test:
//     {ExperimentRegime::ordinary, 10}
// Ordinary paper run:
//     {ExperimentRegime::ordinary, 10'000}
// Synthetic smoke test:
//     {ExperimentRegime::synthetic_window, 10}
// Synthetic paper run:
//     {ExperimentRegime::synthetic_window, 10'000}
constexpr RunConfiguration k_run_configuration{
    ExperimentRegime::ordinary,
    10,
};

constexpr double k_horizon = 1.0;
constexpr double k_initial_value = 0.0;
constexpr int k_fine_expected_jumps = 64000;
constexpr int k_coarse_expected_jumps = 4000;
constexpr int k_random_seed = 2026;
constexpr double k_normal_quantile_975 = 1.95996;

constexpr std::array<double, 3> k_sigma_values = {0.0, 0.25, 0.4999};
constexpr std::array<double, 11> k_alpha_values = {
    0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 1.5, 1.6, 1.7, 1.8, 1.9
};

constexpr double k_synthetic_sigma = 0.6;
constexpr double k_synthetic_window_multiplier = 10.0;
constexpr std::array<double, 16> k_synthetic_alpha_values = {
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
    0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6
};

double stable_tail_constant(double alpha) {
    if (!(alpha > 0.0 && alpha < 2.0)) {
        throw std::invalid_argument("alpha must be in (0, 2)");
    }

    constexpr double pi = 3.141592653589793238462643383279502884;
    const double value =
            std::tgamma(alpha) * std::sin(pi * alpha / 2.0) / pi;
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::runtime_error("Failed to compute the stable tail constant");
    }
    return value;
}

enum class JumpSign {
    negative = -1,
    positive = 1,
};

struct SimulationConfig {
    double horizon;
    double initial_value;
    double alpha;
    double sigma;
    int random_seed;
    ExperimentRegime regime;
    double window_multiplier;

    SimulationConfig(double horizon_value, double initial_value_value,
                     double alpha_value, double sigma_value, int seed,
                     ExperimentRegime regime_value,
                     double window_multiplier_value)
            : horizon(horizon_value), initial_value(initial_value_value),
              alpha(alpha_value), sigma(sigma_value), random_seed(seed),
              regime(regime_value),
              window_multiplier(window_multiplier_value) {
        if (!(horizon > 0.0)) {
            throw std::invalid_argument("horizon must be positive");
        }
        if (!(alpha > 0.0 && alpha < 2.0)) {
            throw std::invalid_argument("alpha must be in (0, 2)");
        }
        if (regime == ExperimentRegime::ordinary) {
            if (!(sigma >= 0.0 && sigma < 0.5)) {
                throw std::invalid_argument("sigma must be in [0, 0.5)");
            }
        } else if (regime == ExperimentRegime::synthetic_window) {
            if (!(sigma > 0.0) || !std::isfinite(sigma)) {
                throw std::invalid_argument(
                        "synthetic sigma must be positive and finite");
            }
            if (!(window_multiplier > 1.0) ||
                !std::isfinite(window_multiplier)) {
                throw std::invalid_argument(
                        "synthetic window multiplier must be finite and "
                        "greater than one");
            }
            if (!(alpha * sigma < 1.0)) {
                throw std::invalid_argument(
                        "synthetic configuration requires alpha * sigma < 1");
            }
        } else {
            throw std::invalid_argument("Unsupported experiment regime");
        }
    }

    virtual ~SimulationConfig() = default;
};

struct DCSimulationConfig : public SimulationConfig {
    double h;
    double epsilon;

    DCSimulationConfig(double horizon_value, double initial_value_value,
                       double alpha_value, double sigma_value, int seed,
                       ExperimentRegime regime_value,
                       double window_multiplier_value,
                       double h_value,
                       double epsilon_value)
            : SimulationConfig(horizon_value, initial_value_value, alpha_value,
                               sigma_value, seed, regime_value,
                               window_multiplier_value),
              h(h_value), epsilon(epsilon_value) {
        if (!(h > 0.0) || !std::isfinite(h)) {
            throw std::invalid_argument("DC h must be positive and finite");
        }
        if (!(epsilon > 0.0 && epsilon < 1.0)) {
            throw std::invalid_argument("DC epsilon must be in (0, 1)");
        }
    }
};

struct ARSimulationConfig : public SimulationConfig {
    double cutoff;

    ARSimulationConfig(double horizon_value, double initial_value_value,
                       double alpha_value, double sigma_value, int seed,
                       ExperimentRegime regime_value,
                       double window_multiplier_value,
                       double cutoff_value)
            : SimulationConfig(horizon_value, initial_value_value, alpha_value,
                               sigma_value, seed, regime_value,
                               window_multiplier_value),
              cutoff(cutoff_value) {
        if (!(cutoff > 0.0) || !std::isfinite(cutoff)) {
            throw std::invalid_argument(
                    "AR cutoff must be positive and finite");
        }
    }
};

struct Path {
    std::vector<double> times;
    std::vector<double> values;
};

struct CoupledPaths {
    Path fine;
    Path coarse;
};

struct JumpSequence {
    std::vector<double> times;
    std::vector<double> sizes;
};

double jump_coefficient(const SimulationConfig &config, double time,
                        double state, double jump) {
    if (config.regime == ExperimentRegime::ordinary) {
        if (std::abs(jump) >= 1.0) {
            return 0.0;
        }
        return jump * std::cos(state) * std::pow(time, -config.sigma);
    }

    if (!(time > 0.0) || !std::isfinite(time)) {
        throw std::invalid_argument(
                "synthetic coefficient requires a positive finite jump time");
    }

    const double lower = std::pow(time, 1.0 / config.alpha);
    const double upper = config.window_multiplier * lower;
    if (!(lower >= 0.0) || !std::isfinite(lower) ||
        !(upper >= lower) || !std::isfinite(upper)) {
        throw std::invalid_argument(
                "synthetic coefficient requires finite ordered window "
                "endpoints");
    }

    const double magnitude = std::abs(jump);
    if (magnitude < lower || magnitude > upper) {
        return 0.0;
    }

    return jump * std::cos(state) * std::pow(time, -config.sigma);
}

class BaseProcess {
protected:
    std::shared_ptr<SimulationConfig> config;
    std::mt19937 random_engine;

public:
    explicit BaseProcess(std::shared_ptr<SimulationConfig> process_config)
            : config(std::move(process_config)),
              random_engine(config->random_seed) {}

    virtual ~BaseProcess() = default;

    virtual double inverse_integrated_intensity(double value) const = 0;
    virtual double inverse_mark_cdf(double probability, double time) const = 0;

    std::vector<double> sample_jump_times() {
        std::vector<double> times;
        std::exponential_distribution<double> exponential(1.0);
        double arrival = exponential(random_engine);

        while (true) {
            const double time = inverse_integrated_intensity(arrival);
            if (!(time < config->horizon)) {
                break;
            }
            times.push_back(time);
            arrival += exponential(random_engine);
        }
        return times;
    }

    double sample_jump_size(double time, JumpSign sign) {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double magnitude = inverse_mark_cdf(uniform(random_engine), time);
        return static_cast<double>(sign) * magnitude;
    }
};

class ARProcess : public BaseProcess {
private:
    std::shared_ptr<ARSimulationConfig> ar_config;
    double tail_constant;

public:
    explicit ARProcess(std::shared_ptr<ARSimulationConfig> process_config)
            : BaseProcess(process_config), ar_config(std::move(process_config)),
              tail_constant(stable_tail_constant(ar_config->alpha)) {}

    double inverse_integrated_intensity(double value) const override {
        return value * std::pow(ar_config->cutoff, ar_config->alpha) /
               tail_constant;
    }

    double inverse_mark_cdf(double probability, double) const override {
        return ar_config->cutoff *
               std::pow(1.0 / (1.0 - probability),
                        1.0 / ar_config->alpha);
    }
};

class DCProcess : public BaseProcess {
private:
    std::shared_ptr<DCSimulationConfig> dc_config;
    double tail_constant;

public:
    explicit DCProcess(std::shared_ptr<DCSimulationConfig> process_config)
            : BaseProcess(process_config), dc_config(std::move(process_config)),
              tail_constant(stable_tail_constant(dc_config->alpha)) {}

    double inverse_integrated_intensity(double value) const override {
        return std::pow(
                value * (1.0 - dc_config->epsilon) *
                        std::pow(dc_config->h, dc_config->epsilon),
                1.0 / (1.0 - dc_config->epsilon));
    }

    double inverse_mark_cdf(double probability, double time) const override {
        const double scaled_time =
                std::pow(time * dc_config->h, dc_config->epsilon) /
                (1.0 - probability);
        return std::pow(tail_constant * scaled_time,
                        1.0 / dc_config->alpha);
    }
};

std::unique_ptr<BaseProcess> create_process(
        const std::shared_ptr<SimulationConfig> &config) {
    if (auto dc = std::dynamic_pointer_cast<DCSimulationConfig>(config)) {
        return std::make_unique<DCProcess>(dc);
    }
    if (auto ar = std::dynamic_pointer_cast<ARSimulationConfig>(config)) {
        return std::make_unique<ARProcess>(ar);
    }
    throw std::invalid_argument("Unsupported simulation configuration");
}

class CoupledSimulator {
private:
    std::shared_ptr<SimulationConfig> fine_config;
    std::shared_ptr<SimulationConfig> coarse_config;
    std::unique_ptr<BaseProcess> fine_process;
    std::function<double(double)> coarse_threshold;

    static void validate_coupling(
            const std::shared_ptr<SimulationConfig> &fine,
            const std::shared_ptr<SimulationConfig> &coarse) {
        if (fine->horizon != coarse->horizon ||
            fine->initial_value != coarse->initial_value ||
            fine->alpha != coarse->alpha || fine->sigma != coarse->sigma ||
            fine->regime != coarse->regime ||
            fine->window_multiplier != coarse->window_multiplier) {
            throw std::invalid_argument(
                    "Fine and coarse configurations must describe the same SDE");
        }

        auto fine_ar = std::dynamic_pointer_cast<ARSimulationConfig>(fine);
        auto coarse_ar = std::dynamic_pointer_cast<ARSimulationConfig>(coarse);
        if (fine_ar || coarse_ar) {
            if (!(fine_ar && coarse_ar &&
                  fine_ar->cutoff <= coarse_ar->cutoff)) {
                throw std::invalid_argument(
                        "AR coupling requires fine cutoff <= coarse cutoff");
            }
            return;
        }

        auto fine_dc = std::dynamic_pointer_cast<DCSimulationConfig>(fine);
        auto coarse_dc = std::dynamic_pointer_cast<DCSimulationConfig>(coarse);
        if (!(fine_dc && coarse_dc &&
              fine_dc->epsilon == coarse_dc->epsilon &&
              fine_dc->h <= coarse_dc->h)) {
            throw std::invalid_argument(
                    "DC coupling requires common epsilon and fine h <= coarse h");
        }
    }

    static std::function<double(double)> make_threshold(
            const std::shared_ptr<SimulationConfig> &config) {
        if (auto dc = std::dynamic_pointer_cast<DCSimulationConfig>(config)) {
            const double h = dc->h;
            const double epsilon = dc->epsilon;
            const double alpha = dc->alpha;
            const double tail_constant = stable_tail_constant(alpha);
            return [h, epsilon, alpha, tail_constant](double time) {
                return std::pow(
                        tail_constant * std::pow(time * h, epsilon),
                        1.0 / alpha);
            };
        }
        if (auto ar = std::dynamic_pointer_cast<ARSimulationConfig>(config)) {
            const double cutoff = ar->cutoff;
            return [cutoff](double) { return cutoff; };
        }
        throw std::invalid_argument("Unsupported simulation configuration");
    }

    static JumpSequence sample_jumps(BaseProcess &process) {
        auto sample_one_sign = [&process](JumpSign sign) {
            std::vector<double> times = process.sample_jump_times();
            std::vector<double> sizes;
            sizes.reserve(times.size());
            for (double time : times) {
                sizes.push_back(process.sample_jump_size(time, sign));
            }
            return JumpSequence{std::move(times), std::move(sizes)};
        };

        const auto positive = sample_one_sign(JumpSign::positive);
        const auto negative = sample_one_sign(JumpSign::negative);

        JumpSequence jumps;
        const std::size_t jump_count =
                positive.times.size() + negative.times.size();
        jumps.times.reserve(jump_count);
        jumps.sizes.reserve(jump_count);

        std::size_t positive_index = 0;
        std::size_t negative_index = 0;
        while (positive_index < positive.times.size() ||
               negative_index < negative.times.size()) {
            const bool take_positive =
                    negative_index == negative.times.size() ||
                    (positive_index < positive.times.size() &&
                     positive.times[positive_index] <=
                             negative.times[negative_index]);
            const JumpSequence &source = take_positive ? positive : negative;
            std::size_t &source_index =
                    take_positive ? positive_index : negative_index;

            jumps.times.push_back(source.times[source_index]);
            jumps.sizes.push_back(source.sizes[source_index]);
            ++source_index;
        }
        return jumps;
    }

    static Path build_path(const SimulationConfig &config,
                           const std::vector<double> &jump_times,
                           const std::vector<double> &jump_sizes) {
        if (jump_times.size() != jump_sizes.size()) {
            throw std::invalid_argument(
                    "Jump-time and jump-size vectors must have equal length");
        }

        Path path;
        path.times.reserve(jump_times.size() + 2);
        path.values.reserve(jump_times.size() + 2);
        path.times.push_back(0.0);
        path.values.push_back(config.initial_value);

        double state = config.initial_value;
        for (std::size_t i = 0; i < jump_times.size(); ++i) {
            state += jump_coefficient(config, jump_times[i], state,
                                      jump_sizes[i]);
            path.times.push_back(jump_times[i]);
            path.values.push_back(state);
        }

        path.times.push_back(config.horizon);
        path.values.push_back(state);
        return path;
    }

public:
    CoupledSimulator(std::shared_ptr<SimulationConfig> fine,
                     std::shared_ptr<SimulationConfig> coarse)
            : fine_config(std::move(fine)), coarse_config(std::move(coarse)) {
        validate_coupling(fine_config, coarse_config);
        fine_process = create_process(fine_config);
        coarse_threshold = make_threshold(coarse_config);
    }

    CoupledPaths simulate() {
        auto fine_jumps = sample_jumps(*fine_process);
        const auto &fine_times = fine_jumps.times;
        const auto &fine_sizes = fine_jumps.sizes;

        std::vector<double> coarse_times;
        std::vector<double> coarse_sizes;
        coarse_times.reserve(fine_times.size());
        coarse_sizes.reserve(fine_sizes.size());
        for (std::size_t i = 0; i < fine_times.size(); ++i) {
            if (std::abs(fine_sizes[i]) >= coarse_threshold(fine_times[i])) {
                coarse_times.push_back(fine_times[i]);
                coarse_sizes.push_back(fine_sizes[i]);
            }
        }

        return {build_path(*fine_config, fine_times, fine_sizes),
                build_path(*coarse_config, coarse_times, coarse_sizes)};
    }
};

struct EstimationResult {
    double discrepancy;
    double ci_lower;
    double ci_upper;
};

class ErrorEstimator {
private:
    std::shared_ptr<SimulationConfig> fine_config;
    std::shared_ptr<SimulationConfig> coarse_config;
    int number_of_paths;

    static double supremum_difference(const Path &fine, const Path &coarse) {
        double maximum = 0.0;
        for (std::size_t i = 0; i < fine.times.size(); ++i) {
            const auto upper =
                    std::upper_bound(coarse.times.begin(), coarse.times.end(),
                                     fine.times[i]);
            const std::size_t coarse_index = static_cast<std::size_t>(
                    std::distance(coarse.times.begin(), upper) - 1);
            maximum = std::max(
                    maximum,
                    std::abs(fine.values[i] - coarse.values[coarse_index]));
        }
        return maximum;
    }

public:
    ErrorEstimator(std::shared_ptr<SimulationConfig> fine,
                   std::shared_ptr<SimulationConfig> coarse,
                   int path_count)
            : fine_config(std::move(fine)), coarse_config(std::move(coarse)),
              number_of_paths(path_count) {
        if (number_of_paths < 2) {
            throw std::invalid_argument("At least two paths are required");
        }
    }

    EstimationResult estimate() const {
        CoupledSimulator simulator(fine_config, coarse_config);
        std::vector<double> discrepancies(number_of_paths);

        for (double &discrepancy : discrepancies) {
            CoupledPaths paths = simulator.simulate();
            discrepancy = supremum_difference(paths.fine, paths.coarse);
            if (!std::isfinite(discrepancy)) {
                throw std::runtime_error(
                        "Encountered a non-finite pathwise discrepancy");
            }
        }

        const double mean =
                std::accumulate(discrepancies.begin(), discrepancies.end(), 0.0) /
                static_cast<double>(number_of_paths);

        double centered_square_sum = 0.0;
        for (double discrepancy : discrepancies) {
            const double centered = discrepancy - mean;
            centered_square_sum += centered * centered;
        }
        const double variance =
                centered_square_sum / static_cast<double>(number_of_paths - 1);

        if (!(mean > 0.0) || !std::isfinite(mean) ||
            !(variance >= 0.0) || !std::isfinite(variance)) {
            throw std::runtime_error(
                    "The square-root interval requires a positive finite mean "
                    "and a finite sample variance");
        }

        // With Y equal to the pathwise supremum discrepancy, apply the delta
        // method to rho_hat = sqrt(mean(Y)) and square the interval endpoints.
        const double root_estimate = std::sqrt(mean);
        const double root_standard_error =
                std::sqrt(variance / number_of_paths) /
                (2.0 * root_estimate);
        const double root_half_width =
                k_normal_quantile_975 * root_standard_error;
        const double root_lower =
                std::max(0.0, root_estimate - root_half_width);
        const double root_upper = root_estimate + root_half_width;

        return {root_estimate * root_estimate,
                root_lower * root_lower,
                root_upper * root_upper};
    }
};

double ar_cutoff(int expected_jumps, double alpha, double tail_constant) {
    if (expected_jumps <= 0) {
        throw std::invalid_argument("Expected jump count must be positive");
    }
    return std::pow(
            2.0 * tail_constant * k_horizon / expected_jumps,
            1.0 / alpha);
}

double dc_epsilon(double alpha, double sigma) {
    const double epsilon = (sigma == 0.0) ? 0.1 : alpha * sigma;
    if (!(epsilon > 0.0 && epsilon < 1.0)) {
        throw std::invalid_argument("DC epsilon must be in (0, 1)");
    }
    return epsilon;
}

double dc_h(int expected_jumps, double epsilon) {
    if (expected_jumps <= 0) {
        throw std::invalid_argument("Expected jump count must be positive");
    }
    return std::pow(
            2.0 * std::pow(k_horizon, 1.0 - epsilon) /
                    (expected_jumps * (1.0 - epsilon)),
            1.0 / epsilon);
}

std::shared_ptr<ARSimulationConfig> make_ar_config(
        double alpha, double sigma, int expected_jumps,
        ExperimentRegime regime, double window_multiplier) {
    const double cutoff = ar_cutoff(
            expected_jumps, alpha, stable_tail_constant(alpha));
    return std::make_shared<ARSimulationConfig>(
            k_horizon, k_initial_value, alpha, sigma, k_random_seed, regime,
            window_multiplier, cutoff);
}

std::shared_ptr<DCSimulationConfig> make_dc_config(
        double alpha, double sigma, int expected_jumps,
        ExperimentRegime regime, double window_multiplier) {
    const double epsilon = dc_epsilon(alpha, sigma);
    return std::make_shared<DCSimulationConfig>(
            k_horizon, k_initial_value, alpha, sigma, k_random_seed,
            regime, window_multiplier, dc_h(expected_jumps, epsilon),
            epsilon);
}

void print_header() {
    std::cout << std::left << std::setw(10) << "sigma"
              << std::setw(8) << "method" << std::setw(10) << "alpha"
              << std::setw(12) << "n_paths"
              << std::setw(24) << "L1 Error"
              << std::setw(24) << "95% CI (lower)"
              << std::setw(24) << "95% CI (upper)" << '\n';
}

void print_result(double sigma, double alpha, std::string_view method,
                  int number_of_paths, const EstimationResult &result) {
    const std::ios_base::fmtflags original_flags = std::cout.flags();
    const std::streamsize original_precision = std::cout.precision();

    std::cout << std::left << std::fixed << std::setprecision(4)
              << std::setw(10) << sigma << std::setw(8) << method
              << std::setprecision(2) << std::setw(10) << alpha
              << std::setw(12) << number_of_paths << std::scientific
              << std::setprecision(16) << std::setw(24) << result.discrepancy
              << std::setw(24) << result.ci_lower << std::setw(24)
              << result.ci_upper << '\n';

    std::cout.flags(original_flags);
    std::cout.precision(original_precision);
}

void run_experiment(double sigma, double alpha, ExperimentRegime regime,
                    double window_multiplier, int number_of_paths) {
    const auto fine_ar = make_ar_config(
            alpha, sigma, k_fine_expected_jumps, regime, window_multiplier);
    const auto coarse_ar = make_ar_config(
            alpha, sigma, k_coarse_expected_jumps, regime, window_multiplier);
    const EstimationResult ar_result =
            ErrorEstimator(fine_ar, coarse_ar, number_of_paths).estimate();
    print_result(sigma, alpha, "AR", number_of_paths, ar_result);

    const auto fine_dc = make_dc_config(
            alpha, sigma, k_fine_expected_jumps, regime, window_multiplier);
    const auto coarse_dc = make_dc_config(
            alpha, sigma, k_coarse_expected_jumps, regime, window_multiplier);
    const EstimationResult dc_result =
            ErrorEstimator(fine_dc, coarse_dc, number_of_paths).estimate();
    print_result(sigma, alpha, "DC", number_of_paths, dc_result);
}

}  // namespace

int main() {
    try {
        print_header();
        if (k_run_configuration.regime == ExperimentRegime::ordinary) {
            for (double sigma : k_sigma_values) {
                for (double alpha : k_alpha_values) {
                    run_experiment(
                            sigma, alpha, ExperimentRegime::ordinary, 0.0,
                            k_run_configuration.number_of_paths);
                }
            }
        } else if (k_run_configuration.regime ==
                   ExperimentRegime::synthetic_window) {
            for (double alpha : k_synthetic_alpha_values) {
                run_experiment(
                        k_synthetic_sigma, alpha,
                        ExperimentRegime::synthetic_window,
                        k_synthetic_window_multiplier,
                        k_run_configuration.number_of_paths);
            }
        } else {
            throw std::invalid_argument("Unsupported experiment regime");
        }
    } catch (const std::exception &error) {
        std::cerr << "Simulation failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
