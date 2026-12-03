#include "exp_tracking.h"
#include "idbd.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <sched.h>
#include <sys/resource.h>

constexpr unsigned kSeed = 1992;

const Setting* Select(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == kPaper.name)
    {
        return &kPaper;
    }
    if (argc == 2 && std::string(argv[1]) == kScaled.name)
    {
        return &kScaled;
    }
    std::cerr << "usage: exp_tracking paper|scaled\n";
    return nullptr;
}

std::vector<float> MakeAlphas(const Setting& setting)
{
    std::vector<float> alphas;
    for (int i = 1; i <= 16; i++)
    {
        alphas.push_back(setting.alpha_paper * static_cast<float>(i));
    }
    return alphas;
}

std::vector<float> MakeThetas(const Setting& setting)
{
    std::vector<float> thetas;
    for (int i = 1; i <= 20; i++)
    {
        thetas.push_back(setting.theta_base * static_cast<float>(i));
    }
    return thetas;
}

void GenerateRun(const Setting& setting, std::vector<float>& inputs, std::vector<float>& targets)
{
    const int steps = setting.burn_in + setting.measure;
    inputs.assign(static_cast<size_t>(steps) * setting.inputs, 0.0f);
    targets.assign(steps, 0.0f);

    std::mt19937 rng(kSeed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int relevant = setting.relevant;
    std::uniform_int_distribution<int> which_relevant(0, relevant - 1);
    std::vector<float> signs(static_cast<size_t>(relevant), 1.0f);

    for (int t = 0; t < steps; t++)
    {
        if (t > 0 && t % 20 == 0)
        {
            signs[which_relevant(rng)] *= -1.0f;
        }

        float target = 0.0f;
        float* x = &inputs[static_cast<size_t>(t) * setting.inputs];
        for (int i = 0; i < setting.inputs; i++)
        {
            x[i] = normal(rng);
            if (i < relevant)
            {
                target += signs[i] * x[i];
            }
        }
        targets[t] = target;
    }
}

Result Summarize(const std::vector<double>& squared_errors)
{
    double sum = 0.0;
    double sum_sq = 0.0;
    for (double error : squared_errors)
    {
        sum += error;
        sum_sq += error * error;
    }
    double mean = sum / static_cast<double>(squared_errors.size());
    double second = sum_sq / static_cast<double>(squared_errors.size());
    double variance = second - mean * mean;
    if (variance < 0.0)
    {
        variance = 0.0;
    }
    Result result;
    result.mse = mean;
    result.se = std::sqrt(variance / static_cast<double>(squared_errors.size()));
    return result;
}

Result RunLMS(const Setting& setting, float alpha, const std::vector<float>& inputs, const std::vector<float>& targets)
{
    const int steps = setting.burn_in + setting.measure;
    std::vector<float> weights(setting.inputs, 0.0f);
    std::vector<double> squared_errors;
    squared_errors.reserve(setting.measure);

    for (int t = 0; t < steps; t++)
    {
        const float* x = &inputs[static_cast<size_t>(t) * setting.inputs];
        float prediction = 0.0f;
        for (int i = 0; i < setting.inputs; i++)
        {
            prediction += weights[i] * x[i];
        }
        float delta = targets[t] - prediction;
        if (t >= setting.burn_in)
        {
            squared_errors.push_back(static_cast<double>(delta) * static_cast<double>(delta));
        }
        for (int i = 0; i < setting.inputs; i++)
        {
            weights[i] += alpha * delta * x[i];
        }
    }
    return Summarize(squared_errors);
}

Result RunIDBD(const Setting& setting, float theta, const std::vector<float>& inputs, const std::vector<float>& targets)
{
    const int steps = setting.burn_in + setting.measure;
    IDBD idbd(setting.inputs, setting.alpha_init, theta);
    std::vector<float> features(setting.inputs, 0.0f);
    std::vector<double> squared_errors;
    squared_errors.reserve(setting.measure);

    for (int t = 0; t < steps; t++)
    {
        const float* x = &inputs[static_cast<size_t>(t) * setting.inputs];
        for (int i = 0; i < setting.inputs; i++)
        {
            features[i] = x[i];
        }
        float prediction = idbd.Step(features, targets[t]);
        if (t >= setting.burn_in)
        {
            double delta = static_cast<double>(targets[t]) - static_cast<double>(prediction);
            squared_errors.push_back(delta * delta);
        }
    }
    return Summarize(squared_errors);
}

void WriteRow(std::ofstream& out, const std::string& name, float parameter, const Result& result)
{
    out << name << "," << parameter << "," << result.mse << "," << result.se << "\n";
    std::cout << name << " " << parameter << "  mse " << result.mse << "  se " << result.se << "\n";
}

int main(int argc, char** argv)
{
    const Setting* setting = Select(argc, argv);
    if (setting == nullptr)
    {
        return 1;
    }

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
    {
        return 1;
    }

    std::vector<float> inputs;
    std::vector<float> targets;
    GenerateRun(*setting, inputs, targets);

    const std::string source = __FILE__;
    const std::string directory = source.substr(0, source.find_last_of('/'));
    const std::string results_path = directory + "/results_" + setting->name + ".csv";
    std::ofstream out(results_path);
    if (!out)
    {
        std::cerr << "Could not write " << results_path << "\n";
        return 1;
    }
    out << "algorithm,parameter,mse,se\n";

    rusage usage{};
    auto tic = std::chrono::steady_clock::now();
    for (float alpha : MakeAlphas(*setting))
    {
        WriteRow(out, "LMS", alpha, RunLMS(*setting, alpha, inputs, targets));
    }
    double lms_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    getrusage(RUSAGE_SELF, &usage);
    long lms_memory_kb = usage.ru_maxrss;

    tic = std::chrono::steady_clock::now();
    for (float theta : MakeThetas(*setting))
    {
        WriteRow(out, "IDBD", theta, RunIDBD(*setting, theta, inputs, targets));
    }
    double idbd_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    getrusage(RUSAGE_SELF, &usage);
    long idbd_memory_kb = usage.ru_maxrss;

    std::ofstream log(directory + "/resources_" + setting->name + ".log");
    log << "vcpu 1\n"
        << "lms_seconds " << lms_seconds << "\n"
        << "lms_memory_kb " << lms_memory_kb << "\n"
        << "idbd_seconds " << idbd_seconds << "\n"
        << "idbd_memory_kb " << idbd_memory_kb << "\n";
    return 0;
}
