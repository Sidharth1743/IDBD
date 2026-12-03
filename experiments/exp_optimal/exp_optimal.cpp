#include "exp_optimal.h"
#include "idbd.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sched.h>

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
    std::cerr << "usage: exp_optimal paper|scaled\n";
    return nullptr;
}

void GenerateRun(const Setting& setting, int steps, std::vector<float>& inputs, std::vector<float>& targets)
{
    inputs.assign(static_cast<size_t>(steps) * setting.inputs, 0.0f);
    targets.assign(steps, 0.0f);

    std::mt19937 rng(kSeed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_int_distribution<int> which_relevant(0, setting.relevant - 1);
    std::vector<float> signs(static_cast<size_t>(setting.relevant), 1.0f);

    for (int t = 0; t < steps; t++)
    {
        if (t > 0 && t % 20 == 0)
        {
            signs[static_cast<size_t>(which_relevant(rng))] *= -1.0f;
        }

        float target = 0.0f;
        float* x = &inputs[static_cast<size_t>(t) * setting.inputs];
        for (int i = 0; i < setting.inputs; i++)
        {
            x[i] = normal(rng);
            if (i < setting.relevant)
            {
                target += signs[static_cast<size_t>(i)] * x[i];
            }
        }
        targets[t] = target;
    }
}

void RunIdbd(const Setting& setting, const std::vector<float>& inputs, const std::vector<float>& targets,
             const std::string& directory)
{
    IDBD idbd(setting.inputs, setting.alpha_init, setting.theta);
    std::vector<float> features(static_cast<size_t>(setting.inputs), 0.0f);
    std::ofstream trace(directory + "/alphas_" + setting.name + ".csv");
    trace << "step,relevant,irrelevant\n";
    trace << "0," << idbd.Alpha(0) << "," << idbd.Alpha(setting.relevant) << "\n";

    for (int t = 0; t < setting.idbd_steps; t++)
    {
        const float* x = &inputs[static_cast<size_t>(t) * setting.inputs];
        for (int i = 0; i < setting.inputs; i++)
        {
            features[static_cast<size_t>(i)] = x[i];
        }
        idbd.Step(features, targets[static_cast<size_t>(t)]);
        if ((t + 1) % 1000 == 0)
        {
            trace << (t + 1) << "," << idbd.Alpha(0) << "," << idbd.Alpha(setting.relevant) << "\n";
        }
    }

    double relevant_sum = 0.0;
    float irrelevant_max = 0.0f;
    std::ofstream final_alphas(directory + "/alphas_final_" + setting.name + ".csv");
    final_alphas << "index,relevant,alpha\n";
    for (int i = 0; i < setting.inputs; i++)
    {
        float alpha = idbd.Alpha(i);
        final_alphas << i << "," << (i < setting.relevant ? 1 : 0) << "," << alpha << "\n";
        if (i < setting.relevant)
        {
            relevant_sum += alpha;
        }
        else
        {
            irrelevant_max = std::max(irrelevant_max, alpha);
        }
    }
    std::cout << "relevant mean " << relevant_sum / setting.relevant << "\n";
    std::cout << "irrelevant max " << irrelevant_max << "\n";
}

void RunFixed(const Setting& setting, const std::vector<float>& inputs, const std::vector<float>& targets,
              const std::string& directory)
{
    const int steps = setting.burn_in + setting.measure;
    const int count = static_cast<int>(std::lround((setting.alpha_max - setting.alpha_min) / setting.alpha_step));
    std::ofstream out(directory + "/results_fixed_" + setting.name + ".csv");
    out << "alpha,mse,se\n";

    for (int k = 0; k <= count; k++)
    {
        float alpha = setting.alpha_min + setting.alpha_step * static_cast<float>(k);
        std::vector<float> weights(static_cast<size_t>(setting.inputs), 0.0f);
        double sum = 0.0;
        double sum_sq = 0.0;
        for (int t = 0; t < steps; t++)
        {
            const float* x = &inputs[static_cast<size_t>(t) * setting.inputs];
            float prediction = 0.0f;
            for (int i = 0; i < setting.relevant; i++)
            {
                prediction += weights[static_cast<size_t>(i)] * x[i];
            }
            float delta = targets[static_cast<size_t>(t)] - prediction;
            if (t >= setting.burn_in)
            {
                double error = static_cast<double>(delta) * static_cast<double>(delta);
                sum += error;
                sum_sq += error * error;
            }
            for (int i = 0; i < setting.relevant; i++)
            {
                weights[static_cast<size_t>(i)] += alpha * delta * x[i];
            }
        }
        double mean = sum / static_cast<double>(setting.measure);
        double variance = sum_sq / static_cast<double>(setting.measure) - mean * mean;
        if (variance < 0.0)
        {
            variance = 0.0;
        }
        double se = std::sqrt(variance / static_cast<double>(setting.measure));
        out << alpha << "," << mean << "," << se << "\n";
        std::cout << "fixed " << alpha << "  mse " << mean << "  se " << se << "\n";
    }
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

    const std::string source = __FILE__;
    const std::string directory = source.substr(0, source.find_last_of('/'));
    const int steps = std::max(setting->idbd_steps, setting->burn_in + setting->measure);

    std::vector<float> inputs;
    std::vector<float> targets;
    GenerateRun(*setting, steps, inputs, targets);
    RunIdbd(*setting, inputs, targets, directory);
    RunFixed(*setting, inputs, targets, directory);
    return 0;
}
