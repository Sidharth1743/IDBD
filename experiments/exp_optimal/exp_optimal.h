#pragma once

#include <string>
#include <vector>

struct Setting {
    const char* name;
    int inputs;
    int relevant;
    int idbd_steps;
    int burn_in;
    int measure;
    float alpha_init;
    float theta;
    float alpha_min;
    float alpha_max;
    float alpha_step;
};

inline constexpr Setting kPaper{"paper", 20, 5, 250000, 20000, 10000, 0.05f, 0.001f, 0.05f, 0.25f, 0.01f};
inline constexpr Setting kScaled{"scaled", 1000, 250, 1000000, 666667, 333333, 0.0005f, 0.0001f, 0.001f, 0.0075f, 0.0005f};

const Setting* Select(int argc, char** argv);
void GenerateRun(const Setting& setting, int steps, std::vector<float>& inputs, std::vector<float>& targets);
void RunIdbd(const Setting& setting, const std::vector<float>& inputs, const std::vector<float>& targets,
             const std::string& directory);
void RunFixed(const Setting& setting, const std::vector<float>& inputs, const std::vector<float>& targets,
              const std::string& directory);
