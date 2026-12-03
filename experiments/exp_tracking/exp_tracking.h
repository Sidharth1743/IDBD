#pragma once

#include <fstream>
#include <string>
#include <vector>

struct Setting {
    const char* name;
    int inputs;
    int relevant;
    int burn_in;
    int measure;
    float alpha_paper;       // LMS sweep base = alpha_paper * i
    float alpha_init;        // IDBD initial per-weight step size
    float theta_base;        // IDBD : nan occurs after 0.005, so base for paper setting
};

inline constexpr Setting kPaper{"paper", 20, 5, 20000, 10000, 0.005f, 0.05f, 0.001f};
inline constexpr Setting kScaled{"scaled", 1000, 250, 666667, 333333, 0.0001f, 0.0005f, 0.0001f};

struct Result {
    double mse;
    double se;
};

const Setting* Select(int argc, char** argv);
std::vector<float> MakeAlphas(const Setting& setting);
std::vector<float> MakeThetas(const Setting& setting);
void GenerateRun(const Setting& setting, std::vector<float>& inputs, std::vector<float>& targets);
Result Summarize(const std::vector<double>& squared_errors);
Result RunLMS(const Setting& setting, float alpha, const std::vector<float>& inputs, const std::vector<float>& targets);
Result RunIDBD(const Setting& setting, float theta, const std::vector<float>& inputs, const std::vector<float>& targets);
void WriteRow(std::ofstream& out, const std::string& name, float parameter, const Result& result);
