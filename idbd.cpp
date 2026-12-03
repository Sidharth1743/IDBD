//
// Incremental Delta-Bar-Delta (Sutton, 1992), Figure 2.


#include "idbd.h"

#include <algorithm>
#include <cmath>
#include <vector>

IDBD::IDBD(int number_of_features, float alpha_init, float theta_init, float beta_min_init, float max_beta_step_init)
{
    this->w = std::vector<float>(number_of_features, 0.0f);
    this->h = std::vector<float>(number_of_features, 0.0f);
    this->beta = std::vector<float>(number_of_features, std::log(alpha_init));
    this->theta = theta_init;
    this->beta_min = beta_min_init;
    this->max_beta_step = max_beta_step_init;
}

float IDBD::Step(const std::vector<float>& features, float target)
{
    float y = Predict(features);
    float delta = target - y;
    for (int i = 0; i < static_cast<int>(features.size()); i++)
    {
        float x = features[i];
        float beta_step = this->theta * delta * x * this->h[i];
        beta_step = std::clamp(beta_step, -this->max_beta_step, this->max_beta_step);
        this->beta[i] += beta_step;
        if (this->beta[i] < this->beta_min)
        {
            this->beta[i] = this->beta_min;
        }

        float alpha = std::exp(this->beta[i]);
        float step = alpha * delta * x;
        this->w[i] += step;

        float decay = 1.0f - alpha * x * x;
        if (decay < 0.0f)
        {
            decay = 0.0f;
        }
        this->h[i] = this->h[i] * decay + step;
    }
    return y;
}

float IDBD::Alpha(int index) const
{
    return std::exp(this->beta[index]);
}

float IDBD::Predict(const std::vector<float>& features) const
{
    float y = 0.0f;
    for (int i = 0; i < static_cast<int>(features.size()); i++)
    {
        y += this->w[i] * features[i];
    }
    return y;
}
