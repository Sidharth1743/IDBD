//
// Incremental Delta-Bar-Delta (Sutton, 1992), Figure 2.
//

#ifndef IDBD_H
#define IDBD_H

#include <vector>

class IDBD
{
    std::vector<float> w;
    std::vector<float> h;
    std::vector<float> beta;

    float theta;
    float beta_min;
    float max_beta_step;

public:
    IDBD(int number_of_features, float alpha_init, float theta_init, float beta_min_init = -10.0f,
         float max_beta_step_init = 2.0f);
    float Step(const std::vector<float>& features, float target);
    float Predict(const std::vector<float>& features) const;
    float Alpha(int index) const;
};

#endif // IDBD_H
