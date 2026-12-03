# IDBD

For Continual learning you need a step size learner rather than hand coded. The algorithm should find a better step size(i.e a meta learner). It has been develeoped in Incremental Delta-Bar-Delta (Sutton, 1992) learns a separate step size for each input of a linear unit. The step size is stored as β, with α = exp(β), and each input keeps a trace of its recent weight changes.

## Run

Requires CMake 4.5.1 and a C++26 compiler.

```bash
cmake -S . -B build -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Release
cmake --build build
taskset -c 0 ./build/exp_tracking paper
taskset -c 0 ./build/exp_tracking scaled
taskset -c 0 ./build/exp_optimal paper
taskset -c 0 ./build/exp_optimal scaled
```

`paper` is the task in the paper. `scaled` uses 1,000 inputs and 1,000,000 examples, with the step sizes reduced so the update stays stable. Each run writes its CSV files next to the experiment source. Plot them with matplotlib:

```bash
python experiments/exp_tracking/plot_exp_tracking.py paper
python experiments/exp_tracking/plot_exp_tracking.py scaled
python experiments/exp_optimal/plot_exp_optimal.py paper
python experiments/exp_optimal/plot_exp_optimal.py scaled
```

## Experiment 1

On a drifting target, five of the inputs are relevant and the rest are noise. One relevant sign flips every 20 examples. The run compares ordinary LMS, which uses one shared step size, with IDBD. After a burn-in, the score is the mean squared error. IDBD keeps the error **lower** across its meta-step sizes.

## Experiment 2

The same tracking task is used to test whether IDBD finds the right step sizes. One long IDBD run records how the step size of a relevant input and an irrelevant input change. A second run freezes the irrelevant step sizes at zero and sweeps one shared step size on the relevant inputs. The error is lowest near the step size IDBD settled on.

# Note:

For scaled experiment, values in alpha and theta are changed in LMS and IDBD because of eigenvalue ceiling and own meta learning rate.

# Pending

Next work is aroung using this in deep neural networks. Stay tuned!

## License

MIT. See [LICENSE](LICENSE).
