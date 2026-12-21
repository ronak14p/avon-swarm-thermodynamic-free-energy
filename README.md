# Learning from Uniform Policies

**Speed Limits and the Cost of Swarm Coordination**
Ronak Patel · Avon Labs · ronak@avonlabs.com

Read the [15-page paper](paper/main.pdf) or its [LaTeX source](paper/main.tex).
The [verification script](scripts/verify_and_run.py) evaluates exact expectations on finite cooperative bandits. No fitted model, external dataset, simulator or random seed is needed. All trainable logits start at zero.

## Main results

- The reward variance available to independent scores is the sum of conditional-mean variances. An exponential tilt gives the sharp finite-step joint KL envelope. The integrated Fisher bound also depends on the choice of clock.
- The product free-energy gap divided by temperature is a minimum reverse KL. Total correlation uses forward KL. A counterexample rules out a universal positive multiple of total correlation as a lower bound. The paper supplies a reward-range-dependent comparison.
- One public fixed-length message with independent private sampling requires exactly one bit per interacting pair for exact Gibbs synthesis. Pre-shared randomness, approximation and interaction change the question.
- Joint mirror descent reaches the one-step free-energy frontier up to the Gibbs point. The path generally differs from a spherical Fisher geodesic. Euclidean softmax gradients have an initial scale penalty that can be removed by a learning-rate change.

## Replay

The tested versions are Python 3.14.8, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, Matplotlib 3.11.2 and Tectonic 0.17.0. Use an environment containing these dependencies. Run from the repository root with Python assertions enabled. The first Tectonic invocation may fetch its TeX bundle. The simulation itself runs offline.

```sh
sha256sum -c SHA256SUMS.txt
mkdir -p .cache
export XDG_CACHE_HOME="$PWD/.cache" SOURCE_DATE_EPOCH=1797724800
cp SHA256SUMS.txt .cache/expected.txt
python scripts/verify_and_run.py
tectonic -Z deterministic-mode paper/main.tex
sha256sum -c .cache/expected.txt
cmp .cache/expected.txt SHA256SUMS.txt
```

The independent copy protects the comparison because the script writes a fresh manifest covering the files present at run time. After intentional edits to the paper, rebuild it and run the script once more to include its final PDF hash. The manifest excludes itself. Byte stability is tested on the stated environment. Other numerical libraries, font bundles or PDF engines can change hashes.

## Outputs and interpretation

- [Results](data/results.json) contains symbolic and numerical diagnostics under `checks`, nine exact-equilibrium cases under `baselines`, and 60 deterministic training runs under `runs`. Each trace has 24 updates. Costs are in nats except for fixed-length message counts in bits. Each `F` is evaluated at that step's temperature. The `frozen_drop` excludes the effect of changing temperature.
- [Training curves](figures/learning.pdf) show the fixed and cooling experiments. [Budget diagnostics](figures/budgets.pdf) compare efficiency across sizes and the two KL directions across temperatures.
- The ratio `eta` divides total return gain by the sum of sharp joint bounds using actual step costs. Near-unit efficiency can accompany very little progress. Check `sum_KL`, `J` and final free energy too.
- `joint PG` uses ordinary softmax logit gradients. `scaled joint PG` multiplies them by the number of joint actions. `product PG` uses a factor of four to match the binary mirror direction at initialization. All five methods use the same KL ceiling and backtracking rule.

These are distributional optimization experiments with a known reward table. The results give no estimate of physical energy use or sample complexity in an unknown environment. The paper includes a separate reversible process with explicit entropy production and linked references for prior work.
