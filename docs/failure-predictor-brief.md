# Failure predictor project brief

## What we are building

The user describes a call by how *busy* the service is and how *big* the request is. The product returns the chance that the call fails, and says whether to make the call or use a backup.

It serves 2 groups:

- **Stream viewers** see vectors, matrices, probability and calculus work together on one problem.
- **Learners** can run it, change a value and watch the probability move.

The [interactive mock-up](https://claude.ai/artifact/5uBX3JMFyfLRgxRBGihmXy) shows the intended behaviour. It uses made-up data, so it proves that the maths works, not that it predicts any real service.

## Where maths-lab stands today

We use the algebra and numerics crate we wrote and this project allows a chance for calculus, probability (and training code).

| Area | What exists | What this project needs |
| --- | --- | --- |
| `numerics` | Float layout, special values, 9 tests | Nothing new. Use `f64` directly for this project |
| `Vector` | Dot product, add, subtract, scale, norms, 13 tests | Nothing new |
| `Matrix` | Transpose, matrix-vector product, 12 tests | Make it public. Other crates can’t use it today |
| Probability | No code | Seeded random numbers, sigmoid, loss, calibration check |
| Calculus | No code | Central differences and a gradient checker |
| Training | No code | Gradient descent and prediction |
| Repository | No commits, and each crate has its own empty `.git` folder | One repository with a first commit |

## The path from today to the finished project

![Diagram: Two new maths crates lead to the predictor (build order · today to Season 2)](images/chart-45271e8a0abb30ab.png)

Each row depends on the one above it.

## Requirements

R1 to R11 are required for the Season 1 finale. A requirement is finished only when its test passes.

### Prepare the workspace

| ID | Requirement | Done when |
| --- | --- | --- |
| R1 | Put everything in one repository and commit it. Confirm the crates’ own `.git` folders are empty before removing them | A fresh clone builds and the existing 34 tests pass |
| R2 | Make `Matrix` public and add empty `probability`, `calculus` and `predictor` crates | `predictor` can create a `Matrix` |

### Probability

| ID | Requirement | Done when |
| --- | --- | --- |
| R3 | Generate 1,000 calls from a seed. Each has a busy value and a size value from −2 to 2, and a failed or succeeded result drawn from known weights. The random numbers live in probability, and the call generator lives in predictor | The same seed gives identical calls twice |
| R4 | Turn a score into a chance with the sigmoid | A score of 0 gives 50%, and very large scores stay between 0 and 1 |
| R5 | Measure the error with a loss that stays stable for extreme scores | A score of 40 on a call that succeeded gives a loss of 40, not infinity |

### Calculus

| ID | Requirement | Done when |
| --- | --- | --- |
| R6 | Estimate a gradient with central differences | It matches a known derivative of sin(x) |
| R7 | Calculate the loss gradient from a formula derived by hand, using the existing transpose and matrix-vector product. This lives in predictor | It agrees with R6 to at least 6 decimals for all three weights |

### Predictor

| ID | Requirement | Done when |
| --- | --- | --- |
| R8 | Train from zero weights with gradient descent and record the loss at each step | The loss starts at 0.693, falls, then settles |
| R9 | Test on 20,000 newly generated calls, sorted into five groups by predicted chance | In every group, the real failure rate is within 5 percentage points of the average prediction |
| R10 | Compare with `linfa-logistic` on the same data, with its weight limit turned off | The weights agree to 4 decimals after checking which result linfa treats as positive |
| R11 | Compare the cost of always calling, always using the backup and following the model | The model’s average cost is the lowest with the example costs: 1 per call, 10 more on failure, 4 for the backup |

### Command line and release

| ID | Requirement | Priority | Done when |
| --- | --- | --- | --- |
| R12 | Offer `generate`, `train`, `compare` and `predict` commands | Should have | A new user can run all four by following the README |
| R13 | Save trained weights to a file and load them again | Should have | A loaded model gives the same prediction as the original |
| R14 | Show the model in a TypeScript dashboard that calls the Rust code | After the finale | It gives the same answer as the command line and works on a phone |


## Risks

| Risk | What to do |
| --- | --- |
| The gradient derivation runs long on stream | Work through it once on paper beforehand |
| `linfa-logistic` appears to disagree | Turn off its weight limit and check the signs before looking for a bug |
| Viewers think it predicts real failures | Say on screen that the calls are made up |
| `Matrix` has a fixed size, so it can’t load a log of unknown length | Stay at 1,000 calls in Season 1 and handle real logs in Season 2 |

## Out of scope for `failure-predictor`

Real service logs, more than two inputs, neural networks, automatic differentiation, a backend, user accounts and the lab’s simulator.
