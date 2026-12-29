# Failure predictor development checkpoints

Build the Rust library first, then a CLI tool, then maybe a TypeScript dashboard on top. The library and command line should fit in two streams. The dashboard is extra.

## Three pieces, one set of maths

The maths lives in one place. The command line and the dashboard only call it.

| Piece | Language | What it does |
| --- | --- | --- |
| `predictor` library | Rust, using `numerics` and `algebra` | Sigmoid, loss, gradient, training, prediction |
| `predictor` command line | Rust/Typescript | `generate`, `train`, `compare`, `predict` |
| Dashboard | TypeScript, calling the library through WebAssembly | Map, sliders, training playback, cost comparison |

## Stream 1: learn the maths (about 2.5 hours)

Each checkpoint is done when its test passes.

- [] **Prepare the workspace.** Make the `matrix` module public and add `predictor`, probability and calculus crates. Done when `cargo test` still passes.
- [x] **Make the data.** Generate 1,000 calls from a fixed seed, using known weights of −1, 2 and 1. Done when the same seed gives the same calls twice.
- [x] **Turn a score into a chance.** Write the sigmoid. Done when a score of 0 gives 50% and every output stays between 0 and 1.
- [ ] **Measure how wrong it is.** Write the loss, first the obvious way, then the stable way. Done when a confident wrong guess (score 40, but the call succeeded) gives 40 instead of infinity.
- [ ] **Find the slope.** Derive the gradient by hand, then code it as the transposed matrix times the errors, divided by the number of calls.
- [ ] **Check the slope.** Compare it with central finite differences. Done when all three values agree to at least 6 decimals.

**Good stopping point:** the gradient check passes on screen.

## Stream 2: prove it works (about 2.5 hours)

- [ ] **Train it.** Start from zero weights and use a learning rate of 0.5. Done when the loss falls from 0.693 to about 0.366 with seed 1. Another random generator will give slightly different numbers.
- [ ] **Test on unseen calls.** Generate new calls and group them by predicted chance. Done when calls predicted at about 70% really fail about 70% of the time.
- [ ] **Compare with production.** Fit `linfa-logistic` on the same data with `alpha(0.0)`, because it limits weight size by default. Check the signs too: in the test run they came out flipped. Done when the weights agree to about 4 decimals.
- [ ] **Show the value.** Compare always calling, always using the backup and letting the model choose. In the mock-up these cost 4.81, 4.00 and 2.88 per request with trained weights.
- [ ] **Wrap it in a command line.** Add `generate`, `train`, `compare` and `predict`. Done when someone can clone the repository and run all four from the README.

**Good stopping point:** the season finale is complete here, even without a dashboard. If time runs short, move the command line off stream.
