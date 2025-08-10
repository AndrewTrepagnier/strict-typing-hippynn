# HIPPYNN Numerical Precision Research

This repository contains my research on how floating-point precision affects neural network training for interatomic potentials. I discovered that the small errors that accumulate from IEEE 754 floating-point arithmetic (like how 0.1 isn't exactly 0.1 in binary) actually make a measurable difference in model performance.

By switching from float32 to float64 and using Python's Decimal package for critical parameters like loss weights and learning rates, I achieved a 7.1% improvement in overall model performance and 18.7% better energy prediction accuracy. The key insight is that even tiny numerical imprecisions in hyperparameters add up during training and impact the final results.

The experiment compares two identical HIPPYNN models trained on the ANI-1 aluminum dataset - one with standard floating-point precision and one with strict numerical typing. All training conditions were kept identical except for the precision improvements.

## Files
- `examples/ani_aluminum_example_multilayer.py` - Original float32 version
- `examples/ani_aluminum_example_multilayer_float64.py` - Enhanced float64 version with strict typing
- `TEST_ALUMINUM_MODEL_MULTILAYER/` - Original experiment results
- `TEST_ALUMINUM_MODEL_MULTILAYER_FLOAT64/` - Enhanced experiment results 