# Smoke Test Suite

Lightweight tests that verify code correctness without loading real data or
running full experiments. All tests use synthetic arrays generated in memory.

## Test Categories

### Category A - Import Tests (`test_imports.py`)

Verify every public module can be imported and exports its declared `__all__`
symbols. Sub-second per test. Failures indicate missing dependencies, syntax
errors, or broken `__init__.py` exports.

### Category B - Synthetic Data Tests

Run each pipeline component on small random tensors (64x64). Verify shapes,
value ranges, and basic mathematical properties. A few seconds per file.

| File | Module | What it checks |
|---|---|---|
| `test_data_synthetic.py` | `src.data` | SDF sign convention, augmentation shapes, dataset keys |
| `test_features_synthetic.py` | `src.features` | Eigenvalue ordering, saddle detection, channel ranges |
| `test_models_synthetic.py` | `src.models` | Forward pass shapes, activation ranges, param counts |
| `test_losses_synthetic.py` | `src.losses` | Loss values, weighted sum identity, backprop |
| `test_inference_synthetic.py` | `src.inference` | Prediction shapes, watershed separation |
| `test_evaluation_synthetic.py` | `src.evaluation` | Perfect-prediction scores, edge case handling |
| `test_visualization_synthetic.py` | `src.visualization` | Figure creation, file saving with Agg backend |

### Category C - Mini Pipeline Test (`test_mini_pipeline.py`)

Run 2 full training epochs with a tiny model (base_filters=4) and 4 synthetic
batches. Verify that parameters change after training and that gradients flow.
Target: under 10 seconds.

## Running the Tests

Run the full suite from the repository root:

```bash
# One command
python run_smoke_tests.py

# Or directly with pytest
pytest tests/ --tb=short -v
```

Run a single file:

```bash
pytest tests/test_features_synthetic.py -v
```

Run only Category A (import checks):

```bash
pytest tests/test_imports.py -v
```

## Expected Output

- **Total tests:** ~160 (grows as phases are added)
- **Expected runtime:** under 60 seconds on CPU
- **All tests use synthetic data** - no real dataset required

## Fixtures (conftest.py)

Shared fixtures available to all test files:

| Fixture | Type | Shape | Description |
|---|---|---|---|
| `synthetic_image` | `np.ndarray` | (64, 64, 3) | Random RGB float32 |
| `synthetic_grayscale` | `np.ndarray` | (64, 64) | Random grayscale float32 |
| `synthetic_instance_mask` | `np.ndarray` | (64, 64) | 3 circular instances |
| `synthetic_predictions_dict` | `dict` | (2, 1, 64, 64) each | Multi-head UNet output |
| `synthetic_six_channels` | `np.ndarray` | (64, 64, 6) | Built from Hessian pipeline |
