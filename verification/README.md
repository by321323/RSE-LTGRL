# Verification

The CPU smoke test passed on PeMS03, PeMS04, PeMS07, PeMS08, METR-LA, and PEMS-BAY. Each run uses 64 input rows and two training epochs to check preparation, gradients, validation, and prediction exports. A PeMS08 restart after epoch one reproduced the uninterrupted run's final model and AdamW state.

```bash
python run.py --device cpu --raw-dir data/raw --smoke-test
```

Use the [paper archive](https://github.com/by321323/RSE-LTGRL/releases/tag/paper) for the experiment configuration and implementation cited in the manuscript.
