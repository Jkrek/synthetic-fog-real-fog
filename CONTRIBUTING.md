# Contributing

Use a small synthetic fixture for scoring changes. Keep model weights, photographs and dataset archives out of pull requests. Report the label space and data split for any change to AP.

## Before opening a pull request

Follow the setup in the [README](README.md), then run the offline checks from the repository root.

```bash
python -m pytest tests
```

Describe the behavior before and after the change, the command you ran and any remaining limitations. For benchmark changes include the input version, sample count and baseline. Explain any change in a reported metric.
