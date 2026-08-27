#!/usr/bin/env bash
#
# Creates 6 GitHub issues for minor bugs / nits found in `torch_geometric.explain`.
# See notes/explain-module-analysis.md for the full analysis.
#
# Prerequisites:
#   - gh CLI installed:      brew install gh   (macOS)  |  https://cli.github.com
#   - authenticated:         gh auth login
#   - issues enabled on the target repo (Settings -> General -> Features -> Issues)
#
# Usage:
#   ./notes/create-explain-issues.sh
#   REPO=some-owner/some-repo ./notes/create-explain-issues.sh   # override target

set -euo pipefail

REPO="${REPO:-msadric/pytorch_geometric}"

command -v gh >/dev/null || { echo "error: gh CLI not found"; exit 1; }
gh auth status >/dev/null || { echo "error: run 'gh auth login' first"; exit 1; }

echo "Creating issues on: $REPO"
echo

mk() {  # mk <title> <labels> <body>
  local title="$1" labels="$2" body="$3"
  echo ">> $title"
  gh issue create --repo "$REPO" --title "$title" --label "$labels" --body "$body"
  echo
}

# ---------------------------------------------------------------------------
mk "explain: wrong error message in unfaithfulness() for regression models" \
   "bug" \
'`torch_geometric/explain/metric/faithfulness.py:40`

```python
if explainer.model_config.mode == ModelMode.regression:
    raise ValueError("Fidelity not defined for '"'"'regression'"'"' models")
```

The message is copy-pasted verbatim from `fidelity.py:51` and names the wrong
metric. `unfaithfulness()` is a KL-divergence based metric (GEF), not fidelity.

**Fix:** change the string to
`"Unfaithfulness not defined for '"'"'regression'"'"' models"`.

Found during a read-through of `torch_geometric.explain`.'

# ---------------------------------------------------------------------------
mk "explain: incorrect \`int\` type annotations in GraphMaskExplainer.__init__" \
   "bug,good first issue" \
'`torch_geometric/explain/algorithm/graphmask_explainer.py:87-91`

```python
penalty_scaling: int = 5,
lambda_optimizer_lr: int = 1e-2,
init_lambda: int = 0.55,
allowance: int = 0.03,
```

Three of the defaults are floats, and all four parameters accept fractional
values (the asserts are range checks such as `0 <= init_lambda <= 1` and
`0 <= allowance <= 1`). The docstrings also describe them as floats
("Value must lie between 0 and 1", etc.).

**Fix:** annotate all four as `float`.

Found during a read-through of `torch_geometric.explain`.'

# ---------------------------------------------------------------------------
mk "explain: broken docstring cross-reference in GNNExplainer (\`coeffs\`)" \
   "documentation" \
'`torch_geometric/explain/algorithm/gnn_explainer.py:61`

The docstring references:

```
:attr:`~torch_geometric.explain.algorithm.GNNExplainer.coeffs`.
```

There is no class-level `coeffs` attribute on `GNNExplainer` — the class defines
`default_coeffs` (class attribute) and only instances get `self.coeffs`. The
Sphinx `:attr:` reference therefore resolves to nothing.

**Fix:** point the reference at `default_coeffs`, e.g.
`:attr:`~torch_geometric.explain.algorithm.GNNExplainer.default_coeffs``.

(Contrast with `PGExplainer`, which does have a class-level `coeffs` dict, so its
identical-looking reference at `pg_explainer.py:60` is fine.)

Found during a read-through of `torch_geometric.explain`.'

# ---------------------------------------------------------------------------
mk "explain: broken docstring cross-reference in GraphMaskExplainer (wrong module path)" \
   "documentation" \
'`torch_geometric/explain/algorithm/graphmask_explainer.py:74`

The docstring references:

```
:attr:`~torch_geometric.nn.models.GraphMaskExplainer.coeffs`.
```

`GraphMaskExplainer` lives in `torch_geometric.explain.algorithm`, not
`torch_geometric.nn.models`, so this Sphinx reference is broken.

**Fix:**
`:attr:`~torch_geometric.explain.algorithm.GraphMaskExplainer.coeffs``.

Found during a read-through of `torch_geometric.explain`.'

# ---------------------------------------------------------------------------
mk "explain: GraphMaskExplainer.allow_multiple_explanations is a dead parameter" \
   "bug" \
'`torch_geometric/explain/algorithm/graphmask_explainer.py:92,106`

```python
allow_multiple_explanations: bool = False,
...
self.allow_multiple_explanations = allow_multiple_explanations
```

The constructor accepts and stores `allow_multiple_explanations`, but the
attribute is never read anywhere in the codebase (`grep -rn
allow_multiple_explanations torch_geometric/ test/` returns only these two
lines). It advertises functionality that does not exist — e.g. passing an
`index` tensor with multiple entries is not actually supported.

**Options:**
- implement the intended multi-index behaviour, or
- raise `NotImplementedError` when set to `True` (removing the parameter would
  be an API break).

Found during a read-through of `torch_geometric.explain`.'

# ---------------------------------------------------------------------------
mk "explain: clear_masks() returns a stray loop variable" \
   "bug,good first issue" \
'`torch_geometric/explain/algorithm/utils.py:67-76`

```python
def clear_masks(model: torch.nn.Module):
    r"""Clear all masks from the model."""
    for module in model.modules():
        ...
    return module
```

The function returns `module`, the last value yielded by `model.modules()`.
It is documented to return nothing meaningful, all three call sites
(`Explainer.get_masked_prediction`, `GNNExplainer._clean_model`,
`CaptumModel.postprocess`) ignore the return value, and the returned object is
not even guaranteed to be a `MessagePassing` layer.

**Fix:** drop the `return` statement (or return `None` explicitly).

Found during a read-through of `torch_geometric.explain`.'

echo "Done. Created 6 issues on $REPO."
