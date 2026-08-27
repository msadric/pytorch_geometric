# `torch_geometric.explain` — in-depth analysis

Analysis of the GNN explainability subsystem of PyG. Covers the configuration layer,
the `Explainer` orchestrator, the `ExplainerAlgorithm` interface, the six algorithms,
the result containers, the evaluation metrics, and supporting infrastructure.

---

## 1. What it is

A first-class framework (added in PyG 2.3) for **instance-level** GNN explanations:
given a trained model and one input graph, identify which **nodes**, **edges**, and
**node features** drove a specific prediction. ~4231 LOC across 19 files, 18 test files,
6 examples.

It provides:

- an `Explainer` orchestrator that separates *what* to explain from *how*,
- 6 algorithms behind one `ExplainerAlgorithm` interface,
- `Explanation` / `HeteroExplanation` containers (subclasses of `Data` / `HeteroData`),
- 5 evaluation metrics,
- synthetic datasets carrying ground-truth masks.

## 2. Module layout

```
explain/
├── config.py            # Enums + 3 validated dataclass configs
├── explainer.py          # Explainer: user-facing orchestrator
├── explanation.py        # Explanation / HeteroExplanation + ExplanationMixin
├── algorithm/
│   ├── base.py           # ExplainerAlgorithm ABC + shared helpers
│   ├── utils.py          # set_masks / set_hetero_masks / clear_masks
│   ├── dummy_explainer.py
│   ├── gnn_explainer.py  # GNNExplainer (+ deprecated GNNExplainer_)
│   ├── pg_explainer.py   # PGExplainer (parametric)
│   ├── attention_explainer.py
│   ├── captum_explainer.py + captum.py   # Captum bridge
│   └── graphmask_explainer.py
└── metric/
    ├── basic.py          # groundtruth_metrics
    ├── fidelity.py        # fidelity, characterization_score, fidelity_curve_auc
    └── faithfulness.py    # unfaithfulness (GEF)
```

## 3. Configuration layer (`config.py`)

Three `@dataclass`es built on `CastMixin` (so a plain `dict` or an existing instance can
be passed anywhere a config is expected). All validation happens in `__init__`.

| Class | Fields | Key validation rules |
|---|---|---|
| `ExplainerConfig` | `explanation_type`, `node_mask_type`, `edge_mask_type` | `edge_mask_type` must be `None` or `object` (no per-feature edge masks); at least one of node/edge mask must be set |
| `ModelConfig` | `mode`, `task_level`, `return_type` | regression ⇒ `return_type` must be `raw` (auto-defaulted); binary classification ⇒ `raw` or `probs` only |
| `ThresholdConfig` | `type`, `value` | `hard` ⇒ value ∈ [0,1]; `topk` / `topk_hard` ⇒ positive int |

Enums: `ExplanationType {model, phenomenon}`, `MaskType {object, common_attributes,
attributes}`, `ModelMode {binary_classification, multiclass_classification,
regression}`, `ModelTaskLevel {node, edge, graph}`, `ModelReturnType {raw, probs,
log_probs}`, `ThresholdType {hard, topk, topk_hard}`.

**`model` vs `phenomenon`** (from the GraphFramEx paper): `model` explanations compute
the algorithm's loss against the model's *own* prediction (target auto-inferred via
`torch.no_grad`); `phenomenon` explanations compute loss against the user-supplied
ground-truth `target`.

**Mask semantics**: `object` = one scalar per node/edge; `attributes` =
`[num_nodes, num_features]`; `common_attributes` = `[1, num_features]` (shared across
nodes). Edges support `object` only.

## 4. `Explainer` orchestrator (`explainer.py`)

Constructed with `model`, `algorithm`, `explanation_type`, `model_config`, and optional
`node_mask_type` / `edge_mask_type` / `threshold_config`. In `__init__` it builds an
`ExplainerConfig` and calls `algorithm.connect(explainer_config, model_config)`, which
also invokes `algorithm.supports()` — **misconfigurations fail fast at construction**.

`__call__(x, edge_index, *, target=None, index=None, **kwargs)` flow:

1. **Target resolution**: `phenomenon` requires `target`; `model` ignores it (warns) and
   computes `prediction = get_prediction(...)` then `target = get_target(prediction)`.
2. `get_prediction` runs the model under `eval()` + `no_grad`, restoring `training`.
3. `get_target` maps raw output → class label (`>0` for binary/raw, `>0.5` for
   binary/probs, `argmax` for multiclass, identity for regression).
4. `index` (int → 1-elem tensor) selects which output rows to explain.
5. Delegates to `algorithm(model, x, edge_index, target=, index=, **kwargs)` under
   `model.eval()`.
6. Attaches bookkeeping to the returned `Explanation`: `_model_config`, `prediction`,
   `target`, `index`, `_model_args` (kwarg names), and the raw inputs `x` /
   `edge_index` / extra kwargs. Hetero path uses `set_value_dict` and strips a trailing
   `_dict` from kwarg names.
7. `explanation.validate_masks()` then `explanation.threshold(threshold_config)`.

**`get_masked_prediction(x, edge_index, node_mask, edge_mask, **kwargs)`** — the shared
primitive used by the metrics: multiplies `x` by `node_mask`, injects `edge_mask` into
every `MessagePassing` layer via `set_masks` (no sigmoid), runs the model, then
`clear_masks`.

## 5. `ExplainerAlgorithm` base (`algorithm/base.py`)

ABC extending `torch.nn.Module`. Subclasses implement `forward(...) -> Explanation` and
`supports() -> bool`.

- `connect(explainer_config, model_config)` stores configs and asserts `supports()`.
- `explainer_config` / `model_config` properties raise a helpful error if not connected.

Shared helpers:

- **`_get_hard_masks(model, node_index, edge_index, num_nodes)`** — for node-level tasks,
  computes the L-hop computation subgraph around `node_index` via `k_hop_subgraph`
  (`L = _num_hops(model)` = count of `MessagePassing` modules; flow taken from the first
  MP layer). Returns boolean node & edge masks so attributions outside the receptive
  field can be zeroed.
- **`_post_process_mask(mask, hard_mask, apply_sigmoid=True)`** — `detach()`, optional
  `sigmoid()`, then zero out entries not in `hard_mask`.
- **`_num_hops` / `_flow`** — introspect the model's `MessagePassing` layers.
- **Loss helpers** — `_loss_binary_classification` (BCE-with-logits / BCE),
  `_loss_multiclass_classification` (CE / NLL, applies `.log()` for `probs`),
  `_loss_regression` (MSE); dispatch keyed on `model_config.return_type`.

## 6. The edge-mask injection mechanism (the crux)

`algorithm/utils.py` + `MessagePassing`:

- **`set_masks(model, mask, edge_index, apply_sigmoid)`** iterates `model.modules()`;
  for every `MessagePassing` layer not explicitly opted out (`module.explain is False`)
  it sets `module.explain = True`, `module._edge_mask = mask`,
  `module._loop_mask = (edge_index[0] != edge_index[1])`, `module._apply_sigmoid`.
- When `module.explain is True`, `MessagePassing.propagate` calls
  `explain_message(out, ...)` right after `message()` (see `message_passing.py:529`
  and `:743`). The default `explain_message` multiplies each message by `edge_mask`
  (sigmoid-optional), padding with 1s for op-added self-loops (`_loop_mask`). This is
  how a differentiable `Parameter` edge mask receives gradients from the model output.
- **`set_hetero_masks`** walks `ModuleDict`s (works for both `to_hetero`-generated and
  native hetero models) and calls `set_masks` per edge-type submodule.
- **`clear_masks`** resets all of the above.
- `GraphMaskExplainer` swaps in a *custom* `explain_message` (module-bound
  `explain_message.__get__`) that does message *scaling + learned-baseline replacement*
  instead of simple multiplication.

Node feature masks are applied more simply: the algorithm multiplies `x` by
`node_mask.sigmoid()` before calling the model.

## 7. Result containers (`explanation.py`)

`ExplanationMixin` (shared by both):

- `available_explanations` — keys ending in `_mask`.
- `validate_masks()` — shape checks: `node_mask` is 2-D with rows ∈ {1, num_nodes} and
  cols ∈ {1, num_features}; `edge_mask` is 1-D of length `num_edges`.
- `_threshold_mask` / `threshold()` — `hard` → `(mask > value).float()`; `topk` → keep
  top-k values, rest 0; `topk_hard` → top-k set to 1. Returns a shallow copy.

`Explanation(Data, ExplanationMixin)`:

- `get_explanation_subgraph()` — induced subgraph of nonzero-attribution nodes/edges.
- `get_complement_subgraph()` — the inverse.
- `_apply_masks()` — slices `edge_index` / edge attrs by mask, then `subgraph()` for
  nodes.
- `visualize_feature_importance(path, feat_labels, top_k)` — sums `node_mask` over nodes
  → horizontal bar chart (matplotlib + pandas). Requires a feature-level mask.
- `visualize_graph(path, backend, node_labels)` — draws the graph with edge opacity ∝
  `edge_mask` via `torch_geometric.visualization.visualize_graph` (graphviz or
  networkx backend).

`HeteroExplanation(HeteroData, ExplanationMixin)` — same API per node/edge type;
`visualize_feature_importance` concatenates scores with `type#label` names;
`visualize_graph` (added in PR #10207) uses `visualize_hetero_graph` with configurable
node size/opacity and edge width/opacity ranges, colouring nodes by type.

Because these subclass `Data` / `HeteroData`, all graph tooling (subgraph, batching,
transforms, viz) works for free.

## 8. The six algorithms

### 8.1 `DummyExplainer`

Returns random masks of the correct shapes for the configured mask types (homogeneous
and heterogeneous). For tests / API scaffolding. `supports()` always True.

### 8.2 `GNNExplainer` (`gnn_explainer.py`, 675 LOC — the largest)

Paper: *GNNExplainer* (Ying et al., 2019, arXiv:1903.03894). **Non-parametric,
per-instance optimisation.**

- **Masks as `Parameter`s**: node mask `torch.randn(...) * 0.1` shaped by mask type;
  edge mask `torch.randn(E) * std` with `std = calc_gain('relu') * sqrt(2/(2N))`.
- **`_train`** (default 100 epochs, Adam lr 0.01): each step multiplies `x` by
  `node_mask.sigmoid()`, sets the edge mask on MP layers, forward pass, slices by
  `index`, computes `_loss`, backprops into the masks only.
- **Hard masks from gradients**: after the *first* iteration only, `hard_node_mask =
  node_mask.grad != 0` (and edge equivalent) — identifies elements actually used in
  message passing; raises a clear error if `.grad is None` (mask unused by the model).
- **`_loss`** = base task loss + for each mask:
  `size_coeff * reduce(sigmoid(mask[hard]))` (compactness) +
  `ent_coeff * mean(binary_entropy)` (discreteness). `default_coeffs`:
  `edge_size=0.005`, `edge_ent=1.0`, `node_feat_size=1.0`,
  `node_feat_reduction='mean'`, `node_feat_ent=0.1`, `edge_reduction='sum'`,
  `EPS=1e-15`. Docstring notes `edge_size` should be tuned to average node degree.
- **Hetero support** (PR #10158): parallel dict-of-masks code paths
  (`_initialize_*`, `_collect_*_gradients`, `_apply_hetero_regularization`) — roughly
  doubled the file size.
- `supports()` → True for everything.
- **`GNNExplainer_`** — deprecated pre-2.3 shim (`explain_node` / `explain_graph`
  returning `(node_mask, edge_mask)` tuples), with string-conversion tables for the old
  `feat_mask_type` / `return_type` vocabularies.

### 8.3 `PGExplainer` (`pg_explainer.py`, 516 LOC)

Paper: *Parameterized Explainer for GNN* (Luo et al., 2020, arXiv:2011.04573).
**Parametric / amortised — must be trained before use.**

- An MLP `Linear(-1,64) → ReLU → Linear(64,1)` scores each edge from the concatenation
  of its two endpoint embeddings (+ the target node's embedding for node-level tasks).
  Embeddings come from `get_embeddings(model, ...)[-1]` (last MP layer).
- **`train(epoch, model, x, edge_index, target=, index=)`** — called by the user in a
  loop. Uses a **concrete / Gumbel-sigmoid relaxation** `_concrete_sample(logits, temp)`
  with an annealed temperature `temp[0] * (temp[1]/temp[0])**(epoch/epochs)` (default
  `temp=[5.0, 2.0]`). Applies the sampled mask, forward pass, loss, step.
- **`_loss`** = base loss + `edge_size * mask.sum()` + `edge_ent * mean(entropy)`
  (`coeffs`: `edge_size=0.05`, `edge_ent=1.0`, `bias=0.01`).
- **`forward`** guards `self._curr_epoch >= epochs-1` (raises if under-trained), then
  emits a deterministic `edge_mask = sigmoid(mlp(inputs))` post-processed with the hard
  k-hop mask.
- **Restrictions** (`supports()`): `phenomenon` only; `task_level` ∈ {node, graph}
  (no edge-level); `node_mask_type` must be `None` (cannot explain features).
- **Hetero support** (PR #10168): per-edge-type MLP inputs via
  `get_embeddings_hetero`; supported native models limited to `HGTConv`, `HANConv`,
  `HeteroConv`. Assumes `index` refers to a source-type node.

### 8.4 `AttentionExplainer` (`attention_explainer.py`, 304 LOC)

Not from a specific paper — uses a GAT / GATv2 / TransformerConv model's own attention
coefficients as the edge explanation. **No optimisation.**

- Registers `register_message_forward_hook` on every `MessagePassing` layer, captures
  `alpha` from message kwargs or `module._alpha`, runs one forward pass, removes hooks.
- `_process_attention_coefficients` reduces heads (`dim=-1`) and layers (`stack` +
  reduce) via `getattr(torch, self.reduce)` — default `reduce='max'` (also `mean`,
  `min`, ...).
- Post-processed with the k-hop hard edge mask; `apply_sigmoid=False`.
- **Restrictions**: `model` explanations only; `node_mask_type` must be `None`.
- **Hetero support** (PR #10169) — matches captured modules to edge types by
  *substring position* of the module's dotted name (`src` before `rel` before `dst`),
  which is heuristic and fragile.

### 8.5 `CaptumExplainer` (`captum_explainer.py` + `captum.py`)

Bridge to **Captum** attribution methods. Supported: `IntegratedGradients`, `Saliency`,
`InputXGradient`, `Deconvolution`, `ShapleyValueSampling`, `GuidedBackprop` (rejects any
method that *requires* a `baselines` arg).

- `MaskLevelType {node, edge, node_and_edge}` derived from the configured mask types.
- `to_captum_input(x, edge_index, mask_type, *extra)` — packs model inputs into the
  `(inputs, additional_forward_args)` tuple Captum expects; edges become an all-ones
  `requires_grad` mask tensor when edge attribution is requested.
- `CaptumModel` / `CaptumHeteroModel` — `nn.Module` adapters whose `forward(mask, *args)`
  applies masks (via `set_masks`), calls the real model, filters to `output_idx`, and
  **reshapes binary classification into 2-class** (`cat([1-x, x])`) so Captum's
  `target` indexing works.
- `convert_captum_output` / `captum_output_to_dicts` — unpacks the attribution tuple
  back into `(node_mask, edge_mask)` or per-type dicts.
- **Restrictions**: `node_mask_type` ∈ {None, `attributes`}; binary classification
  requires `return_type='probs'`. Forces Captum `internal_batch_size=1`.

### 8.6 `GraphMaskExplainer` (`graphmask_explainer.py`, 538 LOC)

Paper: *Interpreting GNNs for NLP with Differentiable Edge Masking* (Schlichtkrull et
al., 2020, arXiv:2010.00577). **Parametric per-layer gates + constrained optimisation.**

- For each MP layer a small "gate" network (3× `Linear` + `LayerNorm` over
  source-emb / message / target-emb, then `ReLU` → `Linear(·,1)`) predicts a
  **hard-concrete** gate value per edge; `_hard_concrete` gives a straight-through
  binary sample plus an L0 penalty.
- Original model is frozen; a custom `explain_message` replaces messages by
  `scale * msg + (1-scale) * baseline` (learned per-layer `baseline`).
- **Lagrangian training**: `loss = penalty*penalty_scaling +
  softplus(lambda_op)*relu(task_loss - allowance).mean() + node-feature size/entropy
  terms`. `lambda_op` is maximised (`grad *= -1`) via a separate RMSprop, clamped to
  [-2, 30]. Layers are trained from last to first (`_enable_layer`).
- Defaults: `epochs=100`, `lr=0.01`, `penalty_scaling=5`, `init_lambda=0.55`,
  `allowance=0.03`, `lambda_optimizer_lr=1e-2`.
- Emits a per-layer edge mask, averaged across layers into one `edge_mask`, plus a node
  feature mask. Progress via `tqdm` (toggle with `log=False`).
- Contains defensive `try/except` blocks re-calling `_set_masks` with different
  dimension combinations — a sign the layer-dim inference is not robust. No hetero path.

## 9. Evaluation metrics (`metric/`)

### `fidelity(explainer, explanation) -> (fid+, fid-)` (`fidelity.py`)

Paper: GraphFramEx (arXiv:2206.09677). Uses `get_masked_prediction` on the explanation
subgraph (`fid-`, keep S) and its complement (`fid+`, remove S).

- `model` type: `fid+ = 1 - mean(pred_complement == y)`,
  `fid- = 1 - mean(pred_subgraph == y)`.
- `phenomenon` type: `|1(ŷ==y) - 1(pred_complement==y)|` etc.
- Undefined for regression (raises).

Higher `fid+` and lower `fid-` = better.

### `characterization_score(fid+, fid-, w+=0.5, w-=0.5)`

Weighted harmonic mean `(w+ + w-) / (w+/fid+ + w-/(1-fid-))`; weights must sum to 1.

### `fidelity_curve_auc(fid+, fid-, x)`

`trapezoid(fid+ / (1-fid-), x)` over a sweep variable `x` (e.g. threshold); raises if
any `fid- == 1` (division by zero).

### `unfaithfulness(explainer, explanation, top_k=None) -> float` (`faithfulness.py`)

Paper: *Evaluating Explainability for GNNs* (arXiv:2208.09339).
`GEF = 1 - exp(-KL(y || ŷ))` where `y` is the full-graph prediction distribution and
`ŷ` the masked-subgraph one. Normalises raw/log outputs to probabilities first.
`top_k` keeps only the k highest-summed node features. Lower = more faithful. Regression
raises.

### `groundtruth_metrics(pred_mask, target_mask, metrics, threshold=0.5)` (`basic.py`)

Wraps `torchmetrics.functional` for `accuracy`, `recall`, `precision`, `f1_score`,
`auroc` — compares a predicted mask against a synthetic ground-truth mask.

## 10. Supporting infrastructure

- **Datasets with ground-truth masks** (`torch_geometric/datasets/`):
  `ExplainerDataset` (graph generator × motif generator, per the GNNExplainer paper),
  `BAShapes` / `BA2MotifDataset` / `BAMultiShapes`, `InfectionDataset`;
  `graph_generator/` (BAGraph, ERGraph, GridGraph, TreeGraph) and `motif_generator/`
  (House, Cycle, Grid, Custom). They attach `node_mask` / `edge_mask` ground truth.
- **`get_embeddings` / `get_embeddings_hetero`** (`torch_geometric/utils/embedding.py`)
  — forward-hook capture of every MP layer's output; used by PGExplainer.
- **Visualization** (`torch_geometric/visualization/`): `visualize_graph`
  (graphviz / networkx) and `visualize_hetero_graph`.
- **Legacy** `torch_geometric/contrib/explain/pgm_explainer.py` — PGMExplainer
  (probabilistic graphical model, perturb-and-explain), not migrated to the new API;
  examples in `examples/contrib/`.
- **Examples** (`examples/explain/`): `gnn_explainer.py`, `gnn_explainer_ba_shapes.py`,
  `gnn_explainer_link_pred.py`, `graphmask_explainer.py`, `captum_explainer.py`,
  `captum_explainer_hetero_link.py`.

## 11. Assessment

**Strengths**

- Clean strategy pattern: `Explainer` (policy) vs `ExplainerAlgorithm` (mechanism);
  `connect()` + `supports()` gives fail-fast configuration validation.
- `CastMixin` on configs makes the API forgiving (`dict` or object interchangeably).
- `Explanation` reusing `Data` means all graph tooling works for free.
- The `MessagePassing.explain` / `explain_message` hook is an elegant, model-agnostic
  injection point shared by every algorithm and by the metrics.
- Metrics are literature-grounded (GraphFramEx, GEF) with docstring math.

**Rough edges / risks**

- **Heterogeneous support is uneven and recent** (PRs #10158 / #10168 / #10169 /
  #10207, mid-2024 → 2025). `GNNExplainer` roughly doubled in size to bolt on dict code
  paths; `AttentionExplainer` matches edge types by string-position heuristics on module
  names; `GraphMaskExplainer` has no hetero path.
- **`GraphMaskExplainer`** has nested `try/except Exception` blocks that re-guess layer
  dimensions — brittle, and swallows real errors. Its `__init__` type hints are wrong
  (`lambda_optimizer_lr: int = 1e-2`, `init_lambda: int`, `allowance: int`).
- **`GNNExplainer._train`** collects gradient-based hard masks only at iteration 0,
  coupling correctness to initialisation.
- **`_post_process_mask`** does `mask[~hard_mask] = 0` in place on a detached tensor.
- `PGExplainer` hetero path assumes `index` is always a source-type node.
- Regression is a second-class citizen: both fidelity and unfaithfulness reject it.
- `edge_mask_type` is hard-limited to `object` — no per-feature edge attribution.
- The tutorial itself carries a `.. warning::` that the API may still change.

### Possible follow-up work

1. Harden `GraphMaskExplainer` layer-dimension inference (remove the `try/except`
   cascade) and/or add heterogeneous support.
2. Refactor `GNNExplainer` to collapse the duplicated homo / hetero code paths.
3. Replace `AttentionExplainer`'s string-position edge-type matching with a robust
   `ModuleDict`-key lookup (mirroring `set_hetero_masks`).
4. Fix the incorrect type annotations in `GraphMaskExplainer.__init__`.
5. Add regression-compatible fidelity / faithfulness variants.
6. Write a comparison harness (all 6 algorithms × the synthetic ground-truth datasets ×
   `groundtruth_metrics`).
7. Migrate `contrib/explain/pgm_explainer.py` to the `ExplainerAlgorithm` interface.
