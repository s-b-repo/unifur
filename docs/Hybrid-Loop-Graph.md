# Hybrid Loop Graph

Dynamic computation graphs for DiffusionBlocks++: skipping blocks, looping
back to refine, and bounding compute per sample.

The quality-gate material that used to share this page now lives in
[Quality Gate](Quality-Gate.md), which also covers training-time verification.

> **In this repository.** `src/loopgraph.rs`.
>
> The decision logic lives in `LoopPlanner`, a host-side state machine with no
> tensors in it. Dynamic control flow is easy to get subtly wrong — loops that
> do not terminate, budgets that are exceeded, mixture weights that do not sum
> to one — so it is separated out and its invariants are asserted directly:
>
> 1. it never authorizes more than `budget` block executions,
> 2. it always terminates within `max_iterations`,
> 3. the ACT mixture weights sum to **exactly 1**.
>
> Invariant 3 is the remainder rule of Graves (2016): the final step is charged
> whatever probability mass is left rather than its own halting probability.
> That is what makes the output a genuine convex combination of block outputs
> rather than an arbitrarily scaled vector. Invariants 1 and 2 are tested
> adversarially — confidence pinned so the planner always wants to loop back,
> halting probability pinned at zero so ACT never terminates the run.
>
> Skip connections are **zero-initialized**, so a fresh loop graph computes the
> pure ACT mixture and any skip pathway is one training deliberately opened —
> the same identity-at-init discipline as the adaLN-zero trunk.
>
> `snr_confidence` is scale-invariant: doubling both the signal and sigma
> leaves it unchanged, so one threshold means the same thing at every point of
> the trajectory.
>
> `LoopGraph::x0_estimate` does **not** plug straight into `solver::integrate`:
> it returns `(output, ExecutionTrace)` and also takes the classifier, pixel
> values and config, whereas `integrate` expects a `FnMut(f64, &Tensor) ->
> Tensor` predictor — a one-line closure adapter (`|sigma, z|
> graph.x0_estimate(model, pixels, z, sigma, &cfg).0`) bridges the two.
>
> The quality-gate half of this page has moved to
> [Quality Gate](Quality-Gate.md), which now also covers training-time
> verification.


## Hybrid Loop Graph Dynamic Transformers

> Everything from here to the end of this page is the original Python design
> spec. The shipped `LoopPlanner` is sequential — run / skip / loop-back
> only, with no fork/branch execution — and its config is the Rust
> `LoopGraphConfig` (`src/loopgraph.rs`), not the YAML below. The
> "Quality Gate" and "Performance Impact" sections that used to follow have
> been removed: the gate lives in [Quality Gate](Quality-Gate.md), and the
> unsourced percentage table had no measurement behind it in this repo.

### Overview

The Hybrid Loop Graph is a dynamic computation graph that adapts to what
needs to be done at each step. Instead of a fixed feedforward architecture,
the model can:

- **Skip blocks** when the output is already good enough
- **Loop back** to refine earlier blocks when later blocks struggle
- **Fork computation** into parallel branches that reconverge *(design sketch — not shipped; the shipped planner is sequential)*
- **Adjust depth** per sample based on difficulty

### Dynamic Graph Construction

```python
class HybridLoopGraph:
    """
    Dynamic computation graph that adapts per sample.
    
    The graph is constructed on-the-fly based on:
    - Current noise level σ
    - Block confidence scores
    - Loss landscape
    - Available compute budget
    """
    
    def __init__(self, blocks, router, quality_gate):
        self.blocks = blocks
        self.router = router
        self.quality_gate = quality_gate
        self.execution_trace = []
    
    def forward(self, x, sigma, budget=None):
        """
        Adaptive forward pass with dynamic graph construction.
        
        Args:
            x: Input tensor
            sigma: Current noise level
            budget: Optional compute budget (max blocks to run)
        
        Returns:
            output: Processed tensor
            trace: Execution trace for analysis
        """
        trace = {'blocks_run': [], 'skipped': [], 'looped': []}
        
        for i, block in enumerate(self.blocks):
            # Check if we have budget
            if budget and len(trace['blocks_run']) >= budget:
                trace['skipped'].append(i)
                continue
            
            # Compute confidence
            confidence = self.router.get_confidence(x, sigma)
            
            # Quality gate check
            if self.quality_gate.should_skip(x, sigma, confidence):
                trace['skipped'].append(i)
                continue
            
            # Run block
            x = block(x, sigma)
            trace['blocks_run'].append(i)
            
            # Check if we should loop back
            if self.quality_gate.needs_refinement(x, sigma):
                # Find which previous block to revisit
                revisit = self.quality_gate.select_refinement_block(x)
                if revisit is not None:
                    x = self.blocks[revisit](x, sigma)
                    trace['looped'].append((i, revisit))
        
        return x, trace
```

### Execution Modes

#### Sequential Mode
```
x → Block0 → Block1 → Block2 → output
```

#### Parallel Mode
```
x → Block0 ─┬─→ merge → output
       └→ Block1 ─┘
```

#### Adaptive Mode
```
x → Block0 → [confident?] → yes → output
                     ↓ no
              Block1 → [confident?] → yes → output
                               ↓ no
                        Block2 → output
```

#### Loop Mode
```
x → Block0 → Block1 → [needs refinement?] → yes → Block0 → output
                                        ↓ no
                                   output
```

### Loop Graph with Skip Connections

```python
class LoopedGraphTransformer(nn.Module):
    """Transformer with dynamic loop graph and skip connections."""
    
    def __init__(self, num_blocks, hidden_size, max_iterations=10):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_size) for _ in range(num_blocks)
        ])
        self.halting = nn.Linear(hidden_size, 1)
        self.max_iterations = max_iterations
        
        # Skip connection weights (learnable)
        self.skip_weights = nn.Parameter(torch.ones(num_blocks, num_blocks) * 0.1)
    
    def forward(self, x):
        batch_size = x.shape[0]
        device = x.device
        
        # Halting probabilities
        halting_probs = torch.zeros(batch_size, device=device)
        outputs = torch.zeros_like(x)
        
        # Skip connection accumulator
        skip_accum = torch.zeros_like(x)
        
        for iteration in range(self.max_iterations):
            # Compute halting probability
            h = self.halting(x.mean(dim=1))
            p = torch.sigmoid(h).squeeze(-1)
            
            # Update outputs for non-halted samples
            active = halting_probs < 0.99
            if not active.any():
                break
            
            # Run active blocks
            block_idx = iteration % len(self.blocks)
            block_output = self.blocks[block_idx](x)
            
            # Accumulate weighted outputs
            weight = (1 - halting_probs) * p
            outputs = outputs + weight.unsqueeze(1).unsqueeze(1) * block_output
            
            # Skip connections
            skip_weight = self.skip_weights[block_idx, :]
            skip_accum = skip_accum + block_output * skip_weight.mean()
            
            halting_probs = halting_probs + weight
        
        # Add skip connection accumulation
        outputs = outputs + skip_accum
        
        return outputs
```

### Confidence-Based Early Exit

```python
class ConfidenceEarlyExit:
    """Early exit based on confidence threshold."""
    
    def __init__(self, threshold=0.9):
        self.threshold = threshold
    
    def should_exit(self, output, sigma):
        """Check if output is good enough to exit early."""
        # Compute confidence score
        confidence = self.compute_confidence(output, sigma)
        
        if confidence > self.threshold:
            return True, confidence
        
        return False, confidence
    
    def compute_confidence(self, output, sigma):
        """Compute confidence score for output quality."""
        # Signal-to-noise ratio
        signal_power = (output ** 2).mean()
        noise_power = (sigma ** 2).mean() + 1e-8
        snr = signal_power / noise_power
        
        # Normalize to [0, 1]
        confidence = 1.0 - torch.exp(-snr)
        
        return confidence
```

## Quality Gate

Moved: see [Quality Gate](Quality-Gate.md). (The Python gate/threshold spec and the unsourced Performance Impact table that stood here were removed in the 2026-12-15 docs audit.)

---

## References

- Universal Transformers (Dehghani et al., 2019)
- PonderNet (Banino et al., 2021)
- Looped Transformers (Fan et al., 2025)
- Knowledge Distillation (Hinton et al., 2015)
