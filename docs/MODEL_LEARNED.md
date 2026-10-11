# Learned model interfaces

The prespecified small models share the same modules and parameter counts:
a linear encoder of flattened numeric values and explicit missingness flags,
asset identity embedding, one 32-dimensional four-head attention block,
64-dimensional feedforward layer, layer norms, and an ordered quantile head.
No dropout is used. Missing values are replaced with standardized zero and
retain an explicit flag. IDs are integer vocabulary positions; when assets are
reordered callers must reorder their IDs as well.

The counts match nominal parameters, not effective capacity: with one self key,
independent attention weights are always one, so its query/key projections
cannot affect predictions. Joint attention activates those interactions.
This inherent mask difference is a limitation of the architectural comparison.

The independent variant permits diagonal attention only. The joint variant
permits each available asset query to attend every available asset key.
Unavailable assets have zero final outputs and cannot influence available ones.
Their inert diagonal fallback prevents all-masked softmax NaNs. This attention
is bidirectional within simultaneously available numerical asset tokens, a
small-model experiment separate from the causal pretrained backbone.

The head predicts a median, lower .1 quantile, and upper .9 quantile using
positive softplus offsets. Normalized pinball loss averages the three quantiles
then balances nonempty horizons. Targets and forecasts remain in the same units;
only loss residuals divide by caller-supplied fit-only positive horizon scales.
Invalid targets, including masked NaNs, are excluded before arithmetic.

`Phi4ForecastModel` accepts the actual frozen hidden-state backbone from the
loaded Microsoft Phi-4 causal LM (`causal_lm.model`). It rejects vocabulary-logit
wrappers and reads hidden size from actual configuration. The caller owns model
loading, exact checkpoint/revision, quantization, device placement, and GPU
admission. No LoRA, downloads, or GPU launches occur in the wrapper.

Each asset/scale grid cell becomes a numerical token with explicit missingness,
asset identity, and scale-position embeddings. The fixed available scale tokens
are cycled deterministically to the requested 16, 32, or 64 context-token budget;
repeated tokens do not add history or information. The context sequence is
followed by one learned asset readout query per asset. The original causal
backbone retains its own causal mask; its all-ones padding mask exposes each
readout to all preceding numerical context. Later readouts can also attend
earlier readouts, so Phi-4 readouts are intentionally order-sensitive. No
bidirectional override is installed.

The backbone runs with `use_cache=False` and returns hidden states only.
Freezing parameters does not disable autograd: encoder gradients pass through
the frozen layers, without `no_grad` or detached activations. Context casts to
the backbone floating dtype and hidden readouts cast back to the head dtype
remain differentiable. Nonreentrant gradient checkpointing, if needed, is
configured by the training/systems owner outside this wrapper.

Fake CPU backbones can validate interfaces, masking expectations, and gradient
connectivity. They do not establish actual Phi-4 14B quantized training or VRAM
feasibility. That requires the separately admitted actual-backbone probe and
independent QA.
