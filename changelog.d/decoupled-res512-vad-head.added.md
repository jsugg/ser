- Add backward-compatible safe `.ser` artifact support, pure-NumPy `SafeClassifier` inference,
  residual bias folding, and deterministic PyTorch training for decoupled ResNet (`LN+GELU`)
  categorical heads (`head_architecture: "res_ln_gelu"`) and standalone `LN+GELU -> tanh`
  continuous VAD trunks (`vad_trunk: "ln_gelu_tanh"`), gated by fail-closed `required` manifest
  extensions while keeping default MLP `.ser` artifacts byte-identical.
