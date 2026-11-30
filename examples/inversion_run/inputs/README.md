Replace the expected input filenames in this directory with symlinks to
permanent scientific assets. See the parent `README.md` for the complete list.

For the portable analytic LM example, link an LTE EOS table whose metadata matches
the requested EOS model, initial atmosphere, H/Ca atoms, partition functions and
observations with the two configured H/Ca spectral regions. The default joint factory
also needs both H and Ca checkpoints. Production Kurucz line lists are used by the
mixed L-BFGS example, not by the analytic LM example.

An Hα-only run can use the dedicated factory
[model_factory_halpha.jl](../../../FFNOInversion.jl/scripts/model_factory_halpha.jl),
which requires only the H checkpoint/atom plus EOS and partition-function assets.
Keep its observation regions and configuration H-only as well. See the
[LM example](../inversion_lm.toml) and
[Hyades/Eagle7 guide](../../../FFNOInversion.jl/docs/hyades-batched-lm.md).
