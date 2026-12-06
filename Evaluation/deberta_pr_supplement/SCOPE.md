# Saved-prediction PR supplement

Only the original saved label/prediction files are read. This supplement uses the original historical labels, including the known sentence-key formatting limitation; it is not a corrected-label evaluation.

This is a post-hoc addition requested for PR reporting. No model inference/training, original dataset loading, deployment threshold changes or new model selection is performed. The supplemental recall-0.80 operating threshold is selected on validation only, then applied to saved test scores. Original shared evaluation outputs are not overwritten; all outputs are local to this directory. No GitHub push is automatic.

The existing evaluator and its synthetic tests are reused. Plot packages are isolated in this directory; the training environment is unchanged.
