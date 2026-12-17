# Instructions for coding agents

- Do not mention the AI assistant that wrote or helped with a change anywhere in this repository: no assistant
  names, bylines, "written by" notes, chat, session or artifact links, and no files named after an assistant. This
  holds for code, comments, docstrings, docs, reports, configs and commit messages. The `Co-Authored-By` trailer on
  a commit is the only acknowledgment.
- Before any commit, push, pull request or cluster submission, run the complete regression: `./run_regression.sh
  OUTPUT_DIR` (Julia suite, MPI checks, Python suite, bf16 on a bf16 GPU, cluster runtime tests). Its header says what
  each part runs and where. Report every part's result; a change is tested only when all pass.
- Do not allocate memory per iteration in solver, derivative or forward-model code that runs every LM/CG iteration:
  allocate buffers once (per run or per problem) and reuse them in place, so garbage collection does not grow with the
  iteration count. This includes hidden allocations: slicing and masking (`v[mask]`, `v[a:b]` without `view`),
  broadcasting into new arrays, `copy`/`collect`, and library calls that allocate scratch (e.g. `Base.partialsort!`).
  Check a new hot-path function with `@allocated` inside a function, and keep the per-iteration `alloc=`/`gc=` of the
  inversion log unchanged.
