# Instructions for coding agents

- Do not mention the AI assistant that wrote or helped with a change anywhere in this repository: no assistant
  names, bylines, "written by" notes, chat, session or artifact links, and no files named after an assistant. This
  holds for code, comments, docstrings, docs, reports, configs and commit messages. The `Co-Authored-By` trailer on
  a commit is the only acknowledgment.
- Before any commit, push, pull request or cluster submission, run the complete regression: `./run_regression.sh
  OUTPUT_DIR` (Julia suite, MPI checks, Python suite, bf16 on a bf16 GPU, cluster runtime tests). Its header says what
  each part runs and where. Report every part's result; a change is tested only when all pass.
