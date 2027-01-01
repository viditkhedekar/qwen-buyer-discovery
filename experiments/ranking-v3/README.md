# Qwen shortlist ranking experiment

This experiment continues the supervised Qwen3-0.6B LoRA checkpoint. It trains the model to pick a candidate from a group for one seller or withhold the batch. The reward is +1 for a matching open bid, +0.4 for a potentially relevant item to verify, −1.5 for a bad match and zero for withholding. The original splits, agent and adapters are preserved.

The newly held-out procurement sample has 105 archived candidates from buyers and project IDs absent from the previous dataset. Its labels come from procurement status, deadlines and scope rules. It measures agreement with those rules on past snapshots. The additional challenge has eight source-linked, manually assessed examples or tender records chosen to include ambiguous expansion news and awarded equipment. It is small and is intended as a reality check.

| Check | Supervised | RL ranking |
| --- | --- | --- |
| Previous procurement holdout, useful in shortlisted 30 | 16 | 17 |
| Fresh procurement holdout, useful in shortlisted 29 | 27 | 26 |
| Additional source-reviewed challenge, useful in shortlisted 4 | 2 | 1 |
| Fresh procurement with wider shortlists, useful in 55 | 38 | 36 |

The fresh procurement set contained 40 useful candidates. Increasing the supervised shortlist from 29 to 55 raised recall from 67.5% to 95% and reduced precision from 93.1% to 69.1%. The warm local scorer processed 315 candidate evaluations at about 49 per second. That measures model scoring alone and excludes sourcing, research and verification.

The supervised checkpoint remains the stronger choice for this evaluation. This experiment fine-tunes the small ranker and leaves the separate 4B discovery model as is. No schedule was enabled.

The included archived procurement snapshots are sourced from the [Open Contracting Partnership's Find a Tender archive](https://data.open-contracting.org/en/publication/41) under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Private-sector rows are paraphrased summaries of publicly linked announcements. The training scripts require the repository's Apple Silicon MLX environment. The Qwen3-0.6B base weights download separately from [Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B) under Apache 2.0.

From this directory, run `../../.venv/bin/python rank_rl.py --output reproduction` to emit a candidate adapter in a new directory. Run `../../.venv/bin/python compare_challenge.py` to evaluate the two shipped adapters and regenerate the challenge report.
