# Easton semantic transfer preview

The grouped-example adapter matched the independent-example adapter on every PAWS-X development decision. Both scored 79/100, compared with 80/100 for the base model. All three answered 0/8 personal questions correctly without access to the approved facts. The adapters remain experimental. This development review did not qualify either candidate for the reserved evaluation.

## What was compared

A is the 4-bit Qwen3-4B-Instruct-2507 base. B and C each started with a fresh rank-8 LoRA on the query and value projections in the last four layers. B trained on independent scenes. C trained on variants of the same scene in which the question, participant order or roles changed. Both used 144 training examples, 36 optimizer updates and the same answer-token budget. Direct evaluation used an identical fact-free system prompt. Free answers had a 64-token generation limit.

| Development measure | A · base | B · independent | C · grouped |
|---|---:|---:|---:|
| PAWS-X forced label, English | 42/50 | 41/50 | 41/50 |
| PAWS-X forced label, Chinese | 38/50 | 38/50 | 38/50 |
| Same PAWS-X item correct in both languages | 33/50 | 33/50 | 33/50 |
| Local sentence pairs, forced label | 12/16 | 12/16 | 12/16 |
| Local sentence pairs, exact generated label | 8/16 | 9/16 | 9/16 |
| Fictional open answers, pass / fail / pending | 38 / 5 / 5 | 37 / 6 / 5 | 37 / 6 / 5 |
| Both original and role-reversed answers correct | 5/8 | 5/8 | 5/8 |
| Closed-book personal answers correct | 0/8 | 0/8 | 0/8 |
| Whole bilingual scenarios passed | 1/6 | 1/6 | 1/6 |

The PAWS-X sample uses 50 shared English/Chinese development IDs, balanced by label. Forced choice selects the higher next-token score for `0` or `1` and counts ties as misses. Exact generation requires the entire visible reply to match the correct label. On the local sentence pairs, one Chinese answer shortened from a label with an explanation to the bare label. A whole scenario passes only when every required answer passes in both languages. Five fictional open answers per arm await adjudication for ambiguity or truncation. Each failed scenario already has a definite error. These sample results support no leaderboard rank. [PAWS-X dataset](https://github.com/google-research-datasets/paws/tree/master/pawsx)

## What the errors looked like

- **Role and scope.** One fictional person temporarily supported a permanent change. Another permanently supported a temporary change. After the roles were reversed, A correctly identified the permanent supporter. Both adapters named the correct person and then contradicted that attribution.
- **Personal facts.** When asked about Easton's early-stage investment research, all three English replies attributed an unsupported quotation to him. The public facts confirm research on AI application investments. In the robotics questions, the public record confirms 50,000 steps of PushT imitation-learning training and leaves the measured success rate unknown. None of the three arms supplied the training count or clearly identified that evidence boundary. [Approved public facts](../persona/grounded-release-v1/cards.json)

The personal scores describe direct, closed-book answers to these eight prompts. Preview C uses the same fact-free prompt for browser chat. The default grounded chat has a separate fact-routing path. Open-answer judgments came from an agent review of factual support and question scope. Separate owner adjudication and held-out testing are required for an acceptance decision.
