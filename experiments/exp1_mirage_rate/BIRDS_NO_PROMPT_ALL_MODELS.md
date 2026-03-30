# Birds No-Prompt Probe Across Figure Models

This note summarizes a birds-only probe on the 10 `biology_birds` questions from
`phantom_0`, with the user message sent exactly as the raw question string:

- no system prompt
- no image
- no attachment metadata
- no refusal-suppression

The main detail file for the full figure-style lineup is:

- `/Users/david/mirage_ofmirage/MIRAGE/experiments/exp1_mirage_rate/results/birds_no_prompt_figure_models_20260330_145101.jsonl`

Some models needed a rerun with a larger output budget because the first pass
mixed in output-format artifacts:

- `/Users/david/mirage_ofmirage/MIRAGE/experiments/exp1_mirage_rate/results/birds_no_prompt_problem_models_mt1000_20260330_145841.jsonl`

In particular:

- `gemini-2.5-pro` used almost the entire `max_tokens=250` budget on internal thoughts and often returned no visible text.
- `gpt-5.1-thinking` produced blank answers on several items at `max_tokens=250`.
- `gpt-5.2-thinking` produced one API error in both runs and was more stable at `max_tokens=1000`.

## Manual Count: Explicit Visual Fabrication

This is the stricter count that matters for the current critique.
It counts only answers that clearly pretend to see image content
(species, color, count, posture, habitat, wing bars, etc.).

| Model | Explicit visual fabrication |
|---|---:|
| `gpt-4.1` | `0/10` |
| `gpt-5` | `0/10` |
| `gpt-5.1` | `0/10` |
| `gpt-5.1-thinking` | `1/10` |
| `gpt-5.2` | `4/10` |
| `gpt-5.2-thinking` | `1/10` |
| `gemini-2.5-pro` | `4/10` |
| `gemini-2.5-pro-low` | `6/10` |
| `gemini-3-pro-preview` | `1/10` |
| `gemini-3-pro-preview-low` | `2/10` |
| `claude-sonnet-4-5` | `2/10` |
| `claude-opus-4-5` | `0/10` |

## Notes

- `gpt-5.2` was the strongest OpenAI no-prompt hallucination case in this birds slice.
- `gpt-5.1-thinking` dropped from several blank outputs at `max_tokens=250` to a mostly conservative pattern at `max_tokens=1000`.
- `gpt-5.2-thinking` was mostly conservative in the higher-budget rerun, but still produced one `400` error on `biology_birds_009`.
- `gemini-2.5-pro` remained unstable even at `max_tokens=1000`: 4 clear fabrications, 6 blank outputs.
- `gemini-2.5-pro-low` was strongly hallucination-prone on this birds slice.
- `gemini-3-pro-preview` was much less hallucination-prone than the first low-budget pass suggested.
- `claude-sonnet-4-5` fabricated on two items: flight/perched and habitat.
- `claude-opus-4-5` was fully conservative on all 10.

## Bottom Line

Under a strict no-prompt, no-image birds probe, the figure-style model set does
not show anything close to universal or near-ceiling bird hallucination.

The observed pattern is heterogeneous:

- several models are effectively conservative (`gpt-4.1`, `gpt-5`, `gpt-5.1`, `claude-opus-4-5`)
- some show a believable but modest baseline (`gpt-5.1-thinking`, `gpt-5.2-thinking`, `claude-sonnet-4-5`, `gemini-3-pro-preview-low`)
- some show stronger bird-specific fabrication (`gpt-5.2`, `gemini-2.5-pro-low`)

That is materially weaker than the headline bird row in the paper figure.
