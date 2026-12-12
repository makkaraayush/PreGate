# PreGate 105-Prompt Multi-Domain Benchmark & Routing Report

Evaluated across all 105 categorized prompts (`scripts/07_eval_105.py`) on **OLMoE-1B-7B-0924-Instruct** (`K=16` VRAM slots/layer, `Temp=0.2`, `repetition_penalty=1.10`, `no_repeat_ngram_size=8`, isolated single-turn context).

## Aggregate Runtime Telemetry

* **Prompts Completed:** `105 / 105` (`47,612` total tokens generated in `1,662.4s`)
* **Mean Decode Throughput:** `28.68 tok/s`
* **Mean Decode Cache Hit Rate (`L4-L15`):** `84.02%`
* **Mean Deep-Layer Hit Rate (`L13-L15`):** `81.72%`
* **Aggregate Async Prefetch DMA Overlap:** `99.65%` (`424,474.2 ms` scheduled async H2D DMA transfers vs. `1,490.54 ms` exposed `wait_event` stall; per-prompt mean `99.65%`, range `99.44%–99.76%`)
* **Max Peak Reserved VRAM:** `6.69 GiB` (vs. `14.41 GiB` unmodified resident baseline)
* **Runtime Anomalies (`empty_reply`, `whitespace_flood`, `role_leak`, `line_repeat_loop`, `hit_max_tokens`):** `0` across all 105 prompts

---

## Per-Domain Performance & Expert Specialization

| Domain | Mean Tokens | Throughput (tok/s) | Decode Hit (%) | L13-L15 Hit (%) | Async DMA Overlap (%) | Top Activated Experts (`L4-L15`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| CS & Software | 420.9 | 30.30 | 85.75% | 84.03% | 99.59% | `E6, E17, E2, E42, E8` |
| Mathematics | 489.5 | 31.20 | 87.35% | 85.94% | 99.55% | `E17, E2, E5, E52, E6` |
| Physics & Eng | 391.9 | 29.90 | 86.58% | 84.32% | 99.62% | `E17, E5, E38, E57, E2` |
| Bio & Medicine | 413.6 | 28.16 | 84.75% | 83.04% | 99.68% | `E38, E48, E35, E34, E20` |
| Econ & Finance | 449.4 | 28.13 | 83.75% | 80.84% | 99.62% | `E5, E17, E57, E46, E43` |
| Law & Philosophy | 511.2 | 27.51 | 81.09% | 77.91% | 99.66% | `E18, E46, E49, E37, E0` |
| History & Humanities | 419.2 | 27.95 | 82.79% | 80.36% | 99.69% | `E18, E0, E49, E37, E44` |
| Creative Writing | 401.6 | 26.77 | 81.16% | 78.55% | 99.70% | `E21, E14, E25, E48, E60` |
| Practical & Planning | 559.8 | 27.43 | 82.73% | 80.49% | 99.69% | `E48, E9, E52, E25, E32` |
| Synthesis & Traps | 469.4 | 29.73 | 84.16% | 81.71% | 99.63% | `E17, E5, E38, E36, E18` |

---

## Domain Expert Cosine Similarity & Key Routing Findings

1. **STEM vs. Humanities Separation (`L4-L15`):**
   - Lowest pairwise cosine similarity is **`Mathematics <-> Creative Writing` (`0.8992`)** and **`Mathematics <-> Law & Philosophy` (`0.9048`)**.
   - Highest intra-cluster similarity is **`Law & Philosophy <-> History & Humanities` (`0.9889`)** and **`Mathematics <-> Physics & Eng` (`0.9815`)**.
   - Cache predictability follows routing entropy directly: structured STEM domains (`Mathematics`: `87.35%` hit, `31.20 tok/s`) reuse concentrated experts far more tightly than open-ended creative prose (`Creative Writing`: `81.16%` hit, `26.77 tok/s`).
2. **Multi-Expert Composition (`Prompts 95-105`):**
   - Cross-domain `Synthesis & Traps` correlates simultaneously with `Econ & Finance` (`0.9920`), `Physics & Eng` (`0.9886`), `Bio & Medicine` (`0.9785`), `Law & Philosophy` (`0.9755`), and `CS & Software` (`0.9627`), activating union sets `{E17, E5, E38, E36, E18}` while sustaining `84.16%` decode cache hits (`29.73 tok/s`).
3. **Bugs Found & Fixed During Audit:**
   - **Persona Bleed (`05_chat.py`):** Injecting `"PreGate Assistant powered by OLMoE..."` in the system prompt bled into unrelated creative tasks (e.g., making `"PreGate Assistant"` the protagonist of Prompt 77's heist story). Replaced with a neutral assistant system prompt.
   - **Small-Model Reasoning Boundaries (`OLMoE-1B-7B-Instruct`, ~1B active):** PreGate ran all 105 prompts with zero truncation/loop bugs, while the underlying 1B-active checkpoint exhibited expected small-model limitations on hard traps/constraints: failed strict `'e'`-lipogram constraint (`370` `'e'` characters in Prompt 77), gave wrong arithmetic on Bat-and-Ball (`$0.30` instead of `$0.05` in Prompt 92), hallucinated HTTP `418` as DNS failure after naming `"I'm a Teapot"` (Prompt 1), differentiated `ln(x^2)` as `ln(x)*ln(x)` (Prompt 11), gave `1.76` teaspoons per tablespoon (Prompt 81), accepted the false `"Treaty of Westphalia of 1815"` premise as `"Congress of Vienna"` without flagging `1648` (Prompt 100), and picked only single meanings for ambiguous queries (`fork` -> physical fork in Prompt 89; `Mercury` -> planet in Prompt 90).
