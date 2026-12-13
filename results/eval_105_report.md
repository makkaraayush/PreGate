# PreGate 105-Prompt Multi-Domain Benchmark & Routing Report

Evaluated across all 105 categorized prompts ([`scripts/07_eval_105.py`](../scripts/07_eval_105.py)) on **OLMoE-1B-7B-0924-Instruct** (`K=16` VRAM slots/layer across offloaded `L2-L15`, `Temp=0.2`, `repetition_penalty=1.10`, `no_repeat_ngram_size=8`, isolated single-turn context).

## Aggregate Runtime Telemetry

* **Prompts Completed:** `105 / 105` (`51,964` total tokens generated in `1,396.6s`)
* **Mean Overall Throughput:** `37.30 tok/s` (`+30.1%` vs. prior v1 `28.68 tok/s`; peak domain throughput `40.35 tok/s` in Mathematics)
* **Mean Decode Cache Hit Rate (`L2-L15`):** `86.39%` (domain range `83.40%` Creative Writing to `89.36%` Mathematics)
* **Mean Deep-Layer Hit Rate (`L13-L15`):** `86.36%` (domain range `81.75%` Creative Writing to `90.02%` Mathematics)
* **Aggregate Async Prefetch DMA Overlap:** `98.65%` (`596,023.4 ms` scheduled async H2D DMA transfers vs. `8,050.41 ms` exposed `wait_event` barrier stall)
* **Max Peak Reserved VRAM:** `5.54 GiB` across long generations up to `1,171` tokens (vs. `13.91 GiB` Stock resident baseline during decode / `14.41 GiB` prior peak)
* **Runtime Anomalies (`empty_reply`, `whitespace_flood`, `role_leak`, `line_repeat_loop`, `hit_max_tokens`):** `0` across all 105 prompts (`flagged_ids: []`)

---

## Per-Domain Performance & Expert Specialization

| Domain | Mean Tokens | Throughput (tok/s) | Decode Hit (%) | L13-L15 Hit (%) | Async DMA Overlap (%) | Peak VRAM (GiB) | Top Activated Experts (`L2-L15`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| CS & Software | 483.8 | 38.69 | 87.94% | 89.25% | 98.82% | 5.53 | `E6, E2, E17, E42, E5` |
| Mathematics | 623.8 | 40.35 | 89.36% | 90.02% | 98.80% | 5.54 | `E17, E2, E5, E35, E6` |
| Physics & Eng | 429.4 | 38.64 | 88.52% | 88.91% | 98.74% | 5.54 | `E35, E17, E5, E38, E57` |
| Bio & Medicine | 480.5 | 37.01 | 86.85% | 87.82% | 98.60% | 5.54 | `E35, E48, E38, E17, E46` |
| Econ & Finance | 462.2 | 38.24 | 87.02% | 86.10% | 98.70% | 5.54 | `E57, E17, E52, E5, E43` |
| Law & Philosophy | 493.0 | 35.45 | 84.06% | 83.53% | 98.67% | 5.54 | `E18, E49, E14, E46, E15` |
| History & Humanities | 474.1 | 36.12 | 84.97% | 84.68% | 98.65% | 5.54 | `E7, E18, E49, E48, E35` |
| Creative Writing | 404.6 | 35.12 | 83.40% | 81.75% | 98.65% | 5.54 | `E21, E22, E14, E50, E25` |
| Practical & Planning | 630.0 | 36.03 | 85.00% | 84.74% | 98.40% | 5.54 | `E52, E48, E9, E1, E32` |
| Synthesis & Traps | 476.7 | 37.38 | 86.65% | 86.62% | 98.63% | 5.54 | `E17, E5, E35, E38, E36` |

---

## Domain Expert Cosine Similarity & Key Routing Findings

1. **STEM vs. Humanities Routing Separation (`L2-L15`):**
   - Lowest pairwise cosine similarity is **`Mathematics <-> Creative Writing` (`0.9164`)** and **`Mathematics <-> Law & Philosophy` (`0.9211`)**.
   - Highest intra-cluster similarity is **`Law & Philosophy <-> History & Humanities` (`0.9911`)** and **`Physics & Eng <-> Econ & Finance` (`0.9889`)** / **`Mathematics <-> Physics & Eng` (`0.9805`)**.
   - Decode cache hit rates track routing concentration closely: structured formal domains (`Mathematics`: `89.36%` hit, `40.35 tok/s`; `Physics & Eng`: `88.52%`, `38.64 tok/s`) reuse hot experts more consistently than divergent creative prose (`Creative Writing`: `83.40%` hit, `35.12 tok/s`).
2. **Multi-Expert Composition (`Synthesis & Traps`):**
   - Cross-domain synthesis prompts correlate strongly with `Physics & Eng` (`0.9932`), `Econ & Finance` (`0.9923`), `Bio & Medicine` (`0.9786`), `History & Humanities` (`0.9782`), and `CS & Software` (`0.9748`), activating broad union sets (`{E17, E5, E35, E38, E36}`) while sustaining `86.65%` decode cache hits (`37.38 tok/s`).
3. **Long-Horizon Stability & Memory Bounds:**
   - Every prompt completed within hard stopping criteria (`max_position_embeddings` budget clamping), peaking at `5.54 GiB` reserved VRAM even on `1,000+`-token outputs (`1,056` tokens in CS, `1,046–1,171` tokens in Mathematics) while maintaining `86.36%` average cache hits in the deepest `L13-L15` layers.
