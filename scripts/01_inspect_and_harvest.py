"""
Stage 1: Inspect OLMoE-1B-7B-0924 module hierarchy and harvest multi-tap hidden states
(Layer 1, Layer 6, Layer 11) along with ground-truth top-8 MoE routing decisions for
Layers 2 through 15 across an expanded 24,000+ token multi-domain corpus.

Outputs:
    scout_dataset.pt -> dict with:
        - "X"     : torch.float16 tensor [N, 2048] (Layer 1 output -> ScoutNet)
        - "X_mid" : torch.float16 tensor [N, 2048] (Layer 6 output -> MidGuard)
        - "X_deep": torch.float16 tensor [N, 2048] (Layer 11 output -> DriftGuard)
        - "Y"     : torch.uint8 multi-hot tensor [N, 14, 64] (1 at 8 active experts for L2..L15)
        - "meta"  : metadata dict (model_id, layer range, token counts, domain breakdown)
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from typing import Any

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "allenai/OLMoE-1B-7B-0924"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(REPO_ROOT, "checkpoints", "scout_dataset.pt")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
SCOUT_INPUT_LAYER = 1
MID_GUARD_LAYER = 6
DRIFT_GUARD_LAYER = 11
TARGET_LAYERS = list(range(2, 16))  # Layers 2..15 (14 offloaded MoE layers)
NUM_EXPERTS = 64
TOP_K = 8
MAX_SEQ_LEN = 256
TARGET_TOKENS = 24_000


def build_diverse_prompts() -> list[tuple[str, str]]:
    """
    Build 50 diverse, multi-paragraph prompts spanning coding, math, creative writing,
    factual QA, and WikiText encyclopedia excerpts (~200-256 tokens each -> ~10k+ tokens).
    """
    coding_prompts = [
        (
            "coding",
            "Write a production-grade Python asyncio connection pool for PostgreSQL that "
            "supports bounded queue backpressure, exponential backoff retries with jitter, "
            "per-connection health checks using lightweight SELECT 1 probes, and graceful "
            "drain on SIGTERM. Explain every synchronization primitive used (asyncio.Lock, "
            "asyncio.Semaphore, asyncio.Event) and trace how a deadlock could occur if a "
            "coroutine acquires two locks in opposite order during pool shutdown. Include "
            "complete type annotations, unit test cases using pytest-asyncio, and analyze "
            "the amortized O(1) cost of checkout and return operations under high concurrency.",
        ),
        (
            "coding",
            "Implement a thread-safe lock-free ring buffer (single-producer, single-consumer) "
            "in modern C++20 using std::atomic with explicit memory_order_acquire and "
            "memory_order_release semantics. Contrast why memory_order_relaxed is unsafe for "
            "publishing the write index on ARM64 vs x86-64 TSO architectures, and show how to "
            "prevent false sharing between the head and tail cache lines using alignas(64). "
            "Finally, write a microbenchmark comparing throughput against a std::mutex queue "
            "for 64-byte payloads across 10 million messages.",
        ),
        (
            "coding",
            "Write a CUDA C++ kernel that performs tiled matrix multiplication C = A * B using "
            "shared memory tiles of size 32x32 with bank-conflict-free padding, and then fuse "
            "a row-wise Softmax reduction using warp-level shuffle intrinsics (__shfl_down_sync). "
            "Explain warp divergence, global memory coalescing, occupancy limits imposed by "
            "register pressure per thread, and how asynchronous cp.async copies hide HBM latency "
            "on modern NVIDIA GPUs. Provide host-side launch configuration and error checking.",
        ),
        (
            "coding",
            "Design a Rust library implementing an LSM-tree storage engine with a SkipList "
            "memtable, write-ahead log (WAL) with CRC32 checksums per frame, SSTable block "
            "indexes, and Bloom filters to skip disk reads for nonexistent keys. Explain how "
            "Rust's ownership and lifetime rules prevent iterator invalidation during concurrent "
            "leveled compaction, and trace the exact read path across memtable, immutable "
            "memtable, and L0-L3 SSTables with binary search over block restart points.",
        ),
        (
            "coding",
            "Explain how PyTorch's autograd engine constructs a dynamic directed acyclic graph "
            "(DAG) during the forward pass, stores saved_tensors via SavedVariable hooks to "
            "detect in-place version counter mutations, and executes backward() in topological "
            "reverse order using a multi-threaded C++ engine. Write a custom torch.autograd.Function "
            "implementing memory-efficient SwiGLU activation that recomputes intermediate gates "
            "during backward instead of storing them in VRAM, and verify gradients with gradcheck.",
        ),
        (
            "coding",
            "Write a complex PostgreSQL analytical query using recursive CTEs, window functions "
            "(LAG, LEAD, SUM OVER RANGE BETWEEN), and JSONB aggregation to detect multi-hop "
            "fraudulent money-laundering cycles across a graph of bank transfers within sliding "
            "24-hour windows. Explain how the query planner chooses between Hash Join, Merge Join, "
            "and Nested Loop Join, why a covering B-tree index with INCLUDE columns enables an "
            "Index-Only Scan, and how EXPLAIN (ANALYZE, BUFFERS) reveals shared buffer cache misses.",
        ),
        (
            "coding",
            "Implement a custom HuggingFace PyTorch inference cache manager that allocates pinned "
            "host memory buffers via torch.empty(..., pin_memory=True), maintains an LRU cache of "
            "expert weight tensors on the GPU, and overlaps host-to-device DMA transfers on a "
            "secondary torch.cuda.Stream with compute on the default stream. Explain why "
            "stream.wait_stream() or torch.cuda.Event.record() is mandatory to avoid read-after-write "
            "data races, and why pageable host memory forces CUDA into synchronous staging copies.",
        ),
        (
            "coding",
            "Build a TypeScript React state-machine hook using useReducer and discriminated unions "
            "to coordinate optimistic UI updates, WebSocket reconnection with heartbeat ping/pong, "
            "and out-of-order server sequence reconciliation for a collaborative code editor. "
            "Explain why stale closures occur in React event listeners, how Operational Transformation "
            "or CRDT LWW-element-sets resolve concurrent edits without central locks, and write tests "
            "simulating dropped packets and duplicate sequence numbers.",
        ),
        (
            "coding",
            "Write a Linux eBPF program in C (using libbpf CO-RE) attached to tcp_v4_connect and "
            "kretprobe/tcp_sendmsg that measures per-PID tail latency histograms in kernel space "
            "using BPF_MAP_TYPE_PERCPU_HASH and exports aggregated percentiles to user space via "
            "a BPF ring buffer. Explain why the eBPF verifier rejects unbounded loops and arbitrary "
            "pointer arithmetic, how BTF makes struct offsets portable across kernel versions, and "
            "contrast ringbuf overhead against perf_event_array.",
        ),
    ]

    math_prompts = [
        (
            "math",
            "Prove rigorously that every real symmetric n x n matrix A is orthogonally "
            "diagonalizable: A = Q Lambda Q^T, where Q is orthogonal and Lambda is real diagonal. "
            "First prove that all eigenvalues of A are real using the complex inner product "
            "<Ax, x> = <x, A^T x>. Then prove that eigenvectors corresponding to distinct "
            "eigenvalues are orthogonal, and complete the proof by induction on dimension n using "
            "an invariant orthogonal complement subspace. Finally, connect this to PCA.",
        ),
        (
            "math",
            "Derive the Kullback-Leibler divergence D_KL(P || Q) between two multivariate Gaussian "
            "distributions N(mu_1, Sigma_1) and N(mu_2, Sigma_2) in R^d from first principles. "
            "Show every algebraic step involving trace cyclicity tr(ABC) = tr(CAB), log-determinants, "
            "and expectations of quadratic forms E[x^T M x] = tr(M Sigma) + mu^T M mu. Explain why "
            "KL divergence is asymmetric, how forward vs reverse KL produces mode-covering vs "
            "mode-seeking behavior in variational inference, and derive the ELBO.",
        ),
        (
            "math",
            "Solve the damped harmonic oscillator differential equation m x'' + c x' + k x = F_0 cos(omega t) "
            "for all three damping regimes: underdamped (zeta < 1), critically damped (zeta = 1), "
            "and overdamped (zeta > 1). Derive the homogeneous solution using characteristic roots, "
            "find the steady-state particular solution via complex phasors, and compute the exact "
            "resonant frequency that maximizes steady-state amplitude as a function of the damping ratio.",
        ),
        (
            "math",
            "Use the Karush-Kuhn-Tucker (KKT) optimality conditions to solve the constrained convex "
            "optimization problem: minimize (1/2) ||w||_2^2 subject to y_i (w^T x_i + b) >= 1 for all i, "
            "which defines the hard-margin Support Vector Machine. Formulate the Lagrangian, take "
            "partial derivatives with respect to w and b to derive the dual quadratic program, "
            "state complementary slackness carefully, and prove why only support vectors lying on the "
            "margin have nonzero dual variables alpha_i.",
        ),
        (
            "math",
            "Prove Bayes' theorem and analyze a multi-stage Bayesian updating problem involving a rare "
            "medical condition with prior prevalence p = 0.002 and a diagnostic test having 99% "
            "sensitivity and 97% specificity. Compute the exact posterior probability after one positive "
            "test, then derive the closed-form posterior odds after k independent conditionally "
            "identical positive tests. Explain the base-rate fallacy using log-odds (Bayes factors) "
            "and compute the Shannon entropy reduction from prior to posterior.",
        ),
        (
            "math",
            "Prove Euler's totient theorem a^phi(n) === 1 (mod n) for gcd(a, n) = 1 using Lagrange's "
            "theorem on the multiplicative group (Z/nZ)*. Then use the Chinese Remainder Theorem to "
            "prove RSA correctness: why (m^e)^d === m (mod p*q) holds even when gcd(m, p*q) > 1. "
            "Work out a complete numerical example with p = 61, q = 53, e = 17, compute d via the "
            "Extended Euclidean Algorithm, and verify decryption using repeated squaring.",
        ),
        (
            "math",
            "Derive the closed-form solution of a continuous-time Markov chain with three states "
            "governed by the Kolmogorov forward equation dP/dt = P(t) Q, where Q is the infinitesimal "
            "generator matrix. Prove that each row of Q sums to zero, find the stationary distribution "
            "pi satisfying pi Q = 0 and sum(pi) = 1, and analyze the spectral gap between 0 and the "
            "second-largest real eigenvalue to bound the mixing time of the chain.",
        ),
        (
            "math",
            "Prove that the expectation of the maximum of n independent standard normal random "
            "variables Z_1, ..., Z_n satisfies E[max_i Z_i] <= sqrt(2 ln n) using Jensen's "
            "inequality and the Chernoff-Cramer bounding method on exp(lambda max_i Z_i). Then "
            "prove the matching lower bound of order sqrt(2 ln n) as n -> infinity, and show how "
            "this concentration bound underpins Rademacher complexity and generalization bounds in "
            "statistical learning theory.",
        ),
        (
            "math",
            "State and prove the Cauchy-Schwarz inequality in an arbitrary inner product space, "
            "identifying the exact necessary and sufficient condition for equality. Then apply it "
            "twice to prove the triangle inequality, derive the angle between high-dimensional random "
            "vectors, and explain why two independent isotropic Gaussian vectors in R^2048 are "
            "nearly orthogonal with overwhelming probability (concentration of measure on the sphere).",
        ),
    ]

    creative_prompts = [
        (
            "creative",
            "Write the opening chapter of a hard science-fiction novel set aboard an interstellar "
            "generation ship whose navigation AI has quietly noticed a 0.004-arcsecond discrepancy "
            "in pulsar timing beacons after passing through an uncharted dark-matter filament. "
            "Contrast the sterile hum of the cryogenic observation deck with the protagonist's "
            "memory of rainfall on Earth, weave authentic orbital mechanics details into the "
            "dialogue with the chief astrogation engineer, and end on a quiet, chilling discovery.",
        ),
        (
            "creative",
            "Compose a noir detective monologue set in a rain-slicked 1940s port city where a "
            "retired telegraph operator hires the investigator to trace an encrypted maritime "
            "dispatch that arrived thirty years too late. Use sharp sensory imagery—wet wool, "
            "sodium streetlights reflecting on harbor oil, the metallic click of a brass key—and "
            "build atmospheric tension as the detective enters an abandoned customs warehouse.",
        ),
        (
            "creative",
            "Write a vivid historical fiction scene set in 1687 London inside a candlelit coffeehouse "
            "near Fleet Street, where an apprentice clockmaker overhears Edmond Halley and Robert "
            "Hooke arguing fiercely over inverse-square planetary orbits and printing costs for "
            "Principia Mathematica. Capture period speech rhythms, ink-stained manuscripts, the smell "
            "of roasted Turkish coffee, and the apprentice's sudden realization about gear ratios.",
        ),
        (
            "creative",
            "Draft a lyrical short story told from the perspective of an ancient coastal lighthouse "
            "lens crafted by Augustin-Jean Fresnel in 1823, watching two centuries of wooden clippers, "
            "iron steamships, wartime blackouts, and modern satellite transponders pass across the "
            "stormy North Atlantic horizon. Emphasize how the stepped glass prisms bend scattered "
            "flame into a single coherent beam cutting through salt fog.",
        ),
        (
            "creative",
            "Write an intense dialogue-driven courtroom thriller scene in which a forensic acoustic "
            "engineer cross-examines an expert witness over a 14-millisecond phase discontinuity in "
            "a purportedly unedited emergency dispatch recording. Balance technical rigor about "
            "electric network frequency (ENF) hum harmonics with dramatic pacing as the gallery "
            "realizes the timestamp metadata was fabricated.",
        ),
        (
            "creative",
            "Describe a bustling night market in an imaginary subterranean city carved beneath a "
            "glacial rift, powered by geothermal steam vents and bioluminescent moss lanterns. "
            "Follow a young glassblower carrying a fragile resonant barometer through crowds of "
            "spice merchants, ice-carvers, and courier automatons as the barometer begins chiming "
            "a warning of an impending pressure shift in the upper ice cavern.",
        ),
        (
            "creative",
            "Write a reflective epistolary story composed of five unsent letters from an aging "
            "botanist tending the Svalbard seed vault during a polar winter to her granddaughter "
            "studying terraforming ecology on Mars. Contrast the frozen permanence of dormant "
            "barley and alpine wildflower seeds at minus eighteen Celsius with the fragile green "
            "shoots struggling inside pressurized regolith greenhouses millions of kilometers away.",
        ),
        (
            "creative",
            "Craft a tense mountaineering narrative describing the final two hundred vertical meters "
            "of a winter ascent up an unclimbed Himalayan granite ridge just before dusk. Focus on "
            "the tactile rhythm of crampon front-points biting blue water ice, spindrift pouring over "
            "the hood, short gasping breaths in thin air, and the unspoken trust along thirty meters "
            "of dynamic climbing rope between two partners.",
        ),
        (
            "creative",
            "Write a whimsical yet poignant fable about a cartographer who maps things people "
            "forget—lost childhood melodies, half-remembered street names, and promises made in "
            "passing trains—until one afternoon a client asks him to chart the exact border "
            "between nostalgia and invention. Use rich metaphor, measured cadence, and a resonant, "
            "bittersweet ending.",
        ),
    ]

    factual_prompts = [
        (
            "factual",
            "Explain in thorough technical detail how PCI Express (PCIe) 4.0 and 5.0 Direct Memory "
            "Access (DMA) works between system DDR5 RAM and a discrete GPU over the root complex. "
            "Cover Transaction Layer Packets (TLPs), 128b/130b encoding overhead, Max Payload Size, "
            "PCIe lane bifurcation, why pinned (page-locked) host memory allows the GPU's copy "
            "engine to DMA directly via physical page addresses, and why pageable memory forces an "
            "extra CPU memcpy into a staging buffer.",
        ),
        (
            "factual",
            "Describe the complete biochemical mechanism of CRISPR-Cas9 genome editing in bacteria "
            "and engineered eukaryotic systems. Explain how crRNA and tracrRNA fuse into a single "
            "guide RNA, why the Cas9 HNH and RuvC nuclease domains require a 5'-NGG-3' Protospacer "
            "Adjacent Motif (PAM) to unwind target duplex DNA, and contrast Non-Homologous End "
            "Joining (NHEJ) vs Homology-Directed Repair (HDR) outcomes in therapeutic editing.",
        ),
        (
            "factual",
            "Give a comprehensive architectural comparison between dense Transformer Feed-Forward "
            "Networks (FFNs) and sparsely gated Mixture-of-Experts (MoE) layers like OLMoE and "
            "Mixtral. Explain how top-k token-choice routing decouples total parameter capacity from "
            "active FLOPs per token, why auxiliary load-balancing loss prevents expert collapse, "
            "how memory-bandwidth limits dominate autoregressive decoding (arithmetic intensity ~1), "
            "and why KV cache grows linearly with context length.",
        ),
        (
            "factual",
            "Explain how modern out-of-order superscalar CPUs execute instructions speculatively "
            "while preserving precise exceptions. Detail register renaming with a Physical Register "
            "File, Reservation Stations, the Reorder Buffer (ROB), TAGE branch prediction, store-to-load "
            "forwarding, and how Spectre v1/v2 side-channel attacks exploit speculative cache fills "
            "even when architectural state is rolled back.",
        ),
        (
            "factual",
            "Trace the physics and engineering of extreme ultraviolet (EUV) lithography at 13.5 nm "
            "wavelength used to pattern sub-3nm semiconductor nodes. Explain how pulsed CO2 lasers "
            "vaporize molten tin droplets into plasma, why refractive glass lenses absorb EUV and "
            "must be replaced by Mo/Si Bragg multilayer mirrors inside ultra-high vacuum, and how "
            "stochastic photon shot noise constrains resist sensitivity and numerical aperture.",
        ),
        (
            "factual",
            "Explain how the Raft consensus algorithm achieves replicated state-machine safety across "
            "unreliable networks. Walk through leader election with randomized timeouts, log matching "
            "and AppendEntries consistency checks, why a leader may only commit entries from its own "
            "term directly by counting a quorum, and how dynamic cluster membership changes avoid "
            "split-brain quorums via joint consensus.",
        ),
        (
            "factual",
            "Summarize the geological evidence and plate-tectonic mechanisms behind the Himalayan "
            "orogeny and Tibetan Plateau uplift. Explain how the closure of the Neo-Tethys Ocean, "
            "continental collision between the Indian and Eurasian plates ~50 million years ago, "
            "crustal thickening, and monsoon erosion coupling shape present-day seismicity and "
            "GPS convergence rates across northern India.",
        ),
        (
            "factual",
            "Explain how NVIDIA Blackwell / Ada / Hopper GPU memory hierarchies are organized from "
            "global GDDR7 or HBM3e down to L2 cache, per-SM L1/shared memory, Tensor Memory "
            "Accelerator (TMA), and warp-level registers. Quantify typical bandwidths and latencies "
            "at each tier, explain why small-batch LLM decoding is severely memory-bandwidth bound, "
            "and describe how Tensor Cores achieve high FLOP/s on BF16 and FP8 GEMMs.",
        ),
        (
            "factual",
            "Provide a clear, rigorous explanation of how atmospheric radiative forcing and ocean "
            "heat uptake regulate Earth's energy imbalance. Detail the infrared absorption bands of "
            "CO2, H2O, and CH4, Planck and lapse-rate feedbacks, ice-albedo amplification in polar "
            "regions, and why deep-ocean thermal inertia delays equilibrium warming by decades.",
        ),
    ]

    prompts: list[tuple[str, str]] = []
    prompts.extend(coding_prompts)
    prompts.extend(math_prompts)
    prompts.extend(creative_prompts)
    prompts.extend(factual_prompts)

    # Pull 14+ diverse encyclopedic passages from WikiText-2 to reach 50 total prompts.
    wikitext_prompts: list[tuple[str, str]] = []
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        buffer_chunks: list[str] = []
        current_words = 0
        for row in ds:
            text = row["text"].strip()
            # Skip empty lines and markdown-like section headers ("= Title =")
            if not text or (text.startswith("=") and text.endswith("=")):
                continue
            buffer_chunks.append(text)
            current_words += len(text.split())
            if current_words >= 200:
                wikitext_prompts.append(("wikitext", " ".join(buffer_chunks)))
                buffer_chunks = []
                current_words = 0
                if len(wikitext_prompts) >= 14:
                    break
    except Exception as exc:
        print(f"[WARN] Could not load WikiText from HuggingFace ({exc}); using fallback prompts.")

    # Fallback factual passages in case WikiText had fewer than 14 chunks or network issue
    fallback_texts = [
        (
            "factual_extra",
            "Explain how Solid-State Drives (SSDs) organize NAND flash into pages, blocks, and dies, "
            "why out-of-place writes require a Flash Translation Layer (FTL) mapping logical LBAs "
            "to physical pages, how garbage collection causes write amplification, and how NVMe "
            "submission/completion queue pairs scale across CPU cores.",
        ),
        (
            "factual_extra",
            "Detail the aerodynamics of transonic swept wings on commercial airliners. Explain "
            "critical Mach number, shock-induced boundary layer separation, why supercritical "
            "airfoils flatten upper-surface pressure peaks to delay wave drag divergence, and how "
            "winglets reduce induced lift-dependent vortex drag.",
        ),
        (
            "factual_extra",
            "Describe the principles of Magnetic Resonance Imaging (MRI) from nuclear spin precession "
            "in a strong B0 field to RF excitation, T1 spin-lattice and T2 spin-spin relaxation, "
            "spatial frequency encoding in k-space via linear gradient coils, and 2D inverse Fourier "
            "reconstruction of soft-tissue contrast.",
        ),
        (
            "factual_extra",
            "Explain how public-key TLS 1.3 handshakes achieve 1-RTT connection setup and forward "
            "secrecy using ephemeral Elliptic Curve Diffie-Hellman (X25519), HKDF key derivation, "
            "AEAD symmetric encryption (AES-GCM / ChaCha20-Poly1305), and X.509 certificate chain "
            "signatures.",
        ),
        (
            "factual_extra",
            "Discuss the metabolic pathways linking glycolysis, the pyruvate dehydrogenase complex, "
            "the citric acid (TCA) cycle, and oxidative phosphorylation across the inner mitochondrial "
            "membrane. Explain how proton-motive force drives ATP synthase rotary catalysis.",
        ),
        (
            "factual_extra",
            "Explain how adaptive Optics systems on ground-based 8-to-30-meter optical telescopes "
            "measure atmospheric wavefront distortion using Shack-Hartmann sensors and sodium laser "
            "guide stars, driving deformable mirrors at kilohertz rates to recover diffraction-limited "
            "angular resolution.",
        ),
        (
            "factual_extra",
            "Describe the evolution of European polyphonic music from medieval organum and Renaissance "
            "imitative counterpoint (Josquin, Palestrina) to Baroque tonal fugues by J.S. Bach, "
            "highlighting voice-leading rules against parallel fifths and invertible counterpoint.",
        ),
        (
            "factual_extra",
            "Explain how modern garbage collectors in managed runtimes combine generational hypothesis "
            "bump-pointer allocation, write barriers / card tables for remembered sets, tri-color "
            "concurrent marking with SATB snapshots, and region-based evacuation to bound pause times.",
        ),
        (
            "factual_extra",
            "Analyze the history and metallurgy of the Bessemer and basic oxygen steelmaking "
            "processes. Explain how blowing high-purity oxygen through molten pig iron oxidizes "
            "excess carbon, silicon, and phosphorus exothermically without external fuel.",
        ),
        (
            "factual_extra",
            "Explain the mathematical and physical principles of GPS / GNSS trilateration, including "
            "CDMA Gold code correlation, ionospheric dual-frequency delay cancellation, ephemeris "
            "broadcasting, and why both special and general relativistic clock corrections are "
            "essential to prevent ~11 km/day positioning drift.",
        ),
        (
            "factual_extra",
            "Describe how lithium-ion batteries store charge via reversible intercalation of Li+ ions "
            "between layered transition-metal oxide cathodes (NMC/LFP) and graphite anodes, the role "
            "of the Solid Electrolyte Interphase (SEI), and mechanisms of lithium plating and thermal "
            "runaway.",
        ),
        (
            "factual_extra",
            "Explain how Zero-Knowledge Succinct Non-Interactive Arguments of Knowledge (zk-SNARKs) "
            "compile arithmetic circuits into R1CS and QAP polynomials, enforce succinct verification "
            "via bilinear elliptic-curve pairings or polynomial commitment schemes (KZG/FRI), and "
            "preserve witness privacy.",
        ),
        (
            "factual_extra",
            "Discuss how ancient Roman hydraulic concrete (opus caementicium) mixed volcanic pozzolan "
            "ash with quicklime and seawater to crystallize durable aluminous tobermorite inside "
            "harbor breakwaters that resisted marine erosion for over two millennia.",
        ),
        (
            "factual_extra",
            "Explain how modern automated weather prediction integrates satellite radiances, radiosonde "
            "profiles, and surface observations using 4D-Var data assimilation to initialize "
            "non-hydrostatic Navier-Stokes grid models and ensemble uncertainty forecasts.",
        ),
    ]

    for item in wikitext_prompts:
        prompts.append(item)
    idx = 0
    while len(prompts) < 50 and idx < len(fallback_texts):
        prompts.append(fallback_texts[idx])
        idx += 1

    return prompts


def inspect_layer_hierarchy(model: AutoModelForCausalLM) -> None:
    """Print the exact PyTorch module tree and tensor specs for model.model.layers[0]."""
    layer0 = model.model.layers[0]
    print("\n" + "=" * 72)
    print("EXACT MODULE HIERARCHY OF model.model.layers[0]")
    print("=" * 72)
    print(layer0)
    print("-" * 72)
    print("Key submodules & parameter shapes:")
    print(f"  self_attn class : {type(layer0.self_attn).__name__}")
    print(f"  mlp class       : {type(layer0.mlp).__name__}")
    print(f"  mlp.gate class  : {type(layer0.mlp.gate).__name__} (weight: {tuple(layer0.mlp.gate.weight.shape)})")
    print(f"  mlp.experts     : {type(layer0.mlp.experts).__name__}")
    for name, param in layer0.mlp.experts.named_parameters():
        print(f"    experts.{name:14s}: shape={tuple(param.shape)}, dtype={param.dtype}, device={param.device}")
    print("=" * 72 + "\n")


def main() -> None:
    global MODEL_ID, OUTPUT_PATH
    parser = argparse.ArgumentParser(description="PreGate Stage 1 Inspection & Routing Trace Harvest")
    parser.add_argument("--model", type=str, default="base", choices=["base", "instruct"], help="Model variant to harvest")
    args = parser.parse_args()
    if args.model == "instruct":
        MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
        OUTPUT_PATH = os.path.join(REPO_ROOT, "checkpoints", "instruct", "scout_dataset.pt")
        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | Total VRAM: {props.total_memory / (1024**2):.1f} MB")

    # ------------------------------------------------------------------
    # 1. Load OLMoE in bfloat16 with local-first resolution
    # ------------------------------------------------------------------
    print(f"\nLoading tokenizer & model: {MODEL_ID} (dtype=torch.bfloat16, device_map='auto')...")
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="auto",
        )
    model.eval()
    print(f"Model loaded in {time.perf_counter() - t0:.2f}s.")

    if hasattr(model, "hf_device_map"):
        print("Accelerate device map summary:")
        for mod_name, dev in model.hf_device_map.items():
            print(f"  {mod_name:24s} -> {dev}")

    # Verify Layer 0 structure as required before attaching hooks
    inspect_layer_hierarchy(model)

    # ------------------------------------------------------------------
    # 2. Register Forward Hooks on L1, L6, L11 and Layers 2..15 Router Gates
    # ------------------------------------------------------------------
    captured: dict[str, Any] = {
        "tap_hidden": {},
        "gate_top8": {},
    }

    def make_tap_hook(tap_idx: int):
        def tap_hook(module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            captured["tap_hidden"][tap_idx] = hidden.detach().reshape(-1, hidden.shape[-1]).cpu()
        return tap_hook

    def make_gate_hook(layer_idx: int):
        def gate_hook(module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if isinstance(output, tuple) and len(output) >= 3:
                top_k_indices = output[2].detach().cpu()
            else:
                logits = output[0] if isinstance(output, tuple) else output
                probs = torch.softmax(logits.detach().float(), dim=-1)
                top_k_indices = torch.topk(probs, k=TOP_K, dim=-1).indices.cpu()

            captured["gate_top8"][layer_idx] = top_k_indices.reshape(-1, TOP_K)

        return gate_hook

    hook_handles = []
    for tap_idx in (SCOUT_INPUT_LAYER, MID_GUARD_LAYER, DRIFT_GUARD_LAYER):
        hook_handles.append(model.model.layers[tap_idx].register_forward_hook(make_tap_hook(tap_idx)))
    for layer_idx in TARGET_LAYERS:
        handle = model.model.layers[layer_idx].mlp.gate.register_forward_hook(make_gate_hook(layer_idx))
        hook_handles.append(handle)

    print(
        f"Registered multi-tap hooks (L{SCOUT_INPUT_LAYER}, L{MID_GUARD_LAYER}, L{DRIFT_GUARD_LAYER}) + "
        f"{len(TARGET_LAYERS)} router gate hooks (Layers {TARGET_LAYERS[0]}..{TARGET_LAYERS[-1]})."
    )

    # ------------------------------------------------------------------
    # 3. Build diverse prompts (>= 24,000 tokens; includes chat formatting for Instruct)
    # ------------------------------------------------------------------
    prompts = build_diverse_prompts()

    tokenized_samples: list[tuple[str, torch.Tensor]] = []
    total_planned_tokens = 0
    for idx_p, (domain, text) in enumerate(prompts):
        # Mix chat-formatted prompts for Instruct so predictor matches real conversation templates
        if args.model == "instruct" and getattr(tokenizer, "chat_template", None) and idx_p % 2 == 0:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tokenizer(formatted, add_special_tokens=False, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
        else:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
        seq_len = int(enc["input_ids"].shape[1])
        tokenized_samples.append((domain, enc["input_ids"]))
        total_planned_tokens += seq_len

    # Fill remaining tokens cleanly from WikiText validation + train splits (local cache first)
    if total_planned_tokens < TARGET_TOKENS:
        for wt_split in ("validation", "train"):
            if total_planned_tokens >= TARGET_TOKENS:
                break
            try:
                ds_extra = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=wt_split)
                buf: list[str] = []
                for row in ds_extra:
                    line = row["text"].strip()
                    if not line or (line.startswith("=") and line.endswith("=")):
                        continue
                    buf.append(line)
                    if len(" ".join(buf).split()) >= 200:
                        chunk = " ".join(buf)
                        buf = []
                        enc = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=MAX_SEQ_LEN)
                        seq_len = int(enc["input_ids"].shape[1])
                        tokenized_samples.append((f"wikitext_{wt_split}", enc["input_ids"]))
                        total_planned_tokens += seq_len
                        if total_planned_tokens >= TARGET_TOKENS:
                            break
            except Exception:
                pass

    print(
        f"Prepared {len(tokenized_samples)} diverse sequences totaling "
        f"{total_planned_tokens} tokens (target >= {TARGET_TOKENS})."
    )

    # ------------------------------------------------------------------
    # 4. Run Inference & Collect Ground-Truth Multi-Tap Routing Traces
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    embed_device = model.model.embed_tokens.weight.device

    all_x1_cpu: list[torch.Tensor] = []
    all_x6_cpu: list[torch.Tensor] = []
    all_x11_cpu: list[torch.Tensor] = []
    all_y_cpu: list[torch.Tensor] = []
    domain_token_counts: dict[str, int] = {}

    t_infer = time.perf_counter()
    with torch.inference_mode():
        for domain, input_ids in tqdm(tokenized_samples, desc="Harvesting multi-tap traces"):
            captured["tap_hidden"].clear()
            captured["gate_top8"].clear()

            _ = model(input_ids=input_ids.to(embed_device), use_cache=False)

            h1 = captured["tap_hidden"][SCOUT_INPUT_LAYER]
            h6 = captured["tap_hidden"][MID_GUARD_LAYER]
            h11 = captured["tap_hidden"][DRIFT_GUARD_LAYER]
            seq_len = int(input_ids.shape[1])
            assert h1.shape == (seq_len, 2048), f"Unexpected Layer {SCOUT_INPUT_LAYER} shape: {h1.shape}"

            seq_multi_hot = torch.zeros((seq_len, len(TARGET_LAYERS), NUM_EXPERTS), dtype=torch.uint8)
            for out_idx, layer_idx in enumerate(TARGET_LAYERS):
                top8_idx = captured["gate_top8"][layer_idx]
                assert top8_idx.shape == (seq_len, TOP_K), (
                    f"Layer {layer_idx} top-k shape mismatch: {top8_idx.shape}"
                )
                seq_multi_hot[:, out_idx, :].scatter_(dim=-1, index=top8_idx.long(), value=1)

            all_x1_cpu.append(h1.to(torch.float16))
            all_x6_cpu.append(h6.to(torch.float16))
            all_x11_cpu.append(h11.to(torch.float16))
            all_y_cpu.append(seq_multi_hot)
            domain_token_counts[domain] = domain_token_counts.get(domain, 0) + seq_len

            captured["tap_hidden"].clear()
            captured["gate_top8"].clear()

    elapsed = time.perf_counter() - t_infer

    for handle in hook_handles:
        handle.remove()

    # ------------------------------------------------------------------
    # 5. Assemble, Validate, and Save scout_dataset.pt + Print VRAM Usage
    # ------------------------------------------------------------------
    X = torch.cat(all_x1_cpu, dim=0).contiguous()
    X_mid = torch.cat(all_x6_cpu, dim=0).contiguous()
    X_deep = torch.cat(all_x11_cpu, dim=0).contiguous()
    Y = torch.cat(all_y_cpu, dim=0).contiguous()

    assert not torch.isnan(X).any(), "NaN detected in harvested X!"
    assert not torch.isinf(X).any(), "Inf detected in float16 X!"
    active_per_layer = Y.sum(dim=-1)
    assert torch.all(active_per_layer == TOP_K), (
        f"Expected exactly {TOP_K} active experts per token-layer, "
        f"got min={active_per_layer.min().item()}, max={active_per_layer.max().item()}"
    )

    dataset_payload = {
        "X": X,
        "X_mid": X_mid,
        "X_deep": X_deep,
        "Y": Y,
        "meta": {
            "model_id": MODEL_ID,
            "scout_input_layer": SCOUT_INPUT_LAYER,
            "mid_guard_layer": MID_GUARD_LAYER,
            "drift_guard_layer": DRIFT_GUARD_LAYER,
            "target_layers": TARGET_LAYERS,
            "num_experts": NUM_EXPERTS,
            "top_k": TOP_K,
            "num_sequences": len(tokenized_samples),
            "num_tokens": int(X.shape[0]),
            "domain_token_counts": domain_token_counts,
        },
    }
    torch.save(dataset_payload, OUTPUT_PATH)
    file_mb = os.path.getsize(OUTPUT_PATH) / (1024**2)

    print("\n" + "=" * 72)
    print("STAGE 1 MULTI-TAP HARVEST COMPLETE")
    print("=" * 72)
    print(f"Elapsed inference time : {elapsed:.2f}s ({X.shape[0] / elapsed:.1f} tok/s)")
    print(f"Saved file             : {os.path.abspath(OUTPUT_PATH)} ({file_mb:.2f} MB)")
    print(f"X (L{SCOUT_INPUT_LAYER}) / X_mid (L{MID_GUARD_LAYER}) / X_deep (L{DRIFT_GUARD_LAYER}): {tuple(X.shape)} | {X.dtype}")
    print(f"Y shape & dtype        : {tuple(Y.shape)} | {Y.dtype}")
    print(f"Domain token counts    : {domain_token_counts}")

    if torch.cuda.is_available():
        peak_bytes = torch.cuda.max_memory_allocated()
        curr_bytes = torch.cuda.memory_allocated()
        reserved_bytes = torch.cuda.max_memory_reserved()
        print(f"torch.cuda.max_memory_allocated() : {peak_bytes:,} bytes ({peak_bytes / (1024**2):.2f} MB / {peak_bytes / (1024**3):.2f} GiB)")
        print(f"torch.cuda.memory_allocated()     : {curr_bytes:,} bytes ({curr_bytes / (1024**2):.2f} MB)")
        print(f"torch.cuda.max_memory_reserved()  : {reserved_bytes:,} bytes ({reserved_bytes / (1024**2):.2f} MB)")

    gc.collect()


if __name__ == "__main__":
    main()
