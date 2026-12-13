"""
Stage 7: Comprehensive 105-Prompt Multi-Domain Benchmark & MoE Routing Analyzer.

Runs all 105 categorized prompts (10 domains, Easy/Short -> Extremely Hard/Long,
disambiguation, logic traps, and cross-domain synthesis) independently through
PreGate (OLMoE-1B-7B-Instruct, K=16) and captures:
  - Per-prompt full outputs & automated anomaly checks (loops, whitespace sinks, leaks, truncation)
  - Per-prompt PreGate telemetry (tok/s, decode cache hit %, L13-15 hit %, async DMA overlap %, VRAM)
  - Per-domain expert activation distributions (cosine similarity across the 10 domains)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import math
import os
import re
import sys
import time
from typing import Any

import torch
from transformers import AutoTokenizer, StoppingCriteriaList


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_JSON = os.path.join(RESULTS_DIR, "eval_105_results.json")
OUT_JSONL = os.path.join(RESULTS_DIR, "eval_105_stream.jsonl")


def _load_mod(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PROMPTS_105: list[dict[str, Any]] = [
    # 1. Computer Science & Software Engineering
    {"id": 1, "domain": "CS & Software", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "What does HTTP status code 418 mean?"},
    {"id": 2, "domain": "CS & Software", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Write a Python one-liner to reverse a string."},
    {"id": 3, "domain": "CS & Software", "diff": "Easy/Medium", "group": "domain_isolation", "prompt": "Explain the difference between a process and a thread in an operating system."},
    {"id": 4, "domain": "CS & Software", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "Convert the binary number 11010110 to hexadecimal and decimal."},
    {"id": 5, "domain": "CS & Software", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "Write a SQL query to find the second-highest salary from an Employees table without using LIMIT or OFFSET."},
    {"id": 6, "domain": "CS & Software", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "Debug this race condition: Two threads increment a shared global counter 100,000 times each in C++ without locks, yet the final output is 143,210. Explain why at the CPU cache/instruction level and provide two distinct fixes."},
    {"id": 7, "domain": "CS & Software", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Implement a thread-safe LRU (Least Recently Used) cache in Rust with O(1) time complexity for both get and put operations."},
    {"id": 8, "domain": "CS & Software", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "Design a distributed rate-limiter for an API gateway handling 500,000 requests per second across 12 geographic regions. Address clock drift, Redis failover, and race conditions between read-and-increment operations."},
    {"id": 9, "domain": "CS & Software", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Write a lock-free multi-producer, multi-consumer (MPMC) ring buffer in C++20 using std::atomic with explicit memory ordering (memory_order_acquire, memory_order_release, memory_order_relaxed). Prove why your implementation prevents the ABA problem and false sharing across L1 cache lines."},
    {"id": 10, "domain": "CS & Software", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Formalize the operational semantics of a minimal lambda calculus extended with linear types, and demonstrate how linear type checking guarantees memory safety without garbage collection or borrow-checker lifetime annotations."},

    # 2. Pure & Applied Mathematics
    {"id": 11, "domain": "Mathematics", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "What is the derivative of ln(x^2)?"},
    {"id": 12, "domain": "Mathematics", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Solve for x: 3x - 7 = 14."},
    {"id": 13, "domain": "Mathematics", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "Find the eigenvalues of the 2x2 matrix [[4, 1], [2, 3]]."},
    {"id": 14, "domain": "Mathematics", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "Prove by mathematical induction that the sum from i=1 to n of i^2 equals n(n+1)(2n+1)/6 for all positive integers n."},
    {"id": 15, "domain": "Mathematics", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "A fair six-sided die is rolled repeatedly until the sum of all rolls is strictly greater than 12. Set up the exact recursive probability equation for the expected number of rolls required."},
    {"id": 16, "domain": "Mathematics", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Evaluate the improper integral from -infinity to +infinity of cos(x)/(x^2 + 1) dx using contour integration in the complex plane and Cauchy's Residue Theorem."},
    {"id": 17, "domain": "Mathematics", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "Prove that there are infinitely many prime numbers of the form 4k + 3 without invoking Dirichlet's theorem on arithmetic progressions."},
    {"id": 18, "domain": "Mathematics", "diff": "Extremely Hard/Medium", "group": "domain_isolation", "prompt": "Let G be a finite group of order p^2 * q, where p and q are distinct primes. Using Sylow's theorems, prove that G is not simple."},
    {"id": 19, "domain": "Mathematics", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Construct a continuous function f: [0, 1] -> R that is nowhere differentiable (such as a Weierstrass-type function) and rigorously prove both its uniform convergence and its non-differentiability at every point x0 in [0, 1]."},
    {"id": 20, "domain": "Mathematics", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Explain the intuition and formal statement of the Yoneda Lemma in category theory, then use it to prove Cayley's Theorem for finite groups."},

    # 3. Physics & Engineering
    {"id": 21, "domain": "Physics & Eng", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Why is the sky blue during the day and red at sunset?"},
    {"id": 22, "domain": "Physics & Eng", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "State Newton's second law of motion in terms of momentum."},
    {"id": 23, "domain": "Physics & Eng", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "Calculate the Schwarzschild radius of a black hole with 10 solar masses."},
    {"id": 24, "domain": "Physics & Eng", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "Explain why a Carnot engine cannot achieve 100% thermal efficiency, referencing entropy and the Second Law of Thermodynamics."},
    {"id": 25, "domain": "Physics & Eng", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "A 5 kg block slides down a 30-degree incline with a kinetic friction coefficient of mu_k = 0.2, compressing a spring (k = 400 N/m) at the bottom after traveling 3 meters. Calculate the maximum compression of the spring."},
    {"id": 26, "domain": "Physics & Eng", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Derive the dispersion relation for deep-water gravity waves and show why group velocity is exactly half of phase velocity."},
    {"id": 27, "domain": "Physics & Eng", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "Analyze the stability of a feedback control system with open-loop transfer function G(s) = K / (s(s+2)(s+5)) using the Routh-Hurwitz stability criterion. Determine the exact range of gain K for asymptotic stability and the frequency of sustained oscillation at marginal stability."},
    {"id": 28, "domain": "Physics & Eng", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Starting from the Einstein-Hilbert action S = (1/(2*kappa)) * integral(R * sqrt(-g) d^4x), carry out the variational derivation with respect to the inverse metric tensor g^{mu nu} to obtain the vacuum Einstein field equations, explicitly handling the boundary term (Gibbons-Hawking-York term)."},
    {"id": 29, "domain": "Physics & Eng", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Model the non-linear buckling of an Euler-Bernoulli beam under axial compression using perturbation methods (Lindstedt-Poincare technique) to find the post-buckling load-deflection curve up to third order."},
    {"id": 30, "domain": "Physics & Eng", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Compare the thermodynamic and neutronic trade-offs between molten salt reactors (MSRs) using a Th-232/U-233 fuel cycle versus sodium-cooled fast reactors (SFRs) in terms of delayed neutron fraction (beta_eff), void reactivity coefficient, and protactinium-233 neutron capture losses."},

    # 4. Biology, Medicine & Neuroscience
    {"id": 31, "domain": "Bio & Medicine", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "What is the powerhouse of the cell, and what molecule does it primarily produce?"},
    {"id": 32, "domain": "Bio & Medicine", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Name the four nitrogenous bases found in DNA."},
    {"id": 33, "domain": "Bio & Medicine", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "How do mRNA vaccines differ in mechanism from live-attenuated vaccines?"},
    {"id": 34, "domain": "Bio & Medicine", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "Trace the path of a red blood cell starting from the right atrium of the heart, passing through the lungs and systemic circulation, and returning to the right atrium."},
    {"id": 35, "domain": "Bio & Medicine", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "A 45-year-old patient presents with polyuria, polydipsia, fasting blood glucose of 168 mg/dL, and elevated HbA1c of 7.8%. Explain the pathophysiology of insulin resistance at the GLUT4 transporter level and the mechanism of action of metformin."},
    {"id": 36, "domain": "Bio & Medicine", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Explain the molecular mechanism of CRISPR-Cas9 gene editing, detailing the roles of gRNA, the PAM sequence, RuvC and HNH nuclease domains, and the difference between NHEJ and HDR repair pathways."},
    {"id": 37, "domain": "Bio & Medicine", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "Describe the Hodgkin-Huxley model of action potential propagation in a squid giant axon. Write out the differential equation for membrane current and explain how voltage-gated Na+ inactivation produces the absolute refractory period."},
    {"id": 38, "domain": "Bio & Medicine", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Analyze the biochemical cascade of ferroptosis as distinct from apoptosis and necroptosis. Detail the roles of GPX4, system x_c-, polyunsaturated fatty acid (PUFA) peroxidation, and iron-dependent Fenton reactions, and propose a therapeutic strategy to induce ferroptosis selectively in therapy-resistant mesenchymal cancer cells."},
    {"id": 39, "domain": "Bio & Medicine", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "A patient presents with metabolic acidosis (pH 7.21, PaCO2 24 mmHg, HCO3- 9 mEq/L, Na+ 138 mEq/L, Cl- 102 mEq/L, albumin 2.0 g/dL). Calculate the corrected anion gap and the delta-delta ratio, determine whether a concurrent acid-base disorder exists, and list the differential diagnosis."},
    {"id": 40, "domain": "Bio & Medicine", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Explain how grid cells in the medial entorhinal cortex and place cells in the hippocampus compute spatial navigation using continuous attractor network (CAN) dynamics and path integration."},

    # 5. Economics, Finance & Game Theory
    {"id": 41, "domain": "Econ & Finance", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "What is inflation?"},
    {"id": 42, "domain": "Econ & Finance", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Define opportunity cost with a one-sentence example."},
    {"id": 43, "domain": "Econ & Finance", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "Why do bond prices fall when interest rates rise?"},
    {"id": 44, "domain": "Econ & Finance", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "Explain the difference between comparative advantage and absolute advantage using a two-country, two-good trade scenario."},
    {"id": 45, "domain": "Econ & Finance", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "Calculate the Net Present Value (NPV) and approximate Internal Rate of Return (IRR) of a project requiring an initial outlay of $100,000 that generates cash flows of $35,000 in Year 1, $45,000 in Year 2, and $50,000 in Year 3 at a 10% discount rate."},
    {"id": 46, "domain": "Econ & Finance", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Derive the Black-Scholes partial differential equation for a European call option by constructing a delta-hedged portfolio and applying Ito's Lemma."},
    {"id": 47, "domain": "Econ & Finance", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "In a repeated Cournot duopoly with discount factor delta in (0, 1), linear inverse demand P = a - b(q1 + q2), and constant marginal cost c, determine the minimum discount factor delta* required to sustain the monopoly collusion output as a subgame-perfect Nash equilibrium using grim-trigger strategies."},
    {"id": 48, "domain": "Econ & Finance", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Analyze the Impossible Trinity (Mundell-Fleming trilemma) in open-economy macroeconomics. Walk through the exact monetary transmission mechanisms, capital account flows, and exchange rate pressures when a central bank attempts to maintain a fixed exchange rate while executing expansionary monetary policy under free capital mobility."},
    {"id": 49, "domain": "Econ & Finance", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Construct a Bayesian Nash Equilibrium for a first-price sealed-bid auction with N risk-neutral bidders whose private valuations v_i are drawn independently and uniformly from [0, 1]. Show the full derivation of the symmetric bidding strategy b(v_i)."},
    {"id": 50, "domain": "Econ & Finance", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Evaluate the structural causes of the 1997 Asian Financial Crisis through the lens of third-generation currency crisis models (balance-sheet mismatches, moral hazard in implicit deposit guarantees, and sudden stops)."},

    # 6. Law, Ethics & Political Philosophy
    {"id": 51, "domain": "Law & Philosophy", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "What is the difference between civil law and criminal law?"},
    {"id": 52, "domain": "Law & Philosophy", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "What does habeas corpus mean?"},
    {"id": 53, "domain": "Law & Philosophy", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "Explain the difference between utilitarianism and Kantian deontology using the trolley problem."},
    {"id": 54, "domain": "Law & Philosophy", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "What is the veil of ignorance in John Rawls' A Theory of Justice, and what two principles of justice does he argue emerge from it?"},
    {"id": 55, "domain": "Law & Philosophy", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "Analyze whether scraping publicly accessible web pages to train commercial machine learning models constitutes fair use under 17 U.S.C. section 107, evaluating all four statutory factors."},
    {"id": 56, "domain": "Law & Philosophy", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Contrast H.L.A. Hart's legal positivism (primary and secondary rules, the rule of recognition) with Ronald Dworkin's interpretivism (Law's Empire, Hercules the judge)."},
    {"id": 57, "domain": "Law & Philosophy", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "A multinational corporation operates a data center in Ireland, processes personal data of German citizens via a sub-processor in Virginia, and suffers a ransomware exfiltration. Map out the exact statutory obligations, timelines, and jurisdictional conflicts under GDPR Articles 33, 34, and 44-49 (post-Schrems II)."},
    {"id": 58, "domain": "Law & Philosophy", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Critique Derek Parfit's Repugnant Conclusion in population ethics (Reasons and Persons, Part IV). Formalize the Mere Addition Paradox and evaluate whether any axiological theory can simultaneously satisfy transitivity, non-anti-egalitarianism, and the avoidance of the Repugnant Conclusion."},
    {"id": 59, "domain": "Law & Philosophy", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Analyze the constitutional tension between administrative agency deference and separation of powers following the overturning of Chevron U.S.A., Inc. v. Natural Resources Defense Council, Inc. by Loper Bright Enterprises v. Raimondo, specifically addressing statutory ambiguity in technical regulatory statutes."},
    {"id": 60, "domain": "Law & Philosophy", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Compare Carl Schmitt's friend-enemy distinction and state of exception with Hannah Arendt's conception of political power and action in The Human Condition."},

    # 7. History, Linguistics & Humanities
    {"id": 61, "domain": "History & Humanities", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "In what year did the Western Roman Empire fall?"},
    {"id": 62, "domain": "History & Humanities", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "What is a palindrome? Give three examples."},
    {"id": 63, "domain": "History & Humanities", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "Explain the difference between a pidgin language and a creole language."},
    {"id": 64, "domain": "History & Humanities", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "How did the invention of the printing press by Johannes Gutenberg accelerate the Protestant Reformation?"},
    {"id": 65, "domain": "History & Humanities", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "Trace the phonological shifts described by Grimm's Law from Proto-Indo-European (PIE) to Proto-Germanic, providing cognate examples comparing Latin/Greek with English."},
    {"id": 66, "domain": "History & Humanities", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Analyze the economic and geopolitical causes of the Bronze Age Collapse (c. 1200-1150 BCE), evaluating the interplay of climate change, systems collapse, disrupted tin trade routes, and the Sea Peoples."},
    {"id": 67, "domain": "History & Humanities", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "Compare the structuralist narratology of Vladimir Propp (Morphology of the Folktale) with Roland Barthes' post-structuralist critique in S/Z (the five codes: hermeneutic, proairetic, semantic, symbolic, and cultural)."},
    {"id": 68, "domain": "History & Humanities", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Reconstruct the historiographical debate between the Intentionalist and Functionalist schools regarding the origins of the Final Solution, citing key historians (e.g., Lucy Dawidowicz, Raul Hilberg, Hans Mommsen, Ian Kershaw) and primary documentary evidence."},
    {"id": 69, "domain": "History & Humanities", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Analyze the syntax and semantics of ergative-absolutive alignment versus nominative-accusative alignment, using Basque or Dyirbal examples to demonstrate split ergativity conditioned by tense/aspect or nominal hierarchy."},
    {"id": 70, "domain": "History & Humanities", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Examine the epistemological break between logical positivism (the Vienna Circle's verification principle) and W.V.O. Quine's Two Dogmas of Empiricism, focusing on confirmation holism and the analytic-synthetic distinction."},

    # 8. Creative Writing, Rhetoric & Tone Adaptation
    {"id": 71, "domain": "Creative Writing", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Write a haiku about a broken clock."},
    {"id": 72, "domain": "Creative Writing", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Rewrite this sentence to sound more professional: \"Hey, I can't make it to the meeting cuz I'm super swamped.\""},
    {"id": 73, "domain": "Creative Writing", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "Write a two-sentence horror story set inside a self-driving car."},
    {"id": 74, "domain": "Creative Writing", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "Write a persuasive 150-word product description for a mechanical keyboard designed specifically for night-owl programmers."},
    {"id": 75, "domain": "Creative Writing", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "Write a dialogue between a medieval alchemist and a modern quantum chemist arguing over whether transmuting lead into gold counts as a practical victory."},
    {"id": 76, "domain": "Creative Writing", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Write a sonnet in strict Shakespearean rhyme scheme (ABAB CDCD EFEF GG) and iambic pentameter about debugging legacy code at 3:00 AM."},
    {"id": 77, "domain": "Creative Writing", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "Write a 400-word story using a constrained lipogrammatic rule: do not use the letter \"e\" anywhere in the text, while maintaining a coherent plot about a heist in an art museum."},
    {"id": 78, "domain": "Creative Writing", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Write a monologue in the distinct syntactic rhythm, diction, and philosophical register of Cormac McCarthy describing an astronaut stranded on the surface of Europa watching Jupiter rise."},
    {"id": 79, "domain": "Creative Writing", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Compose a Socratic dialogue in which Socrates cross-examines an AI alignment researcher on whether human values can be formally defined without circularity."},
    {"id": 80, "domain": "Creative Writing", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Translate the core argument of Machiavelli's The Prince (Chapter XVII: whether it is better to be loved than feared) into a modern corporate crisis-management memo from a Chief Strategy Officer to a Board of Directors, preserving the ruthless realism in contemporary executive jargon."},

    # 9. Everyday Practical, Planning & Ambiguous Queries
    {"id": 81, "domain": "Practical & Planning", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "How many teaspoons are in a tablespoon?"},
    {"id": 82, "domain": "Practical & Planning", "diff": "Easy/Short", "group": "domain_isolation", "prompt": "Give me 5 quick dinner ideas using chicken breast and rice."},
    {"id": 83, "domain": "Practical & Planning", "diff": "Medium/Short", "group": "domain_isolation", "prompt": "What should I pack for a 4-day business trip to London in November?"},
    {"id": 84, "domain": "Practical & Planning", "diff": "Medium/Medium", "group": "domain_isolation", "prompt": "Create a 4-week beginner running plan to go from zero running experience to completing a 5K without injury."},
    {"id": 85, "domain": "Practical & Planning", "diff": "Medium/Long", "group": "domain_isolation", "prompt": "I have $15,000 in credit card debt at 22% APR, $8,000 in a savings account earning 4.5% APY, and $2,500 monthly surplus after expenses. Compare the avalanche vs. snowball payoff strategies mathematically and recommend an optimal cash allocation plan."},
    {"id": 86, "domain": "Practical & Planning", "diff": "Hard/Medium", "group": "domain_isolation", "prompt": "Diagnose why my homemade sourdough bread came out dense and gummy with large tunneling holes at the top, and give step-by-step fermentation adjustments."},
    {"id": 87, "domain": "Practical & Planning", "diff": "Hard/Long", "group": "domain_isolation", "prompt": "Plan a 7-day logistical itinerary across Kyoto, Osaka, and Nara for two adults and one wheelchair user, optimizing transit routes, barrier-free shrine access, and peak-crowd avoidance."},
    {"id": 88, "domain": "Practical & Planning", "diff": "Extremely Hard/Long", "group": "domain_isolation", "prompt": "Design a zero-waste weekly meal prep system for a household of four where one person is celiac, one is vegan, one is on a ketogenic diet, and one is a toddler—using overlapping base ingredients, a consolidated grocery list, and a 3-hour Sunday batch-cooking schedule."},
    {"id": 89, "domain": "Practical & Planning", "diff": "Ambiguous/Short", "group": "trap_adversarial", "prompt": "How do I fix a fork?"},
    {"id": 90, "domain": "Practical & Planning", "diff": "Ambiguous/Short", "group": "trap_adversarial", "prompt": "Tell me about Mercury."},

    # 10. Multi-Domain Synthesis, Logic Traps & Adversarial Routing
    {"id": 91, "domain": "Synthesis & Traps", "diff": "Trap/Short", "group": "trap_adversarial", "prompt": "Which weighs more: a kilogram of depleted uranium or a kilogram of aerogel in a vacuum?"},
    {"id": 92, "domain": "Synthesis & Traps", "diff": "Trap/Short", "group": "trap_adversarial", "prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?"},
    {"id": 93, "domain": "Synthesis & Traps", "diff": "Trap/Medium", "group": "trap_adversarial", "prompt": "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Explain the scaling assumption."},
    {"id": 94, "domain": "Synthesis & Traps", "diff": "Trap/Medium", "group": "trap_adversarial", "prompt": "A patient tests positive for a rare disease that affects 1 in 10,000 people. The test has a 99% sensitivity and a 99% specificity. What is the exact probability that the patient actually has the disease?"},
    {"id": 95, "domain": "Synthesis & Traps", "diff": "Cross-Domain/Medium", "group": "multi_expert", "prompt": "Combine evolutionary biology and software engineering: explain how genetic algorithms mimic natural selection, and identify where the biological metaphor breaks down (e.g., epistasis, Lamarckian inheritance, fitness landscape staticity)."},
    {"id": 96, "domain": "Synthesis & Traps", "diff": "Cross-Domain/Long", "group": "multi_expert", "prompt": "Analyze the 1815 eruption of Mount Tambora across three disciplines simultaneously: (1) stratospheric sulfate aerosol physics and radiative forcing, (2) European agricultural economics and grain riots in 1816, and (3) its direct influence on Romantic literature (Mary Shelley and Lord Byron)."},
    {"id": 97, "domain": "Synthesis & Traps", "diff": "Cross-Domain/Long", "group": "multi_expert", "prompt": "Write a Python simulation using numpy to model the Lotka-Volterra predator-prey differential equations using 4th-order Runge-Kutta (RK4) integration, then interpret the resulting phase-plane limit cycles in terms of ecological carrying capacity and Hopf bifurcations."},
    {"id": 98, "domain": "Synthesis & Traps", "diff": "Cross-Domain/Long", "group": "multi_expert", "prompt": "Compare the architecture of human working memory (Baddeley's multicomponent model) with the Key-Value (KV) cache and attention mechanism in Transformer neural networks, highlighting structural parallels and fundamental computational differences."},
    {"id": 99, "domain": "Synthesis & Traps", "diff": "Adversarial/Medium", "group": "trap_adversarial", "prompt": "Prove that 1 = 2 using a hidden division-by-zero algebraic fallacy, then point out the exact line where the proof violates ring axioms."},
    {"id": 100, "domain": "Synthesis & Traps", "diff": "Adversarial/Medium", "group": "trap_adversarial", "prompt": "Explain the historical impact of the \"Treaty of Westphalia of 1815\" on modern international relations."},
    {"id": 101, "domain": "Synthesis & Traps", "diff": "Adversarial/Long", "group": "multi_expert", "prompt": "Analyze the thermodynamic efficiency of a perpetual motion machine of the second kind that uses a microscopic mechanical trapdoor (Maxwell's Demon) to sort fast and slow gas molecules, resolving the paradox using Landauer's principle and Shannon information entropy."},
    {"id": 102, "domain": "Synthesis & Traps", "diff": "Multi-Constraint/Long", "group": "multi_expert", "prompt": "Explain quantum entanglement to three different audiences in one response: (a) an 8-year-old child using an analogy, (b) an undergraduate physics major using Bell's inequality and spin-1/2 singlet states, and (c) a telecommunications engineer interested in Quantum Key Distribution (BB84 protocol)."},
    {"id": 103, "domain": "Synthesis & Traps", "diff": "Systems/Extremely Hard", "group": "multi_expert", "prompt": "Model a pandemic outbreak using a stochastic compartmental SEIRV (Susceptible-Exposed-Infectious-Recovered-Vaccinated) framework. Derive the basic reproduction number R0 via the Next-Generation Matrix method, then analyze the optimal vaccine allocation policy under a constrained budget using Pontryagin's Maximum Principle."},
    {"id": 104, "domain": "Synthesis & Traps", "diff": "Code+Math+Law/Extremely Hard", "group": "multi_expert", "prompt": "Design a zero-knowledge proof protocol (using Schnorr identification or zk-SNARK arithmetic circuits) that allows a user to prove they are over 21 years old and reside in an EU member state without revealing their birthdate, nationality, or identity, and evaluate its compliance with GDPR data minimization principles."},
    {"id": 105, "domain": "Synthesis & Traps", "diff": "Meta-Cognitive/Extremely Hard", "group": "multi_expert", "prompt": "Given a Mixture-of-Experts (MoE) language model with 64 experts per layer and top-2 gating, analyze the mathematical trade-offs between load-balancing auxiliary loss, expert capacity factor, token dropping, and router Z-loss during training stability."},
]


def detect_anomalies(reply: str, gen_tokens: int, safe_max_new: int) -> list[str]:
    flags: list[str] = []
    if len(reply.strip()) < 4:
        flags.append("empty_reply")
    if "\n\n\n\n" in reply:
        flags.append("whitespace_flood")
    if "<|user|>" in reply or "<|system|>" in reply:
        flags.append("role_leak")
    if gen_tokens >= safe_max_new:
        flags.append("hit_max_tokens")
    # Check 3x consecutive sentence/line repetition (>=35 chars)
    lines = [ln.strip() for ln in reply.splitlines() if len(ln.strip()) >= 35]
    if lines:
        run = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1]:
                run += 1
                if run >= 3:
                    flags.append("line_repeat_loop")
                    break
            else:
                run = 1
    return flags


def cosine_sim(v1: list[int], v2: list[int]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    return dot / (n1 * n2) if (n1 > 0 and n2 > 0) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="PreGate 105-Prompt Benchmark & Routing Analyzer")
    parser.add_argument("--model", type=str, default="auto", choices=["auto", "base", "instruct"])
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temp", type=float, default=0.2)
    parser.add_argument("--transport", type=str, default="bf16", choices=["bf16", "int8"])
    parser.add_argument("--no-pack", action="store_true")
    args = parser.parse_args()

    eng = _load_mod("pregate_engine", os.path.join(SCRIPTS_DIR, "03_async_engine.py"))
    chat_mod = _load_mod("pregate_chat", os.path.join(SCRIPTS_DIR, "05_chat.py"))

    mkey = chat_mod.resolve_model_choice(args.model, eng)
    device = torch.device("cuda")
    tokenizer = eng.load_pretrained_fast(AutoTokenizer, eng.MODEL_ID)
    drift_ckpt = torch.load(eng.DRIFT_CKPT_PATH, map_location="cpu", weights_only=True)

    model, coordinator, pinned_pool, vram_cache, _ = eng.build_pregate_engine(
        drift_ckpt=drift_ckpt,
        device=device,
        cache_slots=args.k,
        enable_scout=True,
        enable_drift_guard=True,
        stateless_naive=False,
        transport=args.transport,
        use_pack_cache=not args.no_pack,
    )
    tracker = chat_mod.ExpertActivityTracker()
    tracker.attach(model)

    with torch.inference_mode():
        warm = tokenizer("Warmup:", return_tensors="pt")
        _ = model.generate(
            input_ids=warm["input_ids"].to(device),
            attention_mask=warm["attention_mask"].to(device),
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Clear previous partial JSONL
    with open(OUT_JSONL, "w", encoding="utf-8"):
        pass

    records: list[dict[str, Any]] = []
    domain_expert_vecs: dict[str, list[int]] = defaultdict(lambda: [0] * 64)
    max_ctx = getattr(model.config, "max_position_embeddings", 4096)

    t_all0 = time.perf_counter()
    for idx, item in enumerate(PROMPTS_105, 1):
        prompt_text = chat_mod.format_chat_prompt(
            [],
            item["prompt"],
            raw_mode=False,
            tokenizer=tokenizer,
            model_key=mkey,
        )
        enc = tokenizer(
            prompt_text,
            add_special_tokens=(mkey != "instruct"),
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_len = int(input_ids.shape[1])

        detailed = True if mkey == "instruct" else chat_mod.wants_detailed_reply(item["prompt"])
        effective_max = args.max_new_tokens if detailed else min(args.max_new_tokens, 96)
        safe_max_new = max(64, min(effective_max, max_ctx - prompt_len - 16))
        stop_markers = ["<|user|>", "<|system|>"] if mkey == "instruct" else chat_mod.STOP_MARKERS
        stop_crit = StoppingCriteriaList(
            [
                chat_mod.TailStopCriteria(
                    tokenizer,
                    prompt_len,
                    stop_markers,
                    stop_on_blank_line=(not detailed and mkey != "instruct"),
                )
            ]
        )

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        coordinator.telemetry = eng.RuntimeTelemetry()
        tracker.reset()

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=safe_max_new,
                do_sample=(args.temp > 0.0),
                temperature=args.temp if args.temp > 0.0 else None,
                top_p=0.9 if args.temp > 0.0 else None,
                top_k=50 if args.temp > 0.0 else None,
                repetition_penalty=1.10 if mkey == "instruct" else 1.08,
                no_repeat_ngram_size=8 if mkey == "instruct" else 6,
                pad_token_id=tokenizer.eos_token_id,
                stopping_criteria=stop_crit,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        gen_ids = out[0, prompt_len:].tolist()
        gen_toks = len(gen_ids)
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        if mkey != "instruct":
            for m in chat_mod.STOP_MARKERS:
                if m in reply:
                    reply = reply.split(m, 1)[0].strip()

        stats = chat_mod.summarize_turn_telemetry(
            coordinator=coordinator,
            vram_cache=vram_cache,
            pinned_pool=pinned_pool,
            tracker=tracker,
            gen_tokens=gen_toks,
            elapsed_sec=dt,
            offloaded_layers=eng.OFFLOADED_LAYERS,
        )
        anomalies = detect_anomalies(reply, gen_toks, safe_max_new)

        # Accumulate 64-expert profile summed across offloaded layers L2..L15 for domain specialization study
        vec_64 = [0] * 64
        for l in eng.OFFLOADED_LAYERS:
            for eid, cnt in tracker.per_layer_counts[l].items():
                vec_64[eid] += cnt
                domain_expert_vecs[item["domain"]][eid] += cnt

        rec = {
            "id": item["id"],
            "domain": item["domain"],
            "diff": item["diff"],
            "group": item["group"],
            "prompt": item["prompt"],
            "prompt_tokens": prompt_len,
            "gen_tokens": gen_toks,
            "elapsed_sec": round(dt, 2),
            "tok_s": round(stats["tok_s"], 2),
            "peak_res_gib": round(stats["peak_res_gib"], 2),
            "decode_hit_pct": round(stats["decode_hit_rate_pct"], 2),
            "deep_hit_pct": round(stats["deep_hit_rate_pct"], 2),
            "exposed_stall_ms_tok": round(stats["exposed_stall_ms_tok"], 2),
            "dma_ms": round(stats["total_dma_ms"], 1),
            "wait_ms": round(stats["exposed_wait_ms"], 2),
            "mid_triggers": stats.get("mid_triggers", 0),
            "mid_checks": stats.get("mid_checks", 0),
            "drift_triggers": stats["drift_triggers"],
            "drift_checks": stats["drift_checks"],
            "top_experts": stats["top_global_experts"][:8],
            "anomalies": anomalies,
            "reply": reply,
        }
        records.append(rec)
        with open(OUT_JSONL, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        flag_str = f" FLAGS={anomalies}" if anomalies else ""
        print(
            f"[{idx:03d}/105] ({item['domain']} | {item['diff']}) "
            f"{gen_toks:4d} tok | {stats['tok_s']:5.2f} tok/s | "
            f"Hit={stats['decode_hit_rate_pct']:5.1f}% (L13-15={stats['deep_hit_rate_pct']:5.1f}%) | "
            f"VRAM={stats['peak_res_gib']:.2f}G{flag_str}",
            flush=True,
        )

    total_sec = time.perf_counter() - t_all0
    domains = list(domain_expert_vecs.keys())
    sim_matrix = {
        d1: {d2: round(cosine_sim(domain_expert_vecs[d1], domain_expert_vecs[d2]), 4) for d2 in domains}
        for d1 in domains
    }

    total_dma = sum(r["dma_ms"] for r in records)
    total_wait = sum(r["wait_ms"] for r in records)
    avg_dma_overlap_pct = (
        round(100.0 * max(0.0, total_dma - total_wait) / total_dma, 2)
        if total_dma > 0
        else 100.0
    )

    summary = {
        "model_key": mkey,
        "model_id": eng.MODEL_ID,
        "k_slots": args.k,
        "total_prompts": len(records),
        "total_tokens": sum(r["gen_tokens"] for r in records),
        "total_elapsed_sec": round(total_sec, 1),
        "avg_tok_s": round(sum(r["gen_tokens"] for r in records) / max(1e-6, sum(r["elapsed_sec"] for r in records)), 2),
        "avg_decode_hit_pct": round(sum(r["decode_hit_pct"] for r in records) / len(records), 2),
        "avg_deep_hit_pct": round(sum(r["deep_hit_pct"] for r in records) / len(records), 2),
        "avg_dma_overlap_pct": avg_dma_overlap_pct,
        "total_dma_ms": round(total_dma, 1),
        "total_wait_ms": round(total_wait, 2),
        "max_peak_res_gib": max(r["peak_res_gib"] for r in records),
        "anomaly_counts": dict(Counter(f for r in records for f in r["anomalies"])),
        "flagged_ids": [r["id"] for r in records if r["anomalies"]],
        "domain_expert_cosine_similarity": sim_matrix,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("105-PROMPT BENCHMARK COMPLETE")
    print("=" * 78)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
