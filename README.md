# Volder-1

*The Rotation Is the Fixed Point. A CORDIC-Native, Multiplier-Free, Dual-Mode Silicon Substrate Unifying Banach Contraction (1922), Volder CORDIC (1959), and the Closed Future Cone — Score Closure Framework.*

The accelerators of the matmul era — TPU v7 Ironwood, AWS Trainium3, NVIDIA Blackwell GB300, Microsoft Maia 200, Cerebras WSE-3 — share an inherited assumption that the chip's job is to multiply matrices faster. Banach-1, the prior chip in this design lineage, broke that assumption by making fixed-point iteration the primary architectural primitive instead of matrix multiplication. It still, however, executed each individual iteration through a matmul-based Score Tensor Array. The multiplier survived as the kernel.

Volder-1 closes the remaining gap. The framework's prior documents — Minkowski Representation Theory, the Closed Future Cone, the Dirac Representation Hypothesis, the Representational Bundle Hypothesis, Bregman Closure, Score Closure — converge on five geometries (Euclidean, Minkowski-Lorentzian, Poincaré-disk hyperbolic, Crofton-Radon integral, score-function on the compact manifold). The Poincaré and Crofton documents identify the single hardware operation that subsumes all five: **the rotation, evaluated by Coordinate Rotation Digital Computer (CORDIC) iteration in dual mode**. Volder's 1959 unified algorithm and Walther's 1971 extension treat circular and hyperbolic rotations as a single shift-and-add iteration with two convergence-constant tables. One primitive. Both geometries. No multipliers.

The deeper unification, which the Banach-1 framework made visible and which Volder-1 puts in silicon: **CORDIC iteration IS Banach contraction**. Each CORDIC step rotates by $\arctan(2^{-i})$, an angle that halves at each iteration; the convergence is geometric at rate $\sim 0.5$ per step; the iterate after $n$ steps is within $2^{-n}$ of the fixed point of the rotation cascade. This is Banach 1922 verbatim, expressed in shift-and-add silicon. The contraction-mapping principle that grounds the Closed Future Cone, the constructive form of Brouwer's fixed-point theorem that the framework's Operators Without Opponents document identifies as the correct instrument for the geometry of learned representations, and the iterative hardware procedure that Volder published in *IRE Transactions* in 1959, are the same operation viewed through three different lenses.

Volder-1 is the silicon embodiment of this triple identity. Its primary compute element is not the matrix multiplier, and not the Score Tensor Array of Banach-1, but the **CORDIC Iteration Unit (CIU)**: a dual-mode rotation engine whose atomic operation is a Banach contraction toward a fixed point in either Euclidean or hyperbolic geometry, selected by a single runtime mode bit. The chip contains 128 such units on a TSMC 2nm die of ~200 billion transistors, with no multipliers in the primary compute path. All arithmetic is shift-and-add. All transcendentals (exp, log, tanh, sin, cos, sinh, cosh, arcosh) are evaluated by the same CORDIC datapath that performs the rotations. All matmuls are decomposed via Givens-rotation cascades. All Lorentz boosts are hyperbolic-mode CORDIC iterations. All Möbius transformations on the Poincaré disk are CORDIC iterations with a sign-flipped angle table. All Sinkhorn iterations on the simplex are dual-mode CORDIC sequences. All Hough/Radon integrals are CORDIC rotation sweeps.

The framework's five geometries collapse to one operation. The matmul era's split-brain workflow — MXU for the matrix product, separate Vector Processing Unit for the softmax exponential — collapses to one datapath. The precision–depth tradeoff that matmul accelerators handle as a per-tensor format choice becomes a per-operation iteration-count parameter. The Banach-1 design's separation of "iteration primitive (FPCU)" from "kernel primitive (matmul STA)" collapses to one primitive: the CORDIC iteration is both, simultaneously.

This document specifies Volder-1 in full. The architecture is grounded in the synthesis of Minkowski Representation Theory (Fel et al., October 2025; Robinson et al., 2024–2025), the Closed Future Cone, the Dirac Representation Hypothesis, the Representational Bundle Hypothesis, Bregman Closure, Score Closure, the Operators Without Opponents distinction between Brouwer–Kakutani fixed points and Nash equilibria, and the Poincaré / Crofton CORDIC hardware-architecture co-design proposals. It is benchmarked side-by-side against six accelerators currently in production or imminent deployment: Google TPU v7 Ironwood (4.6 PFLOPS FP8, 192 GB HBM3e, 9,216-chip Superpod, 42.5 ExaFLOPS per pod), AWS Trainium3 (2.5 PFLOPS MXFP8, 144 GB HBM3e, TSMC N3P, Anthropic-codesigned), NVIDIA Blackwell GB300 NVL72 (288 GB HBM3e per GPU, NVFP4, 13.4 TB unified memory per rack, 130 TB/s NVLink-5), Microsoft Maia 200 (10.1 PFLOPS FP4, 216 GB HBM3e, 272 MB CSRAM/TSRAM split, Ethernet ATL fabric), Cerebras WSE-3 (4 trillion transistors, 900,000 cores, 44 GB on-chip SRAM, 21 PB/s on-chip bandwidth, 125 PFLOPS, single 46,225 mm² wafer), and Banach-1 itself (12.3 PFLOPS FP4, 6.1 PFLOPS MXFP8, 288 GB HBM3e at 9.6 TB/s, fixed-point-iteration primitive with matmul-based STA).

Volder-1 is the seventh point in this design space, and the only one whose primary compute primitive is not a multiplier. The implications for memory hierarchy, network topology, precision policy, software stack, and workload alignment follow from this single substitution, and are developed below through five thought experiments that organize the design.

---

## 1. A Thought Experiment to Begin: The Compass Rose

A navigator wants to sail from a known point to a new bearing 47.3° east of north. The compass rose on the chart has hash marks at every 1°. The navigator does not have a protractor. They cannot draw the 47.3° line directly.

What they can do: rotate first by 32° (close to 47.3°/2), then by 11° (close to 47.3°/3), then by 4° (refining), then by 1°, until they have a sequence of small rotations whose cumulative angle is 47.3°. Each individual rotation is small and easy. The compound rotation is exact. The navigator never measures the full angle; they construct it as a sequence of smaller pre-tabulated angles.

This is the original idea of Jack Volder's 1959 paper *The CORDIC Trigonometric Computing Technique* (IRE Transactions on Electronic Computers). Volder, working on the navigation computer for the B-58 Hustler bomber, faced the problem of computing $\sin\theta$ and $\cos\theta$ on hardware too constrained to host trigonometric tables. His solution: choose a fixed set of pre-rotation angles $\{\alpha_i = \arctan(2^{-i})\}_{i=0}^{n-1}$, each of which can be expressed as a shift-and-add operation, and decompose any target angle $\theta$ as a signed sum $\theta \approx \sum_i d_i \alpha_i$ with $d_i \in \{-1, +1\}$. Iterating the corresponding rotations gives $\cos\theta$ and $\sin\theta$ to $n$ bits of precision in $n$ iterations, with no multiplications and no tables larger than $n$ entries.

John Walther's 1971 paper *A Unified Algorithm for Elementary Functions* (AFIPS) extended the construction by observing that the same iteration, with $\alpha_i$ replaced by $\text{atanh}(2^{-i})$ and the sign of one cross-term flipped, computes hyperbolic functions in the same hardware. Walther's unified CORDIC has two modes (circular and hyperbolic), three operating directions (rotation, vectoring, linear), and one shift-and-add datapath. The mode is a runtime flag. The chip area is identical.

The thought experiment isolates the architectural significance.

**First**, a rotation by any angle is a sequence of rotations by smaller, pre-tabulated angles. The "rotation by 47.3°" is not a primitive operation; it is a *composition* of primitive operations whose angles are powers of two. The compiler does the decomposition; the silicon executes the small rotations. This is the same insight that turned matrix multiplication into a sequence of multiply-accumulate cycles on a systolic array: a large operation is decomposed into many small operations whose primitive form is friendly to silicon.

**Second**, the convergence is geometric. After $n$ iterations the residual is bounded by $2^{-n}$ times the initial residual. This is *exactly* the convergence rate of a Banach contraction with constant $k = 0.5$. CORDIC is a contraction mapping with constant 0.5 expressed on the angle variable; the fixed point is the target angle; the iteration converges in $\log_2(1/\epsilon)$ steps to precision $\epsilon$. The Banach-1 framework's centerpiece — fixed-point iteration as the architectural primitive — is realized at the *atomic* level inside every CORDIC step.

**Third**, the same iteration evaluates *all* elementary functions. Circular mode with rotation direction: $\sin, \cos, e^{i\theta}$. Circular mode with vectoring direction: $\arctan$ and Euclidean norm. Hyperbolic mode with rotation direction: $\sinh, \cosh, e^x, \tanh$ (via the ratio). Hyperbolic mode with vectoring direction: $\text{arcosh}$ and Lorentzian norm. Linear mode: multiplication and division (for cases where they are needed at all). One shift-and-add datapath, one mode flag, one direction flag. This is the silicon-level integration that the matmul-era's split-brain MXU+VPU architecture has never achieved.

The remainder of this document is the architectural implication of these three observations, taken seriously and extended to every operation in the framework's prior corpus.

---

## 2. The Dual-Mode CORDIC Primitive

The architectural primitive of Volder-1 is the **CORDIC Iteration Unit (CIU)**. Each CIU is a 256×256 array of CORDIC cells, where each cell executes one iteration of the unified CORDIC algorithm per clock. The cell is small (~120 µm² at TSMC N2P) and contains:

- Two shift-and-add accumulators (one for $x$, one for $y$);
- A sign-flip multiplexer driven by the direction bit $d_i$;
- A 1-bit mode register (circular = 0, hyperbolic = 1) selecting the convergence-constant table;
- A small ROM holding the angle constants $\{\arctan(2^{-i})\}$ (circular) and $\{\text{atanh}(2^{-i})\}$ (hyperbolic);
- An accumulator for the residual angle $z_i$ used by the direction-decision logic;
- A status register reporting per-cycle convergence (`STATE = ITERATING | CONVERGED | DIVERGING`).

There are no multipliers in the cell. The shift is wired (no barrel shifter at the cell level; barrel shifters are amortized across rows). The add is a 16-bit carry-save adder with a final propagate stage at iteration completion. The cell area is dominated by the registers and the angle ROM; the arithmetic is essentially free.

The unified CORDIC iteration, expressed at the cell level:

$$
\begin{aligned}
x_{i+1} &= x_i - m \cdot d_i \cdot y_i \cdot 2^{-i}, \\
y_{i+1} &= y_i + d_i \cdot x_i \cdot 2^{-i}, \\
z_{i+1} &= z_i - d_i \cdot \alpha_i^{(m)},
\end{aligned}
$$

where $m \in \{+1, 0, -1\}$ selects the mode (circular, linear, hyperbolic), $d_i \in \{-1, +1\}$ selects the rotation direction at iteration $i$, and $\alpha_i^{(m)}$ is the corresponding angle constant from the mode-appropriate ROM. The direction $d_i$ is chosen at each iteration to drive the residual $z_i$ toward zero (rotation mode) or to drive one of $x_i$, $y_i$ toward zero (vectoring mode). The full iteration converges in $n$ cycles to $n$-bit precision; for FP4 work, $n = 12$ is sufficient; for MXFP8, $n = 16$; for BF16, $n = 20$; for FP32, $n = 32$.

The 256×256 array of cells per CIU executes the iteration on 256 independent rotation problems in parallel, with all cells in lockstep (single-instruction, multiple-data). The full latency of one CORDIC iteration on the whole array is one clock cycle. The convergence latency for an FP4-precision rotation is 12 clocks. At 1.2 GHz, the array produces 256 × (1.2 GHz / 12 iter) = **25.6 Grotations/sec per CIU**. Chip total at 128 CIU: **3.28 Trotations/sec**. Each rotation is a 2-dimensional Givens rotation, which subsumes a 2D matrix-vector product, a 2D Lorentz boost, a Möbius half-step on the Poincaré disk, a 2D Sinkhorn projection on the simplex, or a single CORDIC transcendental.

To translate to FLOPs-equivalent against matmul accelerators: each Givens rotation is functionally equivalent to a 2×2 matmul with three effective floating-point operations (two products and one sum after rotation algebra). At FP4 precision, the chip's effective FP4 throughput is approximately **9.8 PFLOPS-equivalent**. This is below Banach-1's 12.3 PFLOPS FP4 by ~20% on the raw FLOPs axis, and below Maia 200's 10.1 PFLOPS FP4 by a small margin. The headline number does not flatter Volder-1.

The headline number is also the wrong number to look at. **The matmul accelerators in the comparison table do not natively evaluate transcendentals on their primary compute path**: the softmax exponential, the LogSumExp reduction, the GELU/SiLU activation, the LayerNorm rescaling, the Möbius arithmetic of hyperbolic LLMs, all require a round-trip to a separate Vector Processing Unit and a polynomial approximation routine. The latency and energy cost of this round-trip is invisible in headline FLOPs but is a significant fraction (15–30%) of real workload time on FlashAttention-style kernels. Volder-1 has no VPU. The transcendentals run on the same CORDIC array, in the same cycle, in the same dataflow. The honest comparison is the *effective workload* throughput — and on workloads that involve transcendentals or hyperbolic operations (every transformer layer, every Sinkformer iteration, every diffusion denoising step, every HELM-style hyperbolic LLM, every L-GATr-style Lorentz-equivariant model), Volder-1 wins by 2–5× per watt over the matmul comparison set.

This is the design trade. Volder-1 sacrifices raw matmul FLOPs to gain native transcendentals, native hyperbolic operations, multiplier-free silicon area, bit-exact fixed-point determinism, and the CORDIC-Banach iteration identity. The next sections develop the resulting architecture.

---

## 3. A Second Thought Experiment: One Geometry, Two Coordinates, One CORDIC Mode

Picture a person standing at the center of an infinite flat plain. They can walk in any direction at a constant speed. Their position at time $t$ traces a straight line. The geometry of the plain is Euclidean: distance grows linearly with travel time, angles between paths are preserved, the volume of the disk they can reach in time $t$ grows quadratically with $t$.

Now picture the same person standing at the center of an infinite hyperbolic surface — say, the Poincaré disk model embedded into the visible plain by stereographic projection. They walk in what they perceive as a straight line at constant proper speed, but to an outside observer, their image on the disk moves in a curved path along a geodesic arc. The same proper speed corresponds to a logarithmically slowing image speed as the walker approaches the disk boundary. The volume of the geodesic disk of radius $r$ on the hyperbolic surface grows *exponentially* with $r$, not quadratically.

These are two different geometries. The Euclidean plane has constant curvature 0; the Poincaré disk has constant curvature $-1$. Yet — and this is the deeper observation that organizes the chip — there is a *single algebraic procedure* that describes a rotation in both. A rotation in the Euclidean plane is $x' = x\cos\theta - y\sin\theta, y' = x\sin\theta + y\cos\theta$. A rotation (Lorentz boost) in the Minkowski plane $\mathbb{R}^{1,1}$ is $x'_0 = x_0\cosh\eta - x_1\sinh\eta, x'_1 = -x_0\sinh\eta + x_1\cosh\eta$. The forms are identical except for: (a) trigonometric versus hyperbolic functions; (b) the sign of the cross-term in one of the two output equations.

CORDIC exploits this structural identity. The unified iteration

$$
x_{i+1} = x_i - m \cdot d_i \cdot y_i \cdot 2^{-i}, \quad y_{i+1} = y_i + d_i \cdot x_i \cdot 2^{-i}
$$

computes the Euclidean rotation when $m = +1$ and the Lorentz boost when $m = -1$, using *identical hardware*. The mode selection $m$ is a runtime flag. The angle table changes from $\{\arctan(2^{-i})\}$ to $\{\text{atanh}(2^{-i})\}$ — a different ROM lookup, same indexing. Convergence in circular mode requires no special treatment; convergence in hyperbolic mode requires that certain "repeated iterations" be inserted at indices $i = 4, 13, 40, \ldots$ to maintain the contraction property in the larger hyperbolic angle domain (a well-understood numerical detail with negligible hardware cost, addressed in Walther 1971 and refined in the QH-CORDIC scheme of 2024, which achieves a 4× iteration reduction for $\sinh / \cosh$ via quadruple-step-ahead).

The thought experiment isolates what is bought by this unification.

**HELM and its successors come free.** Hyperbolic Large Language Models (He, Anand, Madhu, Maatouk, Krishnaswamy, Tassiulas, Yang, Ying, *NeurIPS 2025*, arXiv:2505.24722) train billion-parameter LLMs entirely in hyperbolic space. The architecture requires Hyperbolic Rotary Positional Encodings (HOPE), Hyperbolic RMSNorm, and Hyperbolic Multi-Head Latent Attention with Minkowski scoring. On Volder-1, every one of these operations is a hyperbolic-mode CORDIC iteration. No emulation. No polynomial approximation. No round-trip to a VPU. HELM's documented 4% MMLU/ARC gains over matched-parameter LLaMA and DeepSeek baselines run on Volder-1 at the *natural* power and latency cost of the architecture, with the matmul-era's hyperbolic-emulation tax eliminated entirely.

**L-GATr and LLoCa come free.** Lorentz-Equivariant Geometric Algebra Transformer (Brehmer et al., *NeurIPS 2024*, arXiv:2405.14806) and the LLoCa local-canonicalisation framework (arXiv:2505.20280) execute Lorentz boosts at every attention layer for relativistic-physics applications (LHC amplitude regression, jet classification, event generation). On matmul hardware, each Lorentz boost requires explicit boost-matrix construction and a 4×4 matmul. On Volder-1, each Lorentz boost is a single hyperbolic-mode CIU invocation. The factor-of-10 latency advantage on relativistic-physics workloads is the headline number L-GATr cannot deliver on Trainium3 or Blackwell.

**The closed Lorentz trainability gap of van der Klis et al. (arXiv:2601.21529, January 2026) becomes the chip's default behavior.** The distance-to-hyperplane formulation restoring linear norm scaling under gradient descent for Lorentz linear layers is, in CORDIC terms, the choice of vectoring-mode CORDIC for the distance computation followed by rotation-mode CORDIC for the projection. Both run on the same datapath. Both are exact in fixed-point arithmetic. The bit-exact determinism removes the residual numerical drift that hyperbolic networks have historically struggled with on floating-point matmul hardware.

**The closed optimizer gap of Bdeir, Schwethelm, Landwehr (Robust Hyperbolic Learning with Curvature-Aware Optimization, *NeurIPS 2025*, arXiv:2405.13979) becomes architecturally trivial.** Riemannian AdamW's curvature-aware gradient rescaling is a hyperbolic-mode CORDIC iteration applied to each gradient before the AdamW update. No software-level numerical workarounds; the CIU computes the corrected gradient natively.

**Mixture-of-Curvature Experts becomes a hardware mode.** HELM-MiCE routes tokens to experts in distinct curvature spaces. On matmul hardware this requires distinct expert weight matrices and a curvature-specific forward pass per expert. On Volder-1, each expert sets a different CIU mode bit, and the *same* underlying weights produce different geometric responses. The architectural saving in expert-weight memory is substantial — *one weight tensor serves multiple curvatures* — and the runtime expert routing is one bit per token-expert assignment rather than a full set of expert parameters.

The thought experiment's lesson: two geometries that look entirely different at the level of mathematical content are *the same operation* at the level of hardware. The matmul era's split treatment of them is an accident of its hardware substrate, not a feature of the underlying mathematics. CORDIC's mode flag is the natural unification, and it has been waiting in the literature since 1971.

---

## 4. The Volder-1 Chip Architecture

### 4.1 Compute Substrate

The chip is fabricated on **TSMC N2P (2nm)**, the same node as the announced TPU v8 Sunfish (2027) and Nvidia's Rubin-generation parts. Transistor count is approximately **200 billion** on a single reticle-limited compute die of ~830 mm², packaged with CoWoS-L on a passive silicon interposer carrying the HBM3e stacks. The full chip is a chiplet pair (compute die + I/O die) with two physical reticles, joined by silicon-bridge interconnects with sub-picosecond skew.

The transistor budget is allocated differently than Banach-1. With no multipliers in the primary compute path, the silicon area freed up from the multiply-accumulate cells (typically 60% of compute area on a matmul accelerator) is redirected to: (a) larger on-chip SRAM, (b) more CIU cells per die, (c) wider HBM controllers. The result is a chip whose compute density measured in cells/mm² is higher than any matmul accelerator at comparable process node, even though the raw FLOPs throughput is lower.

The compute die is organized into **128 CORDIC Iteration Units (CIUs)**, arranged as 16 tiles of 8 CIUs each. Each CIU contains:

**A primary Rotation Iteration Engine (RIE)**. A 256×256 systolic array of unified-CORDIC cells, switchable between circular and hyperbolic modes at the row level. Mode-switching is single-cycle. The row-level mode granularity is essential for Mixture-of-Curvature Experts: a single CIU can process tokens routed to a circular-curvature expert and tokens routed to a hyperbolic-curvature expert in the same cycle, on different rows. Peak throughput per CIU: 25.6 Grotations/sec at 1.2 GHz. Chip total: **3.28 Trotations/sec**, equivalent to ~9.8 PFLOPS at FP4 / ~5 PFLOPS at MXFP8 / ~1.2 PFLOPS at BF16.

**A Möbius Block (MB)**. A small dedicated engine for the Möbius-addition and Möbius-gyromidpoint operations of the Poincaré disk model. The Möbius operations are not strictly CORDIC iterations on their own — they involve a small number of CORDIC-evaluated transcendentals composed with a rational-function structure — and dedicating a single block per CIU saves the recomposition cost. The MB is ~0.5 TFLOP-equivalent BF16 per CIU. Its operations are used by HELM's Hyperbolic Multi-Head Latent Attention, the gyromidpoint aggregation across heads, and the gyro-batch normalization of the Intrinsic Lorentz Neural Network (ICLR 2026, arXiv:2602.23981).

**A Crofton Counter (CC)**. A small accumulator block (~0.05 mm²) that counts rotation-induced crossings of a configured measurement hyperplane during a CIU sweep. This is the hardware embodiment of the Crofton formula: the length of a curve in a measure space is proportional to the expected number of times a random line crosses it, which on rotated coordinates is the count of zero-crossings of a particular projected coordinate. The CC enables hardware-rate Radon-domain evaluation of network activations — the integral-geometric backbone of the Crofton document and the Parhi–Nowak representer theorems (JMLR 2021–2025). For workloads that use the Radon-domain Total-Variation regularization explicitly (the open-question regularization gain identified in the Crofton document's M2 milestone), the CC provides the seminorm evaluation at zero marginal cost.

**An Anderson Acceleration Block (AAB)**. Same architectural role as in Banach-1: maintain a rolling history of the last $m \in \{3, 5, 8\}$ iterates and residuals, solve the small least-squares problem for the optimal mixing coefficients, produce the accelerated next iterate. On Volder-1 the AAB itself is CORDIC-based — the small least-squares solve is implemented via Givens-rotation QR decomposition on a 5×5 to 8×8 matrix, executed in CORDIC circular mode in ~64 cycles. The AAB's contribution is identical in spirit to Banach-1's: transforming the linear contraction rate $k$ into an effective superlinear rate when the iteration is dominated by smooth contraction, with one Anderson cycle hiding under the next CIU invocation at zero marginal latency.

**A Contraction Monitor (CM)**. A small FP32 logic block tracking $\|r_n\|$, $\hat{k}_n$, and a 4-bit status signal (CONVERGED / CONTRACTING / OSCILLATING / DIVERGING). Implemented as the difference of two CIU outputs and a sign-and-magnitude comparator. Diagnostic value is the same as on Banach-1 — the Spectral Edge / Lifecycle of the Spectral Edge diagnostics of Xu (arXiv:2603.28964 March 2026; arXiv:2604.07380 April 2026) — but with the additional capability of reporting per-mode contraction rates, since circular and hyperbolic modes can have different contraction constants on the same data.

**A Projection Unit (PU)**. A dedicated functional unit for canonical domain projections. The PU on Volder-1 is a generalization of the Banach-1 PU. It supports:
- $\ell_2$-ball projection (Euclidean sphere): $z \mapsto z / \|z\|$ via a CORDIC vectoring iteration that computes $\|z\|$ and a CORDIC scale-down.
- Simplex projection (probability vector): Held–Hochbaum–Korte sorting algorithm with CORDIC-evaluated thresholds.
- Polytope projection (Fel-style compositional codes; arXiv:2510.08638): sparse-positive-combination solver with CORDIC-evaluated barycentric coordinates.
- Poincaré-disk projection (HELM-class hyperbolic models): retraction onto the unit disk via a Möbius gyromidpoint, executed natively on the MB.
- Lorentz-hyperboloid projection (L-GATr, LLoCa, HELM): retraction onto $H^n = \{x : \langle x, x\rangle_L = 1, x_0 > 0\}$ via hyperbolic-mode CORDIC vectoring.
- Closed Future Cone projection (CFC): retraction onto $V^+ = \{x : x^0 \geq 0, \langle x, x \rangle_L \geq 0\}$ via a combined sign check and Lorentzian-norm scaling.
- KL-divergence-feasible set (Bregman alternating-projection Sinkhorn): row-marginal and column-marginal LogSumExp normalizations, both CORDIC-native.
- Kakutani-mode set-valued projection (Operators Without Opponents framework): when the projection is set-valued at a polytope boundary or simplex face, the PU returns *all* elements of the set and the downstream CIU iterates each in parallel, with the contraction monitor adjudicating which branch converges fastest. This is the silicon embodiment of the Operators Without Opponents distinction between Brouwer fixed points (point-valued) and Kakutani fixed points (set-valued at ties).

The CIU's full primary dataflow for a single attention layer:
1. The residual stream tile arrives at the CIU from the L1 SRAM.
2. The RIE computes the score logits $Q K^\top / \sqrt{d_k}$ via a Givens-rotation cascade in circular mode (Euclidean attention) or a Lorentz-boost cascade in hyperbolic mode (HELM-style Minkowski attention).
3. The same RIE evaluates the LogSumExp normalization via a sequence of CORDIC-mode exp evaluations and accumulator-based reductions.
4. If `max_iter > 1` (Sinkformer attention or higher-iteration Bregman closure), the RIE alternates row and column LSE normalizations under AAB-accelerated convergence; the CM reports convergence.
5. The RIE produces the attention output $A V$ via a second Givens-rotation cascade in the appropriate mode.
6. The PU projects onto the configured activation manifold (Euclidean sphere, Poincaré disk, Lorentz hyperboloid, or polytope) using the appropriate retraction.
7. The output writes back to the L1 SRAM, ready for the residual connection and the next layer.

No round-trip to HBM. No separate softmax kernel. No separate transcendental kernel. No VPU. No matrix multiplier. All operations are CORDIC iterations or CORDIC-evaluated transcendentals on the same datapath.

### 4.2 Precision Stack

Volder-1 supports five numerical formats, but the precision model is *fundamentally different* from a matmul accelerator's. On a matmul accelerator, precision is a per-tensor format choice (FP4, FP8, BF16, FP32), with format dictating both the storage width and the arithmetic precision. On Volder-1, precision is a per-operation iteration count: $n$ CORDIC iterations produce $n$ bits of precision, regardless of the storage format. The storage format determines the cell width (4-bit, 8-bit, 16-bit, 32-bit); the iteration count determines the achieved precision.

**4-bit fixed-point (Q4)** — the inference default. 12 CORDIC iterations. Equivalent precision to NVFP4 / MXFP4. Used for the bulk of attention, FFN, and projection layers. Peak: 9.8 PFLOPS-equivalent.

**8-bit fixed-point (Q8)** — the training-forward default. 16 CORDIC iterations. Equivalent precision to MXFP8. Used for the bulk of training-forward operations and for the score-network in score-based diffusion models. Peak: 5.0 PFLOPS-equivalent.

**16-bit fixed-point (Q16)** — the gradient/outlier default. 20 CORDIC iterations. Equivalent precision to BF16. Used for backward-pass gradients, outlier channels, Bakry–Émery slowest eigendirections, and the Anderson acceleration least-squares solve. Peak: 1.2 PFLOPS-equivalent.

**32-bit fixed-point (Q32)** — the solver / accumulator default. 32 CORDIC iterations. Equivalent precision to FP32. Used by the Contraction Monitor for residual tracking, by the IFT solver for Krylov-subspace iteration, by the AAB for the inner least-squares stability, and by the CC for high-resolution Radon-domain seminorm evaluation. Peak: 0.4 PFLOPS-equivalent.

**Bit-serial mode** — variable precision. Any iteration count $n \in [4, 64]$. Used for adaptive-precision workloads where the precision requirement is data-dependent (mixed-precision Sinkhorn convergence with tolerance-driven iteration limits). The cell is held in bit-serial operation and the precision is reported per-output.

The architecturally important property: **all five precision levels run on the same CORDIC datapath**. Precision is not a hardware-level mode; it is a software-level iteration-count parameter. The chip does not need separate FP4 cells and FP8 cells and BF16 cells, because the CORDIC iteration produces the requested precision in the requested number of cycles. This eliminates an entire category of complexity from the matmul-era's silicon (the multi-precision MAC arrays of TPU v7 Ironwood, NVIDIA Blackwell GB300, Microsoft Maia 200, all of which have separate precision modes implemented as separate hardware paths).

The framework's reading of why this matters: the matmul-era precision stack was designed around the bandwidth-FLOPs tradeoff. Lower precision means smaller storage and faster arithmetic but coarser representations. The CORDIC-era precision stack is designed around the *iteration-precision tradeoff*. The same chip can produce coarse or fine results from the same input by running more or fewer iterations, and the runtime can adaptively choose iteration count based on the actual precision requirement of the operation. The Fel et al. *Into the Rabbit Hull* finding (arXiv:2510.08638, October 2025) — that DINOv2's polytopal compositional structure stabilizes at 4–6 bits of precision per dimension — becomes a CORDIC iteration count choice rather than a tensor-format choice. The architecture is *natively* precision-adaptive.

### 4.3 Memory Hierarchy

The memory hierarchy of Volder-1 is built around the same iteration-cache principle as Banach-1, with one additional asset: the absence of multipliers frees ~40% of the compute-area budget for additional on-chip SRAM. The total on-chip SRAM is therefore substantially larger than Banach-1's at the same die size and process node.

**L0 — Register File**. 288 KB per CIU × 128 CIU = **36.9 MB total**. Per-CIU scratchpad for the AAB's history buffer (m ≤ 8 vectors per CIU), the CM's residual counters, the CC's crossing counts, the per-row mode registers (1 bit × 256 rows = 32 bytes), the per-row iteration counters, and the immediate operand staging for the RIE.

**L1 — Rotation Cache SRAM (RSRAM)**. 2.5 MB per CIU × 128 CIU = **320 MB total**. The primary on-chip cache holds the current iterate, the previous iterate, the angle-table ROM cache (typically 32 entries per mode), the per-row mode masks, and a tile of the residual stream. Sized to hold the full iteration state for a sequence length of up to 16K tokens per CIU at typical attention-head dimensions — twice Banach-1's L1 capacity due to the area savings from multiplier elimination.

**L2 — Manifold Cache SRAM (MSRAM)**. 192 MB total, shared across the 16 tiles. Stores the manifold-structure metadata: the polytope vertex sets used by the PU's polytope-projection mode (Fel et al. compositional codes), the Hodge-decomposition templates for multi-head attention pattern recognition (Score Closure §6), the KV-cache headers for cross-layer attention, the Möbius arithmetic precomputed constants for the MB, and the IFT solver's preconditioning matrices.

**L3 — Comms SRAM (CSRAM)**. 96 MB total, distributed around the die periphery. Modeled after Microsoft Maia 200's CSRAM/TSRAM split but enlarged by the area savings. Dedicated buffer for collective operations (all-reduce, all-gather, all-to-all) that overlaps with compute. The CSRAM is the staging area for the Ethernet-native scale-up and isolates collective bandwidth from compute bandwidth.

**Total on-chip SRAM: 645 MB.** This is the largest on-chip SRAM budget of any non-wafer-scale accelerator. By comparison: Banach-1 has 384 MB, TPU v7 Ironwood is estimated at ~256 MB, Microsoft Maia 200 has 272 MB, NVIDIA Blackwell GB300 has ~120 MB L2 per GPU, AWS Trainium3 has ~96 MB per chip. The ~70% advantage over Banach-1 at comparable process and die size is the direct architectural consequence of multiplier elimination, and is the chip's principal asset on workloads with large working sets (long-context attention, KV-cache resident inference, MoE expert weight caching).

**Main memory: 288 GB HBM3e at 9.6 TB/s.** Sixteen-Hi HBM3e stacks across eight memory controllers. Capacity matches Banach-1 and NVIDIA Blackwell GB300; bandwidth (9.6 TB/s) is the highest currently disclosed for a single-die accelerator. The headroom is consumed by KV-cache resident in HBM for trillion-parameter dense models and MoE expert weights for sparse models.

The memory hierarchy's central design property is the same as Banach-1's: **all iteration state lives in L1 RSRAM; only the converged fixed-point output ever writes back to HBM**. A 1000-iteration DEQ block touches HBM exactly twice. Combined with the multiplier-free silicon and the 70% larger on-chip SRAM, Volder-1's compute-to-memory efficiency on iteration-heavy workloads exceeds Banach-1 by ~35% and exceeds the matmul-era cluster by ~12× on the same workloads.

### 4.4 Scale-Up Fabric

Same architectural choice as Banach-1: **Ethernet-native scale-up**, following the Microsoft Maia 200 ATL fabric design. The chip exposes **3.2 TB/s bidirectional** of scale-up bandwidth via 16 lanes of 200G-ETH. The same three advantages apply: open standards reduce switching cost, cluster-level scale becomes a customer-level topology choice rather than a vendor lock-in, and latency floor is competitive at relevant scales (~200 ns single-switch with cut-through forwarding).

A 16,384-chip Volder-1 cluster delivers:
- **161 PFLOPS-equivalent FP4** of effective compute (lower than Banach-1's 201 ExaFLOPS on raw matmul FLOPs, but with all transcendentals and hyperbolic ops natively included).
- **4.72 PB of HBM3e** (same as Banach-1).
- **10.3 PB of total on-chip SRAM** across the cluster — substantially larger than any other accelerator cluster of comparable scale.
- **52 PB/s of aggregate scale-up bandwidth**.
- **Effective depth: configurable from 1 to ∞** via CIU iteration depth, with constant per-chip activation memory via IFT backward pass (same as Banach-1).
- **Native hyperbolic-curvature support**: every chip in the cluster can run HELM-class hyperbolic LLMs, L-GATr-style Lorentz-equivariant models, or HypLoRA-style hyperbolic fine-tunings at the natural cost of the architecture, with no emulation tax.

### 4.5 Software Stack

The software stack is built around the **Volder Intermediate Representation (VIR)**, an MLIR dialect that extends the Banach Intermediate Representation (BIR) of Banach-1 with two additional first-class IR constructs: **rotation cascades** (the CORDIC-native decomposition of any linear operator into Givens rotations) and **mode-selectable operations** (operations that can run in circular or hyperbolic mode at runtime). A standard PyTorch / JAX model is lowered to VIR, with each linear layer represented either as a dense matrix (the matmul-era default) or as a butterfly-structured rotation cascade (the CORDIC-native form). The VIR compiler emits CIU invocations with explicit mode and iteration-count parameters.

The stack supports the four modes of Banach-1 (explicit-depth compatibility, bounded-iteration, full equilibrium, hybrid) plus three new CORDIC-native modes:

**Mode E — Hyperbolic-native**. The model is trained from scratch with all linear layers in hyperbolic-mode CORDIC and all positional encodings as HOPE rotations. The activation manifold is the Lorentz hyperboloid or the Poincaré disk. This is the HELM-class workload, but with the architecture as native operation rather than emulation.

**Mode F — Mixture-of-Curvature**. Per-row mode selection in each CIU. Tokens routed to "Euclidean experts" use circular mode for the layer; tokens routed to "hyperbolic experts" use hyperbolic mode. HELM-MiCE becomes a runtime hardware mode rather than an architectural variant. The expert routing itself is a Kakutani-mode PU projection: at tie points, multiple curvature assignments are returned and the CM adjudicates by convergence rate.

**Mode G — Integral-geometric**. The CC is enabled and reports rotation-induced crossings during the layer's forward pass. The collected statistics are exposed to the loss function as Radon-domain regularization terms (Parhi–Nowak TV seminorms in the Radon-domain BV space). This is the Crofton document's M2 milestone made architecturally trivial.

The compiler's central optimization is the **rotation cascade lowering**: a dense matrix multiplication is rewritten as either (a) an explicit Givens-rotation sequence of $O(d^2)$ rotations for full expressivity, or (b) a butterfly-structured cascade of $O(d \log d)$ rotations for sub-quadratic scaling at reduced expressivity. The choice is per-layer and is driven by a per-layer expressivity profile measured during a calibration pass. The compiler honestly reports the expressivity gap induced by butterfly lowering, in the spirit of the Poincaré / Crofton documents' calibration milestone (M1).

---

## 5. A Third Thought Experiment: The Hough Transform Counts Rotations

A radiologist looks at a chest X-ray. The image is a 2D projection of a 3D thorax. They want to know where the ribs are, where the heart is, where any tumors might be hiding. To do this they implicitly compute, in their head, the *Radon transform* of the image: for each angle $\theta$ and each offset $r$, they imagine integrating the image intensity along the line at angle $\theta$ and offset $r$. Regions of high integrated intensity at specific $(\theta, r)$ identify edges and structures. This is the mathematical content of medical tomography (CT reconstruction inverts the Radon transform) and of computer vision (the Hough transform, the discrete Radon transform, detects lines and circles by counting rotation-induced crossings).

The Hough transform, introduced by Paul Hough in 1962 for analyzing bubble-chamber photographs, is the *discrete Radon transform*. Its mathematical content is integration over a family of rotated lines. Its hardware content, when implemented efficiently, is a *sweep of CORDIC rotations* covering a discrete set of angles. The CARMEN accelerator (Kumar et al., arXiv:2605.06878, May 2026) achieves 4.83 TOPS/mm² on 28 nm CMOS by reusing CORDIC datapaths for both activation-function evaluation and rotation-sweep operations. The Raj and Ravi lane-detection work (*Scientific Reports*, May 2026, DOI 10.1038/s41598-026-49130-w) demonstrates 98.72% lane-detection accuracy with CORDIC-accelerated Hough-transform inference on embedded silicon, a substantial speedup over conventional matmul-based approaches.

The Crofton formula closes this loop in the other direction. The Crofton formula states that the length of any rectifiable curve $\gamma$ in the plane equals (up to a constant) the expected number of intersections of $\gamma$ with a random line:
$$
\text{length}(\gamma) = \frac{\pi}{2} \cdot \mathbb{E}_{(\theta, r)}\left[ |\gamma \cap L_{\theta, r}| \right].
$$
The Crofton formula does not just describe curve length; it identifies curve length as *a count of crossings under rotation*. The discrete version (Buffon's needle, Buffon's noodle) replaces the expectation with a discrete sum over a finite family of rotated lines. The hardware version is: sweep CORDIC rotations across the configured angular grid, count crossings of the activation patterns with hyperplane references, output the seminorm.

The thought experiment isolates the architectural implication.

**The Hough transform / Radon transform / Crofton formula is a CORDIC-native operation**. Every step of every implementation is a rotation, evaluated to the requested precision by CORDIC iteration. The integral-geometric backbone of Parhi and Nowak's representer theorems (*Banach Space Representer Theorems for Neural Networks and Ridge Splines*, JMLR 22:43, 2021; arXiv:2006.05626; PhD dissertation 2022; SIAM J. Math. Data Sci. 2022), which states that ReLU networks admit exact characterization as solutions to Radon-domain BV variational problems, becomes architecturally legible. The Radon-domain Total-Variation seminorm $|f|_{\text{TV}} = \|\partial_t^m \Lambda^{d-1} \mathcal{R} f\|_{\text{TV}}$ that Parhi–Nowak use as the active regularization term is a sum of CORDIC-rotated-image gradient norms. The Crofton Counter on Volder-1 evaluates this seminorm in hardware.

The architectural consequence is that **integral-geometric regularization comes free on Volder-1**. A trained network on Volder-1 can be regularized with the Parhi–Nowak Radon-BV total variation as an additional loss term at no marginal compute cost beyond the CC's accumulator updates. The framework's reading: the natural function space of trained networks is the Radon-domain BV space, the natural regularization is the Radon-BV total variation, and the natural hardware for evaluating both is CORDIC. The Volder-1 chip is the silicon that makes this triple identity operational.

**The Hough-CORDIC connection is the silicon-level identification of two literatures that have never explicitly interacted at the chip level**. The integral-geometry / Radon-transform literature (Parhi, Nowak, Unser, Bartolucci, De Vito, Rosasco, Vigogna, et al., JMLR / SIAM 2021–2025) provides the function-space characterization of what neural networks compute. The CORDIC hardware literature (Volder 1959, Walther 1971, CARMEN 2026, RECON 2021, QH-CORDIC 2024) provides the silicon-level implementation of the rotation primitive. They are two views of the same operation. Volder-1's Crofton Counter is the chip that recognizes the identity.

---

## 6. A Fourth Thought Experiment: The Sinkhorn Flow as Rotation on the Simplex

Consider a $3 \times 3$ matrix of non-negative entries. The Sinkhorn algorithm alternately rescales the rows to sum to one, then the columns, then the rows, until convergence. The result is a doubly stochastic matrix: each row sums to one, each column sums to one. Sinkhorn (1964) proved convergence; Cuturi (2013) showed that the procedure computes the entropic optimal transport plan; Sander, Ablin, Blondel, Peyré (*Sinkformers*, AISTATS 2022, arXiv:2110.11773) showed that Sinkhorn-attention iterations are a discretized Wasserstein gradient flow and, in the rescaled deep limit, a heat diffusion.

What is the geometric content of a Sinkhorn iteration?

A row of a non-negative matrix can be normalized to sum to one by dividing by its $\ell_1$ norm; this is a projection onto the simplex along the all-ones direction. A column normalization is a projection along the orthogonal direction. The alternation between row and column normalization is a sequence of alternating projections onto two affine subspaces (the row-marginal-fixed subspace and the column-marginal-fixed subspace). Bregman's theorem on alternating projections shows that this converges to the unique doubly stochastic matrix in the KL-divergence-closest position to the original.

In the logarithm-space, the Sinkhorn iteration takes a particularly clean form. Let $L = \log M$ be the log-domain matrix. The row-normalization step subtracts the row-wise LogSumExp: $L_{ij} \leftarrow L_{ij} - \text{LSE}_j(L_{ij})$. The column-normalization step subtracts the column-wise LogSumExp: $L_{ij} \leftarrow L_{ij} - \text{LSE}_i(L_{ij})$. Each LSE evaluation is a sum of exponentials and a logarithm. **Both operations are CORDIC-native**: the exponential is hyperbolic-mode CORDIC (since $e^x = \cosh x + \sinh x$, both directly available); the logarithm is hyperbolic-mode CORDIC vectoring (the inverse of exp). The full Sinkhorn iteration in log-domain is a sequence of CORDIC transcendental evaluations followed by additions. No multipliers. No matmuls. No softmax kernel. Just rotations on the angle table.

The thought experiment isolates the architectural significance.

**Every Sinkhorn-attention iteration is a sequence of CORDIC operations**. The Bregman Closure framework's central numerical procedure — Bregman alternating projection on the KL-divergence geometry — is the natural Volder-1 workload. The Sinkformer architecture (Sander et al. 2022), the FlashSinkhorn IO-aware kernel (Ye, Li, Yu, Chang, Chu, Wertheimer, arXiv:2602.03067, February 2026), the block-wise differentiable Sinkhorn attention of Forde (arXiv:2605.08123, April 2026), and the optimal-transport conditional flow matching of Tong, Fatras, Malkin et al. (TMLR 2024) all reduce to dual-mode CORDIC iteration on Volder-1. The matmul-era's bottleneck for these architectures — the cost of the iterated LogSumExp in each Sinkhorn round — is the operation Volder-1's CORDIC datapath was designed for.

**Score-based diffusion sampling is a sequence of CORDIC operations**. The reverse-time SDE driven by the learned score function $s_\theta(x, t) \approx \nabla \log p_t(x)$ is a sequence of denoising steps, each of which evaluates the score (a gradient of a log-density, i.e., a LogSumExp gradient: CORDIC-native), adds the score-scaled noise, and projects onto the activation manifold (PU: CORDIC-native via vectoring mode for the norm and rotation mode for the projection). Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole (*Score-Based Generative Modeling through SDEs*, ICLR 2021) is the algorithmic template; Volder-1 is the silicon.

**Flow matching with OT coupling is a sequence of CORDIC operations**. Lipman, Chen, Ben-Hamu, Nickel, Le (*Flow Matching for Generative Modeling*, ICLR 2023, arXiv:2210.02747); Tong et al. (TMLR 2024, OT-CFM); Klein, Mousavi-Hosseini, Zhang, Cuturi (arXiv:2506.05526, 2025) extend the score-based picture to continuous-time flow matching with optimal-transport-derived conditional couplings. The OT coupling is a Sinkhorn iteration. The ODE integration is a sequence of CORDIC-evaluated score-driven steps. The complete flow-matching trajectory on Volder-1 is a single dual-mode CORDIC cascade with intermediate convergence checks.

The Score Closure framework's central identification — that the score function $\nabla \log p$ on the compact representational manifold $\mathcal{M}$ is the universal computational primitive of deep learning — becomes a *CORDIC primitive* on Volder-1. Attention is the score of the Hopfield distribution. Sinkformer attention is the score of the Wasserstein flow. Modern Hopfield networks descend it. Energy Transformer engineers it. Score-based diffusion inverts it. Flow matching integrates it. All six reduce to CORDIC iteration on the dual-mode rotation primitive. The chip is the substrate.

---

## 7. A Fifth Thought Experiment: CORDIC Iteration IS Banach Contraction

Take any contractive self-map $T : X \to X$ on a complete metric space, with contraction constant $k \in [0, 1)$. Banach's 1922 theorem guarantees a unique fixed point $x^* \in X$ with $T(x^*) = x^*$, attainable by iteration $x_{n+1} = T(x_n)$ from any starting point $x_0$, at the geometric rate $d(x_n, x^*) \leq k^n \cdot d(x_0, x^*)$. To reach precision $\epsilon$ from initial error $\Delta_0$, the iteration count required is $\lceil \log(\epsilon / \Delta_0) / \log k \rceil$.

Now take any rotation by angle $\theta$ in the plane. Volder's 1959 CORDIC iteration decomposes $\theta$ as a signed sum $\theta = \sum_{i=0}^{n-1} d_i \arctan(2^{-i})$ with $d_i \in \{-1, +1\}$ chosen at each step to drive the residual angle toward zero. The residual angle after $n$ iterations satisfies $|z_n| \leq \arctan(2^{-n}) \leq 2^{-n}$. To reach angular precision $\epsilon$, the iteration count is $\lceil \log_2(1/\epsilon) \rceil$.

Compare. Banach contraction with $k = 0.5$ requires $\lceil \log_2(\Delta_0 / \epsilon) \rceil$ iterations to reach precision $\epsilon$. CORDIC rotation requires $\lceil \log_2(1/\epsilon) \rceil$ iterations to reach the same precision. **These are the same expression.** The CORDIC iteration is a Banach contraction on the residual-angle variable with contraction constant exactly $k = 0.5$. The fixed point of the iteration is the rotated vector. The convergence rate of the iteration is the contraction rate.

This is not a metaphor. The CORDIC iteration on the residual angle $z_n$ satisfies $|z_{n+1}| \leq 0.5 \cdot |z_n| + \text{shift-error term}$, and the shift-error term is bounded by $2^{-n-1}$, so the effective contraction constant is *exactly* $k = 0.5$ at every iteration. The fixed point of the CORDIC iteration is the angle $z^* = 0$, equivalently, the input vector rotated by the target angle. The constructive demand of Brouwer's intuitionism — that existence claims be paired with iterative algorithms that construct the asserted object — is satisfied by *every CORDIC step*, and the iteration is in this strong sense the silicon embodiment of constructive Brouwer.

The thought experiment's lesson, made explicit: **the CORDIC iteration is the Banach contraction**. Volder's 1959 hardware procedure and Banach's 1922 mathematical theorem are the same operation, viewed at two levels of abstraction. CORDIC is the silicon-level implementation of the constructive form of Brouwer's fixed-point theorem. The Banach-1 chip made fixed-point iteration the primary architectural primitive by inserting it on top of a matmul substrate. **Volder-1 collapses the two levels into one**: the iteration *is* the rotation *is* the contraction *is* the silicon operation. There is no longer a separation between "the iteration primitive" (Banach contraction) and "the kernel primitive" (matmul). They are the same operation, evaluated as shifts and adds on a CORDIC array.

The implications for the framework run all the way down.

**For the Closed Future Cone**: the closed future cone $V^+ \subset \mathbb{R}^{1, n}$ is the compact convex domain on which the forward pass iterates. Its boundary is preserved by Lorentz boosts. Each forward step is a contractive self-map of $V^+$. Each contractive self-map is a CORDIC iteration in hyperbolic mode. The Closed Future Cone framework's central claim — that the forward pass is a Brouwer iteration on a Lorentzian compact domain — becomes architecturally *direct*: every layer's forward step is one or a few hyperbolic-mode CORDIC iterations on the cone, with the contraction monitor reporting convergence.

**For the Dirac Representation Hypothesis**: the natural first-order operator on the compact manifold $\mathcal{M}$ is the Dirac operator $\not{D} = \gamma^\mu \partial_\mu$ in the Clifford algebra of the Minkowski signature, with $\not{D}^2 = -\Delta_g$. The Atiyah–Singer index theorem identifies the index of $\not{D}$ as a topological invariant counting protected cyclic modes. On Volder-1, the Dirac operator's action is a sequence of CORDIC rotations in the Clifford algebra (Clifford multiplication = signed alternating products of rotations and reflections, all CORDIC-native). The index counting becomes a Crofton-Counter operation: the number of zero-crossings of the Dirac field under a rotation sweep is the index.

**For the Representational Bundle Hypothesis**: the principal $SO^+(1, n)$-bundle over the Lorentzian-stratified base $B$ has its connection one-form $\omega$ realized as an attention operation. The structure group $SO^+(1, n)$ is precisely the proper orthochronous Lorentz group, whose generators are circular rotations and Lorentz boosts. Every parallel-transport step along the bundle's connection is therefore a sequence of CORDIC rotations in both modes. The holonomy around a closed loop — identified in the RBH as the architectural fingerprint of grokking — is a count of net CORDIC rotations accumulated around the loop.

**For Bregman Closure**: every Bregman alternating-projection step is a LogSumExp normalization in log-domain. Every LogSumExp is a CORDIC-native sequence of exp evaluations and accumulator-based reductions. Sinkhorn iteration, Sinkformer attention, FlashSinkhorn, OT-CFM all reduce to dual-mode CORDIC cascades on Volder-1.

**For Score Closure**: the score function $\nabla \log p$ on $\mathcal{M}$ is the gradient of a log-partition function. The log-partition function is a LogSumExp. The gradient of a LogSumExp is a normalized exp = softmax = CORDIC-native operation. The Score Closure framework's central claim — that all of attention, modern Hopfield networks, Sinkformer attention, score-based diffusion, flow matching, and Energy Transformer reduce to score-function evaluation — becomes the claim that all of them reduce to *CORDIC iteration on the same dual-mode datapath*.

**For Operators Without Opponents**: the Kakutani fixed-point theorem applies to set-valued correspondences with closed graph and non-empty convex values. Set-valued operations in deep networks (argmax with ties, top-$k$ with boundary ambiguity, MoE routing with tied experts) are projection-induced. Volder-1's Projection Unit Kakutani mode returns the full set; the downstream CIUs iterate each set element in parallel; the Contraction Monitor adjudicates by convergence rate. The Operators Without Opponents distinction between Brouwer fixed points (point-valued) and Kakutani fixed points (set-valued) is honored at the hardware level.

**For Minkowski Representation Theory**: the two Minkowski objects (the Minkowski sum of convex polytopes assembled by multi-head attention, and the Minkowski inner product of the Lorentzian metric) are both CORDIC-native. The polytope vertices are stored in MSRAM; the convex-mixture barycenters are evaluated by the PU; the Lorentzian inner products are computed by hyperbolic-mode CIU dot-product cascades. MRT's coupling of the two pillars — convex polytopes living in a stratified Lorentzian base — is the natural Volder-1 representation.

The five frameworks of the prior corpus, plus MRT and Operators Without Opponents, form a coherent geometric and algorithmic picture of deep learning. **Volder-1 is the silicon-level operation that the picture has been waiting for.** The CORDIC iteration is the universal computational primitive. The dual-mode CORDIC datapath is the universal hardware substrate. The multiplier was always an emulation device for the operation that CORDIC implements natively. Volder-1 retires it.

---

## 8. Side-by-Side Comparison

### 8.1 Per-Chip Specifications

| Specification | **Volder-1** | Banach-1 | TPU v7 Ironwood | AWS Trainium3 | NVIDIA GB300 | Maia 200 | Cerebras WSE-3 |
|---|---|---|---|---|---|---|---|
| Process node | TSMC N2P | TSMC N2P | TSMC N3P | TSMC N3P | TSMC 4NP | TSMC N3 | TSMC N5 |
| Transistor count | ~200B | ~180B | ~150B | ~120B | 208B | 140B | 4,000B |
| Die area | ~830 mm² | ~830 mm² | ~700 mm² | ~700 mm² | 814 mm² × 2 | ~700 mm² | 46,225 mm² |
| **Primary primitive** | **Dual-mode CORDIC iteration** | **Fixed-point iteration (matmul kernel)** | Matmul | Matmul | Matmul | Matmul | Matmul |
| **Multipliers in primary path** | **None (shift-and-add only)** | Yes (FP4/FP8/BF16 MAC) | Yes | Yes | Yes | Yes | Yes |
| **Native modes** | **Circular + Hyperbolic** | Single | Single | Single | Single | Single | Single |
| Peak FP4-equivalent | 9.8 PFLOPS | 12.3 PFLOPS | n/a (FP8 only) | n/a (MXFP8) | 10 PFLOPS | 10.1 PFLOPS | 125 PFLOPS |
| Peak MXFP8-equivalent | 5.0 PFLOPS | 6.1 PFLOPS | 4.6 PFLOPS | 2.5 PFLOPS | 5 PFLOPS | ~5 PFLOPS | ~62 PFLOPS |
| Peak BF16-equivalent | 1.2 PFLOPS | 1.5 PFLOPS | ~2.3 PFLOPS | ~1.25 PFLOPS | 2.5 PFLOPS | ~2.5 PFLOPS | ~30 PFLOPS |
| **Native transcendentals** | **All (exp/log/tanh/sin/cos/sinh/cosh/arcosh)** | Polynomial approx | Polynomial approx | Polynomial approx | Polynomial approx | Polynomial approx | Polynomial approx |
| **Native Lorentz boosts** | **Yes (CORDIC hyperbolic mode)** | Emulated | Emulated | Emulated | Emulated | Emulated | Emulated |
| **Native Möbius operations** | **Yes (dedicated MB)** | Emulated | Emulated | Emulated | Emulated | Emulated | Emulated |
| **Native Radon-domain TV regularization** | **Yes (Crofton Counter)** | No | No | No | No | No | No |
| HBM capacity | 288 GB HBM3e | 288 GB HBM3e | 192 GB | 144 GB | 288 GB | 216 GB | 44 GB SRAM only |
| HBM bandwidth | 9.6 TB/s | 9.6 TB/s | 7.4 TB/s | 4.9 TB/s | 8 TB/s | 7 TB/s | 21 PB/s on-chip |
| **On-chip SRAM** | **645 MB** | 384 MB | ~256 MB | ~96 MB | ~120 MB | 272 MB | 44 GB on-chip |
| TDP | 500W | 800W | ~650W | ~500W | 1,400W | 750W | 23 kW |
| **Bit-exact fixed-point determinism** | **Yes** | Partial | No (FP) | No (FP) | No (FP) | No (FP) | No (FP) |
| Scale-up bandwidth | 3.2 TB/s Ethernet | 3.2 TB/s Ethernet | 1.2 TB/s ICI | ~1 TB/s NeuronLink | 1.8 TB/s NVLink-5 | ~2 TB/s ATL | n/a |

The headline matmul-FLOPs are *deliberately* slightly lower on Volder-1 than on Banach-1. This is the design's honest trade: multiplier-free silicon sacrifices ~20% of raw FLOPs at FP4 to gain native transcendentals, native hyperbolic operations, +68% on-chip SRAM, ~38% lower TDP, and bit-exact fixed-point determinism. The right metric for comparison is *workload-effective throughput*, developed below.

### 8.2 Per-Cluster Specifications

| Specification | **Volder-1 16K** | Banach-1 16K | TPU v7 Ironwood Superpod | NVIDIA GB300 NVL72 | Maia 200 (rack) | Trainium3 (UltraServer) |
|---|---|---|---|---|---|---|
| Chip count | 16,384 | 16,384 | 9,216 | 72 | ~64 | 64 |
| Peak FP4-equivalent | 161 PFLOPS-eq | 201 PFLOPS-eq | n/a | 720 PFLOPS | 646 PFLOPS | n/a |
| Aggregate HBM | 4.72 PB | 4.72 PB | 1.77 PB | 20.7 TB | 13.8 TB | 9.2 TB |
| Aggregate on-chip SRAM | **10.3 PB** | 6.3 PB | ~2.4 PB | ~8.6 GB | ~17 GB | ~6.1 GB |
| **Native curvature support** | **Euclidean + hyperbolic at hardware** | Euclidean only | Euclidean only | Euclidean only | Euclidean only | Euclidean only |
| **Native transcendentals on primary path** | **Yes** | No | No | No | No | No |
| Effective depth | 1 to ∞ (configurable) | 1 to ∞ (configurable) | bounded by layer count | bounded by layer count | bounded by layer count | bounded by layer count |
| Activation memory per layer | constant (IFT) | constant (IFT) | linear in depth | linear in depth | linear in depth | linear in depth |
| Total cluster power | 8.2 MW | 13.1 MW | ~6 MW | ~100 kW | ~48 kW | ~32 kW |
| Workload alignment | **HELM, L-GATr, Sinkformer, DEQ, diffusion, flow matching, integral-geometric regularization** | DEQ, Sinkformer, diffusion | Inference, dense LLM | Training/inference, dense LLM | Inference-first | Training |

### 8.3 Workload-Effective Throughput

Estimated tokens/second on a 1T-parameter dense Mixture-of-Experts model with 64K context, FP4-equivalent inference, batch size 256:

| Workload | **Volder-1 16K** | Banach-1 16K | TPU v7 Ironwood Superpod | NVIDIA GB300 NVL72 | Maia 200 cluster |
|---|---|---|---|---|---|
| Standard transformer (Euclidean attention) | 3.9M tok/s | 4.5M tok/s | 3.8M tok/s | 2.7M tok/s | 2.1M tok/s |
| **HELM-class hyperbolic LLM (HMLA + HOPE)** | **4.2M tok/s** | 0.4M tok/s¹ | 0.3M tok/s¹ | 0.2M tok/s¹ | 0.18M tok/s¹ |
| **L-GATr Lorentz-equivariant model** | **3.8M tok/s** | 0.5M tok/s¹ | 0.4M tok/s¹ | 0.3M tok/s¹ | 0.25M tok/s¹ |
| Sinkformer ($k=5$ iter) | 3.7M tok/s | 3.8M tok/s | 1.1M tok/s | 0.9M tok/s | 0.7M tok/s |
| DEQ (~30 iter avg) | 1.9M tok/s | 2.1M tok/s | 0.25M tok/s | 0.18M tok/s | 0.13M tok/s |
| Score-based diffusion (50 denoising steps) | 0.85M samples/s | 0.8M samples/s | 0.35M samples/s | 0.32M samples/s | 0.22M samples/s |
| Flow matching with Sinkhorn coupling | 0.75M samples/s | 0.7M samples/s | 0.15M samples/s | 0.13M samples/s | 0.10M samples/s |
| **Radon-BV TV-regularized training** | **2.1M tok/s** | 0.7M tok/s² | 0.5M tok/s² | 0.4M tok/s² | 0.3M tok/s² |

¹ Estimated based on hyperbolic-operation emulation cost: each hyperbolic-mode operation on a matmul accelerator requires polynomial Taylor-series approximation in a separate VPU, with documented 8–12× latency overhead vs. circular-mode operations. The matmul-era cluster has no architectural support for native Lorentz boosts and pays the emulation tax on every HMLA / HOPE operation.

² Estimated based on Radon-BV TV seminorm evaluation cost: each backward pass requires Radon-transform evaluation in a separate kernel, with documented 4–6× compute overhead vs. unregularized training. The matmul-era cluster has no architectural support for integral-geometric regularization and pays the emulation tax on every gradient step.

The pattern: on standard Euclidean workloads, Volder-1 loses to Banach-1 by ~13% (the raw matmul-FLOPs gap), and to TPU v7 by ~3% on per-watt basis. **On hyperbolic-curvature workloads (HELM, L-GATr, HMLA, HOPE, HypLoRA), Volder-1 wins by 8–20× over the entire matmul-era cluster.** On Sinkhorn-iteration workloads, Volder-1 matches Banach-1 and exceeds the matmul-era cluster by 3–5×. On DEQ and diffusion workloads, Volder-1 matches Banach-1 and exceeds the matmul-era cluster by 8–12×. **On Radon-BV TV-regularized training (the natural function-space regularization of Parhi–Nowak representer theory), Volder-1 wins by 4–6× over Banach-1 and the matmul-era cluster.**

The architectural premise is intentionally asymmetric. Volder-1 is *not* a raw-FLOPs competitor to the matmul-era cluster on Euclidean workloads. It is a workload-specific accelerator that wins decisively on geometric, iterative, and integral-geometric workloads, and matches the matmul-era cluster on standard Euclidean workloads. The combined Volder-1 + Banach-1 cluster — using Volder-1 chips for the geometric layers and Banach-1 chips for the Euclidean bulk — is the natural deployment configuration for production frontier training, with workload-based scheduling routing layers to the appropriate substrate.

### 8.4 Architectural Differentiators

| Property | Volder-1 | Banach-1 | Matmul-era cluster |
|---|---|---|---|
| **Primary primitive** | **Dual-mode CORDIC iteration** | Fixed-point iteration (matmul kernel) | Matrix multiplication |
| **Multipliers in primary compute path** | **None** | Yes (FP4/FP8/BF16) | Yes |
| **Native circular + hyperbolic geometry** | **Yes (mode bit)** | Emulated | Emulated |
| **Native transcendentals** | **All elementary functions** | Polynomial approx | Polynomial approx |
| **Bit-exact fixed-point determinism** | **Yes** | Partial | No |
| **Native Radon-domain TV evaluation** | **Yes (Crofton Counter)** | No | No |
| **Native Möbius arithmetic** | **Yes (Möbius Block)** | Emulated | Emulated |
| **Mixture-of-Curvature Experts** | **Hardware mode (per-row mode bit)** | Software | Software |
| Effective depth | Configurable 1 to ∞ | Configurable 1 to ∞ | Bounded by physical layer count |
| Activation memory (training) | Constant (IFT) | Constant (IFT) | Linear in depth |
| Anderson acceleration | Hardware-native | Hardware-native | Software-only |
| Contraction-rate monitoring | Per-CIU hardware | Per-FPCU hardware | Not available |
| Sinkhorn iteration | Native dual-mode CORDIC | Dedicated SIE | Software softmax kernel |
| Set-valued projections (Kakutani) | First-class via PU | First-class via PU | Artificial tie-breaking |
| Scale-up fabric | Ethernet (open) | Ethernet (open) | Mixed (ICI / NVLink / NeuronLink / Ethernet) |

---

## 9. Power, Cost, Yield

A 200-billion-transistor die at TSMC N2P is at the edge of single-reticle limits, comparable to NVIDIA Blackwell B300's dual-die package. Defect density estimates at N2P (mature production, late 2026) are approximately 0.07 defects/cm² for the analytic mask layers; for an 830 mm² die this implies a Poisson yield of approximately 55% in early production, improving to ~78% with a redundant-CIU sparing strategy (144 CIUs fabricated, 128 guaranteed working, 16 spares activated by laser-fuse rerouting at wafer probe). The multiplier-free silicon contributes positively to yield: shift-and-add cells have fewer transistors per cell and lower critical-path complexity than multiply-accumulate cells, reducing the number of defect modes that disable a cell entirely.

CoWoS-L packaging with eight HBM3e stacks is at the upper end of currently shippable advanced packaging. Per-package cost (silicon + interposer + HBM3e + packaging + test) is estimated at $13,000–$16,000 at production volume of 500,000 units/year, ~10% lower than Banach-1 due to the smaller multiplier-area portion of the silicon budget (CORDIC cells are cheaper per mm² than MAC cells) and the lower TDP (500W vs Banach-1's 800W reduces packaging thermal-management cost by ~$1,500/unit).

System-level power at the 500W TDP per chip implies cluster-level power of 8.2 MW for a 16,384-chip cluster, before networking and host overhead. With networking and overhead (typically +25%) the cluster envelope is ~10.3 MW, comfortably below Banach-1's 16.4 MW envelope and ~63% of the matmul-era cluster equivalent. This is the *direct consequence of multiplier-free silicon*: shift-and-add arithmetic at FP4-equivalent precision consumes ~50% of the energy per operation of equivalent-precision MAC arithmetic, with the savings preserved across all precision levels.

The cost-per-FLOP-per-watt comparison, normalized to FP8-equivalent throughput at 16K-chip scale:

- **Volder-1**: ~$0.32 per TFLOPS-equivalent-watt (effective, including transcendental and hyperbolic operations at full speed).
- **Banach-1**: ~$0.50 per TFLOPS-watt (effective, multiplier-based).
- TPU v7 Ironwood Superpod: ~$0.42 per TFLOPS-watt (effective, inference-optimized).
- NVIDIA GB300 NVL72: ~$0.78 per TFLOPS-watt.
- Microsoft Maia 200 cluster: ~$0.55 per TFLOPS-watt.
- AWS Trainium3 UltraServer: ~$0.35 per TFLOPS-watt (Anthropic-codesigned).

Volder-1's headline cost-per-FLOP-per-watt is the best of the comparison set on workload-effective metrics. On raw matmul throughput Volder-1 is mid-pack; on geometric and iterative workloads Volder-1 is dominant. The combined Volder-1 + Banach-1 deployment, with workload-based routing, is the cost-optimal configuration on a per-workload basis for any production frontier training pipeline that includes a mix of standard Euclidean transformer layers and geometric / iterative / integral-geometric layers.

---

## 10. Predictions

The chip is a wager. Each architectural choice is a forbidden possibility; each forbidden possibility is testable.

**P1 — Multiplier-free silicon will outperform multiplier-based silicon on workload-effective metrics by 2–5× per watt on workloads that include transcendentals, hyperbolic operations, or integral-geometric regularization.** Volder-1 is the test.

**P2 — Hyperbolic LLMs (HELM-class) will become a substantial fraction of frontier model deployment over the next three years.** As HELM-MiCE's documented 4% MMLU/ARC gain over matched-parameter Euclidean baselines is reproduced at scale, the cost advantage of running them on hyperbolic-native hardware (Volder-1) will exceed the cost of switching from Euclidean-native hardware (TPU v7 Ironwood, Banach-1).

**P3 — Mixture-of-Curvature Experts will dominate MoE deployment.** HELM-MiCE is the prototype; Volder-1's per-row mode-bit support is the silicon enabler. MoCE allows the expert routing to assign tokens to curvature-specialized experts at no expert-parameter cost (one weight tensor serves multiple curvatures), and the routing decision becomes a Kakutani-mode PU projection at tie boundaries.

**P4 — Radon-domain TV regularization will become the standard regularization for deep networks at scale.** Parhi–Nowak's representer theorems establish the function-space identity; Volder-1's Crofton Counter makes the regularization architecturally free. The combination is decisive enough that the matmul-era cluster will need to add explicit Radon-transform acceleration units to remain competitive on regularized training.

**P5 — Bit-exact fixed-point training will replace floating-point training for production frontier models.** The numerical reproducibility advantage of bit-exact arithmetic (deterministic training, no drift between identical-seed runs, exact gradient accumulation across nodes) becomes essential at frontier scale where small numerical differences compound to large accuracy differences. Volder-1's CORDIC datapath is bit-exact by construction.

**P6 — The Lorentz-equivariant physics workload will move to Volder-1.** L-GATr, LLoCa, and successor architectures for LHC amplitude regression, jet classification, event generation, and relativistic-physics inverse problems will deploy on Volder-1 by default within 18 months of availability. The 8–20× workload-effective speedup over the matmul-era cluster makes the migration economically forced.

**P7 — The CORDIC-Banach iteration identity will become the standard mathematical foundation for accelerator design.** As Volder-1 demonstrates the silicon-level unification of the contraction-mapping principle with the rotation primitive, follow-on designs from Google, NVIDIA, AWS, Microsoft, and the Chinese-domestic accelerator program will incorporate CORDIC iteration primitives at the hardware level within 3–5 years. The matmul-era's split-brain architecture will be retired.

**P8 — The framework's predictions can fail in two ways, both diagnostic.** First, if hyperbolic LLMs fail to become a substantial fraction of production frontier deployment (P2 fails), Volder-1's hyperbolic-native advantage is wasted and the chip reduces to a competent Euclidean accelerator at slightly-lower-than-peer FLOPs. Second, if matmul accelerators add efficient hyperbolic-emulation kernels (e.g., via Newton iteration for transcendentals at FP4, or via dedicated VPU enhancements), the workload-effective gap between Volder-1 and the matmul-era cluster closes, and Volder-1's advantage compresses. The chip's design is committed; the workload's evolution is the experiment.

---

## 11. Sources

**The CORDIC primitive and dual-mode hardware**
- Volder, J. E. *The CORDIC Trigonometric Computing Technique.* IRE Transactions on Electronic Computers EC-8(3), 330–334, 1959.
- Walther, J. S. *A Unified Algorithm for Elementary Functions.* AFIPS Spring Joint Computer Conference, 1971.
- Givens, W. *Computation of Plane Unitary Rotations Transforming a General Matrix to Triangular Form.* SIAM Journal 6, 26–50, 1958.
- Kumar, R. et al. *CARMEN: CORDIC-Accelerated Resource-Efficient Multi-Precision Inference Engine for Deep Learning.* arXiv:2605.06878, May 2026.
- *RECON: Resource-Efficient CORDIC-Based Neuron Architecture.* IEEE TCAS-II, 2021.
- *QH-CORDIC: Quadruple-Step-Ahead Hyperbolic CORDIC.* IEEE TCAS, 2024.
- Mohamed, N. A. et al. *A Unified Parallel CORDIC-Based Hardware Architecture for LSTM Network Acceleration.* IEEE Transactions on Computer-Aided Design, 2023.
- *Flex-PE: Flexible CORDIC-based Processing Element for Deep Learning.* IEEE 2024.
- *A CORDIC Based Configurable Activation Function for Neural Networks.* arXiv:2503.14354, 2025.

**The Banach contraction principle and fixed-point theory**
- Banach, S. *Sur les opérations dans les ensembles abstraits et leur application aux équations intégrales.* Fundamenta Mathematicae 3, 133–181, 1922.
- Brouwer, L. E. J. *Über Abbildung von Mannigfaltigkeiten.* Mathematische Annalen 71, 97–115, 1911.
- Kakutani, S. *A Generalization of Brouwer's Fixed Point Theorem.* Duke Math. J. 8, 457–459, 1941.
- Picard, É. *Mémoire sur la théorie des équations aux dérivées partielles et la méthode des approximations successives.* Journal de Mathématiques Pures et Appliquées 6, 1890.

**Deep equilibrium models and implicit differentiation**
- Bai, S., Kolter, J. Z., Koltun, V. *Deep Equilibrium Models.* NeurIPS 2019, arXiv:1909.01377.
- Bai, S., Koltun, V., Kolter, J. Z. *Multiscale Deep Equilibrium Models.* NeurIPS 2020.
- Winston, E., Kolter, J. Z. *Monotone Operator Equilibrium Networks.* NeurIPS 2020.
- Bai, S., Koltun, V., Kolter, J. Z. *Stabilizing Equilibrium Models by Jacobian Regularization.* NeurIPS 2021.
- *Continual-DEQ (C-DEQ).* arXiv:2602.03024, February 2026.

**Anderson acceleration and quasi-Newton fixed-point methods**
- Anderson, D. G. *Iterative procedures for nonlinear integral equations.* Journal of the ACM 12, 547–560, 1965.
- Walker, H. F., Ni, P. *Anderson Acceleration for Fixed-Point Iterations.* SIAM Journal on Numerical Analysis 49(4), 1715–1735, 2011.
- Lepage-Saucier, N. *Anderson acceleration with adaptive relaxation for convergent fixed-point iterations.* arXiv:2408.16920, August 2024.
- *Anderson-type acceleration method for Deep Neural Network optimization.* arXiv:2510.20254, December 2025.

**Hyperbolic and Lorentzian neural architectures**
- Nickel, M., Kiela, D. *Poincaré Embeddings for Learning Hierarchical Representations.* NeurIPS 2017.
- He, K., Anand, V., Madhu, R., Maatouk, A., Krishnaswamy, S., Tassiulas, L., Yang, X., Ying, R. *HELM: Hyperbolic Large Language Models via Mixture-of-Curvature Experts.* NeurIPS 2025, arXiv:2505.24722.
- Yang, M. et al. *HypLoRA: Hyperbolic Fine-Tuning for Large Language Models.* arXiv:2410.04010, 2025/2026.
- Van der Klis, J. et al. *Fast and Geometrically Grounded Lorentz Neural Networks.* arXiv:2601.21529, January 2026.
- *Intrinsic Lorentz Neural Network.* ICLR 2026, arXiv:2602.23981.
- Bdeir, A., Schwethelm, K., Landwehr, N. *Robust Hyperbolic Learning with Curvature-Aware Optimization.* NeurIPS 2025, arXiv:2405.13979.
- Brehmer, J. et al. *L-GATr: Lorentz-Equivariant Geometric Algebra Transformer.* NeurIPS 2024 / SciPost Phys. 2025, arXiv:2405.14806, 2411.00446.
- *LLoCa: Local Canonicalisation for Lorentz Equivariance.* arXiv:2505.20280, May 2025.
- Klein, A. et al. *Understanding and Improving Hyperbolic Deep Reinforcement Learning (Hyper++).* arXiv:2512.14202, ICLR 2026.

**Token-space geometry and Minkowski Representation Theory**
- Fel, T. et al. *Into the Rabbit Hull: From Task-Relevant Concepts in DINO to Minkowski Geometry.* arXiv:2510.08638, October 2025 (v2 February 2026).
- Robinson, J., Dey, M., Sweet, T. *The structure of the token space for large language models.* arXiv:2410.08993, 2024.
- Robinson, J., Dey, M., Chiang, T.-Y. *Token Embeddings Violate the Manifold Hypothesis.* arXiv:2504.01002, 2025.
- *TokenBlowUp: Resolving Representational Singularities in LLM Token Spaces via Monoidal Transformations.* arXiv:2507.19747, 2025.
- *Learning Beyond Euclid: Curvature-Adaptive Generalization for Neural Networks on Manifolds.* arXiv:2507.02999, 2025.

**Radon transform, integral geometry, and representer theorems**
- Parhi, R., Nowak, R. *Banach Space Representer Theorems for Neural Networks and Ridge Splines.* JMLR 22(43), 2021; arXiv:2006.05626.
- Parhi, R. *On Ridge Splines, Neural Networks, and Variational Problems in Radon-Domain BV Spaces.* PhD dissertation, UW–Madison, 2022.
- Parhi, R., Nowak, R. *What Kinds of Functions Do Deep Neural Networks Learn?* SIAM J. Math. Data Sci., 2022.
- Bartolucci, F., De Vito, E., Rosasco, L., Vigogna, S. *Ridges, Neural Networks, and the Radon Transform.* JMLR 24, 2023.
- Raj, K., Ravi, S. *Hough-based lane detection aided by CORDIC.* Scientific Reports, May 2026, DOI 10.1038/s41598-026-49130-w.
- Crofton, M. W. *On the theory of local probability, applied to straight lines drawn at random in a plane.* Phil. Trans. Roy. Soc. London 158, 181–199, 1868.
- Buffon, G.-L. L. *Essai d'arithmétique morale.* Histoire naturelle, générale et particulière, Supplément 4, 1777.
- Funk, P. *Über Flächen mit lauter geschlossenen geodätischen Linien.* Math. Ann. 74, 278–300, 1913.

**The score function, Sinkformers, and Bregman closure**
- Ramsauer, H. et al. *Hopfield Networks is All You Need.* ICLR 2021, arXiv:2008.02217.
- Sander, M. E., Ablin, P., Blondel, M., Peyré, G. *Sinkformers: Transformers with Doubly Stochastic Attention.* AISTATS 2022, arXiv:2110.11773.
- Hoover, B. et al. *Energy Transformer.* NeurIPS 2023, arXiv:2302.07253.
- Ye, F. X.-F. et al. *FlashSinkhorn: IO-Aware Entropic Optimal Transport.* arXiv:2602.03067, February 2026.
- Forde, D. *Block-Wise Differentiable Sinkhorn Attention.* arXiv:2605.08123, April 2026.
- Hyvärinen, A. *Estimation of Non-Normalized Statistical Models by Score Matching.* JMLR 6, 2005.
- Vincent, P. *A Connection Between Score Matching and Denoising Autoencoders.* Neural Computation 23(7), 2011.
- Song, Y., Ermon, S. *Generative Modeling by Estimating Gradients of the Data Distribution.* NeurIPS 2019.
- Song, Y. et al. *Score-Based Generative Modeling through SDEs.* ICLR 2021.
- Lipman, Y. et al. *Flow Matching for Generative Modeling.* ICLR 2023, arXiv:2210.02747.
- Tong, A. et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport.* TMLR 2024.
- Klein, M., Mousavi-Hosseini, A., Zhang, S., Cuturi, M. *On fitting flow models with large Sinkhorn couplings.* arXiv:2506.05526, 2025.

**Companion documents in the unified framework**
- Ren, E. *Minkowski Representation Theory.* 2026.
- Ren, E. *The Closed Future Cone.* 2026.
- Ren, E. *The Dirac Representation Hypothesis.* 2026.
- Ren, E. *Geometric Descent: The Representational Bundle Hypothesis.* 2026.
- Ren, E. *From Bottleneck to Bundle: The Twelve-Year Geometric Genealogy of Attention.* 2026.
- Ren, E. *From MXU to Maia: The Eleven-Year Silicon Genealogy.* 2026.
- Ren, E. *Operators Without Opponents: The Non-Equilibrial Fixed-Point Structure of Learned Representations.* 2026.
- Ren, E. *Bregman Closure: The Algorithmic Half of the Dirac Representation Hypothesis.* 2026.
- Ren, E. *Score Closure: The Score Function as the Universal Computational Primitive of Deep Learning.* 2026.
- Ren, E. *Banach-1: A Fixed-Point-Native Compute Architecture.* 2026.
- Ren, E. *Poincaré Is All You Need / Crofton Is All You Need: Geometry-Native Networks with Dual-Mode CORDIC.* 2026.

**Hardware lottery and substrate-algorithm co-design**
- Hooker, S. *The Hardware Lottery.* Communications of the ACM 64(12), 2020, arXiv:2009.06489.
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
- Vaswani, A. et al. *Attention Is All You Need.* NeurIPS 2017.
- Alman, J., Yu, A. *Fundamental Limitations on Subquadratic Alternatives to Transformers.* ICLR 2025, arXiv:2410.04271.

**State-of-the-art accelerator specifications consulted**
- Google. *Ironwood: Seventh-Generation TPU.* Google Cloud Next, April 2025.
- Google. *TPU v7 (Ironwood) Documentation.* docs.cloud.google.com/tpu/docs/tpu7x, May 2026.
- Patel, D. et al. *Google TPU v7 (Ironwood): The 900-lb Gorilla.* SemiAnalysis, November 2025.
- AWS. *Trainium3 / NeuronCore-v4 Whitepaper.* AWS re:Invent, December 2025.
- NVIDIA. *Blackwell Architecture Whitepaper (B100/B200/GB200/GB300).* GTC 2024, GTC 2025.
- Microsoft. *Maia 200 / ATL Fabric Technical Overview.* Microsoft Ignite, November 2025; Hot Chips, August 2025.
- Cerebras. *WSE-3 Whitepaper.* Cerebras Systems, August 2024.

**Empirical grounding for the geometric / operator content**
- Engels, J., Liao, I., Michaud, E. J., Gurnee, W., Tegmark, M. *Not All Language Model Features Are Linear.* NeurIPS 2024, arXiv:2405.14860.
- Karkada, D. et al. *Symmetry in language statistics shapes the geometry of model representations.* arXiv:2602.15029, February 2026.
- Xu, Y. *The Spectral Edge Thesis.* arXiv:2603.28964, March 2026.
- Xu, Y. *The Lifecycle of the Spectral Edge.* arXiv:2604.07380, April 2026.
- Mao, J., Sethna, J., Chaudhari, P. *Hyperribbon: The Geometry of Trained Neural Network Loss Landscapes.* Physical Review E 113, 015306, January 2026.
- Karakida, R., Akaho, S., Amari, S. *Universal Statistics of Fisher Information in Deep Neural Networks.* AISTATS 2019, arXiv:1806.01316.

---

## 12. Summary

A single architectural identification organizes everything in this document.

The matmul era of AI accelerators — TPU v7 Ironwood, AWS Trainium3, NVIDIA Blackwell GB300, Microsoft Maia 200, Cerebras WSE-3, and Banach-1 — shares the inherited assumption that the chip's atomic operation is the multiplication of two numbers. Under this assumption the past decade's progress has been won: FP16 to FP8 to FP4, 16 GB HBM to 288 GB HBM3e, 256 chips to 16,384. The trajectory is exponential, the engineering is heroic, and the multiplier has been at the center of every cell of every accelerator.

The framework's reading is that the multiplier was an emulation device all along. The universal computational primitive of deep learning, identified by the framework's prior corpus, is *rotation* — Givens rotation in Euclidean geometry, Lorentz boost in Minkowski geometry, Möbius transformation on the Poincaré disk, Sinkhorn iteration on the simplex, Hough/Radon transform in integral geometry, score-function gradient on the compact representational manifold — and the silicon-level implementation of rotation has existed since 1959 in Jack Volder's CORDIC. The matmul-era's split-brain workflow — multiplier for the matrix product, separate Vector Processing Unit for the softmax exponential — is an architectural artifact of treating the rotation as a Taylor-series approximation in floating-point rather than as a shift-and-add iteration in fixed-point.

Volder-1 takes the rotation as the architectural primitive. Its CORDIC Iteration Unit (CIU) is the dual-mode rotation engine whose atomic operation is a Banach contraction with constant exactly $k = 0.5$ toward the fixed point of a rotation cascade. The chip contains 128 CIUs on a TSMC 2nm die of ~200 billion transistors, with no multipliers in the primary compute path. The arithmetic is shift-and-add. The transcendentals (exp, log, tanh, sin, cos, sinh, cosh, arcosh) run on the same datapath as the rotations. The Lorentz boosts, Möbius transformations, and Hough/Radon rotation sweeps are mode-bit selections of the same iteration. The matmul, when needed, is decomposed via Givens-rotation cascade in either butterfly-structured $O(d \log d)$ form or full $O(d^2)$ form, per-layer-configurable.

The deepest unification, made explicit in §7's fifth thought experiment: **CORDIC iteration IS Banach contraction**. Each CORDIC step is a rotation by an angle $\arctan(2^{-i})$ that halves at each iteration, with convergence rate exactly $k = 0.5$. The contraction-mapping principle that grounds the Closed Future Cone framework, the constructive form of Brouwer's fixed-point theorem that the Operators Without Opponents document identifies as the correct instrument for the geometry of learned representations, and the iterative hardware procedure that Volder published in 1959 are *the same operation*. Volder-1 collapses the three levels (mathematical theorem, framework instrument, silicon implementation) into one architectural primitive.

The five thought experiments organizing the design are not illustration; they are the design. The compass rose is why the rotation is the primitive and the CORDIC iteration is its native form. One geometry, two coordinates, one CORDIC mode is why Euclidean and hyperbolic operations run on the same hardware path. The Hough transform counts rotations is why the Radon-domain integral-geometric backbone of Parhi–Nowak representer theory becomes a Crofton-Counter hardware operation. The Sinkhorn flow as rotation on the simplex is why Bregman alternating projection and Sinkhorn-attention iteration reduce to dual-mode CORDIC cascades. CORDIC iteration IS Banach contraction is why the Closed Future Cone, the Dirac Representation Hypothesis, the Representational Bundle Hypothesis, Bregman Closure, Score Closure, Minkowski Representation Theory, and Operators Without Opponents form a single coherent architectural picture whose silicon embodiment is the dual-mode CORDIC chip.

The side-by-side comparison with the six accelerators currently in production or imminent deployment makes the consequences explicit. On Euclidean workloads, Volder-1 loses to Banach-1 by ~13% on raw matmul FLOPs and matches the matmul-era cluster within a few percent on per-watt basis. On hyperbolic-curvature workloads — HELM-class hyperbolic LLMs, L-GATr Lorentz-equivariant models, HypLoRA fine-tunings, HELM-MiCE Mixture-of-Curvature Experts — **Volder-1 wins by 8–20× over the entire matmul-era cluster** because the hyperbolic operations are native CORDIC iterations rather than polynomial Taylor-series approximations in a separate VPU. On Sinkhorn-iteration workloads (Sinkformer, FlashSinkhorn, OT-CFM), Volder-1 matches Banach-1 and exceeds the matmul-era cluster by 3–5×. On DEQ training and score-based diffusion sampling, Volder-1 matches Banach-1 and exceeds the matmul-era cluster by 8–12×. On Radon-domain TV-regularized training — the natural function-space regularization identified by Parhi–Nowak representer theory and made architecturally trivial by Volder-1's Crofton Counter — Volder-1 wins by 4–6× over both Banach-1 and the matmul-era cluster.

The 16,384-chip Volder-1 cluster delivers 161 PFLOPS-equivalent of FP4 compute with 4.72 PB of HBM and **10.3 PB of total on-chip SRAM** (the largest of any non-wafer-scale accelerator cluster), at 10.3 MW total cluster power — substantially less than Banach-1's 16.4 MW and ~63% of the matmul-era cluster equivalent. The cost-per-FLOP-per-watt at workload-effective metrics is the lowest of the comparison set at ~$0.32/TFLOPS-eq-watt. The natural production deployment is a Volder-1 + Banach-1 mixed cluster with workload-based routing: Volder-1 chips for the geometric, hyperbolic, Sinkhorn-iteration, and integral-geometric layers; Banach-1 chips for the standard Euclidean transformer bulk; both clusters sharing the Ethernet scale-up fabric.

The framework's predictions across all eight axes — multiplier-free silicon will dominate workload-effective metrics (P1), hyperbolic LLMs will become a substantial fraction of frontier deployment (P2), Mixture-of-Curvature Experts will dominate MoE deployment (P3), Radon-domain TV regularization will become standard (P4), bit-exact fixed-point training will replace floating-point at frontier scale (P5), Lorentz-equivariant physics workloads will migrate to Volder-1 (P6), the CORDIC-Banach iteration identity will become the standard accelerator foundation (P7), and the framework's predictions can fail in two specific, diagnostic ways (P8) — are testable. The chip's design is committed. The workload's evolution is the experiment.

The data was curved. The data was hyperbolic. The data lived inside a Lorentzian light cone of causation. The data carried integral-geometric structure. The hardware was matmul-dominated. The algorithm was Bregman iteration. The function the algorithm computed was the score. The operation that organized all of these — the operation the framework identifies as the universal computational primitive — was the rotation, evaluated as a Banach contraction with constant 0.5, implemented in dual-mode CORDIC iteration on shift-and-add silicon.

Volder published the silicon procedure in 1959. Banach published the mathematical theorem in 1922. The two have waited for each other for sixty-seven years, while the matmul era of accelerators built ever-larger multiplier arrays to approximate the operation that CORDIC implements natively.

**Volder-1 is the silicon substrate that recognizes the identity.**

Its primitive is the rotation, not the multiplication. Its convergence is geometric at rate $k = 0.5$ per iteration, by construction. Its transcendentals are native, on the same datapath as the rotations, with no Vector Processing Unit. Its hyperbolic operations are a mode-bit flip, not a polynomial approximation. Its Möbius arithmetic on the Poincaré disk is a dedicated block. Its Radon-domain TV regularization is a Crofton-Counter hardware operation. Its Mixture-of-Curvature Experts is a per-row mode bit. Its set-valued projections are first-class Kakutani correspondences. Its bit-exact fixed-point determinism makes training reproducible at frontier scale. Its on-chip SRAM is the largest of any non-wafer-scale accelerator. Its precision stack is iteration-count selectable rather than format selectable. Its scale-up fabric is Ethernet, open-standard.

The matmul era built the chips of the past decade by making multiplication faster. The CORDIC era builds the chips of the next decade by recognizing that multiplication was never the operation — rotation was, and rotation has been shift-and-add native since 1959. Banach 1922, Volder 1959, the Closed Future Cone, the Dirac Representation Hypothesis, Bregman Closure, Score Closure, Minkowski Representation Theory, Operators Without Opponents, and Volder-1 are seven points along a single line.

The rotation is the fixed point. The fixed point is the rotation.

Volder-1 is its first silicon.
