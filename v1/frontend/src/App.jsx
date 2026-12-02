import React, { useRef, useState, useEffect } from 'react';
import { motion, useScroll, useSpring, useInView } from 'framer-motion';
import Canvas3D from './components/Canvas3D';

/* 3D background is in Canvas3D.jsx */

/* ══════════════════════════════════════════
   SCROLL PROGRESS
══════════════════════════════════════════ */
function Scroller() {
  const { scrollYProgress } = useScroll();
  const sp = useSpring(scrollYProgress, { stiffness: 100, damping: 30 });
  return <motion.div className="scroller" style={{ scaleX: sp }} />;
}

import DemoSection from './components/DemoSection';

/* ══════════════════════════════════════════
   NAV
══════════════════════════════════════════ */
function Nav() {
  const links = [
    { href: '#abstract', label: 'Abstract' },
    { href: '#compare', label: 'vs Standard' },
    { href: '#problem', label: 'Problem' },
    { href: '#dataset', label: 'Dataset' },
    { href: '#model', label: 'Model' },
    { href: '#privacy', label: 'Privacy Stack' },
    { href: '#results', label: 'Results' },
    { href: '#demo', label: '⚡ Simulator' },
  ];
  return (
    <motion.nav className="nav"
      initial={{ opacity: 0, y: -20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 1.5, duration: 0.8 }}>
      {links.map(l => <a key={l.href} href={l.href}>{l.label}</a>)}
      <a href="https://github.com/Aayush-Deshpande/FedNeMo" target="_blank" rel="noreferrer" style={{ color: '#76b900', fontWeight: 700 }}>
        GitHub ↗
      </a>
    </motion.nav>
  );
}

/* ══════════════════════════════════════════
   REUSABLE ANIMATION WRAPPERS
══════════════════════════════════════════ */
const FadeUp = ({ children, delay = 0, style = {} }) => (
  <motion.div style={style}
    initial={{ opacity: 0, y: 36, filter: 'blur(8px)' }}
    whileInView={{ opacity: 1, y: 0, filter: 'blur(0px)' }}
    viewport={{ once: true, margin: '-60px' }}
    transition={{ duration: 1, delay, ease: [0.16, 1, 0.3, 1] }}>
    {children}
  </motion.div>
);

const FadeLeft = ({ children, delay = 0 }) => (
  <motion.div
    initial={{ opacity: 0, x: -40, filter: 'blur(8px)' }}
    whileInView={{ opacity: 1, x: 0, filter: 'blur(0px)' }}
    viewport={{ once: true, margin: '-60px' }}
    transition={{ duration: 1, delay, ease: [0.16, 1, 0.3, 1] }}>
    {children}
  </motion.div>
);

const FadeRight = ({ children, delay = 0 }) => (
  <motion.div
    initial={{ opacity: 0, x: 40, filter: 'blur(8px)' }}
    whileInView={{ opacity: 1, x: 0, filter: 'blur(0px)' }}
    viewport={{ once: true, margin: '-60px' }}
    transition={{ duration: 1, delay, ease: [0.16, 1, 0.3, 1] }}>
    {children}
  </motion.div>
);

/* Animated counter */
function Counter({ target, suffix = '', decimals = 1 }) {
  const ref = useRef(null);
  const inView = useInView(ref, { once: true });
  const [val, setVal] = useState(0);
  useEffect(() => {
    if (!inView) return;
    let s = 0;
    const step = target / (1800 / 16);
    const t = setInterval(() => {
      s += step;
      if (s >= target) { setVal(target); clearInterval(t); }
      else setVal(s);
    }, 16);
    return () => clearInterval(t);
  }, [inView, target]);
  return <span ref={ref}>{val.toFixed(decimals)}{suffix}</span>;
}

/* ══════════════════════════════════════════
   SECTION 0 — HERO
══════════════════════════════════════════ */
function HeroSection() {
  return (
    <section className="s s-center" id="hero">
      <motion.div
        initial={{ opacity: 0, scale: 0.88, filter: 'blur(16px)' }}
        animate={{ opacity: 1, scale: 1, filter: 'blur(0px)' }}
        transition={{ duration: 1.6, ease: [0.16, 1, 0.3, 1] }}
        style={{ textAlign: 'center' }}>

        <div className="eyebrow" style={{ justifyContent: 'center', marginBottom: '2rem' }}>
          Federated LLM Fine-Tuning &nbsp;·&nbsp; Medical NLP &nbsp;·&nbsp; NVIDIA Nemotron
        </div>

        <h1 className="t-hero" style={{ marginBottom: '1.5rem' }}>
          <span className="t-green">FedNeMo</span>
        </h1>

        <p className="t-large" style={{ margin: '0 auto 2.5rem', textAlign: 'center' }}>
          A local, privacy-preserving federated fine-tuning system for large language models — trained entirely on your machine, with no federation server, no cloud orchestration, and layered privacy (FedRand A/B splitting, Laplace DP, and RDP budget tracking).
        </p>

        <div style={{ display: 'flex', gap: '0.75rem', justifyContent: 'center', flexWrap: 'wrap' }}>
          {['87.5% Accuracy', '0.86 Macro-F1', '5 Federated Nodes', '4 Rounds', 'Laplace DP', 'FedRand', '8-bit Quantization', '6GB GPU'].map(t => (
            <motion.span key={t} className="chip"
              whileHover={{ scale: 1.1, borderColor: '#76b900' }}>
              {t}
            </motion.span>
          ))}
        </div>
      </motion.div>

      <motion.div
        style={{ position: 'absolute', bottom: '2.5rem', color: '#333', fontSize: '1.4rem' }}
        animate={{ y: [0, 10, 0] }}
        transition={{ repeat: Infinity, duration: 2.2, ease: 'easeInOut' }}>
        ↓
      </motion.div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 1 — ABSTRACT
══════════════════════════════════════════ */
function AbstractSection() {
  return (
    <section className="s" id="abstract" style={{ background: 'rgba(0,0,0,0.55)' }}>
      <FadeUp>
        <div className="eyebrow">Abstract</div>
        <h2 className="t-h2">The Research</h2>
      </FadeUp>
      <FadeUp delay={0.2}>
        <p className="abstract-quote" style={{ marginTop: '1rem' }}>
          We present <strong>FedNeMo</strong>, a fully local, in-process federated fine-tuning
          framework for NVIDIA's <strong>Nemotron-Mini-4B-Instruct</strong> applied to medical text
          classification (symptom → disease). Training is 100% local — no data leaves the device.
          Our privacy stack combines <strong>FedRand split-adapter sharing</strong>,{' '}
          <strong>Laplace differential privacy</strong>, <strong>adaptive quantization</strong>, and{' '}
          <strong>trust-weighted aggregation</strong>. We achieve{' '}
          <strong>87.5% accuracy</strong> and <strong>0.862 Macro-F1</strong> on 192 stratified held-out
          records (from 1,200 total) across 24 disease classes, with <strong>0.0% unparseable outputs</strong>.
        </p>
      </FadeUp>
      <FadeUp delay={0.4} style={{ marginTop: '2rem' }}>
        <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
          {['Federated Learning','Differential Privacy','Quantization','LoRA','Medical NLP',
            'NVIDIA Nemotron','FedRand','Trust Aggregation','RDP Composition'].map(k => (
            <span key={k} className="chip">{k}</span>
          ))}
        </div>
      </FadeUp>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 1.5 — SELLING POINTS / COMPARE
══════════════════════════════════════════ */
function CompareSection() {
  const comparisons = [
    {
      metric: 'Compute & Hardware Footprint',
      bad:  { val: '40 GB+ / Cloud Cluster', sub: 'Standard federated LLM setups often require multi-GPU cloud instances or 40 GB+ A100 nodes.' },
      good: { val: '6 GB GPU / $0 Cloud', sub: 'Runs 100% locally on a single RTX 4050 6 GB GPU via 4-bit NF4 body + CPU float32 embeddings.' },
    },
    {
      metric: 'Reproducibility & Auditability',
      bad:  { val: 'Opaque / Unlogged', sub: 'High-level summaries without layer-by-layer gradient and quantization verification.' },
      good: { val: 'Full Per-Round Audit', sub: 'Every round records pre-DP, post-DP, post-quantization stats, RNG coin flips, and held-out confusion matrix.' },
    },
    {
      metric: 'Communication Cost',
      bad:  { val: '32-bit FedAvg (92.3 MB)', sub: 'Full-precision transmission of both A and B LoRA matrices every round.' },
      good: { val: '8× – 32× Smaller', sub: 'FedRand (0.5×) + 8-bit quant = 87.5% savings (~8×: 11.5 MB). 2-bit quant = 96.9% savings (~32×: 2.9 MB).' },
    },
    {
      metric: 'Gradient Inversion Resistance',
      bad:  { val: 'Fully Exposed (cos 1.0)', sub: 'Standard FedAvg transmits both A and B, allowing exact dW = B·A reconstruction.' },
      good: { val: 'Underdetermined (cos ≈ 0.0002)', sub: 'FedRand shares only A or B per layer per round — never both simultaneously. Exact dW = B·A inversion is structurally underdetermined.' },
    },
    {
      metric: 'Poisoning Defence',
      bad:  { val: 'Uniform FedAvg', sub: 'Standard federated averaging applies fixed sample-count weights without update-health checks.' },
      good: { val: 'Trust × Entropy', sub: 'Deterministic health heuristic (+ optional base-model auditor) paired with label-entropy × volume weighting.' },
    },
    {
      metric: 'Hardware Requirement',
      bad:  { val: 'Cloud / HPC', sub: 'Training a 4B LLM typically requires high-VRAM workstation or cloud GPUs.' },
      good: { val: '6 GB Consumer GPU', sub: 'Split-device placement: 4-bit NF4 body + 4-bit lm_head on GPU, 256k-vocab embeddings on CPU.' },
    },
    {
      metric: 'Privacy Accounting',
      bad:  { val: 'No Budget Tracking', sub: 'Standard FL provides no per-round differential privacy accounting.' },
      good: { val: 'ε ≈ 16.0 (RDP, δ=1e-5)', sub: 'Analytical Laplace RDP composition across 4 rounds. Default relative mode is a heuristic; strict (ε,0)-DP uses --dp-mode absolute.' },
    },
    {
      metric: 'Unparseable Outputs',
      bad:  { val: 'Free-Form Drift', sub: 'Unconstrained LLM decoding on classification can produce out-of-vocabulary labels.' },
      good: { val: '0.0% (192/192)', sub: 'Deterministic label extraction + fuzzy label snapping maps every evaluated output to a valid disease class.' },
    },
  ];

  const winCards = [
    { num: '6 GB',  title: 'Consumer GPU Training',     desc: '4-bit NF4 transformer body + CPU float32 embeddings fit on a 6 GB laptop GPU' },
    { num: '$0',    title: 'Cloud Training Cost',       desc: 'Zero external cloud servers during training; 100% single-process local Python' },
    { num: '87.5%', title: 'Comm. Savings (8-bit)',     desc: '92.27 MB → 11.54 MB per node/round (~8× smaller) via FedRand + 8-bit quant' },
    { num: '96.9%', title: 'Max Comm. Savings (2-bit)', desc: '92.27 MB → 2.89 MB per node/round (~32× smaller) in 2-bit mode' },
    { num: '87.5%', title: 'Held-Out Accuracy',         desc: '168 / 192 stratified unseen test records across 24 disease classes' },
    { num: '0.862', title: 'Macro-F1 Score',            desc: 'Measured across all 24 balanced Symptom2Disease classes' },
    { num: '0.0%',  title: 'Unparseable Outputs',       desc: 'Deterministic parsing + fuzzy label snapping across all 192 test cases' },
    { num: '100%',  title: 'Local Training',            desc: 'Zero network calls during training. Raw patient text never leaves the client.' },
  ];

  return (
    <section className="s" id="compare" style={{ background: 'rgba(0,0,0,0.6)' }}>
      <div style={{ maxWidth: '1200px', width: '100%' }}>
        {/* Header */}
        <FadeUp>
          <div className="eyebrow">Why FedNeMo Wins</div>
          <h2 className="t-h2">Standard Approach vs FedNeMo</h2>
          <p className="t-body" style={{ marginBottom: '3.5rem' }}>
            Every design choice in FedNeMo was made to outperform the state-of-the-art on a
            concrete, measurable dimension. Here's how it stacks up.
          </p>
        </FadeUp>

        {/* Big win banners (top 2) */}
        <div className="g2" style={{ marginBottom: '2rem' }}>
          <FadeUp delay={0.1}>
            <motion.div className="win-banner" whileHover={{ scale: 1.02 }}>
              <div className="win-banner-label">Communication Savings (8-bit / 2-bit)</div>
              <div className="win-banner-num">87.5%</div>
              <div className="win-banner-desc">
                FedRand half-sharing plus 8-bit quantization reduces per-round traffic from{' '}
                <strong>92.27 MB → 11.54 MB</strong> (~8× smaller) in the audited 87.5%-accuracy run.
                Switching to 2-bit mode cuts traffic by <strong>96.9%</strong> (2.89 MB, ~32×).
              </div>
            </motion.div>
          </FadeUp>
          <FadeUp delay={0.2}>
            <motion.div className="win-banner" whileHover={{ scale: 1.02 }}>
              <div className="win-banner-label">GIA Reconstruction Cosine (vs 1.00 Unprotected)</div>
              <div className="win-banner-num">0.0002</div>
              <div className="win-banner-desc">
                In <code style={{ fontFamily: 'var(--mono)' }}>eval/gia.py</code> across 48 LoRA layers of the
                trained adapter, sharing only A or B per layer plus DP &amp; quantization makes exact{' '}
                <code style={{ fontFamily: 'var(--mono)' }}>dW = B·A</code> reconstruction underdetermined
                (relative error 157% vs 0% unprotected).
              </div>
            </motion.div>
          </FadeUp>
        </div>

        {/* Repo Validation Banner */}
        <FadeUp delay={0.25}>
          <motion.div className="repo-banner" whileHover={{ scale: 1.01 }}>
            <div className="eyebrow" style={{ justifyContent: 'center', marginBottom: '0.8rem' }}>
              Audited Artifacts &amp; Reproducible Codebase
            </div>
            <h3 style={{ fontSize: '1.75rem', color: '#fff', fontWeight: 800, marginBottom: '0.75rem' }}>
              ~8.4 GB Base Model (Hugging Face) — Clone &amp; Run Locally on 6 GB GPU
            </h3>
            <p style={{ color: '#aaa', fontSize: '1.05rem', maxWidth: '820px', margin: '0 auto 1.6rem', lineHeight: 1.65 }}>
              Because <code style={{ fontFamily: 'var(--mono)' }}>Nemotron-Mini-4B-Instruct</code> (~8.4 GB safetensors)
              requires a local CUDA GPU, this web showcase runs offline visualizations alongside the trained adapter
              and archived audit logs. Clone the repo, pull the base weights via Hugging Face, and reproduce every check locally!
            </p>
            <a href="https://github.com/Aayush-Deshpande/FedNeMo" target="_blank" rel="noreferrer" className="btn-primary">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0024 12c0-6.63-5.37-12-12-12z"/></svg>
              Clone Repo & Run Demo (github.com/Aayush-Deshpande/FedNeMo) ↗
            </a>
          </motion.div>
        </FadeUp>

        {/* Side-by-side compare rows */}
        <div style={{ marginTop: '3rem' }}>
          <FadeUp>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr auto 1fr', gap: '0.5rem',
              marginBottom: '0.75rem', maxWidth: '1100px', margin: '0 auto 1rem' }}>
              <div style={{ fontFamily: 'var(--mono)', fontSize: '.6rem', color: '#c0392b',
                letterSpacing: '.15em', textTransform: 'uppercase' }}>❌ Standard Approach</div>
              <div />
              <div style={{ fontFamily: 'var(--mono)', fontSize: '.6rem', color: '#76b900',
                letterSpacing: '.15em', textTransform: 'uppercase', textAlign: 'right' }}>✅ FedNeMo</div>
            </div>
          </FadeUp>

          {comparisons.map((row, i) => (
            <motion.div
              key={row.metric}
              className="compare-row"
              initial={{ opacity: 0, y: 24 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, margin: '-40px' }}
              transition={{ duration: 0.7, delay: i * 0.08 }}
            >
              <div className="compare-bad">
                <div className="compare-label">Standard · {row.metric}</div>
                <div className="compare-val">{row.bad.val}</div>
                <div className="compare-sub">{row.bad.sub}</div>
              </div>

              <div className="compare-vs">VS</div>

              <div className="compare-good">
                <div className="compare-label">FedNeMo · {row.metric}</div>
                <div className="compare-val">{row.good.val}</div>
                <div className="compare-sub">{row.good.sub}</div>
              </div>
            </motion.div>
          ))}
        </div>

        {/* Win cards grid */}
        <FadeUp delay={0.2}>
          <div style={{ marginTop: '4rem' }}>
            <div className="eyebrow" style={{ marginBottom: '1rem' }}>All Selling Points at a Glance</div>
            <div className="win-grid">
              {winCards.map((w, i) => (
                <motion.div
                  key={w.title}
                  className="win-card"
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, margin: '-30px' }}
                  transition={{ duration: 0.6, delay: i * 0.07 }}
                  whileHover={{ scale: 1.04 }}
                >
                  <div className="win-card-num">{w.num}</div>
                  <div className="win-card-title">{w.title}</div>
                  <div className="win-card-desc">{w.desc}</div>
                </motion.div>
              ))}
            </div>
          </div>
        </FadeUp>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 2 — THE PROBLEM
══════════════════════════════════════════ */
function ProblemSection() {
  return (
    <section className="s" id="problem">
      <div style={{ maxWidth: '1100px', width: '100%' }}>
        <FadeUp>
          <div className="eyebrow">§ 1 — Introduction</div>
          <h2 className="t-h2">The Problem with Medical AI</h2>
        </FadeUp>

        <div className="g2" style={{ marginTop: '3rem', alignItems: 'start' }}>
          <FadeLeft delay={0.1}>
            <p className="t-body" style={{ marginBottom: '1.25rem' }}>
              Fine-tuning language models on clinical text — like mapping symptom descriptions to
              diagnoses — is powerful but legally and ethically fraught. Sending patient records to
              centralized cloud servers for training violates data residency rules and patient privacy.
            </p>
            <p className="t-body" style={{ marginBottom: '1.25rem' }}>
              Standard <strong>FedAvg</strong> [McMahan et al., 2017] distributes training across
              nodes but still exposes full gradient updates — which can be mathematically inverted
              to reconstruct raw training data [Zhu et al., 2019].
            </p>
            <p className="t-body">
              <strong>FedNeMo</strong> layers structural privacy via FedRand, Laplace DP noise,
              quantized communication, and trust-weighted aggregation — all inside a single local
              Python process during training.
            </p>
          </FadeLeft>

          <FadeRight delay={0.2}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              {[
                { n: '01', t: 'No Data Centralization', d: 'Raw patient records never leave the local node. Zero network calls during training.' },
                { n: '02', t: 'Structural Gradient Privacy', d: 'FedRand leaves dW = B·A algebraically underdetermined in each single-round transmission.' },
                { n: '03', t: 'Consumer Hardware', d: 'A 4B-parameter QLoRA pipeline runs entirely on a single 6 GB GPU.' },
                { n: '04', t: 'RDP Budget Accounting', d: 'Analytical RDP composition tracks ε_total ≈ 16.0 (δ=1e-5); relative DP keeps SNR sane.' },
              ].map(item => (
                <motion.div key={item.n} className="panel" whileHover={{ x: 6 }}>
                  <div className="panel-title">
                    <span style={{ fontFamily: 'var(--mono)', color: 'var(--green)', fontSize: '.68rem', marginRight: '.5rem' }}>{item.n}</span>
                    {item.t}
                  </div>
                  <p className="panel-body">{item.d}</p>
                </motion.div>
              ))}
            </div>
          </FadeRight>
        </div>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 3 — DATASET
══════════════════════════════════════════ */
function DatasetSection() {
  return (
    <section className="s s-center" id="dataset">
      <div style={{ maxWidth: '1100px', width: '100%' }}>
        <FadeUp>
          <div className="eyebrow" style={{ justifyContent: 'center' }}>§ 2 — Data</div>
          <h2 className="t-h2">Symptom2Disease Dataset</h2>
          <p className="t-body" style={{ margin: '0 auto 3rem' }}>
            Free-form symptom descriptions mapped to <strong>24 disease classes</strong>.
            FedNeMo's data layer is dataset-agnostic — any text/label CSV or JSON works.
          </p>
        </FadeUp>

        {/* visual flow */}
        <FadeUp delay={0.2}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', justifyContent: 'center', flexWrap: 'wrap', marginBottom: '3rem' }}>
            {[
              { label: 'Symptom2Disease.csv', sub: 'full dataset', col: '#fff' },
              null,
              { label: 'Stratified Holdout', sub: '192 records (16%) · never seen by clients', col: '#76b900' },
              { label: 'IID Partition × 5', sub: '1,008 records (84%) · balanced splits/node', col: '#76b900' },
            ].map((item, i) =>
              item === null
                ? <span key={i} style={{ color: '#333', fontSize: '1.8rem' }}>→</span>
                : (
                  <motion.div key={i} className="panel"
                    style={{ padding: '1.5rem 2rem', textAlign: 'center', minWidth: '200px' }}
                    whileHover={{ scale: 1.04 }}>
                    <div style={{ fontFamily: 'var(--mono)', fontSize: '1.2rem', fontWeight: 700, color: item.col, marginBottom: '.25rem' }}>
                      {item.label}
                    </div>
                    <div style={{ fontSize: '.75rem', color: '#555' }}>{item.sub}</div>
                  </motion.div>
                )
            )}
          </div>
        </FadeUp>

        <div className="g2" style={{ textAlign: 'left', margin: '0 auto' }}>
          <FadeLeft delay={0.3}>
            <div className="t-h3">Stratified Holdout</div>
            <p className="t-body">
              Reserved before any partitioning via <span className="chip">stratified_holdout()</span>.
              Class-balanced and completely invisible to all federated nodes during training — this
              is the only data used for final evaluation.
            </p>
          </FadeLeft>
          <FadeRight delay={0.35}>
            <div className="t-h3">IID Partition</div>
            <p className="t-body">
              The rest is split via <span className="chip">iid_partition()</span> into equal parts
              across N nodes. Each node sees the same class-frequency distribution, isolating the
              federation's privacy contribution from class-imbalance effects.
            </p>
          </FadeRight>
        </div>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 4 — MODEL
══════════════════════════════════════════ */
function ModelSection() {
  return (
    <section className="s" id="model">
      <div style={{ maxWidth: '1100px', width: '100%' }}>
        <FadeUp>
          <div className="eyebrow">§ 3 — Model Architecture</div>
          <h2 className="t-h2">Nemotron-Mini-4B-Instruct</h2>
          <p className="t-body" style={{ marginBottom: '3rem' }}>
            NVIDIA's 4-billion parameter instruction-tuned LLM, adapted via QLoRA
            (<span className="chip">r=16, α=32</span>) on attention and MLP projection layers
            (<span className="chip">q/k/v/o/up/down_proj</span>). Base weights stay frozen; only A and B train.
          </p>
        </FadeUp>

        <div className="g3">
          {[
            { chip: 'GPU · 4-bit NF4', t: 'Transformer Body', d: 'The entire transformer body is quantized to 4-bit NF4 via bitsandbytes and placed on GPU. This is what makes a 4B model fit inside 6GB VRAM.' },
            { chip: 'CPU · embed_tokens', t: 'Embeddings on CPU', d: 'The 256k-vocab embedding matrix lives on CPU. A cross-device autograd bridge connects it seamlessly to the GPU body — no OOM errors.' },
            { chip: 'CUDA · lm_head', t: 'LM Head on GPU (Default)', d: 'By default lm_head runs in 4-bit on GPU (configurable to CPU for <2.4 GB VRAM). Label-masked loss + constrained parsing yields 0% unparseable outputs.' },
          ].map((item, i) => (
            <FadeUp key={item.t} delay={i * 0.15}>
              <motion.div className="panel" style={{ height: '100%' }} whileHover={{ scale: 1.03 }}>
                <span className="chip" style={{ marginBottom: '1rem', display: 'inline-block' }}>{item.chip}</span>
                <div className="panel-title">{item.t}</div>
                <p className="panel-body">{item.d}</p>
              </motion.div>
            </FadeUp>
          ))}
        </div>

        <FadeUp delay={0.4} style={{ marginTop: '2.5rem' }}>
          <div className="formula">
            Forward Pass: embed_tokens (CPU) → 4-bit transformer body (GPU) → lm_head (GPU) → logits<br/>
            LoRA injection: W = W₀ + (α/r) · B·A &nbsp;|&nbsp; r = 16, α = 32 &nbsp;|&nbsp; W₀ frozen throughout
          </div>
        </FadeUp>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 5 — PRIVACY STACK
══════════════════════════════════════════ */
function PrivacySection() {
  const steps = [
    {
      n: '01', t: 'Local Training',
      d: 'Each ClientNode fine-tunes its LoRA adapter on its local data shard. The shard is reshuffled every round. Gradient accumulation (steps=4) increases effective batch size without extra GPU memory. Poisoning simulation (label-flip) is optionally enabled per node for trust validation.',
    },
    {
      n: '02', t: 'FedRand Split-Adapter',
      d: 'For each LoRA layer, Bernoulli(ρ=0.5) decides whether matrix A or B is transmitted. The other stays private locally across rounds, keeping single-round dW = B·A reconstruction underdetermined.',
    },
    {
      n: '03', t: 'Laplace Differential Privacy',
      d: 'Transmitted slices receive Laplace noise. Relative mode (default): b = η · RMS(Δ) — signal-calibrated heuristic for stable SNR (not pure (ε,0)-DP). Absolute mode: C/ε for formal (ε,0)-DP. RDP accountant reports ε_total ≈ 16.0 (ε_round=4, 4 rounds, δ=1e-5).',
    },
    {
      n: '04', t: 'Adaptive Quantization',
      d: 'Per-tensor affine quantization to QUANT_BITS ∈ {2, 8} with scale and zero-point. Combined with FedRand (0.5×) vs 32-bit FedAvg: 8-bit saves 87.5% (~8×) and 2-bit saves 96.9% (~32×).',
    },
    {
      n: '05', t: 'Trust × Entropy Aggregation',
      d: 'Combines an update-health heuristic with optional base-model scoring (falling back cleanly to heuristic when unparseable — used in all 4 rounds of the final run). Weighted per slot: w_i = trust_i · ν_i.',
    },
  ];

  return (
    <section className="s" id="privacy">
      <div style={{ maxWidth: '1100px', width: '100%' }}>
        <FadeUp>
          <div className="eyebrow">§ 4 — Federated Core</div>
          <h2 className="t-h2">The Privacy Stack</h2>
          <p className="t-body" style={{ marginBottom: '3rem' }}>
            Four layered mechanisms applied in sequence every round — each one independently
            protecting different attack surfaces.
          </p>
        </FadeUp>

        <div className="g2" style={{ alignItems: 'start' }}>
          <FadeLeft delay={0.1}>
            <div className="flow">
              {steps.map((step, i) => (
                <motion.div key={step.n} className="flow-row"
                  initial={{ opacity: 0, x: -24 }}
                  whileInView={{ opacity: 1, x: 0 }}
                  viewport={{ once: true, margin: '-40px' }}
                  transition={{ duration: 0.7, delay: i * 0.1 }}>
                  <div className="flow-dot">{step.n}</div>
                  <div className="flow-body">
                    <div className="flow-title">{step.t}</div>
                    <div className="flow-desc">{step.d}</div>
                  </div>
                </motion.div>
              ))}
            </div>
          </FadeLeft>

          <FadeRight delay={0.2}>
            <div style={{ position: 'sticky', top: '15vh', display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
              <div style={{
                background: 'rgba(8, 8, 14, 0.75)',
                border: '1px solid rgba(118, 185, 0, 0.3)',
                borderRadius: '16px',
                padding: '1.25rem',
                backdropFilter: 'blur(16px)',
                boxShadow: '0 12px 36px rgba(0,0,0,0.6), inset 0 1px 0 rgba(255,255,255,0.06)'
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '1rem', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: '0.6rem' }}>
                  <div style={{ fontWeight: 800, color: '#fff', fontSize: '0.88rem', letterSpacing: '0.02em', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                    <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: '#76b900', boxShadow: '0 0 10px #76b900' }}></span>
                    Round Architecture Pipeline
                  </div>
                  <span style={{ fontFamily: 'var(--mono)', fontSize: '0.62rem', color: '#76b900', background: 'rgba(118,185,0,0.12)', padding: '0.2rem 0.55rem', borderRadius: '100px', border: '1px solid rgba(118,185,0,0.3)', fontWeight: 700 }}>
                    5 Nodes · 4 Communication Rounds
                  </span>
                </div>

                {/* Stage Flow Header */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '0.35rem', marginBottom: '1rem' }}>
                  {[
                    { label: 'Train', icon: '⚡', desc: 'LoRA r=16', color: '#fff' },
                    { label: 'FedRand', icon: '🎲', desc: 'ρ = 0.5', color: '#bef264' },
                    { label: 'Laplace DP', icon: '🛡️', desc: 'η = 0.25', color: '#76b900' },
                    { label: '8-bit Quant', icon: '📦', desc: 'Affine', color: '#88d400' },
                  ].map((st) => (
                    <div key={st.label} style={{
                      background: 'rgba(255,255,255,0.03)',
                      border: '1px solid rgba(255,255,255,0.06)',
                      borderRadius: '8px',
                      padding: '0.35rem 0.25rem',
                      textAlign: 'center'
                    }}>
                      <div style={{ fontSize: '0.68rem', fontWeight: 700, color: st.color }}>
                        {st.icon} {st.label}
                      </div>
                      <div style={{ fontSize: '0.58rem', color: '#888', fontFamily: 'var(--mono)', marginTop: '0.1rem' }}>{st.desc}</div>
                    </div>
                  ))}
                </div>

                {/* Nodes Rows */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', marginBottom: '1rem' }}>
                  {[1, 2, 3, 4, 5].map((n) => (
                    <div key={n} style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      background: 'rgba(118,185,0,0.04)',
                      border: '1px solid rgba(118,185,0,0.15)',
                      borderRadius: '8px',
                      padding: '0.35rem 0.6rem'
                    }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                        <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#76b900' }}></span>
                        <span style={{ fontFamily: 'var(--mono)', fontSize: '0.68rem', color: '#fff', fontWeight: 700 }}>Node {n}</span>
                      </div>

                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.2rem' }}>
                        <span style={{ fontSize: '0.58rem', padding: '0.1rem 0.35rem', borderRadius: '4px', background: 'rgba(255,255,255,0.06)', color: '#ccc', fontFamily: 'var(--mono)' }}>Train</span>
                        <span style={{ fontSize: '0.55rem', color: '#555' }}>→</span>
                        <span style={{ fontSize: '0.58rem', padding: '0.1rem 0.35rem', borderRadius: '4px', background: 'rgba(118,185,0,0.18)', color: '#bef264', fontFamily: 'var(--mono)', fontWeight: 700 }}>FedRand</span>
                        <span style={{ fontSize: '0.55rem', color: '#555' }}>→</span>
                        <span style={{ fontSize: '0.58rem', padding: '0.1rem 0.35rem', borderRadius: '4px', background: 'rgba(118,185,0,0.1)', color: '#76b900', fontFamily: 'var(--mono)' }}>DP</span>
                        <span style={{ fontSize: '0.55rem', color: '#555' }}>→</span>
                        <span style={{ fontSize: '0.58rem', padding: '0.1rem 0.35rem', borderRadius: '4px', background: 'rgba(255,255,255,0.06)', color: '#aaa', fontFamily: 'var(--mono)' }}>8-bit</span>
                      </div>
                    </div>
                  ))}
                </div>

                {/* Converging Orchestrator */}
                <div style={{
                  background: 'linear-gradient(135deg, rgba(118,185,0,0.18), rgba(10,10,16,0.95))',
                  border: '1px solid rgba(118,185,0,0.4)',
                  borderRadius: '10px',
                  padding: '0.75rem 0.85rem',
                  textAlign: 'center',
                  boxShadow: '0 4px 18px rgba(118,185,0,0.12)'
                }}>
                  <div style={{ fontSize: '0.65rem', fontFamily: 'var(--mono)', color: '#76b900', textTransform: 'uppercase', letterSpacing: '0.1em', fontWeight: 800, marginBottom: '0.15rem' }}>
                    Central Aggregator & Orchestrator
                  </div>
                  <div style={{ fontSize: '0.78rem', color: '#fff', fontWeight: 700 }}>
                    Trust × Entropy Aggregation: <span style={{ color: '#bef264', fontFamily: 'var(--mono)', fontSize: '0.72rem' }}>w_i = trust_i · ν_i</span>
                  </div>
                  <div style={{ fontSize: '0.64rem', color: '#aaa', marginTop: '0.2rem' }}>
                    Produces Global LoRA Adapter Update Δ_global
                  </div>
                </div>
              </div>

              <div className="formula">
                Bernoulli(ρ=0.5) → share A|B per layer<br/>
                b = η · RMS(Δ)  (Laplace scale, η=0.25)<br/>
                Q(x) = round(x/s + z) at {`{2,8}`}-bit<br/>
                w_i = trust_i · ν_i  (trust × entropy importance)
              </div>

              <div className="panel">
                <div className="panel-title">Hyperparameters</div>
                <table className="tbl" style={{ marginTop: '0.75rem' }}>
                  <tbody>
                    {[['Clients','5'],['Rounds','4'],['FedRand ρ','0.5'],
                      ['DP Mode','Relative'],['Noise η','0.25'],['Quant Bits','8'],
                      ['ε_total','≈ 16'],['LoRA r / α','16 / 32']].map(([k,v]) => (
                      <tr key={k}>
                        <td><span className="chip">{k}</span></td>
                        <td style={{ color: '#76b900', fontFamily: 'var(--mono)', fontSize: '.78rem' }}>{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </FadeRight>
        </div>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 6 — INFERENCE
══════════════════════════════════════════ */
function InferenceSection() {
  return (
    <section className="s s-center" id="inference">
      <div style={{ maxWidth: '1000px' }}>
        <FadeUp>
          <div className="eyebrow" style={{ justifyContent: 'center' }}>§ 5 — Inference</div>
          <h2 className="t-h2">End-to-End Pipeline</h2>
          <p className="t-body" style={{ margin: '0 auto 3rem' }}>
            The only external network call in the entire system — optional image transcription at inference time.
          </p>
        </FadeUp>

        <FadeUp delay={0.2}>
          <div style={{ display: 'flex', gap: '0', alignItems: 'stretch', justifyContent: 'center', flexWrap: 'wrap' }}>
            {[
              { step: '1', label: 'Scanned Report Image', icon: '🗒️' },
              { arrow: true },
              { step: '2', label: 'nemotron-parse API', icon: '☁️', note: 'Only external call' },
              { arrow: true },
              { step: '3', label: 'Field Mapping', icon: '🔗', note: 'Rule-based, deterministic' },
              { arrow: true },
              { step: '4', label: 'Local LLM Inference', icon: '🤖', note: 'Constrained decoding' },
              { arrow: true },
              { step: '5', label: 'Disease Prediction', icon: '✅', note: '0% unparseable' },
            ].map((item, i) =>
              item.arrow
                ? <div key={i} style={{ display: 'flex', alignItems: 'center', color: '#333', fontSize: '1.2rem', padding: '0 .5rem' }}>→</div>
                : (
                  <motion.div key={i} className="panel"
                    style={{ padding: '1.25rem 1.5rem', textAlign: 'center', flex: 1, minWidth: '140px' }}
                    whileHover={{ scale: 1.05, borderColor: '#76b900' }}>
                    <div style={{ fontSize: '1.5rem', marginBottom: '.5rem' }}>{item.icon}</div>
                    <div style={{ fontFamily: 'var(--mono)', fontSize: '.6rem', color: '#76b900', marginBottom: '.25rem' }}>Step {item.step}</div>
                    <div style={{ fontSize: '.8rem', fontWeight: 600, color: '#ccc' }}>{item.label}</div>
                    {item.note && <div style={{ fontSize: '.65rem', color: '#555', marginTop: '.25rem' }}>{item.note}</div>}
                  </motion.div>
                )
            )}
          </div>
        </FadeUp>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 7 — RESULTS
══════════════════════════════════════════ */
function ResultsSection() {
  return (
    <section className="s s-center" id="results">
      <div style={{ maxWidth: '1100px', width: '100%' }}>
        <FadeUp>
          <div className="eyebrow" style={{ justifyContent: 'center' }}>§ 6 — Results</div>
          <h2 className="t-h2">Performance on Symptom2Disease</h2>
          <p className="t-body" style={{ margin: '0 auto 3.5rem' }}>
            Evaluated on 192 stratified held-out records (from 1,200 total) across 24 disease classes —
            never seen by any federated node during training.
          </p>
        </FadeUp>

        {/* animated big numbers */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: '2rem', marginBottom: '4rem' }}>
          {[
            { target: 87.5, suffix: '%', dec: 1, label: 'Accuracy' },
            { target: 0.86, suffix: '', dec: 2, label: 'Macro-F1' },
            { target: 0.0, suffix: '%', dec: 1, label: 'Unparseable Outputs' },
          ].map(stat => (
            <FadeUp key={stat.label}>
              <div>
                <div className="big-num">
                  <Counter target={stat.target} suffix={stat.suffix} decimals={stat.dec} />
                </div>
                <div className="stat-lbl">{stat.label}</div>
              </div>
            </FadeUp>
          ))}
        </div>

        {/* tables */}
        <div className="g2" style={{ textAlign: 'left', margin: '0 auto' }}>
          <FadeLeft delay={0.2}>
            <div className="panel">
              <div className="panel-title">Evaluation Configuration</div>
              <table className="tbl" style={{ marginTop: '.75rem' }}>
                <tbody>
                  {[['Dataset','Symptom2Disease (1,200 total)'],['Holdout Records','192 (168 correct)'],['Classes','24'],
                    ['Nodes','5'],['Rounds','4'],['DP','On (Relative, η=0.25)'],['Quant','8-bit'],['LoRA r / α','16 / 32']].map(([k,v]) => (
                    <tr key={k}><td>{k}</td><td style={{ color: '#76b900', fontFamily: 'var(--mono)', fontSize: '.75rem' }}>{v}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </FadeLeft>

          <FadeRight delay={0.25}>
            <div className="panel">
              <div className="panel-title">Key Results</div>
              <table className="tbl" style={{ marginTop: '.75rem' }}>
                <thead><tr><th>Metric</th><th>Value</th></tr></thead>
                <tbody>
                  <tr className="hl"><td>Accuracy</td><td style={{ fontFamily: 'var(--mono)', color: '#76b900' }}>87.5%</td></tr>
                  <tr className="hl"><td>Macro-F1</td><td style={{ fontFamily: 'var(--mono)', color: '#76b900' }}>0.862</td></tr>
                  <tr><td>Unparseable Outputs</td><td style={{ fontFamily: 'var(--mono)', color: '#555' }}>0.0%</td></tr>
                  <tr><td>Comm. vs FedAvg-32 (8-bit)</td><td style={{ fontFamily: 'var(--mono)', color: '#555' }}>87.5% saved (~8×)</td></tr>
                  <tr><td>Comm. vs FedAvg-32 (2-bit)</td><td style={{ fontFamily: 'var(--mono)', color: '#555' }}>96.9% saved (~32×)</td></tr>
                </tbody>
              </table>
            </div>
          </FadeRight>
        </div>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   SECTION 8 — CONCLUSION + REFS
══════════════════════════════════════════ */
function ConclusionSection() {
  return (
    <section className="s s-center" id="conclusion" style={{ paddingBottom: '18vh' }}>
      <div style={{ maxWidth: '900px' }}>
        <FadeUp>
          <div className="eyebrow" style={{ justifyContent: 'center' }}>§ 7 — Conclusion</div>
          <h2 className="t-h2">Privacy Without Compromise</h2>
        </FadeUp>
        <FadeUp delay={0.2}>
          <p style={{ fontSize: '1.35rem', fontWeight: 300, lineHeight: 1.8, color: '#bbb',
            fontStyle: 'italic', margin: '0 auto 1.5rem', textAlign: 'center' }}>
            "FedNeMo demonstrates that a 4B-parameter LLM can be fine-tuned federally on
            sensitive medical text — entirely locally, on a consumer 6 GB GPU — while layering
            FedRand privacy, signal-relative DP, quantization, and full auditability."
          </p>
        </FadeUp>
        <FadeUp delay={0.35}>
          <p className="t-body" style={{ margin: '0 auto 3rem', textAlign: 'center' }}>
            The layered defence of FedRand, Laplace DP, quantized transmission, and
            trust-weighted aggregation runs in one process — no federation servers, no cloud clusters.
          </p>
        </FadeUp>

        <FadeUp delay={0.4}>
          <div className="repo-banner" style={{ margin: '2.5rem 0' }}>
            <div className="eyebrow" style={{ justifyContent: 'center', marginBottom: '0.6rem' }}>Open Source &amp; Audited Evidence</div>
            <h3 style={{ color: '#fff', fontSize: '1.6rem', fontWeight: 800, marginBottom: '0.6rem' }}>
              ~8.4 GB Base Checkpoint + Committed 92.4 MB LoRA Adapter
            </h3>
            <p style={{ color: '#aaa', fontSize: '.95rem', marginBottom: '1.4rem', lineHeight: 1.6 }}>
              Clone the repo, download the base checkpoint via the included Hugging Face helper, and verify
              every metric against the committed adapter and audit archive.
            </p>
            <a href="https://github.com/Aayush-Deshpande/FedNeMo" target="_blank" rel="noreferrer" className="btn-primary">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0024 12c0-6.63-5.37-12-12-12z"/></svg>
              Clone Repo & Run Demo (GitHub) ↗
            </a>
          </div>
        </FadeUp>

        <FadeUp delay={0.5}>
          <div className="hr" />
          <div style={{ textAlign: 'left' }}>
            <div className="panel-title" style={{ marginBottom: '1rem' }}>References</div>
            {[
              ['[1]','McMahan, B., et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS.'],
              ['[2]','Hu, E., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.'],
              ['[3]','Mironov, I. (2017). Rényi Differential Privacy. CSF 2017.'],
              ['[4]','Zhu, L., et al. (2019). Deep Leakage from Gradients. NeurIPS 2019.'],
              ['[5]','Fowl, L., et al. (2022). Robbing the Fed: Directly Obtaining Private Data in Federated Learning. ICLR 2022.'],
              ['[6]','NVIDIA. (2024). Nemotron-Mini-4B-Instruct. NVIDIA AI Foundation Models.'],
              ['[7]','Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.'],
            ].map(([tag, text]) => (
              <div key={tag} className="ref">
                <span className="ref-tag">{tag}</span>
                <span>{text}</span>
              </div>
            ))}
          </div>
        </FadeUp>
      </div>
    </section>
  );
}

/* ══════════════════════════════════════════
   ROOT APP
══════════════════════════════════════════ */
export default function App() {
  return (
    <>
      <Canvas3D />
      <Scroller />
      <Nav />
      <main className="page">
        <HeroSection />
        <AbstractSection />
        <CompareSection />
        <ProblemSection />
        <DatasetSection />
        <ModelSection />
        <PrivacySection />
        <InferenceSection />
        <ResultsSection />
        <ConclusionSection />
        <section id="demo" style={{ paddingTop: '4rem' }}>
          <DemoSection />
        </section>
      </main>
    </>
  );
}
