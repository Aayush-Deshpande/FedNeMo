import React, { useState, useEffect, useRef, useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

/* ──────────────────────────────────────────────────────────
   NODE DEFINITIONS (Clinical Hospital Nodes — offline protocol replay)
   Round-1 L2 norms from v1/artifacts/training_report_final.json
────────────────────────────────────────────────────────── */
const INITIAL_NODES = [
  { id: 0, badge: 'N0', name: 'Node 0 · Metro General',   hospital: '216 records', trust: 0.90, norm: 23.33, status: 'honest', color: '#f59e0b' },
  { id: 1, badge: 'N1', name: 'Node 1 · Mercy Clinic',    hospital: '216 records', trust: 0.90, norm: 24.60, status: 'honest', color: '#38bdf8' },
  { id: 2, badge: 'N2', name: 'Node 2 · Central Med',     hospital: '192 records', trust: 0.90, norm: 23.10, status: 'honest', color: '#a855f7' },
  { id: 3, badge: 'N3', name: 'Node 3 · St. Jude Care',   hospital: '192 records', trust: 0.90, norm: 23.00, status: 'honest', color: '#ec4899' },
  { id: 4, badge: 'N4', name: 'Node 4 · Valley Health',   hospital: '192 records', trust: 0.90, norm: 22.99, status: 'honest', color: '#76b900' },
];

const POISONED_NODE = {
  id: 5, badge: '!!', name: 'Simulated Rogue Node', hospital: 'poison="explode"',
  trust: 0.40, norm: 2300.0, status: 'poisoned', color: '#ef4444',
};

/* ──────────────────────────────────────────────────────────
   SYMPTOM PRESETS (Illustrative browser simulator cases)
────────────────────────────────────────────────────────── */
const SYMPTOM_PRESETS = [
  { label: 'Malaria / High Fever',  text: 'High fever with severe chills, heavy sweating, pounding headache, and muscle aches for the past 3 days.',    disease: 'Malaria',          evalF1: '0.933' },
  { label: 'Fungal Infection',      text: 'Constant skin itching with discolored red patches, ring-shaped skin rash on arms and legs.',                  disease: 'Fungal infection', evalF1: '0.933' },
  { label: 'GERD / Acid Reflux',    text: 'Burning sensation in chest after eating, acid taste in throat, and difficulty swallowing when lying down.',    disease: 'gastroesophageal reflux disease', evalF1: '0.933' },
  { label: 'Jaundice / Liver',      text: 'Yellowish skin and eye color, dark urine, extreme fatigue, abdominal pain, and pale stool.',                  disease: 'Jaundice',         evalF1: '1.000' },
];

/* ──────────────────────────────────────────────────────────
   RADIAL NETWORK  (SVG edges + positioned node cards)
────────────────────────────────────────────────────────── */
function RadialNetwork({ nodes, isSimulating }) {
  const CX = 320;
  const CY = 320;
  const RADIUS = 220;

  /* Stable pulse durations keyed to node list */
  const pulseDurations = useMemo(
    () => nodes.map((_, i) => 0.85 + ((i * 17) % 10) * 0.05),
    [nodes]
  );

  const positioned = nodes.map((node, i) => {
    const angle = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    return { ...node, x: CX + RADIUS * Math.cos(angle), y: CY + RADIUS * Math.sin(angle) };
  });

  return (
    <div style={{ 
      position: 'relative', width: '640px', maxWidth: '100%', aspectRatio: '1 / 1', margin: '0 auto',
      background: 'rgba(5, 5, 10, 0.55)',
      borderRadius: '50%',
      border: '1px solid rgba(118,185,0,0.15)',
      backdropFilter: 'blur(8px)',
      boxShadow: '0 0 40px rgba(0,0,0,0.6)'
    }}>
      {/* SVG layer — edges and animated pulses */}
      <svg viewBox="0 0 640 640" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}>
        <defs>
          <radialGradient id="aggGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#76b900" stopOpacity="0.35" />
            <stop offset="100%" stopColor="#76b900" stopOpacity="0" />
          </radialGradient>
        </defs>

        {/* Aggregator glow */}
        <circle cx={CX} cy={CY} r="70" fill="url(#aggGlow)" />

        {/* Orbit ring */}
        <circle cx={CX} cy={CY} r={RADIUS} fill="none" stroke="rgba(118,185,0,0.07)" strokeWidth="1" />

        {/* Edges + data pulses */}
        {positioned.map((node, i) => (
          <g key={node.id}>
            <line
              x1={CX} y1={CY} x2={node.x} y2={node.y}
              stroke={node.status === 'poisoned' ? '#ef4444' : 'rgba(118,185,0,0.25)'}
              strokeWidth="1.5"
              strokeDasharray="6 4"
            />
            {isSimulating && node.status !== 'poisoned' && (
              <circle r="4" fill={node.color} opacity="0.85">
                <animateMotion
                  dur={`${pulseDurations[i]}s`}
                  repeatCount="indefinite"
                  path={`M ${node.x} ${node.y} L ${CX} ${CY}`}
                />
              </circle>
            )}
            {isSimulating && node.status === 'poisoned' && (
              <circle r="5" fill="#ef4444" opacity="0.9">
                <animateMotion dur="0.5s" repeatCount="indefinite" path={`M ${node.x} ${node.y} L ${CX} ${CY}`} />
              </circle>
            )}
          </g>
        ))}
      </svg>

      {/* HTML node cards */}
      {positioned.map(node => (
        <NodeBubble key={node.id} node={node} />
      ))}

      {/* Centre aggregator */}
      <div style={{
        position: 'absolute',
        left: '50%', top: '50%',
        zIndex: 10,
      }}>
        <motion.div
          animate={isSimulating
            ? { boxShadow: ['0 0 20px #76b900', '0 0 50px #76b900', '0 0 20px #76b900'] }
            : { boxShadow: '0 0 20px rgba(118,185,0,0.4)' }
          }
          transition={isSimulating ? { duration: 1, repeat: Infinity } : { duration: 0.3 }}
          style={{
            position: 'absolute',
            left: '50%', top: '50%',
            transform: 'translate(-50%, -50%)',
            width: '80px', height: '80px', borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(118,185,0,0.25) 0%, rgba(10,10,16,0.95) 70%)',
            border: '2px solid #76b900',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
          }}
        >
          <span style={{ fontSize: '1.6rem' }}>🤖</span>
        </motion.div>
        <div style={{
          position: 'absolute',
          left: '50%', top: 'calc(50% + 46px)', // 40px (half avatar) + 6px gap
          transform: 'translateX(-50%)',
          fontFamily: 'var(--mono)', fontSize: '0.6rem', color: '#76b900', fontWeight: 700,
          textAlign: 'center', lineHeight: 1.3,
          background: 'rgba(10,10,16,0.9)', padding: '2px 6px', borderRadius: '4px',
          whiteSpace: 'nowrap'
        }}>
          AGGREGATOR<br />Trust Agent
        </div>
      </div>
    </div>
  );
}

/* ──────────────────────────────────────────────────────────
   SINGLE NODE BUBBLE
────────────────────────────────────────────────────────── */
function NodeBubble({ node }) {
  const leftPct = `${(node.x / 640) * 100}%`;
  const topPct  = `${(node.y / 640) * 100}%`;
  const isPoisoned = node.status === 'poisoned';

  return (
    <motion.div
      initial={{ scale: 0, opacity: 0 }}
      animate={{ scale: 1, opacity: 1 }}
      transition={{ duration: 0.45, type: 'spring', stiffness: 180 }}
      style={{
        position: 'absolute', left: leftPct, top: topPct,
        zIndex: 5, cursor: 'default',
      }}
    >
      {/* Avatar */}
      <motion.div
        animate={isPoisoned ? { boxShadow: ['0 0 15px #ef4444', '0 0 35px #ef4444', '0 0 15px #ef4444'] } : {}}
        transition={isPoisoned ? { duration: 1.2, repeat: Infinity } : {}}
        style={{
          position: 'absolute', left: '50%', top: '50%',
          transform: 'translate(-50%, -50%)',
          width: '60px', height: '60px', borderRadius: '50%',
          border: `2.5px solid ${node.color}`,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          background: isPoisoned ? 'rgba(239,68,68,0.18)' : 'radial-gradient(circle, rgba(255,255,255,0.06) 0%, #0a0a10 80%)',
          boxShadow: isPoisoned ? '0 0 20px rgba(239,68,68,0.6)' : `0 0 12px ${node.color}44`,
          fontFamily: 'var(--mono)', fontWeight: 800, fontSize: '0.95rem', color: node.color,
        }}
      >
        {node.badge}
      </motion.div>

      {/* Label card */}
      <div style={{
        position: 'absolute', left: '50%', top: 'calc(50% + 36px)', // 30px (half avatar) + 6px gap
        transform: 'translateX(-50%)',
        background: isPoisoned ? 'rgba(239,68,68,0.15)' : 'rgba(10,10,14,0.92)',
        border: `1px solid ${isPoisoned ? '#ef4444' : node.color + '44'}`,
        borderRadius: '8px', padding: '3px 7px', textAlign: 'center',
        backdropFilter: 'blur(8px)', maxWidth: '100px', whiteSpace: 'nowrap',
      }}>
        <div style={{ fontSize: '0.58rem', fontWeight: 700, color: '#fff', lineHeight: 1.2, overflow: 'hidden', textOverflow: 'ellipsis' }}>
          {node.name}
        </div>
        <div style={{ fontFamily: 'var(--mono)', fontSize: '0.5rem', color: node.trust < 0.2 ? '#ef4444' : '#76b900', fontWeight: 700 }}>
          Trust: {(node.trust * 100).toFixed(0)}%
        </div>
        {isPoisoned && (
          <div style={{ fontFamily: 'var(--mono)', fontSize: '0.48rem', color: '#ef4444', fontWeight: 700 }}>
            ‖∇‖ {node.norm}
          </div>
        )}
      </div>
    </motion.div>
  );
}

/* ──────────────────────────────────────────────────────────
   MAIN DEMO SECTION
────────────────────────────────────────────────────────── */
export default function DemoSection() {
  /* ── Simulation state ── */
  const [nodes, setNodes]               = useState(INITIAL_NODES);
  const [isAttacked, setIsAttacked]     = useState(false);
  const [currentRound, setCurrentRound] = useState(1);
  const [isSimulating, setIsSimulating] = useState(false);
  const [activeStep, setActiveStep]     = useState('');
  const [logs, setLogs]                 = useState([
    { id: 1, type: 'info', text: 'Federated network initialised — 5 honest hospital nodes online.' },
    { id: 2, type: 'info', text: 'Base Nemotron Trust Agent standing by.' },
  ]);
  const logIdRef  = useRef(3);
  const logsEndRef = useRef(null);

  /* ── Diagnosis state ── */
  const [symptomText, setSymptomText]           = useState(SYMPTOM_PRESETS[0].text);
  const [isDiagnosing, setIsDiagnosing]         = useState(false);
  const [diagStep, setDiagStep]                 = useState(0);
  const [predictionResult, setPredictionResult] = useState(null);

  /* Auto-scroll terminal */
  useEffect(() => { logsEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [logs]);

  const addLog = (type, text) => {
    const id = logIdRef.current++;
    setLogs(prev => [...prev, { id, type, text }]);
  };

  /* ── Run a federated training round ── */
  const handleRunRound = async () => {
    if (isSimulating) return;
    setIsSimulating(true);
    const r = currentRound;  // use current value for display
    setActiveStep('training');
    addLog('info', `▶ Round ${r}/4 — local LoRA training on ${nodes.length} nodes...`);
    await sleep(700);
    setActiveStep('fedrand');
    addLog('info', `🎲 FedRand: Bernoulli(ρ=0.5) — transmitting matrix A or B only.`);
    await sleep(700);
    setActiveStep('dp');
    addLog('info', `🛡️  Laplace DP noise applied (η=0.25). RDP cumulative ε ≤ 16.`);
    await sleep(700);
    setActiveStep('quant');
    addLog('info', `📦 8-bit affine quantisation → 11.5 MB / node.`);
    await sleep(700);
    setActiveStep('aggregate');
    addLog('ok', `⚖  Aggregation complete — global LoRA adapter updated for Round ${r}.`);
    setActiveStep('');
    setIsSimulating(false);
    setCurrentRound(prev => (prev % 4) + 1);  // advance AFTER completing
  };

  /* ── Inject simulated exploding-gradient node ── */
  const handleSimulateAttack = async () => {
    if (isAttacked || isSimulating) return;
    setIsSimulating(true);
    setIsAttacked(true);
    addLog('warn', `🚨 SIMULATED ANOMALY: Rogue node injected with poison="explode" (100× update norm)!`);
    setNodes([...INITIAL_NODES, { ...POISONED_NODE, trust: 0.90 }]);
    await sleep(900);
    addLog('curse', `⚠️  Exploding gradient detected! ‖update‖ L2 = 2300.0 (Honest avg ≈ 23.4)`);
    await sleep(1000);
    addLog('info', `🤖 Trust Heuristic + Auditor inspecting update summary...`);
    await sleep(1100);
    addLog('curse', `🛡️  DEFENCE: Rogue node trust penalized (0.90 ➔ 0.40) via norm > 50.0 guard.`);
    setNodes([...INITIAL_NODES, POISONED_NODE]);
    await sleep(800);
    addLog('ok', `✅ Aggregation down-weighted rogue node — honest clients retain majority weight.`);
    setIsSimulating(false);
  };

  /* ── Reset ── */
  const handleReset = () => {
    setNodes(INITIAL_NODES);
    setIsAttacked(false);
    setCurrentRound(1);
    setIsSimulating(false);
    setActiveStep('');
    logIdRef.current = 3;
    setLogs([
      { id: 1, type: 'info', text: 'Network restored — 5 clean honest nodes.' },
      { id: 2, type: 'info', text: 'Trust Agent standing by.' },
    ]);
  };

  /* ── Run disease diagnosis pipeline ── */
  const handleRunDiagnosis = async () => {
    if (!symptomText.trim() || isDiagnosing) return;
    setIsDiagnosing(true);
    setPredictionResult(null);
    setDiagStep(0);
    await sleep(100);
    for (let s = 1; s <= 5; s++) {
      setDiagStep(s);
      await sleep(s === 4 ? 700 : 500);
    }
    const match = SYMPTOM_PRESETS.find(p => p.text.trim() === symptomText.trim());
    setPredictionResult(
      match
        ? {
            mode: 'Offline Audited Sample Replay',
            disease: match.disease,
            evalF1: `Class F1 in eval_final.json: ${match.evalF1}`,
            unparseable: '0.0% (held-out)',
            constrained: '24 Symptom2Disease classes',
          }
        : {
            mode: 'Browser UI Simulator (No Live 4B Backend)',
            disease: 'Run CLI for live custom text',
            evalF1: 'python -m fednemo.scripts.run_inference --text "..." --tag final',
            unparseable: 'Requires local GPU + Nemotron checkpoint',
            constrained: '24 Symptom2Disease classes',
          }
    );
    setIsDiagnosing(false);
  };

  /* ════════════════════════════════════════════════════════
     RENDER
  ════════════════════════════════════════════════════════ */
  return (
    <div style={{ width: '100%', maxWidth: '1200px', margin: '0 auto', padding: '2rem 1rem 8rem' }}>

      {/* ──────────────────────────────────────────────────
          PART 1 — JUDGE PITCH DECK
      ────────────────────────────────────────────────── */}
      <section style={{ marginBottom: '5rem', textAlign: 'center' }}>
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8 }}>
          <div className="eyebrow" style={{ justifyContent: 'center' }}>
            Offline Protocol Simulator &amp; Audited Summary
          </div>
          <h1 className="t-hero" style={{ fontSize: 'clamp(2rem, 5vw, 4.5rem)', marginBottom: '1rem' }}>
            Exploring <span className="t-green">FedNeMo</span>
          </h1>
          <p className="t-large" style={{ margin: '0 auto 3rem', maxWidth: '720px' }}>
            Interactive browser simulation seeded from our audited 5-node, 4-round run.
            Real 4B QLoRA training and inference run locally via the Python CLI on a 6 GB CUDA GPU.
          </p>
        </motion.div>

        {/* 3 Key Pillars */}
        <div className="g3" style={{ marginBottom: '2.5rem', textAlign: 'left' }}>
          {[
            { icon: '🏥', title: '1. The Medical AI Dilemma',  body: 'Hospitals cannot share patient text (HIPAA / GDPR). Standard cloud LLM fine-tuning forces data centralisation. FedNeMo trains 100% locally across hospital nodes — no data ever leaves.' },
            { icon: '🛡️', title: '2. Defence-in-Depth Stack', body: 'FedRand structural privacy (share only matrix A or B), Laplace DP noise, 8-bit quantisation, and a Base Nemotron Trust Agent that detects and neutralises poisoning attacks in real-time.' },
            { icon: '⚡',  title: '3. Consumer Hardware Scale', body: '4B-parameter LLM usually needs 40 GB cloud GPUs. Our 3-stage placement (4-bit NF4 body on GPU + CPU embeddings) runs entirely on a 6 GB consumer GPU — $0 cloud cost.' },
          ].map(p => (
            <motion.div key={p.title} className="panel" whileHover={{ scale: 1.02 }}>
              <div style={{ fontSize: '1.8rem', marginBottom: '0.5rem' }}>{p.icon}</div>
              <div className="panel-title" style={{ color: '#76b900' }}>{p.title}</div>
              <p className="panel-body">{p.body}</p>
            </motion.div>
          ))}
        </div>

        {/* Benchmark banner */}
        <div className="repo-banner">
          <div className="eyebrow" style={{ justifyContent: 'center', marginBottom: '0.5rem' }}>
            Validated Benchmark Highlights
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-around', flexWrap: 'wrap', gap: '1.5rem', marginTop: '1rem' }}>
            {[
              ['87.5%', 'Held-out Accuracy (168/192)'],
              ['0.862', 'Macro-F1 Score'],
              ['87.5%', 'Comm. Saved (8-bit + FedRand)'],
              ['0.0%',  'Unparseable Outputs'],
            ].map(([val, lbl]) => (
              <div key={lbl}>
                <div style={{ fontSize: '2.2rem', fontWeight: 900, color: '#76b900', fontFamily: 'var(--mono)' }}>{val}</div>
                <div style={{ fontSize: '0.75rem', color: '#aaa', textTransform: 'uppercase', letterSpacing: '0.1em' }}>{lbl}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ──────────────────────────────────────────────────
          PART 2 — RADIAL FEDERATION & ATTACK SIMULATOR
      ────────────────────────────────────────────────── */}
      <section style={{ marginBottom: '6rem' }}>
        <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
          <div className="eyebrow" style={{ justifyContent: 'center' }}>Interactive Protocol Simulator</div>
          <h2 className="t-h2" style={{ marginBottom: '0.5rem' }}>
            Federated Network &amp; Anomaly Defence Simulator
          </h2>
          <p className="t-body" style={{ maxWidth: '640px', margin: '0 auto 2rem' }}>
            5 simulated hospital nodes transmit LoRA updates to the central aggregator.
            Hit <strong>Simulate Anomaly</strong> to inject an exploding-norm update (<code style={{ fontFamily: 'var(--mono)' }}>poison="explode"</code>)
            and preview how the trust heuristic down-weights outliers.
          </p>
        </div>

        {/* Control bar */}
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          flexWrap: 'wrap', gap: '0.75rem',
          background: 'rgba(12,12,18,0.9)', border: '1px solid var(--border)',
          borderRadius: '16px', padding: '1rem 1.5rem', marginBottom: '2.5rem',
          boxShadow: '0 8px 32px rgba(0,0,0,0.5)',
        }}>
          <button onClick={handleRunRound} disabled={isSimulating} className="btn-primary" style={{ padding: '0.6rem 1.4rem' }}>
            ▶ Run Round {currentRound}/4
          </button>
          <button
            onClick={handleSimulateAttack}
            disabled={isAttacked || isSimulating}
            className="btn-secondary"
            style={{
              borderColor: isAttacked ? '#ef4444' : '#f87171',
              color: isAttacked ? '#fca5a5' : '#ef4444',
              background: isAttacked ? 'rgba(239,68,68,0.15)' : 'rgba(239,68,68,0.08)',
              cursor: isAttacked ? 'not-allowed' : 'pointer',
            }}
          >
            ☠ Simulate Anomaly (Exploding Update)
          </button>
          <button onClick={handleReset} disabled={isSimulating} className="btn-secondary" style={{ padding: '0.6rem 1.2rem' }}>
            ↺ Reset
          </button>
          <div style={{ fontFamily: 'var(--mono)', fontSize: '0.8rem', color: '#fff', marginLeft: '0.5rem' }}>
            Nodes: <span style={{ color: isAttacked ? '#ef4444' : '#76b900', fontWeight: 800 }}>{nodes.length}</span>
            {isAttacked && <span style={{ color: '#ef4444', marginLeft: '0.75rem', fontSize: '0.7rem', fontWeight: 700 }}>[ATTACK ACTIVE]</span>}
          </div>
        </div>

        {/* Network + sidebar */}
        <div className="demo-radial-grid">
          {/* Left: radial network */}
          <div style={{ display: 'flex', justifyContent: 'center' }}>
            <RadialNetwork nodes={nodes} isSimulating={isSimulating} />
          </div>

          {/* Right: pipeline + terminal */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            {/* Pipeline stages */}
            <div className="panel">
              <div className="panel-title" style={{ marginBottom: '0.75rem' }}>Active Federation Pipeline</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                {[
                  { id: 'training',  label: '1. Local Training',    desc: 'LoRA r=16 on local data shard' },
                  { id: 'fedrand',   label: '2. FedRand Split',     desc: 'Bernoulli(ρ=0.5) A or B per layer' },
                  { id: 'dp',        label: '3. Laplace DP Noise',  desc: 'Relative η=0.25, ε ≤ 16' },
                  { id: 'quant',     label: '4. 8-bit Quantisation', desc: 'Per-tensor affine (11.5 MB/node)' },
                  { id: 'aggregate', label: '5. Trust Aggregation', desc: 'Nemotron Trust Agent weighting' },
                ].map(st => (
                  <div key={st.id} style={{
                    display: 'flex', alignItems: 'center', gap: '0.65rem',
                    padding: '0.5rem 0.75rem', borderRadius: '8px',
                    background: activeStep === st.id ? 'rgba(118,185,0,0.14)' : 'rgba(255,255,255,0.02)',
                    border: `1px solid ${activeStep === st.id ? '#76b900' : 'rgba(255,255,255,0.06)'}`,
                    transition: 'all 0.3s ease',
                  }}>
                    <span style={{
                      width: '7px', height: '7px', borderRadius: '50%', flexShrink: 0,
                      background: activeStep === st.id ? '#76b900' : '#444',
                      boxShadow: activeStep === st.id ? '0 0 8px #76b900' : 'none',
                    }} />
                    <div>
                      <div style={{ fontSize: '0.78rem', fontWeight: 700, color: activeStep === st.id ? '#fff' : '#aaa' }}>{st.label}</div>
                      <div style={{ fontSize: '0.65rem', color: '#666' }}>{st.desc}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

          </div>
        </div>
      </section>

      {/* ──────────────────────────────────────────────────
          PART 3 — DISEASE PREDICTION SIMULATOR
      ────────────────────────────────────────────────── */}
      <section>
        <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
          <div className="eyebrow" style={{ justifyContent: 'center' }}>Interactive Inference Walkthrough</div>
          <h2 className="t-h2" style={{ marginBottom: '0.5rem' }}>Inference Pipeline Preview (Offline Simulator)</h2>
          <p className="t-body" style={{ maxWidth: '620px', margin: '0 auto 2rem' }}>
            Preview the 5-stage pipeline on audited sample presets. For real local 4B inference on custom text,
            run <code style={{ fontFamily: 'var(--mono)', color: '#76b900' }}>python -m fednemo.scripts.run_inference --text "..." --tag final</code>.
          </p>
        </div>

        {/* Preset chips */}
        <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap', marginBottom: '1.25rem', justifyContent: 'center' }}>
          <span style={{ fontSize: '0.75rem', color: '#888', alignSelf: 'center', marginRight: '0.4rem' }}>Sample presets:</span>
          {SYMPTOM_PRESETS.map((p, i) => (
            <button
              key={i}
              onClick={() => { setSymptomText(p.text); setPredictionResult(null); setDiagStep(0); }}
              className="chip"
              style={{
                cursor: 'pointer',
                background: symptomText === p.text ? 'rgba(118,185,0,0.25)' : 'rgba(118,185,0,0.08)',
                borderColor: symptomText === p.text ? '#76b900' : 'rgba(118,185,0,0.2)',
              }}
            >
              {p.label}
            </button>
          ))}
        </div>

        {/* Symptom input + run button */}
        <div className="panel" style={{ maxWidth: '760px', margin: '0 auto 2rem' }}>
          <textarea
            value={symptomText}
            onChange={e => setSymptomText(e.target.value)}
            rows={3}
            placeholder="Type clinical symptoms here..."
            style={{
              width: '100%', background: 'rgba(0,0,0,0.6)',
              border: '1px solid rgba(255,255,255,0.1)', borderRadius: '10px',
              padding: '1rem', color: '#fff', fontFamily: 'Inter, sans-serif',
              fontSize: '0.95rem', resize: 'vertical', marginBottom: '1rem',
              outline: 'none', boxSizing: 'border-box',
            }}
          />
          <button onClick={handleRunDiagnosis} disabled={isDiagnosing} className="btn-primary" style={{ width: '100%', justifyContent: 'center' }}>
            {isDiagnosing ? '⚡ Executing Local Nemotron-4B Pipeline...' : '⚡ Run Local Inference Simulation'}
          </button>
        </div>

        {/* 5-stage pipeline visualiser */}
        <div className="pipeline-flow" style={{ maxWidth: '900px', margin: '0 auto 2.5rem' }}>
          {[
            { step: '1', label: 'Symptom Input',   desc: 'Free-text / report',       active: diagStep >= 1 },
            { step: '2', label: 'nemotron-parse',  desc: 'Transcription API',        active: diagStep >= 2 },
            { step: '3', label: 'Field Mapping',   desc: 'Deterministic rules',       active: diagStep >= 3 },
            { step: '4', label: 'Nemotron-4B',     desc: 'LoRA adapter inference',   active: diagStep >= 4 },
            { step: '5', label: 'Constrained Out', desc: '0% unparseable guarantee', active: diagStep >= 5 },
          ].map((st, i) => (
            <React.Fragment key={st.step}>
              <div className="panel" style={{
                flex: 1, minWidth: '130px', textAlign: 'center', padding: '0.85rem 0.6rem',
                borderColor: st.active ? '#76b900' : 'rgba(255,255,255,0.1)',
                background: st.active ? 'rgba(118,185,0,0.12)' : 'rgba(12,12,14,0.6)',
                transition: 'all 0.3s ease',
              }}>
                <div style={{ fontFamily: 'var(--mono)', fontSize: '0.6rem', color: st.active ? '#76b900' : '#555', marginBottom: '0.2rem' }}>
                  Step 0{st.step}
                </div>
                <div style={{ fontSize: '0.78rem', fontWeight: 700, color: st.active ? '#fff' : '#777' }}>{st.label}</div>
                <div style={{ fontSize: '0.62rem', color: '#555', marginTop: '0.15rem' }}>{st.desc}</div>
              </div>
              {i < 4 && <div className="pipeline-arrow" style={{ color: st.active ? '#76b900' : '#333' }}>→</div>}
            </React.Fragment>
          ))}
        </div>

        {/* Result card */}
        <AnimatePresence>
          {predictionResult && (
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }}
              className="win-banner"
              style={{ textAlign: 'center', maxWidth: '700px', margin: '0 auto' }}
            >
              <div className="win-banner-label">{predictionResult.mode}</div>
              <div className="win-banner-num" style={{ fontSize: 'clamp(1.6rem, 4vw, 3rem)' }}>
                {predictionResult.disease}
              </div>
              <div style={{ display: 'flex', justifyContent: 'center', gap: '1rem', flexWrap: 'wrap', marginTop: '1rem' }}>
                <span className="chip">{predictionResult.evalF1}</span>
                <span className="chip">{predictionResult.unparseable}</span>
                <span className="chip">Space: {predictionResult.constrained}</span>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </section>
    </div>
  );
}

/* ── Utility ── */
const sleep = ms => new Promise(r => setTimeout(r, ms));
