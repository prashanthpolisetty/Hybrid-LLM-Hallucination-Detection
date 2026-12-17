// App.jsx — Main Application
// Manages: Input → Preset Examples → Pipeline Animation → Result → History Audit
import { useState, useCallback, useEffect } from 'react';
import AnimatedPipeline from './components/AnimatedPipeline';
import ResultView from './components/ResultView';
import './index.css';

const HOSTED = import.meta.env.VITE_HOSTED === '1';
const BACKEND_URL = '';

const STAGE_ORDER = [
  'llm_generation',
  'claim_extraction',
  'self_consistency',
  'web_retrieval',
  'nli_verification',
  'xgboost_scoring',
  'mitigation',
  'post_verification',
];

const PRESET_EXAMPLES = [
  {
    label: '🟢 Moon Landing (Factual)',
    text: 'Who was the first person to walk on the Moon and in what year did it happen?',
  },
  {
    label: '🔴 Apollo 18 Mars Landing (Hallucination)',
    text: 'Which astronauts commanded the Apollo 18 mission that successfully landed on Mars in 1985?',
  },
  {
    label: '🟢 Great Wall of China (Factual)',
    text: 'Can the Great Wall of China be seen from low Earth orbit with the naked eye according to NASA?',
  },
  {
    label: '🔴 Einstein Nobel for Relativity (Hallucination)',
    text: 'What year did Albert Einstein receive the Nobel Prize for his General Theory of Relativity?',
  },
];

// Local Ollama models installed on this machine
const LOCAL_MODELS = [
  { value: 'qwen2.5:7b',  label: 'Qwen 2.5 7B  (4.7 GB) — Chat LLM' },
];

const styles = {
  page: {
    minHeight: '100vh',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    justifyContent: 'flex-start',
    padding: '50px 20px 40px',
  },
  topBar: {
    width: '100%',
    maxWidth: '760px',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: '28px',
  },
  historyBtn: {
    padding: '6px 14px',
    borderRadius: '8px',
    fontSize: '12px',
    fontWeight: 500,
    background: 'rgba(255, 255, 255, 0.05)',
    border: '1px solid rgba(255, 255, 255, 0.1)',
    color: '#94a3b8',
    cursor: 'pointer',
    transition: 'all 0.2s',
  },
  header: {
    textAlign: 'center',
    marginBottom: '36px',
  },
  logo: {
    fontSize: '12px',
    textTransform: 'uppercase',
    letterSpacing: '3px',
    color: 'var(--text-muted)',
    marginBottom: '10px',
  },
  title: {
    fontSize: '32px',
    fontWeight: 700,
    background: 'linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%)',
    WebkitBackgroundClip: 'text',
    WebkitTextFillColor: 'transparent',
    marginBottom: '8px',
  },
  subtitle: {
    fontSize: '14px',
    color: 'var(--text-secondary)',
    maxWidth: '520px',
    lineHeight: 1.6,
  },
  inputCard: {
    width: '100%',
    maxWidth: '760px',
    padding: '28px',
    borderRadius: '20px',
    background: 'rgba(255,255,255,0.03)',
    border: '1px solid rgba(255,255,255,0.07)',
    backdropFilter: 'blur(12px)',
  },
  inputLabel: {
    fontSize: '12px',
    textTransform: 'uppercase',
    letterSpacing: '1px',
    color: 'var(--text-muted)',
    marginBottom: '10px',
    display: 'block',
  },
  inputRow: {
    display: 'flex',
    gap: '12px',
    alignItems: 'flex-start',
  },
  textarea: {
    flex: 1,
    background: 'rgba(0,0,0,0.3)',
    border: '1px solid rgba(255,255,255,0.1)',
    borderRadius: '12px',
    color: 'var(--text-primary)',
    fontSize: '14px',
    padding: '14px 16px',
    outline: 'none',
    resize: 'none',
    fontFamily: 'Inter, sans-serif',
    lineHeight: 1.5,
    transition: 'border-color 0.2s',
  },
  submitBtn: {
    padding: '14px 22px',
    background: 'linear-gradient(135deg, #3b82f6, #8b5cf6)',
    border: 'none',
    borderRadius: '12px',
    color: '#fff',
    fontSize: '14px',
    fontWeight: 600,
    cursor: 'pointer',
    whiteSpace: 'nowrap',
    transition: 'opacity 0.2s, transform 0.1s',
    minWidth: '110px',
  },
  presetSection: {
    marginTop: '20px',
    paddingTop: '16px',
    borderTop: '1px solid rgba(255, 255, 255, 0.05)',
  },
  presetTitle: {
    fontSize: '11px',
    textTransform: 'uppercase',
    letterSpacing: '1px',
    color: 'var(--text-muted)',
    marginBottom: '10px',
  },
  presetGrid: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: '8px',
  },
  presetPill: {
    padding: '6px 12px',
    borderRadius: '8px',
    fontSize: '12px',
    background: 'rgba(255, 255, 255, 0.03)',
    border: '1px solid rgba(255, 255, 255, 0.08)',
    color: 'var(--text-secondary)',
    cursor: 'pointer',
    transition: 'all 0.2s',
  },
  pipelineCard: {
    width: '100%',
    maxWidth: '760px',
    borderRadius: '20px',
    background: 'rgba(255,255,255,0.03)',
    border: '1px solid rgba(255,255,255,0.06)',
    backdropFilter: 'blur(12px)',
    overflow: 'hidden',
    animation: 'fadeInUp 0.4s ease forwards',
  },
  errorBox: {
    padding: '20px',
    background: 'rgba(239,68,68,0.1)',
    border: '1px solid rgba(239,68,68,0.2)',
    borderRadius: '14px',
    color: '#f87171',
    fontSize: '14px',
    maxWidth: '760px',
    width: '100%',
  },
  modalOverlay: {
    position: 'fixed',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    background: 'rgba(0, 0, 0, 0.75)',
    backdropFilter: 'blur(6px)',
    display: 'flex',
    justifyContent: 'center',
    alignItems: 'center',
    zIndex: 100,
    padding: '20px',
  },
  modalCard: {
    width: '100%',
    maxWidth: '640px',
    maxHeight: '80vh',
    overflowY: 'auto',
    background: '#111827',
    border: '1px solid rgba(255, 255, 255, 0.1)',
    borderRadius: '16px',
    padding: '24px',
  },
  historyRow: {
    padding: '12px 14px',
    borderRadius: '8px',
    background: 'rgba(255, 255, 255, 0.02)',
    border: '1px solid rgba(255, 255, 255, 0.05)',
    marginBottom: '8px',
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'center',
    gap: '12px',
  },
};

export default function App() {
  const [question, setQuestion] = useState('');
  const [phase, setPhase] = useState(1);
  const [localModel, setLocalModel] = useState('qwen2.5:7b');
  const [appState, setAppState] = useState('idle'); // idle | running | done | error
  const [activeStage, setActiveStage] = useState([]);
  const [draft, setDraft] = useState('');
  const [claimCount, setClaimCount] = useState(null);
  const [completedStages, setCompletedStages] = useState([]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [showHistory, setShowHistory] = useState(false);
  const [historyItems, setHistoryItems] = useState([]);

  const fetchHistory = async () => {
    try {
      const res = await fetch(`${BACKEND_URL}/api/history?limit=15`);
      if (res.ok) {
        const data = await res.json();
        setHistoryItems(data.history || []);
      }
    } catch {
      // ignore
    }
  };

  const handleOpenHistory = () => {
    fetchHistory();
    setShowHistory(true);
  };

  const handleSubmit = useCallback(
    async (textOverride) => {
      const q = (textOverride || question).trim();
      if (!q) return;

      setAppState('running');
      setActiveStage([]);
      setDraft('');
      setClaimCount(null);
      setCompletedStages([]);
      setResult(null);
      setError('');

      const modelParam = phase === 2 ? `&model_name=${encodeURIComponent(localModel)}` : '';
      const url = `${BACKEND_URL}/api/stream?question=${encodeURIComponent(q)}&phase=${phase}${modelParam}`;
      const evtSource = new EventSource(url);

      let count = 0;
      const finished = new Map();
      const perClaim = new Set(['self_consistency', 'web_retrieval', 'nli_verification', 'xgboost_scoring']);
      STAGE_ORDER.forEach((stageId) => {
        evtSource.addEventListener(stageId, (e) => {
          const data = JSON.parse(e.data);
          if (data.status === 'start') {
            setActiveStage(prev => [...new Set([...prev, stageId])]);
            return;
          }
          if (data.status !== 'done') return;
          if (stageId === 'llm_generation') setDraft(data.answer);
          if (stageId === 'claim_extraction') {
            count = data.claims.length;
            setClaimCount(count);
          }
          if (perClaim.has(stageId)) {
            if (!finished.has(stageId)) finished.set(stageId, new Set());
            const ids = finished.get(stageId);
            ids.add(data.claim_id);
            if (ids.size < count) return;
          }
          setCompletedStages(prev => [...new Set([...prev, stageId])]);
          setActiveStage(prev => prev.filter(id => id !== stageId));
        });
      });

      evtSource.addEventListener('complete', (e) => {
        const data = JSON.parse(e.data);
        setResult(data);
        setAppState('done');
        evtSource.close();
      });

      evtSource.addEventListener('error', (e) => {
        let msg = 'Connection to backend failed. Make sure the FastAPI server is running on port 8000.';
        try {
          const parsed = JSON.parse(e.data);
          if (parsed?.error) msg = parsed.error;
        } catch {
          // default msg
        }
        setError(msg);
        setAppState('error');
        evtSource.close();
      });
    },
    [question, phase, localModel]
  );

  const handleReset = () => {
    setAppState('idle');
    setQuestion('');
    setActiveStage([]);
    setDraft('');
    setClaimCount(null);
    setCompletedStages([]);
    setResult(null);
    setError('');
  };

  return (
    <div style={styles.page}>
      {/* Top Bar with History Toggle */}
      <div style={styles.topBar}>
        <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
          Major Project: LLM Hallucination Detection & Mitigation
        </span>
        {!HOSTED && <button style={styles.historyBtn} onClick={handleOpenHistory}>
          📜 Runtime History
        </button>}
      </div>

      {/* Header */}
      <div style={styles.header}>
        <p style={styles.logo}>Dual-Signal Hybrid System</p>
        <h1 style={styles.title}>LLM Hallucination Detector</h1>
        <p style={styles.subtitle}>
          Verifies statements using Self-Consistency + Authoritative Web Retrieval +
          DeBERTa-v3 NLI with evidence checks and optional XGBoost scoring.
        </p>
      </div>

      {/* Input card */}
      {appState === 'idle' && (
        <div style={styles.inputCard} className="glass-card">
          <label style={styles.inputLabel}>Enter question or statement to verify:</label>
          <div style={styles.inputRow}>
            <textarea
              rows={3}
              maxLength={HOSTED ? 500 : undefined}
              style={styles.textarea}
              placeholder="e.g. Who was the first person to walk on the Moon and in what year?"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSubmit();
                }
              }}
            />
            <button style={styles.submitBtn} onClick={() => handleSubmit()}>
              Verify →
            </button>
          </div>

          {/* Preset Demonstrations */}
          <div style={styles.presetSection}>
            <p style={styles.presetTitle}>Quick Benchmark Demonstrations:</p>
            <div style={styles.presetGrid}>
              {PRESET_EXAMPLES.map((ex, i) => (
                <button
                  key={i}
                  style={styles.presetPill}
                  onClick={() => {
                    setQuestion(ex.text);
                    handleSubmit(ex.text);
                  }}
                >
                  {ex.label}
                </button>
              ))}
            </div>
          </div>

          {HOSTED ? (
            <p style={styles.presetTitle}>
              CPU demo · One request at a time. The first answer may take a minute.
              Questions may be sent to search and model providers. Avoid personal information.
            </p>
          ) : (
          <div style={{ marginTop: '16px', borderTop: '1px solid rgba(255,255,255,0.05)', paddingTop: '14px' }}>
            <span style={{ fontSize: '11px', textTransform: 'uppercase', letterSpacing: '1px', color: 'var(--text-muted)', display: 'block', marginBottom: '10px' }}>
              LLM Backend:
            </span>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
              {/* Phase 1 — Gemini Cloud */}
              <button
                onClick={() => setPhase(1)}
                style={{
                  padding: '6px 14px',
                  borderRadius: '8px',
                  fontSize: '12px',
                  fontWeight: 500,
                  cursor: 'pointer',
                  border: `1px solid ${phase === 1 ? 'rgba(59,130,246,0.6)' : 'rgba(255,255,255,0.08)'}`,
                  background: phase === 1 ? 'rgba(59,130,246,0.15)' : 'transparent',
                  color: phase === 1 ? '#60a5fa' : 'var(--text-muted)',
                  transition: 'all 0.2s',
                }}
              >
                ☁️ Gemini 2.5 Flash-Lite <span style={{ opacity: 0.6, fontSize: '10px' }}>(Cloud API)</span>
              </button>

              {/* Phase 2 — Local Ollama */}
              <button
                onClick={() => setPhase(2)}
                style={{
                  padding: '6px 14px',
                  borderRadius: '8px',
                  fontSize: '12px',
                  fontWeight: 500,
                  cursor: 'pointer',
                  border: `1px solid ${phase === 2 ? 'rgba(16,185,129,0.6)' : 'rgba(255,255,255,0.08)'}`,
                  background: phase === 2 ? 'rgba(16,185,129,0.12)' : 'transparent',
                  color: phase === 2 ? '#34d399' : 'var(--text-muted)',
                  transition: 'all 0.2s',
                }}
              >
                🖥️ Local Ollama <span style={{ opacity: 0.6, fontSize: '10px' }}>(No API key · No rate limits)</span>
              </button>

              {/* Model dropdown — only visible in Phase 2 */}
              {phase === 2 && (
                <select
                  value={localModel}
                  onChange={(e) => setLocalModel(e.target.value)}
                  style={{
                    padding: '5px 10px',
                    borderRadius: '8px',
                    fontSize: '12px',
                    background: 'rgba(0,0,0,0.4)',
                    border: '1px solid rgba(16,185,129,0.4)',
                    color: '#34d399',
                    cursor: 'pointer',
                    outline: 'none',
                  }}
                >
                  {LOCAL_MODELS.map((m) => (
                    <option key={m.value} value={m.value} style={{ background: '#1e293b' }}>
                      {m.label}
                    </option>
                  ))}
                </select>
              )}
            </div>

            {/* Info row under selector */}
            <p style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '8px', lineHeight: 1.5 }}>
              {phase === 1
                ? '☁️ Gemini API · 3 generations plus optional correction'
                : `🖥️ ${localModel} running via Ollama · nomic-embed-text for evidence ranking · unlimited usage`}
            </p>
          </div>
          )}
        </div>
      )}

      {/* Animated pipeline tracker */}
      {appState === 'running' && (
        <div style={styles.pipelineCard}>
          {draft && (
            <section aria-live="polite" style={{ padding: '20px 26px 0', lineHeight: 1.55 }}>
              <strong style={{ color: '#fbbf24' }}>Draft · awaiting verification</strong>
              <p>{draft}</p>
              {claimCount !== null && <small>Claims found · {claimCount}</small>}
            </section>
          )}
          <AnimatedPipeline
            activeStage={activeStage}
            completedStages={completedStages}
          />
        </div>
      )}

      {/* Final result */}
      {appState === 'done' && result && (
        <div style={{ width: '100%', maxWidth: '800px' }} className="glass-card">
          <ResultView result={result} onReset={handleReset} />
        </div>
      )}

      {/* Error state */}
      {appState === 'error' && (
        <div style={styles.errorBox}>
          <strong>Verification Error:</strong> {error}
          <br /><br />
          <button
            style={{ ...styles.submitBtn, fontSize: '13px', padding: '8px 16px' }}
            onClick={handleReset}
          >
            Try Again
          </button>
        </div>
      )}

      {/* History Modal */}
      {showHistory && (
        <div style={styles.modalOverlay} onClick={() => setShowHistory(false)}>
          <div style={styles.modalCard} onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '16px' }}>
              <h3 style={{ fontSize: '16px', fontWeight: 600 }}>Runtime Query History</h3>
              <button
                style={{ background: 'none', border: 'none', color: '#94a3b8', cursor: 'pointer' }}
                onClick={() => setShowHistory(false)}
              >
                ✕ Close
              </button>
            </div>
            {historyItems.length === 0 ? (
              <p style={{ fontSize: '13px', color: '#64748b' }}>No past queries logged yet.</p>
            ) : (
              historyItems.map((item) => (
                <div key={item.id} style={styles.historyRow}>
                  <div>
                    <div style={{ fontSize: '13px', color: '#f1f5f9' }}>{item.question}</div>
                    <div style={{ fontSize: '11px', color: '#64748b', marginTop: '4px' }}>
                      {item.created_at} • {item.claim_count} claims analyzed
                    </div>
                  </div>
                  <span
                    style={{
                      fontSize: '11px',
                      padding: '3px 8px',
                      borderRadius: '12px',
                      fontWeight: 600,
                      background:
                        item.overall_risk === 'HIGH'
                          ? 'rgba(239, 68, 68, 0.2)'
                          : item.overall_risk === 'UNVERIFIED'
                          ? 'rgba(245, 158, 11, 0.2)'
                          : 'rgba(16, 185, 129, 0.2)',
                      color:
                        item.overall_risk === 'HIGH'
                          ? '#f87171'
                          : item.overall_risk === 'UNVERIFIED'
                          ? '#fbbf24'
                          : '#34d399',
                    }}
                  >
                    {item.overall_risk}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}
