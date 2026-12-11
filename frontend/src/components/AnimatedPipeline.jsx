// AnimatedPipeline.jsx
// Displays live animated step-by-step pipeline execution tracker
// driven by SSE stage events from the FastAPI backend

const STAGES = [
  { id: 'llm_generation',   icon: '✍️',  label: 'Generating LLM Response' },
  { id: 'claim_extraction', icon: '📑',  label: 'Extracting Atomic Claims' },
  { id: 'self_consistency', icon: '🔄',  label: 'Self-Consistency Sampling' },
  { id: 'web_retrieval',    icon: '🌐',  label: 'Web Retrieval (Verified Sources)' },
  { id: 'nli_verification', icon: '⚖️',  label: 'NLI Evidence Verification' },
  { id: 'xgboost_scoring',   icon: '📊',  label: 'XGBoost Risk Scoring' },
  { id: 'mitigation',        icon: '🛠️',  label: 'Evidence-Grounded Correction' },
  { id: 'post_verification', icon: '🛡️',  label: 'Post-Correction Verification' },
];

const styles = {
  wrapper: {
    padding: '32px',
    maxWidth: '640px',
    margin: '0 auto',
  },
  title: {
    fontSize: '14px',
    color: 'var(--text-secondary)',
    textTransform: 'uppercase',
    letterSpacing: '1.5px',
    marginBottom: '28px',
    textAlign: 'center',
  },
  stageRow: (status) => ({
    display: 'flex',
    alignItems: 'center',
    gap: '16px',
    padding: '14px 20px',
    borderRadius: '12px',
    marginBottom: '8px',
    background: status === 'active'
      ? 'rgba(59,130,246,0.08)'
      : status === 'done'
      ? 'rgba(16,185,129,0.06)'
      : 'rgba(255,255,255,0.02)',
    border: `1px solid ${
      status === 'active' ? 'rgba(59,130,246,0.3)'
      : status === 'done' ? 'rgba(16,185,129,0.2)'
      : 'rgba(255,255,255,0.05)'}`,
    transition: 'all 0.35s ease',
    opacity: status === 'queued' ? 0.4 : 1,
  }),
  icon: { fontSize: '20px', width: '28px', textAlign: 'center' },
  label: (status) => ({
    flex: 1,
    fontSize: '14px',
    fontWeight: status === 'active' ? 600 : 400,
    color: status === 'done' ? 'var(--accent-green)'
      : status === 'active' ? 'var(--accent-blue)'
      : 'var(--text-secondary)',
  }),
  spinner: {
    width: '16px',
    height: '16px',
    border: '2px solid rgba(59,130,246,0.3)',
    borderTopColor: 'var(--accent-blue)',
    borderRadius: '50%',
    animation: 'spin 0.8s linear infinite',
  },
  check: { color: 'var(--accent-green)', fontSize: '16px', fontWeight: 700 },
};

export default function AnimatedPipeline({ activeStage, completedStages }) {
  const getStatus = (stageId) => {
    if (completedStages.includes(stageId)) return 'done';
    if (activeStage === stageId) return 'active';
    return 'queued';
  };

  return (
    <div style={styles.wrapper}>
      <p style={styles.title}>🔍 Verifying your question...</p>
      {STAGES.map((stage) => {
        const status = getStatus(stage.id);
        return (
          <div key={stage.id} style={styles.stageRow(status)}>
            <span style={styles.icon}>{stage.icon}</span>
            <span style={styles.label(status)}>{stage.label}</span>
            {status === 'active' && <div style={styles.spinner} />}
            {status === 'done' && <span style={styles.check}>✓</span>}
          </div>
        );
      })}
    </div>
  );
}
