// ClaimCard.jsx
// Detailed breakdown card for an individual atomic claim
// Displays: Claim Text, Risk Badge, Self-Consistency, NLI Probabilities, and Evidence Sources
import { useState } from 'react';

const styles = {
  card: (riskLabel) => {
    const isHigh = riskLabel === 'HIGH';
    const isUnverified = riskLabel === 'UNVERIFIED';
    return {
      padding: '18px 20px',
      borderRadius: '14px',
      marginBottom: '12px',
      background: isHigh
        ? 'rgba(239, 68, 68, 0.04)'
        : isUnverified
        ? 'rgba(245, 158, 11, 0.04)'
        : 'rgba(16, 185, 129, 0.04)',
      border: `1px solid ${
        isHigh
          ? 'rgba(239, 68, 68, 0.2)'
          : isUnverified
          ? 'rgba(245, 158, 11, 0.25)'
          : 'rgba(16, 185, 129, 0.2)'
      }`,
      transition: 'all 0.25s ease',
    };
  },
  header: {
    display: 'flex',
    alignItems: 'flex-start',
    justifyContent: 'space-between',
    gap: '12px',
    cursor: 'pointer',
  },
  claimId: {
    fontSize: '11px',
    fontWeight: 700,
    textTransform: 'uppercase',
    letterSpacing: '1px',
    color: 'var(--text-muted)',
    marginBottom: '4px',
  },
  claimText: {
    fontSize: '15px',
    fontWeight: 500,
    color: 'var(--text-primary)',
    lineHeight: 1.5,
  },
  badge: (riskLabel) => {
    const isHigh = riskLabel === 'HIGH';
    const isUnverified = riskLabel === 'UNVERIFIED';
    return {
      padding: '4px 10px',
      borderRadius: '20px',
      fontSize: '11px',
      fontWeight: 700,
      textTransform: 'uppercase',
      letterSpacing: '0.8px',
      whiteSpace: 'nowrap',
      background: isHigh
        ? 'rgba(239, 68, 68, 0.15)'
        : isUnverified
        ? 'rgba(245, 158, 11, 0.15)'
        : 'rgba(16, 185, 129, 0.15)',
      color: isHigh ? '#f87171' : isUnverified ? '#fbbf24' : '#34d399',
      border: `1px solid ${
        isHigh
          ? 'rgba(239, 68, 68, 0.3)'
          : isUnverified
          ? 'rgba(245, 158, 11, 0.3)'
          : 'rgba(16, 185, 129, 0.3)'
      }`,
    };
  },
  toggleBtn: {
    background: 'none',
    border: 'none',
    color: 'var(--text-secondary)',
    fontSize: '12px',
    cursor: 'pointer',
    padding: '4px 8px',
    borderRadius: '6px',
    marginTop: '6px',
  },
  detailsContainer: {
    marginTop: '16px',
    paddingTop: '16px',
    borderTop: '1px solid rgba(255, 255, 255, 0.06)',
    animation: 'fadeInUp 0.3s ease forwards',
  },
  metricGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
    gap: '10px',
    marginBottom: '16px',
  },
  metricBox: {
    padding: '10px 12px',
    background: 'rgba(255, 255, 255, 0.02)',
    border: '1px solid rgba(255, 255, 255, 0.05)',
    borderRadius: '8px',
  },
  metricLabel: {
    fontSize: '10px',
    textTransform: 'uppercase',
    letterSpacing: '1px',
    color: 'var(--text-muted)',
    marginBottom: '4px',
  },
  metricVal: {
    fontSize: '14px',
    fontWeight: 600,
    color: 'var(--text-primary)',
  },
  evidenceSection: {
    marginTop: '12px',
  },
  evidenceTitle: {
    fontSize: '11px',
    textTransform: 'uppercase',
    letterSpacing: '1px',
    color: 'var(--text-muted)',
    marginBottom: '8px',
  },
  evidenceItem: {
    padding: '10px 14px',
    borderRadius: '8px',
    background: 'rgba(0, 0, 0, 0.25)',
    border: '1px solid rgba(255, 255, 255, 0.06)',
    marginBottom: '8px',
    fontSize: '13px',
    lineHeight: 1.5,
    color: 'var(--text-secondary)',
  },
  sourceLink: {
    display: 'inline-block',
    marginTop: '6px',
    fontSize: '11px',
    color: '#60a5fa',
    textDecoration: 'none',
    wordBreak: 'break-all',
  },
};

export default function ClaimCard({ claim }) {
  const [expanded, setExpanded] = useState(false);
  const riskLabel = claim.risk_label || 'LOW';
  const isHighRisk = riskLabel === 'HIGH';
  const isUnverified = riskLabel === 'UNVERIFIED';

  const badgeText = isHighRisk
    ? '⚠️ High Risk'
    : isUnverified
    ? '🔍 Unverified'
    : '✓ Verified';

  const consistencyScore = claim.consistency?.consistency_score ?? 0;
  const topEvidence = claim.evidence?.[0];
  const maxEntailment = topEvidence?.entailment_prob ?? 0;
  const maxContradiction = topEvidence?.contradiction_prob ?? 0;
  const modelDisplay =
    claim.model_used === 'evidence_gated'
      ? 'Evidence-Gated'
      : claim.model_used === 'heuristic'
      ? 'Heuristic'
      : 'XGBoost';
  const ci = Array.isArray(claim.confidence_interval) && claim.confidence_interval.length === 2
    ? `${(claim.confidence_interval[0] * 100).toFixed(0)}–${(claim.confidence_interval[1] * 100).toFixed(0)}%`
    : null;

  return (
    <div style={styles.card(riskLabel)}>
      <div style={styles.header} onClick={() => setExpanded(!expanded)}>
        <div style={{ flex: 1 }}>
          <div style={styles.claimId}>{claim.claim_id}</div>
          <div style={styles.claimText}>{claim.claim_text}</div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '6px' }}>
          <span style={styles.badge(riskLabel)}>
            {badgeText} ({(claim.risk_score * 100).toFixed(0)}%)
          </span>
          <button style={styles.toggleBtn}>
            {expanded ? '▲ Hide Signals' : '▼ View Signals'}
          </button>
        </div>
      </div>

      {expanded && (
        <div style={styles.detailsContainer}>
          {claim.explanation && (
            <div style={{ marginBottom: '14px', fontSize: '13px', color: isHighRisk ? '#f87171' : isUnverified ? '#fbbf24' : '#34d399', background: 'rgba(255,255,255,0.02)', padding: '8px 12px', borderRadius: '8px', border: '1px solid rgba(255,255,255,0.05)' }}>
              ℹ️ {claim.explanation}
            </div>
          )}
          <div style={styles.metricGrid}>
            <div style={styles.metricBox}>
              <div style={styles.metricLabel}>Self-Consistency</div>
              <div style={styles.metricVal}>{(consistencyScore * 100).toFixed(1)}%</div>
            </div>
            <div style={styles.metricBox}>
              <div style={styles.metricLabel}>NLI Entailment</div>
              <div style={{ ...styles.metricVal, color: '#34d399' }}>
                {(maxEntailment * 100).toFixed(1)}%
              </div>
            </div>
            <div style={styles.metricBox}>
              <div style={styles.metricLabel}>NLI Contradiction</div>
              <div style={{ ...styles.metricVal, color: '#f87171' }}>
                {(maxContradiction * 100).toFixed(1)}%
              </div>
            </div>
            <div style={styles.metricBox}>
              <div style={styles.metricLabel}>Decision Engine</div>
              <div style={styles.metricVal}>{modelDisplay}</div>
            </div>
            {ci && (
              <div style={styles.metricBox}>
                <div style={styles.metricLabel}>Risk CI Band</div>
                <div style={styles.metricVal}>{ci}</div>
              </div>
            )}
          </div>

          {claim.evidence && claim.evidence.length > 0 && (
            <div style={styles.evidenceSection}>
              <div style={styles.evidenceTitle}>Retrieved Authoritative Evidence:</div>
              {claim.evidence.slice(0, 2).map((ev, idx) => (
                <div key={idx} style={styles.evidenceItem}>
                  <div>"{ev.passage}"</div>
                  {ev.source_url && (
                    <a
                      href={ev.source_url}
                      target="_blank"
                      rel="noreferrer"
                      style={styles.sourceLink}
                    >
                      🔗 {ev.source_url}
                    </a>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

