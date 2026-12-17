// ResultView.jsx
// Focused final result presentation:
//  - Question asked
//  - Verdict Badges & Overall Risk
//  - Original vs. Corrected (if HIGH RISK) or Verified Response (if LOW RISK)
//  - Claim-Level Signal Breakdown (ClaimCard)
import ClaimCard from './ClaimCard';

const styles = {
  container: {
    maxWidth: '760px',
    margin: '0 auto',
    padding: '32px',
    animation: 'fadeInUp 0.5s ease forwards',
  },
  questionBox: {
    marginBottom: '28px',
    padding: '16px 20px',
    background: 'rgba(255,255,255,0.03)',
    border: '1px solid rgba(255,255,255,0.07)',
    borderRadius: '12px',
  },
  questionLabel: {
    fontSize: '11px',
    textTransform: 'uppercase',
    letterSpacing: '1.5px',
    color: 'var(--text-muted)',
    marginBottom: '8px',
  },
  questionText: {
    fontSize: '16px',
    fontWeight: 500,
    color: 'var(--text-primary)',
    lineHeight: 1.5,
  },
  verdictRow: {
    display: 'flex',
    alignItems: 'center',
    gap: '12px',
    marginBottom: '16px',
    flexWrap: 'wrap',
  },
  sectionLabel: {
    fontSize: '11px',
    textTransform: 'uppercase',
    letterSpacing: '1.5px',
    color: 'var(--text-muted)',
    marginBottom: '10px',
    marginTop: '24px',
  },
  responseBox: (variant) => ({
    padding: '18px 20px',
    borderRadius: '12px',
    marginBottom: '12px',
    background: variant === 'original'
      ? 'rgba(239,68,68,0.06)'
      : variant === 'corrected'
      ? 'rgba(16,185,129,0.07)'
      : variant === 'unverified'
      ? 'rgba(245,158,11,0.06)'
      : 'rgba(59,130,246,0.06)',
    border: `1px solid ${
      variant === 'original' ? 'rgba(239,68,68,0.2)'
      : variant === 'corrected' ? 'rgba(16,185,129,0.2)'
      : variant === 'unverified' ? 'rgba(245,158,11,0.25)'
      : 'rgba(59,130,246,0.15)'}`,
  }),
  responseLabel: (variant) => ({
    fontSize: '11px',
    textTransform: 'uppercase',
    letterSpacing: '1.2px',
    fontWeight: 600,
    marginBottom: '8px',
    color: variant === 'original' ? '#f87171'
      : variant === 'corrected' ? '#34d399'
      : variant === 'unverified' ? '#fbbf24'
      : '#60a5fa',
  }),
  responseText: {
    fontSize: '15px',
    lineHeight: 1.7,
    color: 'var(--text-primary)',
  },
  statusLine: {
    fontSize: '13px',
    color: 'var(--text-secondary)',
    marginBottom: '16px',
  },
  divider: {
    height: '1px',
    background: 'var(--glass-border)',
    margin: '24px 0',
  },
  claimsContainer: {
    marginTop: '20px',
  },
  resetBtn: {
    marginTop: '28px',
    padding: '10px 24px',
    background: 'rgba(59,130,246,0.15)',
    border: '1px solid rgba(59,130,246,0.3)',
    borderRadius: '8px',
    color: '#60a5fa',
    fontSize: '14px',
    fontWeight: 500,
    cursor: 'pointer',
    transition: 'all 0.2s ease',
  },
};

export default function ResultView({ result, onReset }) {
  const {
    question,
    original_answer,
    overall_risk_label,
    corrected_answer,
    post_verification,
    supporting_evidence,
    claim_results,
  } = result;
  const isHigh = overall_risk_label === 'HIGH';
  const isUnverified = overall_risk_label === 'UNVERIFIED';

  return (
    <div style={styles.container}>
      {/* Question */}
      <div style={styles.questionBox}>
        <p style={styles.questionLabel}>Question Asked</p>
        <p style={styles.questionText}>{question}</p>
      </div>

      {/* Risk Verdict Badge */}
      <div style={styles.verdictRow}>
        {isHigh ? (
          <span className="badge-high">🔴 HIGH RISK — HALLUCINATION DETECTED</span>
        ) : isUnverified ? (
          <span className="badge-unverified">🟡 UNVERIFIED — INSUFFICIENT EVIDENCE</span>
        ) : (
          <span className="badge-low">🟢 LOW RISK — VERIFIED</span>
        )}
      </div>

      <p style={styles.statusLine}>
        {isHigh
          ? '⚠️ The response contains statements contradicted or unsupported by verified authoritative evidence.'
          : isUnverified
          ? '🔍 One or more claims lack sufficient support or have conflicting signals.'
          : '✅ The response is corroborated by authoritative sources and internal consistency.'}
      </p>

      {result.metrics && (
        <p style={styles.statusLine}>
          {(result.metrics.total_ms / 1000).toFixed(1)} s · {result.metrics.llm_attempts} LLM attempts · {result.metrics.unique_urls} unique URLs
        </p>
      )}
      <div style={styles.divider} />

      {/* HIGH RISK: Show original (contradicted) + corrected */}
      {isHigh && (
        <>
          <p style={styles.sectionLabel}>Original Response (Preserved)</p>
          <div style={styles.responseBox('original')}>
            <p style={styles.responseLabel('original')}>⚠️ Flagged Content</p>
            <p style={styles.responseText}>{original_answer}</p>
          </div>

          {corrected_answer && (
            <>
              <p style={styles.sectionLabel}>Correction</p>
              <div style={styles.responseBox('corrected')}>
                <p style={styles.responseLabel('corrected')}>{post_verification?.verified ? '✓ Verified correction' : 'Proposed correction · verification incomplete'}</p>
                <p style={styles.responseText}>{corrected_answer}</p>
                {post_verification && post_verification.status !== 'not_required' && (
                  <div
                    style={{
                      marginTop: '12px',
                      paddingTop: '10px',
                      borderTop: '1px solid rgba(255,255,255,0.08)',
                      fontSize: '12px',
                      color:
                        post_verification.status === 'contradicted'
                          ? '#f87171'
                          : post_verification.verified
                          ? '#34d399'
                          : '#fbbf24',
                    }}
                  >
                    <strong>
                      {post_verification.status === 'verified'
                        ? '🛡️ Post-Verification Passed:'
                        : post_verification.status === 'partially_verified'
                        ? '🛡️ Post-Verification (No Contradictions):'
                        : post_verification.status === 'contradicted'
                        ? '⚠️ Post-Verification Flagged:'
                        : '🔍 Post-Verification:'}
                    </strong>{' '}
                    {post_verification.summary}
                  </div>
                )}
              </div>
            </>
          )}
        </>
      )}

      {/* UNVERIFIED: Show original response with explanatory notice */}
      {isUnverified && (
        <>
          <p style={styles.sectionLabel}>Original Response</p>
          <div style={styles.responseBox('unverified')}>
            <p style={styles.responseLabel('unverified')}>🔍 Unverified Output</p>
            <p style={styles.responseText}>{original_answer}</p>
          </div>
          <p style={{ fontSize: '13px', color: '#fbbf24', marginTop: '8px' }}>
            ℹ️ Notice: No whitelisted authoritative evidence (Wikipedia, Britannica, .edu, .gov) was found for one or more claims in this answer. It is retained unedited rather than erroneously assumed to be a hallucination.
          </p>
        </>
      )}

      {/* LOW RISK: Show supported response */}
      {!isHigh && !isUnverified && (
        <>
          <p style={styles.sectionLabel}>Verified Response</p>
          <div style={styles.responseBox('supported')}>
            <p style={styles.responseLabel('supported')}>✓ Supported by Evidence</p>
            <p style={styles.responseText}>{original_answer}</p>
          </div>

          {supporting_evidence && supporting_evidence.length > 0 && (
            <>
              <p style={styles.sectionLabel}>Authoritative Sources</p>
              {supporting_evidence.map((ev, i) => (
                <div key={i} style={{ marginBottom: '8px', fontSize: '13px', color: 'var(--text-secondary)' }}>
                  <a
                    href={ev.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    style={{ color: '#60a5fa', textDecoration: 'none' }}
                  >
                    🔗 {ev.source_url}
                  </a>
                </div>
              ))}
            </>
          )}
        </>
      )}

      {/* Claim-Level Breakdown */}
      {claim_results && claim_results.length > 0 && (
        <div style={styles.claimsContainer}>
          <div style={styles.divider} />
          <p style={styles.sectionLabel}>Claim-Level Dual-Signal Verification</p>
          {claim_results.map((claim) => (
            <ClaimCard key={claim.claim_id} claim={claim} />
          ))}
        </div>
      )}

      <br />
      <button style={styles.resetBtn} onClick={onReset}>
        ← Ask Another Question
      </button>
    </div>
  );
}
