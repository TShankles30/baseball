import { useState, useEffect } from 'react';
import axios from 'axios';
import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer } from 'recharts';

const LEGAL_DISCLAIMER = `⚠️ LEGAL DISCLAIMER

Sports betting laws vary by jurisdiction. As of 2025, Alabama does not have legal, regulated sports betting. The nearest legal option for Alabama residents is Tennessee (online apps including DraftKings, FanDuel, BetMGM operate statewide).

By switching to live mode, you confirm you are physically located in a jurisdiction where sports betting is legal, and that you accept full responsibility for compliance with all applicable laws.

OFFSHORE BOOKS: Risks include withdrawal delays ($2,000–$3,000/week limits), account closure for consistent winners, no regulatory recourse, and complex tax treatment.

This tool is for research and analytical purposes only. Not financial or legal advice.`;

export default function PaperTrading() {
  const [report, setReport] = useState(null);
  const [bets, setBets] = useState([]);
  const [loading, setLoading] = useState(true);
  const [goLiveModal, setGoLiveModal] = useState(false);
  const [goLiveResult, setGoLiveResult] = useState(null);
  const [going, setGoing] = useState(false);

  useEffect(() => {
    Promise.all([
      axios.get('/api/paper/report').catch(() => ({ data: null })),
      axios.get('/api/paper/bets').catch(() => ({ data: { bets: [] } })),
    ]).then(([reportResp, betsResp]) => {
      setReport(reportResp.data);
      setBets(betsResp.data?.bets || []);
      setLoading(false);
    });
  }, []);

  const handleGoLive = () => {
    setGoing(true);
    axios.post('/api/paper/go-live')
      .then(r => { setGoLiveResult(r.data); setGoing(false); setGoLiveModal(false); })
      .catch(e => { setGoLiveResult({ success: false, reason: e.response?.data?.reason || e.message }); setGoing(false); setGoLiveModal(false); });
  };

  const allChecksPassed = report?.checklist && Object.values(report.checklist).every(Boolean);
  const clvData = bets.filter(b => b.clv != null).map((b, i) => ({ bet: i + 1, clv: b.clv }));

  const s = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    section: { background: '#fff', border: '1px solid #e5e7eb', borderRadius: 8, padding: 24, marginBottom: 16 },
    title: { fontSize: 18, fontWeight: 700, marginBottom: 16, color: '#1e293b' },
    statsGrid: { display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12, marginBottom: 20 },
    statCard: { background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 8, padding: '16px 20px', textAlign: 'center' },
    statValue: { fontSize: 28, fontWeight: 800, color: '#6366f1' },
    statLabel: { fontSize: 12, color: '#6b7280', marginTop: 4 },
    checkRow: { display: 'flex', alignItems: 'center', gap: 10, padding: '8px 0', borderBottom: '1px solid #f3f4f6', fontSize: 14 },
    checkIcon: (pass) => ({ fontSize: 18, color: pass ? '#10b981' : '#ef4444' }),
    goLiveBtn: (enabled) => ({
      background: enabled ? '#10b981' : '#d1d5db', color: '#fff',
      border: 'none', padding: '12px 28px', borderRadius: 8, cursor: enabled ? 'pointer' : 'not-allowed',
      fontSize: 16, fontWeight: 700, marginTop: 16,
    }),
    modalOverlay: { position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.5)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' },
    modal: { background: '#fff', borderRadius: 12, padding: 32, maxWidth: 560, width: '90%', maxHeight: '80vh', overflow: 'auto' },
    resultBanner: (ok) => ({ background: ok ? '#d1fae5' : '#fee2e2', color: ok ? '#065f46' : '#991b1b', padding: '12px 16px', borderRadius: 8, marginBottom: 16, fontSize: 14 }),
    tableWrap: { overflowX: 'auto' },
    table: { width: '100%', borderCollapse: 'collapse', fontSize: 13 },
    th: { background: '#f8fafc', padding: '8px 10px', textAlign: 'left', fontSize: 12, color: '#374151', borderBottom: '2px solid #e5e7eb' },
    td: { padding: '8px 10px', borderBottom: '1px solid #f3f4f6' },
  };

  if (loading) return <div style={s.container}>Loading paper trading data...</div>;

  const settledBets = bets.filter(b => ['WIN', 'LOSS', 'PUSH'].includes(b.result));
  const wins = settledBets.filter(b => b.result === 'WIN').length;
  const winRate = settledBets.length > 0 ? (wins / settledBets.length * 100).toFixed(1) : '—';
  const avgClv = bets.filter(b => b.clv != null).length > 0
    ? (bets.filter(b => b.clv != null).reduce((s, b) => s + b.clv, 0) / bets.filter(b => b.clv != null).length * 100).toFixed(2)
    : '—';
  const weeksElapsed = report?.weeks_paper_trading?.toFixed(1) || '—';

  const checklist = report?.checklist || {};

  return (
    <div style={s.container}>
      <h2 style={{ marginBottom: 4 }}>Paper Trading</h2>
      <p style={{ color: '#6b7280', fontSize: 14, marginBottom: 20 }}>
        Minimum 4 weeks of paper trading required before going live. Review CLV and readiness below.
      </p>

      {goLiveResult && (
        <div style={s.resultBanner(goLiveResult.success)}>
          {goLiveResult.success
            ? '✓ All checks passed. Update PAPER_TRADING_MODE=False in config.py to activate live mode.'
            : `✗ Cannot go live: ${goLiveResult.reason}. Failed checks: ${goLiveResult.failed_checks?.join(', ')}`}
        </div>
      )}

      {/* Stats */}
      <div style={s.statsGrid}>
        <div style={s.statCard}>
          <div style={s.statValue}>{weeksElapsed}</div>
          <div style={s.statLabel}>Weeks Elapsed</div>
        </div>
        <div style={s.statCard}>
          <div style={s.statValue}>{bets.length}</div>
          <div style={s.statLabel}>Bets Logged</div>
        </div>
        <div style={s.statCard}>
          <div style={{ ...s.statValue, color: Number(avgClv) > 0 ? '#10b981' : '#ef4444' }}>{avgClv}%</div>
          <div style={s.statLabel}>Avg CLV</div>
        </div>
      </div>

      {/* Readiness checklist */}
      <div style={s.section}>
        <div style={s.title}>Readiness Checklist</div>
        {Object.entries(checklist).map(([key, pass]) => (
          <div key={key} style={s.checkRow}>
            <span style={s.checkIcon(pass)}>{pass ? '✓' : '✗'}</span>
            <span style={{ color: pass ? '#374151' : '#ef4444' }}>{key.replace(/_/g, ' ')}</span>
          </div>
        ))}
        {Object.keys(checklist).length === 0 && <div style={{ color: '#9ca3af', fontSize: 13 }}>No data yet. Log paper bets to see checklist.</div>}
        <button style={s.goLiveBtn(allChecksPassed)} disabled={!allChecksPassed}
          onClick={() => allChecksPassed && setGoLiveModal(true)}>
          {allChecksPassed ? 'Go Live →' : 'Complete all checks to go live'}
        </button>
      </div>

      {/* CLV chart */}
      {clvData.length > 5 && (
        <div style={s.section}>
          <div style={s.title}>Rolling CLV (Paper Period)</div>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={clvData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="bet" label={{ value: 'Bet #', position: 'insideBottom', offset: -5 }} />
              <YAxis tickFormatter={v => `${(v*100).toFixed(1)}%`} />
              <Tooltip formatter={v => `${(v*100).toFixed(2)}%`} />
              <Line type="monotone" dataKey="clv" stroke="#6366f1" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Bet history */}
      <div style={s.section}>
        <div style={s.title}>Paper Bet History</div>
        {bets.length === 0
          ? <div style={{ color: '#9ca3af', fontSize: 13 }}>No paper bets logged yet.</div>
          : (
            <div style={s.tableWrap}>
              <table style={s.table}>
                <thead>
                  <tr>
                    {['Date', 'Game', 'Type', 'Odds', 'Units', 'Result', 'CLV'].map(h => (
                      <th key={h} style={s.th}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {bets.slice(0, 50).map((b, i) => (
                    <tr key={i}>
                      <td style={s.td}>{b.bet_date?.split('T')[0]}</td>
                      <td style={s.td}>{b.away_team} @ {b.home_team}</td>
                      <td style={s.td}>{b.bet_type}</td>
                      <td style={s.td}>{b.odds > 0 ? `+${b.odds}` : b.odds}</td>
                      <td style={s.td}>{b.units}</td>
                      <td style={s.td} style={{ color: b.result === 'WIN' ? '#10b981' : b.result === 'LOSS' ? '#ef4444' : '#9ca3af' }}>{b.result || 'pending'}</td>
                      <td style={s.td}>{b.clv != null ? `${(b.clv * 100).toFixed(2)}%` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
      </div>

      {/* Go live modal */}
      {goLiveModal && (
        <div style={s.modalOverlay} onClick={() => setGoLiveModal(false)}>
          <div style={s.modal} onClick={e => e.stopPropagation()}>
            <h3 style={{ marginBottom: 12 }}>Confirm: Switch to Live Mode</h3>
            <pre style={{ whiteSpace: 'pre-wrap', background: '#fef9c3', padding: 16, borderRadius: 8, fontSize: 12, color: '#713f12', marginBottom: 20, lineHeight: 1.5 }}>
              {LEGAL_DISCLAIMER}
            </pre>
            <div style={{ display: 'flex', gap: 12 }}>
              <button style={{ ...s.goLiveBtn(true), flex: 1 }} onClick={handleGoLive} disabled={going}>
                {going ? 'Processing...' : 'I Understand — Confirm Go Live'}
              </button>
              <button style={{ flex: 1, padding: '12px 28px', borderRadius: 8, border: '1px solid #d1d5db', cursor: 'pointer', fontSize: 16 }}
                onClick={() => setGoLiveModal(false)}>Cancel</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
