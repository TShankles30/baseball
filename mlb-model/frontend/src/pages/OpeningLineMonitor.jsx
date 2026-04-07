import { useState, useEffect } from 'react';
import axios from 'axios';
import OpeningLineAlert from '../components/OpeningLineAlert';
import BetModal from '../components/BetModal';

export default function OpeningLineMonitor() {
  const [alerts, setAlerts] = useState([]);
  const [history, setHistory] = useState(null);
  const [betModal, setBetModal] = useState(null);
  const [lastRefresh, setLastRefresh] = useState(null);

  const fetchAlerts = () => {
    axios.get('/api/alerts/opening-lines')
      .then(r => { setAlerts(r.data.alerts || []); setLastRefresh(new Date()); })
      .catch(() => {});
  };

  useEffect(() => {
    fetchAlerts();
    const interval = setInterval(fetchAlerts, 30000);  // poll every 30s
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    axios.get('/api/bankroll/projection').then(r => setHistory(r.data)).catch(() => {});
  }, []);

  const s = {
    container: { maxWidth: 900, margin: '0 auto', padding: '20px 16px' },
    header: { display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 },
    title: { fontSize: 22, fontWeight: 700, color: '#1e293b' },
    refreshBadge: { fontSize: 12, color: '#6b7280' },
    alertList: { display: 'flex', flexDirection: 'column', gap: 12 },
    emptyState: {
      display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
      minHeight: 300, color: '#9ca3af', gap: 12,
    },
    pulsingDot: {
      width: 16, height: 16, borderRadius: '50%', background: '#10b981',
      animation: 'pulse 2s infinite',
    },
    historyCard: { background: '#fff', border: '1px solid #e5e7eb', borderRadius: 8, padding: 20, marginTop: 24 },
    historyTitle: { fontSize: 16, fontWeight: 700, marginBottom: 12, color: '#374151' },
    statRow: { display: 'flex', gap: 24, flexWrap: 'wrap' },
    stat: { textAlign: 'center' },
    statValue: { fontSize: 22, fontWeight: 800, color: '#6366f1' },
    statLabel: { fontSize: 12, color: '#6b7280' },
  };

  // Sort by urgency (high first) then by edge (highest first)
  const sortedAlerts = [...alerts].sort((a, b) => {
    if (a.urgency === 'high' && b.urgency !== 'high') return -1;
    if (b.urgency === 'high' && a.urgency !== 'high') return 1;
    return Math.abs(b.juice_adjusted_edge || 0) - Math.abs(a.juice_adjusted_edge || 0);
  });

  return (
    <div style={s.container}>
      <style>{`@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }`}</style>
      <div style={s.header}>
        <div>
          <div style={s.title}>Opening Line Monitor</div>
          <div style={{ fontSize: 13, color: '#6b7280', marginTop: 4 }}>
            Alerts fire when fresh lines open with model edge. Highest-CLV window.
          </div>
        </div>
        <div style={s.refreshBadge}>
          Auto-refreshes every 30s
          {lastRefresh && <div>Last: {lastRefresh.toLocaleTimeString()}</div>}
        </div>
      </div>

      {sortedAlerts.length === 0 ? (
        <div style={s.emptyState}>
          <div style={s.pulsingDot} />
          <div style={{ fontSize: 16, fontWeight: 600 }}>Monitoring for new lines...</div>
          <div style={{ fontSize: 13, textAlign: 'center', maxWidth: 400 }}>
            Alerts will appear here when a line opens with model edge &gt; 3%.
            Sharp books (Pinnacle/Circa) typically open 48-72h before game.
            Recreational books (DraftKings/FanDuel/BetMGM) open 24h before.
          </div>
        </div>
      ) : (
        <div style={s.alertList}>
          {sortedAlerts.map((alert, i) => (
            <OpeningLineAlert key={i} alert={alert} onBet={prefill => setBetModal(prefill)} />
          ))}
        </div>
      )}

      {/* Historical performance */}
      <div style={s.historyCard}>
        <div style={s.historyTitle}>Opening Line Performance</div>
        <p style={{ fontSize: 13, color: '#6b7280', marginBottom: 16 }}>
          Bets placed within 30 minutes of line opening historically show higher CLV than
          bets placed later — sharp money hasn't fully corrected the line yet.
        </p>
        <div style={s.statRow}>
          <div style={s.stat}>
            <div style={s.statValue}>~30 bps</div>
            <div style={s.statLabel}>Typical opening window CLV advantage</div>
          </div>
          <div style={s.stat}>
            <div style={s.statValue}>72h</div>
            <div style={s.statLabel}>Earliest lines (Pinnacle)</div>
          </div>
          <div style={s.stat}>
            <div style={s.statValue}>24h</div>
            <div style={s.statLabel}>Recreational book lines open</div>
          </div>
        </div>
        <div style={{ fontSize: 12, color: '#9ca3af', marginTop: 16 }}>
          Note: After 50+ opening-line bets are logged, this section will show your actual historical advantage.
        </div>
      </div>

      {betModal && <BetModal isOpen={true} onClose={() => setBetModal(null)} prefill={betModal} />}
    </div>
  );
}
