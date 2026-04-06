import React, { useState } from 'react';
import { LayoutDashboard, Calendar, BookOpen, Brain } from 'lucide-react';
import Dashboard     from './pages/Dashboard';
import Games         from './pages/Games';
import BetTracker    from './pages/BetTracker';
import ModelInsights from './pages/ModelInsights';
import './index.css';

const TABS = [
  { key: 'dashboard', label: 'Dashboard',     Icon: LayoutDashboard, Component: Dashboard     },
  { key: 'games',     label: 'Games',          Icon: Calendar,        Component: Games         },
  { key: 'tracker',   label: 'Bet Tracker',    Icon: BookOpen,        Component: BetTracker    },
  { key: 'insights',  label: 'Model Insights', Icon: Brain,           Component: ModelInsights },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const ActiveComponent = TABS.find(t => t.key === activeTab)?.Component ?? Dashboard;

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <span className="brand-icon">⚾</span>
          <span className="brand-text">MLB Edge</span>
        </div>
        <nav className="sidebar-nav">
          {TABS.map(({ key, label, Icon }) => (
            <button
              key={key}
              className={`nav-item ${activeTab === key ? 'nav-active' : ''}`}
              onClick={() => setActiveTab(key)}
            >
              <Icon size={18} />
              <span>{label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="sidebar-version">MLB Betting Model v1.0</span>
          <span className="sidebar-disclaimer">For educational use only</span>
        </div>
      </aside>

      <main className="main-content">
        <ActiveComponent />
      </main>
    </div>
  );
}
