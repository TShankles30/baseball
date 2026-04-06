import React from 'react';

export default function StatCard({ label, value, sub, positive, negative, icon: Icon }) {
  const colorClass = positive ? 'stat-positive' : negative ? 'stat-negative' : '';

  return (
    <div className="stat-card">
      <div className="stat-card-top">
        <span className="stat-label">{label}</span>
        {Icon && <Icon size={18} className="stat-icon" />}
      </div>
      <div className={`stat-value ${colorClass}`}>{value ?? '--'}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}
