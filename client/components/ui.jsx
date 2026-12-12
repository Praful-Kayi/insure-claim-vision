import React from 'react';

export function Card({ title, hint, actions, children, bodyClass = 'card-body', className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <h2>{title}</h2>
          <div className="row" style={{ gap: 8 }}>
            {hint && <span className="hint">{hint}</span>}
            {actions}
          </div>
        </header>
      )}
      <div className={bodyClass}>{children}</div>
    </section>
  );
}

export function Stat({ label, value, sub, tone }) {
  return (
    <div className="card stat">
      <div className="label">{label}</div>
      <div className="value" style={tone ? { color: `var(--${tone})` } : undefined}>
        {value}
      </div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

export function Badge({ tone = 'neutral', children }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

export function Alert({ tone = 'info', children }) {
  return (
    <div className={`alert ${tone}`} role={tone === 'error' ? 'alert' : undefined}>
      <span>{children}</span>
    </div>
  );
}

export function Spinner({ label }) {
  return (
    <span className="row" style={{ gap: 8, color: 'var(--muted)', fontSize: 13 }}>
      <span className="spinner" aria-hidden="true" />
      {label || 'Working…'}
    </span>
  );
}

export function EmptyState({ title, children }) {
  return (
    <div className="overlay-empty">
      <div>
        <div style={{ color: 'var(--text)', fontWeight: 600, marginBottom: 6 }}>{title}</div>
        <div>{children}</div>
      </div>
    </div>
  );
}

/** Diverging bar chart for signed SHAP-style contributions (log-odds). */
export function ContributionBars({ items, max }) {
  const limit = max || Math.max(0.001, ...items.map((i) => Math.abs(i.contribution)));
  return (
    <div className="bars">
      {items.map((item) => {
        const ratio = Math.min(1, Math.abs(item.contribution) / limit) * 50;
        const positive = item.contribution >= 0;
        return (
          <div className="bar-row" key={item.key}>
            <div>
              <div className="row between" style={{ gap: 8 }}>
                <span style={{ fontSize: 12.5 }}>{item.label}</span>
                <span className="faint mono" style={{ fontSize: 10.5 }}>
                  {item.display}
                </span>
              </div>
              <div className="bar-track" style={{ marginTop: 4 }}>
                <div className="bar-mid" />
                <div
                  className={`bar-fill ${positive ? 'pos' : 'neg'}`}
                  style={{
                    position: 'absolute',
                    left: positive ? '50%' : `${50 - ratio}%`,
                    width: `${ratio}%`,
                  }}
                />
              </div>
            </div>
            <div className="bar-val" style={{ color: positive ? 'var(--bad)' : 'var(--ok)' }}>
              {positive ? '+' : ''}
              {item.contribution.toFixed(3)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function RiskMeter({ score }) {
  return (
    <div className="risk-meter">
      <div className="risk-track">
        <div className="risk-pin" style={{ left: `calc(${Math.min(100, Math.max(0, score * 100))}% - 2px)` }} />
      </div>
      <div className="row between small faint">
        <span>0% low risk</span>
        <span>50% review</span>
        <span>100% refer to SIU</span>
      </div>
    </div>
  );
}
