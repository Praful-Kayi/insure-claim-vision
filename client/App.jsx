import React, { useCallback, useEffect, useState } from 'react';
import { api } from './lib/api.js';
import Login from './pages/Login.jsx';
import Queue from './pages/Queue.jsx';
import NewClaim from './pages/NewClaim.jsx';
import ClaimDetail from './pages/ClaimDetail.jsx';
import Insights from './pages/Insights.jsx';
import AuditPage from './pages/AuditPage.jsx';
import Profile from './pages/Profile.jsx';

function useRoute() {
  const [path, setPath] = useState(() => window.location.pathname);
  useEffect(() => {
    const onPop = () => setPath(window.location.pathname);
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);
  const navigate = useCallback((to) => {
    window.history.pushState({}, '', to);
    setPath(to);
    window.scrollTo({ top: 0 });
  }, []);
  return { path, navigate };
}

const NAV = [
  { href: '/', label: 'Claims queue', icon: '▤' },
  { href: '/claims/new', label: 'New claim', icon: '＋' },
  { href: '/insights', label: 'Portfolio insights', icon: '◔' },
  { href: '/audit', label: 'Audit trail', icon: '⛓' },
  { href: '/profile', label: 'My profile', icon: '☰' },
];

export default function App() {
  const { path, navigate } = useRoute();
  const [user, setUser] = useState(null);
  const [boot, setBoot] = useState(true);
  const [queueCount, setQueueCount] = useState(null);
  const [model, setModel] = useState(null);

  useEffect(() => {
    (async () => {
      try {
        const me = await api.me();
        setUser(me.user);
        const [claims, modelInfo] = await Promise.all([api.claims(), api.model()]);
        setQueueCount(claims.claims.filter((c) => c.status === 'awaiting_assessment' || c.status === 'assessed').length);
        setModel(modelInfo);
      } catch {
        setUser(null);
      } finally {
        setBoot(false);
      }
    })();
  }, []);

  const onLogout = async () => {
    await api.logout();
    setUser(null);
    navigate('/');
  };

  if (boot) {
    return (
      <div style={{ display: 'grid', placeItems: 'center', minHeight: '100vh' }}>
        <div className="row" style={{ gap: 10, color: 'var(--muted)' }}>
          <span className="spinner" /> Loading claims console…
        </div>
      </div>
    );
  }

  if (!user) {
    return (
      <Login
        onDone={async (loggedIn) => {
          setUser(loggedIn);
          try {
            const [claims, modelInfo] = await Promise.all([api.claims(), api.model()]);
            setQueueCount(claims.claims.length);
            setModel(modelInfo);
          } catch { /* non-fatal */ }
        }}
      />
    );
  }

  // `/claims/new` is the create form, not a claim id — match the id route only otherwise.
  const detail = path.match(/^\/claims\/([^/]+)$/);
  const claimId = detail && detail[1] !== 'new' ? detail[1] : null;
  const activeHref = claimId ? '/claims' : path;

  let page;
  if (claimId) page = <ClaimDetail id={claimId} navigate={navigate} user={user} />;
  else if (path === '/claims/new') page = <NewClaim navigate={navigate} />;
  else if (path === '/insights') page = <Insights navigate={navigate} />;
  else if (path === '/audit') page = <AuditPage />;
  else if (path === '/profile') page = <Profile user={user} onUserChange={setUser} />;
  else page = <Queue navigate={navigate} />;

  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href="/" onClick={(e) => { e.preventDefault(); navigate('/'); }}>
          <span className="brand-mark">IC</span>
          <span className="brand-text">
            <strong>InsureClaim Vision</strong>
            <span>Motor claims assessment</span>
          </span>
        </a>

        <nav className="nav">
          <span className="nav-label">Workbench</span>
          {NAV.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className={activeHref === item.href ? 'active' : ''}
              onClick={(e) => { e.preventDefault(); navigate(item.href); }}
            >
              <span aria-hidden="true">{item.icon}</span>
              {item.label}
              {item.href === '/' && queueCount !== null && <span className="count">{queueCount}</span>}
            </a>
          ))}
        </nav>

        <div className="sidebar-foot">
          {model && (
            <div>
              <div className="mono" style={{ fontSize: 10.5 }}>{model.modelVersion}</div>
              <div>Artifact-driven inference · {model.store}</div>
            </div>
          )}
          <a
            className="user-chip"
            href="/profile"
            onClick={(e) => { e.preventDefault(); navigate('/profile'); }}
            title="Edit my profile"
          >
            <span className="avatar">{(user.name || 'A').split(' ').map((p) => p[0]).slice(0, 2).join('')}</span>
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: 12.5, fontWeight: 600 }}>{user.name}</div>
              <small>{user.roleLabel || user.role} · {user.team}</small>
            </div>
          </a>
          <button type="button" className="btn sm ghost" onClick={onLogout}>Sign out</button>
        </div>
      </aside>

      <main className="main">{page}</main>
    </div>
  );
}
