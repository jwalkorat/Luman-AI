/* ===========================================================
   Luman AI — Global JS (Theme, Auth, Navbar, GSAP)
   =========================================================== */

/* ── CONFIG ─────────────────────────────────────────────── */
const API_BASE_URL = ''; // Relative path uses current origin (works locally and on Hugging Face/Render!


/* ── THEME — apply immediately before DOM paints ────────── */
(function () {
  const stored = localStorage.getItem('theme');
  const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  if (stored === 'dark-theme' || (!stored && prefersDark)) {
    document.body.classList.add('dark-theme');
  }
})();

/* ── SUPABASE INIT ───────────────────────────────────────── */
// Supabase URL and key are injected by FastAPI Jinja2 templates.
// In template mode (no backend), they contain {{ }} placeholders.
function initSupabase() {
  try {
    const url = typeof SUPABASE_URL !== 'undefined' ? SUPABASE_URL : '';
    const key = typeof SUPABASE_ANON_KEY !== 'undefined' ? SUPABASE_ANON_KEY : '';
    if (!url || !key || url.includes('{{')) return null;
    const { createClient } = window.supabase;
    return createClient(url, key);
  } catch (e) {
    console.warn('[Luman] Supabase init skipped:', e.message);
    return null;
  }
}
const supabaseClient = initSupabase();

/* ── AUTH CHECK — call on every protected page ───────────── */
async function checkAuth() {
  if (!supabaseClient) {
    console.warn('[Luman] Template mode — auth check skipped');
    return { id: 'demo', email: 'demo@lumanai.com' };
  }
  try {
    const { data: { user }, error } = await supabaseClient.auth.getUser();
    if (error || !user) {
      window.location.href = '/auth';
      return null;
    }
    return user;
  } catch (e) {
    window.location.href = '/auth';
    return null;
  }
}


/* ── LOGOUT ──────────────────────────────────────────────── */
async function logout() {
  try {
    if (supabaseClient) {
      await supabaseClient.auth.signOut();
    }
  } catch (e) {
    console.warn("Logout error:", e);
  }
  
  // Aggressively wipe local storage of any Supabase session keys
  const keysToRemove = [];
  for (let i = 0; i < localStorage.length; i++) {
    const key = localStorage.key(i);
    if (key && key.startsWith('sb-')) {
      keysToRemove.push(key);
    }
  }
  keysToRemove.forEach(k => localStorage.removeItem(k));
  localStorage.removeItem('lastScanResult');
  
  // Redirect to landing page
  window.location.href = '/';
}

/* ── NAVBAR AUTH STATE (index.html only) ─────────────────── */
async function updateLandingNavbar() {
  if (!supabaseClient) return;
  try {
    const { data: { user } } = await supabaseClient.auth.getUser();
    if (user) {
      const header = document.querySelector('.header');
      if (header) {
        // Change header to a sticky dashboard navbar
        header.className = 'navbar';
        
        // Ensure dashboard styles are loaded for the buttons
        if (!document.querySelector('link[href="dashboard.css"]')) {
          const l = document.createElement('link'); 
          l.rel = 'stylesheet'; 
          l.href = 'dashboard.css';
          document.head.appendChild(l);
        }

        // Write the exact same HTML struct as our dashboard pages
        header.innerHTML = `
          <div class="nav-left">
            <a href="/" class="header__logo">
              <div class="header__logo-icon-wrap">
                <svg class="header__logo-icon" viewBox="0 0 32 32" fill="none">
                  <rect width="32" height="32" rx="8" fill="#C82333"/>
                  <path d="M8 16C8 11.58 11.58 8 16 8C20.42 8 24 11.58 24 16C24 20.42 20.42 24 16 24" stroke="white" stroke-width="2.5" stroke-linecap="round"/>
                  <path d="M12 16H20M16 12V20" stroke="white" stroke-width="2" stroke-linecap="round"/>
                </svg>
              </div>
              <span class="header__logo-text">Luman <span class="header__logo-highlight">AI</span></span>
            </a>
          </div>
          <div class="nav-right">
            <div class="love">
              <input id="switch" type="checkbox">
              <label class="love-heart" for="switch" aria-label="Toggle Dark Mode"><div class="round"></div></label>
            </div>
            <button class="nav-btn-outline" onclick="window.location.href='/dashboard'">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>
              <span>Dashboard</span>
            </button>
            <button class="nav-btn-outline" onclick="window.location.href='/scanner'">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
              <span>Upload Scan</span>
            </button>
            <button class="nav-btn-outline" onclick="window.location.href='/ai-chatbot'">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
              <span>AI Chatbot</span>
            </button>
            <button class="nav-logout" id="logoutBtn">Logout</button>
          </div>
        `;
        
        // Rebind the JS listeners to the newly minted buttons
        initToggle();
        initLogoutBtn();
      }
    }
  } catch (e) {}
}

/* ── TOGGLE INIT ─────────────────────────────────────────── */
function initToggle() {
  const toggleSwitch = document.getElementById('switch');
  if (!toggleSwitch) return;

  // Sync checkbox state with current theme
  if (document.body.classList.contains('dark-theme')) {
    toggleSwitch.checked = true;
  }

  toggleSwitch.addEventListener('change', (e) => {
    if (e.target.checked) {
      document.body.classList.add('dark-theme');
      localStorage.setItem('theme', 'dark-theme');
    } else {
      document.body.classList.remove('dark-theme');
      localStorage.setItem('theme', 'light-theme');
    }
  });
}

/* ── LOGOUT BUTTON INIT ──────────────────────────────────── */
function initLogoutBtn() {
  const btn = document.getElementById('logoutBtn');
  if (btn) btn.addEventListener('click', logout);
}

/* ── GSAP ANIMATIONS (landing page only) ────────────────── */
function initGSAP() {
  if (typeof gsap === 'undefined') return;
  gsap.registerPlugin(ScrollTrigger);

  const defaultEase = 'expo.out';
  const tl = gsap.timeline({ defaults: { ease: defaultEase } });

  if (document.querySelector('.hero__graphic')) {
    tl.fromTo('.hero__graphic',
      { opacity: 0, scale: 1.15 },
      { opacity: 0.15, scale: 1.05, duration: 3 }, 0);
  }
  if (document.querySelector('.gs-text')) {
    tl.fromTo('.gs-text',
      { y: '120%', rotateZ: 4, transformOrigin: 'left top' },
      { y: '0%', rotateZ: 0, duration: 1.8, stagger: 0.12 }, 0.2);
  }
  if (document.querySelector('.gs-reveal')) {
    tl.fromTo('.gs-reveal',
      { y: -30, opacity: 0 },
      { y: 0, opacity: 1, duration: 1.5, stagger: 0.15 }, 0.8);
  }

  // Mouse parallax
  const container = document.getElementById('hero-container');
  const text = document.getElementById('hero-text');
  const graphic = document.getElementById('hero-graphic');
  if (container && text && graphic) {
    container.addEventListener('mousemove', (e) => {
      const xPos = (e.clientX / window.innerWidth - 0.5);
      const yPos = (e.clientY / window.innerHeight - 0.5);
      gsap.to(text, { duration: 1, x: xPos * -30, y: yPos * -30, ease: 'sine.out' });
      gsap.to(graphic, { duration: 1.5, x: xPos * 40, y: yPos * 40, ease: 'sine.out' });
    });
    container.addEventListener('mouseleave', () => {
      gsap.to([text, graphic], { duration: 1.5, x: 0, y: 0, ease: 'power3.out' });
    });
  }

  // Scroll animations
  if (document.querySelector('#how-it-works')) {
    const hiwTl = gsap.timeline({
      scrollTrigger: { trigger: '#how-it-works', start: 'top 80%', toggleActions: 'play none none none' }
    });
    hiwTl
      .fromTo('.gs-hiw-header', { y: 40, opacity: 0 }, { y: 0, opacity: 1, duration: 1.2, ease: defaultEase })
      .fromTo('.gs-step', { y: 40, opacity: 0 }, { y: 0, opacity: 1, duration: 1.2, stagger: 0.15, ease: defaultEase, clearProps: "all" }, '-=0.8');
  }
  if (document.querySelector('#features')) {
    const featTl = gsap.timeline({
      scrollTrigger: { trigger: '#features', start: 'top 85%', toggleActions: 'play none none none' }
    });
    featTl
      .fromTo('.gs-feat-header', { y: 40, opacity: 0 }, { y: 0, opacity: 1, duration: 1.2, ease: defaultEase })
      .fromTo('.gs-feat-card', { y: 40, opacity: 0 }, { y: 0, opacity: 1, duration: 1.2, stagger: 0.1, ease: defaultEase, clearProps: "all" }, '-=0.8');
  }
}

/* ── DOM READY ───────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  initToggle();
  initLogoutBtn();
  initGSAP();

  // Landing page: update navbar if logged in
  if (document.querySelector('.auth-capsule')) {
    updateLandingNavbar();
  }
});