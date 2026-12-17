/* Shared navigation behaviour: mobile menu toggle + landing section highlighting. */
(function () {
  const toggle = document.querySelector('.nav-toggle');
  const nav = document.querySelector('.site-nav');
  if (toggle && nav) {
    toggle.addEventListener('click', () => {
      const open = nav.classList.toggle('open');
      toggle.setAttribute('aria-expanded', String(open));
    });
    nav.querySelectorAll('#nav-links a').forEach((a) => {
      a.addEventListener('click', () => {
        nav.classList.remove('open');
        toggle.setAttribute('aria-expanded', 'false');
      });
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && nav.classList.contains('open')) {
        nav.classList.remove('open');
        toggle.setAttribute('aria-expanded', 'false');
        toggle.focus();
      }
    });
  }

  // Highlight the section currently in view on single-page landing nav links.
  const sectionLinks = Array.from(document.querySelectorAll('#nav-links a[data-section]'));
  if (!sectionLinks.length || !('IntersectionObserver' in window)) return;
  const sections = sectionLinks
    .map((a) => document.getElementById(a.dataset.section))
    .filter(Boolean);
  if (!sections.length) return;
  const byId = new Map(sectionLinks.map((a) => [a.dataset.section, a]));
  const obs = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        sectionLinks.forEach((a) => a.classList.remove('active'));
        const link = byId.get(entry.target.id);
        if (link) link.classList.add('active');
      });
    },
    { rootMargin: '-35% 0px -55% 0px', threshold: 0 }
  );
  sections.forEach((s) => obs.observe(s));
})();
