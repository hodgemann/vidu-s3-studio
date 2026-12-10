/* Shared colour choices. Load in <head> so the saved skin applies before first paint.
   Preferences belong to this browser; storage events also update open tabs and the viewer. */
(() => {
  'use strict';
  const key = 'mondocraft-theme';
  const randomKey = 'mondocraft-random-theme', startupKey = 'mondocraft-theme-startup';
  const choices = ['teal', 'purple', 'sage', 'midnight', 'amber', 'olive', 'aubergine', 'monochrome', 'espresso', 'storm', 'abyss', 'galactic', 'garnet', 'claret', 'scarlet', 'crimson', 'cardinal', 'oxblood', 'crtgreen', 'crtamber'];
  const valid = value => choices.includes(value) ? value : 'teal';
  let startup = document.currentScript?.dataset.startup;
  let observedStartup;
  const read = name => { try { return localStorage.getItem(name); } catch { return null; } };
  const write = (name, value) => { try { localStorage.setItem(name, value); } catch {} };
  function apply(value) {
    const theme = valid(value);
    document.documentElement.dataset.theme = theme;
    const select = document.getElementById('theme');
    if (select) select.value = theme;
  }
  function serverStartup(id) {
    // Viewers have no startup ID and only follow the saved choice.
    if (!id || id === observedStartup) return Promise.resolve();
    observedStartup = id;
    startup = id;
    const choose = () => {
      if (read(randomKey) === 'true' && read(startupKey) !== id) {
        const theme = choices[Math.floor(Math.random() * choices.length)];
        write(key, theme);
        write(startupKey, id);
        apply(theme);
      } else apply(read(key));
    };
    // Serialize simultaneous polling replies from open tabs, including page loads.
    try {
      if (window.navigator?.locks) return window.navigator.locks.request('mondocraft-startup-theme', choose).catch(choose);
    } catch {} // A browser can expose Web Locks while refusing access to them.
    choose();
    return Promise.resolve();
  }
  // Choose a theme for this browser, as picking it in Options does (a workspace's colour theme uses this).
  function set(value) {
    apply(value);
    write(key, document.documentElement.dataset.theme);
  }
  window.MondocraftTheme = {serverStartup, set};
  apply(read(key));
  serverStartup(startup);
  window.addEventListener('storage', event => {
    if (event.key === key || event.key === null) apply(read(key));
    const checkbox = document.getElementById('randomtheme');
    if (checkbox && (event.key === randomKey || event.key === null)) checkbox.checked = read(randomKey) === 'true';
  });
  document.addEventListener('DOMContentLoaded', () => {
    const select = document.getElementById('theme');
    if (!select) return;
    select.value = document.documentElement.dataset.theme;
    select.addEventListener('change', () => {
      apply(select.value);
      write(key, select.value);
    });
    const checkbox = document.getElementById('randomtheme');
    checkbox.checked = read(randomKey) === 'true';
    checkbox.addEventListener('change', () => {
      write(randomKey, String(checkbox.checked));
      // Enabling takes effect on the next server start, not on this page's next reload.
      if (startup) write(startupKey, startup);
    });
  });
})();
