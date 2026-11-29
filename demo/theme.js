// Tema claro/escuro. Roda antes de desenhar a página (script comum no <head>, sem módulo) para não piscar.
// Sem escolha salva, segue o sistema; o botão alterna e guarda a escolha neste navegador (localStorage).
(() => {
  const KEY = "tema", root = document.documentElement, mq = window.matchMedia("(prefers-color-scheme: dark)");
  const saved = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
  function apply(t) {
    root.dataset.theme = t;
    const btn = document.getElementById("theme");
    if (btn) {
      btn.setAttribute("aria-pressed", String(t === "dark"));
      btn.querySelector(".theme-label").textContent = t === "dark" ? "Escuro" : "Claro";
      btn.title = t === "dark" ? "Mudar para o tema claro" : "Mudar para o tema escuro";
    }
    window.dispatchEvent(new CustomEvent("theme:change", { detail: t }));
  }
  apply(saved() || (mq.matches ? "dark" : "light"));
  mq.addEventListener("change", (e) => { if (!saved()) apply(e.matches ? "dark" : "light"); });
  document.addEventListener("DOMContentLoaded", () => {
    apply(root.dataset.theme);
    document.getElementById("theme").addEventListener("click", () => {
      const t = root.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem(KEY, t); } catch { /* modo privado: vale só nesta visita */ }
      root.classList.add("theming");
      apply(t);
      setTimeout(() => root.classList.remove("theming"), 500);
    });
  });
})();
