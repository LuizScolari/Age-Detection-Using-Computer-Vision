// Fundo em three.js: um único shader de tela cheia (gradiente fluido com manchas que orbitam) desenhado em resolução reduzida
// e a no máximo 30 quadros/s, por isso é leve. A cor acompanha a última decisão (verde, vermelho ou âmbar) e
// volta ao neutro devagar. Sem WebGL, fica o brilho em CSS (.glow). Com "reduzir movimento", um quadro parado.
import * as THREE from "./vendor/three.module.js";

const canvas = document.getElementById("bg");
const still = window.matchMedia("(prefers-reduced-motion: reduce)");
const cssColor = (el, name) => getComputedStyle(el).getPropertyValue(name).trim();


let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, powerPreference: "low-power" });
} catch {
  canvas.remove();                                                       // sem WebGL: fica o brilho em CSS
}
if (renderer) setup();

function setup() {
  document.documentElement.classList.add("has-gl");
  const SCALE = 0.35;                                                    // fração da resolução: o desenho é desfocado de propósito
  renderer.setPixelRatio(SCALE);

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const uniforms = {
    uTime: { value: Math.random() * 100 },
    uAspect: { value: 1 },
    uBase: { value: new THREE.Color() },      // tom neutro das manchas
    uMood: { value: new THREE.Color() },      // cor atual (anima até a cor-alvo)
    uMoodAmt: { value: 0 },
    uDark: { value: 0 },
  };
  scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: /* glsl */ `
      precision mediump float;
      uniform float uTime, uAspect, uMoodAmt, uDark;
      uniform vec3 uBase, uMood;
      varying vec2 vUv;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p) {
        vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
      }
      float fbm(vec2 p) { float v = 0.0, a = 0.5; for (int i = 0; i < 3; i++) { v += a * noise(p); p = p * 2.02 + 7.3; a *= 0.5; } return v; }
      void main() {
        vec2 p = vec2((vUv.x - 0.5) * uAspect, vUv.y - 0.5) * 1.6;
        float t = uTime * 0.09;
        // campo de distorção que flui (domain warping em dois níveis)
        vec2 q = vec2(fbm(p + vec2(0.0, t)), fbm(p + vec2(5.2, -t * 0.8)));
        vec2 r = vec2(fbm(p + 2.2 * q + vec2(1.7 - t * 0.5, 9.2)), fbm(p + 2.2 * q + vec2(8.3, 2.8 + t * 0.4)));
        float n = fbm(p + 2.4 * r);
        // três manchas que orbitam devagar pela tela
        vec2 c1 = vec2(0.62 * uAspect + 0.22 * sin(t * 1.3), 0.42 + 0.18 * cos(t * 1.1));
        vec2 c2 = vec2(-0.6 * uAspect + 0.25 * cos(t * 0.9), -0.55 + 0.2 * sin(t * 1.4));
        vec2 c3 = vec2(0.35 * uAspect * sin(t * 0.7), -0.1 + 0.3 * cos(t * 0.6));
        float m1 = smoothstep(0.75, 0.0, length(p - c1 + r * 0.6));
        float m2 = smoothstep(0.85, 0.0, length(p - c2 - r * 0.5));
        float m3 = smoothstep(0.55, 0.0, length(p - c3 + q * 0.7));
        float shape = clamp((m1 + 0.85 * m2 + 0.55 * m3) * (0.5 + 1.0 * n), 0.0, 1.0);
        // a cor da decisão domina; o tom neutro varia um pouco com o fluxo para dar profundidade
        vec3 cool = mix(vec3(0.70, 0.78, 0.88), vec3(0.20, 0.25, 0.34), uDark);
        vec3 base = mix(mix(uBase, uBase * 1.18 + 0.04, r.x), cool, 0.45 * smoothstep(0.35, 0.75, r.y));
        vec3 col = mix(base, uMood, uMoodAmt * (0.6 + 0.2 * n));
        float alpha = shape * mix(0.34, 0.42, uDark) * mix(0.85, 1.0, uMoodAmt);
        alpha += (hash(gl_FragCoord.xy + uTime) - 0.5) * 0.015;        // grão leve contra faixas
        gl_FragColor = vec4(col, clamp(alpha, 0.0, 1.0));
      }`,
  })));

  const target = new THREE.Color();
  let moodTarget = 0;
  function readTheme() {
    uniforms.uDark.value = document.documentElement.dataset.theme === "dark" ? 1 : 0;
    uniforms.uBase.value.set(cssColor(document.documentElement, "--aura") || "#c9c6bd");
    const mood = document.body.dataset.mood;
    if (mood) target.set(cssColor(document.body, "--mood"));
    moodTarget = mood ? 1 : 0;
    if (!mood) target.copy(uniforms.uBase.value);
  }
  readTheme();
  uniforms.uMood.value.copy(target);

  function resize() {
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    uniforms.uAspect.value = window.innerWidth / window.innerHeight;
    if (still.matches) render();
  }
  window.addEventListener("resize", resize);
  window.addEventListener("theme:change", () => { readTheme(); if (still.matches) render(); });   // botão de tema ou mudança no sistema
  window.addEventListener("age:result", () => { requestAnimationFrame(() => { readTheme(); if (still.matches) { uniforms.uMood.value.copy(target); uniforms.uMoodAmt.value = moodTarget; render(); } }); });

  const render = () => renderer.render(scene, camera);
  let last = 0, running = false;
  function loop(now) {
    if (!running) return;
    requestAnimationFrame(loop);
    if (now - last < 33) return;                                         // ~30 quadros/s bastam para um gradiente lento
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    uniforms.uTime.value += dt;
    uniforms.uMood.value.lerp(target, Math.min(1, dt * 1.5));
    uniforms.uMoodAmt.value += (moodTarget - uniforms.uMoodAmt.value) * Math.min(1, dt * 1.5);
    render();
  }
  function start() {
    if (still.matches) { running = false; render(); return; }
    if (!running && !document.hidden) { running = true; last = performance.now(); requestAnimationFrame(loop); }
  }
  document.addEventListener("visibilitychange", () => { if (document.hidden) running = false; else start(); });
  still.addEventListener("change", start);
  resize();
  start();
  requestAnimationFrame(() => canvas.classList.add("ready"));
}
