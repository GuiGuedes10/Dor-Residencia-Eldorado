/* Dør v3 — assistente de acessibilidade on-device (content script, Manifest V3).
   Roda em qualquer página. Painel minimalista com as 6 fases da jornada:
     Localização (voz → até 4 links → halo) · Acesso (ampliar, escuro, contraste)
     Percepção (fonte, espaço, menos ruído) · Conteúdo (resumir, ler, perguntar)
     Execução (guiar formulário) · Autonomia (perfis, preferências salvas).
   O Dør indica e orienta — a pessoa decide e clica. Tudo local; voz pela Web Speech API. */
(() => {
  if (window.__reiaDor) return;
  window.__reiaDor = true;

  const norm = (s) => (s || '').toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '');
  const tokens = (s) => norm(s).match(/[a-z0-9]+/g) || [];
  const esc = (s) => (s || '').replace(/[&<>"']/g, (c) => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[c]));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  const SIN = {
    vestibular:'vestibular ingresso inscricao inscrever enem selecao graduacao prova vaga',
    cursos:'cursos graduacao curso area bacharelado licenciatura',
    extensao:'extensao cursos livres capacitacao formacao continuada oficinas',
    concursos:'concurso concursos edital selecao servidor docente professor tecnico administrativo vaga',
    bolsas:'bolsa bolsas auxilio assistencia estudantil financiamento permanencia moradia',
    pos:'pos graduacao mestrado doutorado especializacao residencia',
    contato:'contato fale conosco telefone endereco secretaria email atendimento',
  };

  /* ---------- classificador de tópicos (models/intent.json) ---------- */
  let topicNet = null;
  async function loadTopicNet() {
    try { const r = await fetch(chrome.runtime.getURL('models/intent.json')); const j = await r.json();
      j.idx = new Map(j.vocab.map((w, i) => [w, i])); topicNet = j; } catch { topicNet = null; }
  }
  function topicOf(text) {
    if (!topicNet) { // fallback leve por sinônimos
      const qt = new Set(tokens(text)); let best=null, s0=0;
      for (const [t,w] of Object.entries(SIN)) { const ws=tokens(w); const h=ws.filter(x=>qt.has(x)).length; const s=h/Math.sqrt(ws.length); if(s>s0){s0=s;best=t;} }
      return best && s0>0 ? { topic:best, confidence:clamp(0.45+s0*0.9,0,0.97) } : null;
    }
    const act = [...new Set(tokens(text).map((w) => topicNet.idx.get(w)).filter((i) => i !== undefined))];
    if (!act.length) return null;
    const h = topicNet.w1.map((row, j) => Math.max(0, act.reduce((s, i) => s + row[i], topicNet.b1[j])));
    const z = topicNet.w2.map((row, k) => row.reduce((s, w, j) => s + w * h[j], topicNet.b2[k]));
    const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
    const p = e.map((v) => v / sum), b = p.indexOf(Math.max(...p));
    return { topic: topicNet.classes[b], confidence: p[b] };
  }

  /* ---------- links da página ---------- */
  function pageLinks() {
    const seen = new Set(), out = [];
    for (const a of document.querySelectorAll('a[href]')) {
      const text = (a.innerText || a.getAttribute('aria-label') || a.title || '').replace(/\s+/g, ' ').trim();
      if (text.length < 3 || text.length > 80) continue;
      if (/^(javascript:|mailto:|tel:|#)/i.test(a.getAttribute('href') || '')) continue;
      const r = a.getBoundingClientRect(); if (!r.width || !r.height) continue;
      const k = norm(text); if (seen.has(k)) continue; seen.add(k);
      let heading=''; try { heading = (a.closest('section,article,nav,header,main,li,div')?.querySelector('h1,h2,h3')?.innerText || '').slice(0,80); } catch {}
      let pathw=''; try { pathw = decodeURIComponent(new URL(a.href).pathname).replace(/[^a-z0-9]+/gi,' '); } catch {}
      out.push({ el:a, text, href:a.href, inNav:!!a.closest('nav,header'), busca:`${text} ${a.getAttribute('aria-label')||''} ${a.title||''} ${heading} ${pathw}`.replace(/\s+/g,' ').trim() });
    }
    return out;
  }
  function rankLinks(query) {
    const links = pageLinks(); const t = topicOf(query);
    if (!links.length) return { top:[], topic:t };
    const q = query + ' ' + (t && t.confidence>0.5 ? (SIN[t.topic]||'') : '');
    const ranked = ReiaRank.rank(q, links.map(l=>l.busca)).map(r=>({ ...r, score:r.score+(links[r.i].inNav?0.02:0) })).sort((a,b)=>b.score-a.score);
    return { top: ranked.slice(0,4).map(r=>links[r.i]), topic:t };
  }

  /* ---------- preferências (chrome.storage.local) — fase Autonomia ---------- */
  const DEF = { zoom:100, dark:false, contrast:false, font:false, space:false, noise:false, highlight:false, speed:1, remember:true };
  let prefs = { ...DEF };
  function savePrefs() { if (prefs.remember) { try { chrome.storage.local.set({ reiaPrefs: prefs }); } catch {} } }

  /* ---------- efeitos aplicados à PÁGINA (fases Acesso/Percepção) ----------
     Injetados num <style> no documento hospedeiro, mirando `body` — o painel
     Dør fica fora de `body` (filho de <html>), então nunca é afetado. */
  let hostStyle = null;
  function hostCSS(p) {
    const out = [];
    const bf = [];
    if (p.dark) bf.push('invert(0.92) hue-rotate(180deg)');
    if (p.contrast) bf.push('contrast(1.32)');
    if (bf.length) out.push(`html{background:#0f1116 !important}body{filter:${bf.join(' ')} !important}`);
    if (p.dark) out.push(`body :is(img,video,picture,canvas,svg,iframe,[style*="background-image"]){filter:invert(1) hue-rotate(180deg) !important}`);
    if (p.zoom && p.zoom !== 100) out.push(`body{zoom:${(p.zoom/100).toFixed(2)}}`);
    if (p.font) out.push(`body, body :not([class*="icon" i]):not([class*="fa-"]):not([class*="material" i]){font-family:"Atkinson Hyperlegible","Verdana","Tahoma","Segoe UI",sans-serif !important}`);
    if (p.space) out.push(`body :is(p,li,span,a,h1,h2,h3,h4,label){line-height:1.7 !important;letter-spacing:.02em !important;word-spacing:.07em !important}`);
    if (p.noise) out.push(`[class*="cookie" i],[id*="cookie" i],[class*="consent" i],[class*="banner" i],[class*="popup" i],[class*="newsletter" i],[aria-label*="cookie" i],[role="dialog"]:not([data-reia]){display:none !important}`);
    if (p.highlight) out.push(`body :is(a[href],button){outline:2px solid #9d671c !important;outline-offset:1px;background-color:rgba(157,103,28,.10) !important}`);
    return out.join('\n');
  }
  function applyHost() {
    if (!hostStyle) { hostStyle = document.createElement('style'); hostStyle.id = 'reia-host'; (document.head || document.documentElement).appendChild(hostStyle); }
    hostStyle.textContent = hostCSS(prefs);
  }

  /* ---------- interface (Shadow DOM, minimalista) ---------- */
  const host = document.createElement('div');
  host.setAttribute('data-reia', '');
  host.style.cssText = 'all:initial;position:fixed;z-index:2147483647;inset:0;pointer-events:none';
  const root = host.attachShadow({ mode:'open' });
  root.innerHTML = `
  <style>
    :host{ --bg:#0d0f16; --sf:#171a24; --sf2:#1f2330; --ink:#f4f7fb; --soft:#aeb9c8; --line:rgba(255,255,255,.10);
           --acc:#8fd0ff; --blue:#256deb; --amber:#f5b718; --red:#d32f2f;
           --access:#6f7f93; --perc:#c06a6e; --disc:#c08a2e; --cont:#2f9fd0; --exec:#2fa58f; --auto:#9472d4; }
    *{box-sizing:border-box;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
    button{font:inherit;cursor:pointer}
    @media (prefers-reduced-motion:reduce){*{transition:none !important}}

    #fab{position:fixed;right:22px;bottom:22px;width:62px;height:62px;border-radius:50%;border:0;font-size:25px;
         background:var(--bg);color:#fff;pointer-events:auto;box-shadow:0 5px 18px rgba(0,0,0,.5);transition:transform .15s}
    #fab:hover{transform:translateY(-2px)}
    #fab:focus-visible{outline:3px solid var(--acc);outline-offset:3px}

    #panel{position:fixed;top:0;right:0;height:100%;width:min(324px,96vw);pointer-events:auto;display:flex;flex-direction:column;
           background:var(--bg);color:var(--ink);border-left:1px solid var(--line);box-shadow:-12px 0 40px rgba(0,0,0,.45);
           transform:translateX(104%);transition:transform .26s ease;font-size:14px}
    #panel.open{transform:translateX(0)}
    .hd{display:flex;align-items:center;gap:8px;padding:13px 14px;border-bottom:1px solid var(--line)}
    .logo{font-weight:700;font-size:20px;letter-spacing:.5px} .logo .o{color:var(--acc)}
    .hd .v{font-size:11px;color:var(--soft);margin-right:auto}
    .ic{width:38px;height:38px;border-radius:10px;border:1px solid var(--line);background:var(--sf);color:var(--ink);font-size:17px;display:grid;place-items:center}
    .ic:hover{border-color:var(--acc)}
    .body{flex:1;overflow-y:auto;padding:13px;display:flex;flex-direction:column;gap:14px;scrollbar-width:thin}

    /* busca (Localização) */
    .find .q{display:flex;gap:7px}
    .find input{flex:1;min-width:0;height:46px;padding:10px 12px;border-radius:11px;border:1.5px solid var(--line);background:#fff;color:#10141c;font-size:15px}
    .mic{width:48px;height:46px;border:0;border-radius:11px;background:var(--disc);color:#fff;font-size:18px}
    .mic.on{background:var(--red);animation:pls 1s infinite}
    @keyframes pls{50%{box-shadow:0 0 0 6px rgba(211,47,47,.35)}}
    .ok{height:46px;padding:0 13px;border:0;border-radius:11px;background:#eef3f9;color:#10141c;font-weight:700}
    .st{font-size:12.5px;color:var(--soft);min-height:16px;margin-top:8px;line-height:1.4}
    .opts{display:flex;flex-direction:column;gap:7px;margin-top:8px}
    .opt{display:flex;gap:9px;align-items:center;text-align:left;min-height:48px;padding:10px 11px;border-radius:10px;border:2px solid transparent;background:#eef3f9;color:#10141c;font-weight:600}
    .opt:hover{background:#fff} .opt .n{flex:0 0 24px;height:24px;border-radius:6px;background:#10141c;color:#fff;display:grid;place-items:center;font-size:13px}
    .meter{height:6px;border-radius:999px;background:rgba(255,255,255,.12);overflow:hidden;margin-top:8px;display:none}
    .meter.on{display:block} .meter>i{display:block;height:100%;width:0;transition:width .3s,background-color .3s}

    /* tamanho (Acesso) */
    .zoom{display:flex;align-items:center;gap:8px}
    .zoom .lb{color:var(--soft);font-size:12px;flex:1}
    .step{width:40px;height:40px;border-radius:10px;border:1px solid var(--line);background:var(--sf);color:var(--ink);font-size:19px}
    .step:hover{border-color:var(--acc)}
    .zoom .val{min-width:46px;text-align:center;font-variant-numeric:tabular-nums;font-weight:700}

    /* grade de toggles (Acesso/Percepção/Execução) */
    .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:7px}
    .tog{display:flex;flex-direction:column;align-items:center;gap:4px;padding:11px 4px;border-radius:11px;border:1px solid var(--line);background:var(--sf);color:var(--ink);transition:border-color .15s,background .15s}
    .tog .g{font-size:19px;line-height:1} .tog .l{font-size:11.5px;color:var(--soft)}
    .tog[aria-pressed="true"]{background:color-mix(in srgb,var(--acc) 20%,var(--sf));border-color:var(--acc)}
    .tog[aria-pressed="true"] .l{color:var(--ink)}
    .tog:focus-visible,.step:focus-visible,.ic:focus-visible,.ok:focus-visible,.mic:focus-visible,.opt:focus-visible,.act:focus-visible{outline:3px solid var(--acc);outline-offset:2px}

    /* ações (Conteúdo/Execução) */
    .acts{display:flex;flex-wrap:wrap;gap:7px}
    .act{flex:1 1 auto;min-height:44px;padding:0 12px;border-radius:10px;border:1px solid var(--line);background:var(--sf);color:var(--ink);font-weight:600;display:inline-flex;align-items:center;justify-content:center;gap:6px}
    .act:hover{border-color:var(--acc)} .act.on{background:var(--cont);border-color:transparent;color:#fff}

    .out{background:#0b0d12;border:1px solid var(--line);border-radius:10px;padding:11px;font-size:13px;line-height:1.5;display:none}
    .out.on{display:block} .out h4{margin:0 0 6px;font-size:12px;color:var(--acc)} .out ul{margin:0;padding-left:17px} .out li{margin:3px 0}

    /* ⓘ avançado (Conteúdo-perguntar / Autonomia / sobre) */
    details.adv{border-top:1px solid var(--line);padding-top:10px}
    details.adv>summary{list-style:none;cursor:pointer;color:var(--soft);font-size:12.5px;display:flex;align-items:center;gap:6px}
    details.adv>summary::-webkit-details-marker{display:none}
    .adv .sec{margin-top:11px}
    .adv .ttl{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--soft);margin-bottom:6px}
    .ask{display:flex;gap:7px}.ask input{flex:1;min-width:0;height:42px;padding:9px 11px;border-radius:10px;border:1.5px solid var(--line);background:#fff;color:#10141c}
    .ask button{height:42px;padding:0 12px;border:0;border-radius:10px;background:var(--cont);color:#fff;font-weight:700}
    .qa{margin-top:7px;padding:9px 11px;border-radius:10px;font-size:13px;line-height:1.5}
    .qa.me{background:var(--sf2)} .qa.dor{background:color-mix(in srgb,var(--cont) 18%,var(--bg));border:1px solid color-mix(in srgb,var(--cont) 36%,transparent)}
    .qa .src{display:block;margin-top:5px;font-size:10.5px;color:var(--soft)}
    .chips{display:flex;gap:6px;flex-wrap:wrap}
    .chip{flex:1 1 92px;border:1px solid var(--line);background:var(--sf);color:var(--ink);border-radius:10px;padding:9px 8px;text-align:center}
    .chip:hover{border-color:var(--auto)} .chip b{display:block;font-size:13px} .chip small{color:var(--soft);font-size:10.5px}
    .lede{font-size:12px;color:var(--soft);line-height:1.5}
    .legend{display:flex;gap:10px;flex-wrap:wrap;font-size:11px;color:var(--soft)}
    .legend i{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:4px}
    .speed{display:flex;align-items:center;gap:8px}.speed input{flex:1;accent-color:var(--acc)}
    .mini{height:38px;border:1px solid var(--line);background:var(--sf);color:var(--ink);border-radius:10px;padding:0 11px;font-weight:600}
    .mini:hover{border-color:var(--acc)}
    .princ{font-size:12px;color:var(--soft);line-height:1.5;border-left:3px solid var(--auto);padding-left:10px}

    /* halo + dica + aviso (Localização/Execução) */
    #halo{position:fixed;width:52px;height:52px;margin:-26px 0 0 -26px;border-radius:50%;pointer-events:none;display:none;border:6px solid var(--red);color:var(--red);box-shadow:0 0 20px currentColor;opacity:.92;transition:border-color .08s,color .08s,width .08s,height .08s,margin .08s}
    #hint{position:fixed;left:50%;top:14px;transform:translateX(-50%);max-width:92vw;display:none;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:11px;padding:10px 15px;font-size:14px;line-height:1.5;box-shadow:0 8px 28px rgba(0,0,0,.5);pointer-events:none}
    #hint .lg{display:inline-flex;align-items:center;gap:4px;margin:0 4px}#hint .sw{width:11px;height:11px;border-radius:50%;display:inline-block;box-shadow:0 0 0 1px rgba(255,255,255,.4)}
    kbd{background:#2a2f3a;border-radius:4px;padding:1px 6px;font-size:12px}
    #toast{position:fixed;left:50%;bottom:24px;transform:translateX(-50%) translateY(16px);background:var(--bg);color:var(--ink);border:1px solid var(--line);border-left:4px solid #37b24d;border-radius:11px;padding:11px 16px;font-size:14px;box-shadow:0 9px 30px rgba(0,0,0,.5);opacity:0;pointer-events:none;transition:opacity .22s,transform .22s;max-width:90vw}
    #toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
    @media (forced-colors:active){.tog,.act,.ic,.step,.opt,#panel,#hint{border:1px solid CanvasText}}
  </style>
  <button id="fab" aria-label="Abrir o Dør — acessibilidade (Alt+V)" aria-expanded="false" title="Dør · Alt+V">🎤</button>
  <aside id="panel" aria-label="Dør — assistente de acessibilidade" aria-hidden="true">
    <div class="hd">
      <span class="logo">D<span class="o">ø</span>r</span><span class="v">v3</span>
      <button class="ic" id="info-btn" aria-label="Sobre e opções">ⓘ</button>
      <button class="ic" id="close" aria-label="Fechar">×</button>
    </div>
    <div class="body">
      <div class="find">
        <div class="q">
          <button class="mic" id="mic" aria-label="Falar o que procura" title="Falar">🎤</button>
          <input id="q" type="text" placeholder="o que você procura?" aria-label="O que você procura" autocomplete="off">
          <button class="ok" id="go">OK</button>
        </div>
        <div class="meter" id="meter"><i></i></div>
        <p class="st" id="st" role="status" aria-live="polite">Fale ou digite. Teclas 1–4 escolhem.</p>
        <div class="opts" id="opts" role="group" aria-label="Opções"></div>
      </div>

      <div class="zoom">
        <span class="lb">Tamanho do texto</span>
        <button class="step" id="z-" aria-label="Diminuir">−</button>
        <span class="val" id="z-val">100%</span>
        <button class="step" id="z+" aria-label="Ampliar">+</button>
      </div>

      <div class="grid" id="grid"></div>

      <div class="acts">
        <button class="act" id="a-sum" title="Resumo da página">📄 Resumir</button>
        <button class="act" id="a-read" title="Ler em voz alta">🔊 Ler</button>
        <button class="act" id="a-form" title="Guia passo a passo nos formulários">🧭 Guiar</button>
      </div>
      <div class="out" id="out" role="status" aria-live="polite"></div>

      <details class="adv">
        <summary>ⓘ Perguntar, perfis e sobre</summary>
        <div class="sec">
          <div class="ttl">Perguntar sobre a página <span style="color:#e8a13a">🟠 RAG</span></div>
          <div class="ask"><input id="ask" placeholder="ex.: prazo de inscrição?" aria-label="Perguntar"><button id="ask-go">Enviar</button></div>
          <div id="qa"></div>
        </div>
        <div class="sec">
          <div class="ttl">Perfis</div>
          <div class="chips">
            <button class="chip" data-preset="padrao"><b>Padrão</b><small>neutro</small></button>
            <button class="chip" data-preset="baixa-visao"><b>Baixa visão</b><small>grande+contraste</small></button>
            <button class="chip" data-preset="audio"><b>Áudio</b><small>ler+limpo</small></button>
          </div>
          <div class="speed" style="margin-top:9px"><span class="lede">Leitura</span><input type="range" id="speed" min="0.7" max="1.6" step="0.1" value="1" aria-label="Velocidade da leitura"><span id="speed-v" class="lede">1.0×</span></div>
          <div style="display:flex;gap:7px;margin-top:9px">
            <button class="mini" id="reset" style="flex:1">↺ Restaurar</button>
            <button class="mini" id="forget" style="flex:1">🗑 Esquecer</button>
          </div>
          <p class="lede" id="persist" style="margin-top:8px">✓ Preferências salvas neste navegador.</p>
        </div>
        <div class="sec">
          <div class="ttl">Sobre</div>
          <p class="princ">O Dør indica e orienta — você decide e clica. Nada é enviado sem você; tudo roda no navegador.</p>
          <p class="lede" style="margin-top:8px">6 fases: Localização (voz+halo) · Acesso (tamanho/escuro/contraste) · Percepção (fonte/espaço/menos ruído) · Conteúdo (resumir/ler/perguntar) · Execução (guiar) · Autonomia (perfis/salvas).</p>
          <div class="legend" style="margin-top:8px"><span><i style="background:#37b24d"></i>real</span><span><i style="background:#e8a13a"></i>planejado (back-end)</span></div>
        </div>
      </details>
    </div>
  </aside>
  <div id="halo" aria-hidden="true"></div>
  <div id="hint" role="status" aria-live="polite"></div>
  <div id="toast" role="status" aria-live="polite"></div>`;
  document.documentElement.appendChild(host);
  const $ = (id) => root.getElementById(id);
  const panel = $('panel'), fab = $('fab'), stEl = $('st'), opts = $('opts'), meter = $('meter'), halo = $('halo'), hint = $('hint');
  const say = (m) => { stEl.textContent = m; };
  let toastT; const toast = (m) => { const t=$('toast'); t.textContent=m; t.classList.add('show'); clearTimeout(toastT); toastT=setTimeout(()=>t.classList.remove('show'),3000); };

  /* ---------- toggles (Acesso/Percepção/Execução) ---------- */
  const TOGS = [
    { k:'dark', g:'🌙', l:'Escuro' }, { k:'contrast', g:'◐', l:'Contraste' }, { k:'font', g:'Aa', l:'Fonte' },
    { k:'space', g:'↕', l:'Espaço' }, { k:'noise', g:'🧹', l:'Menos ruído' }, { k:'highlight', g:'▣', l:'Destacar' },
  ];
  const grid = $('grid');
  TOGS.forEach(t => { const b=document.createElement('button'); b.className='tog'; b.id='t-'+t.k; b.setAttribute('aria-pressed','false');
    b.innerHTML=`<span class="g">${t.g}</span><span class="l">${t.l}</span>`; b.setAttribute('aria-label',t.l);
    b.onclick=()=>setPref(t.k, !prefs[t.k]); grid.appendChild(b); });

  function reflect() {
    $('z-val').textContent = prefs.zoom + '%';
    TOGS.forEach(t => $('t-'+t.k).setAttribute('aria-pressed', prefs[t.k] ? 'true':'false'));
    $('speed').value = prefs.speed; $('speed-v').textContent = prefs.speed.toFixed(1)+'×';
    $('persist').textContent = prefs.remember ? '✓ Preferências salvas neste navegador.' : '○ Memória desligada — valem só nesta visita.';
  }
  function applyAll() { applyHost(); reflect(); }
  function setPref(k, v) { prefs[k]=v; applyHost(); reflect(); savePrefs(); }

  $('z-').onclick = () => setPref('zoom', clamp(prefs.zoom-15, 90, 220));
  $('z+').onclick = () => setPref('zoom', clamp(prefs.zoom+15, 90, 220));
  $('speed').addEventListener('input', e => { prefs.speed=+e.target.value; $('speed-v').textContent=prefs.speed.toFixed(1)+'×'; savePrefs(); });

  const PRESETS = { padrao:{...DEF}, 'baixa-visao':{...DEF,zoom:160,contrast:true,font:true,highlight:true}, audio:{...DEF,noise:true} };
  root.querySelectorAll('.chip').forEach(c => c.onclick = () => { prefs={...PRESETS[c.dataset.preset], remember:prefs.remember}; applyAll(); savePrefs(); toast('Perfil: '+c.querySelector('b').textContent); if(c.dataset.preset==='audio') setTimeout(readPage,250); });
  $('reset').onclick = () => { prefs={...DEF, remember:prefs.remember}; applyAll(); savePrefs(); toast('Restaurado.'); };
  $('forget').onclick = () => { try{chrome.storage.local.remove('reiaPrefs');}catch{} prefs.remember=false; applyAll(); toast('Preferências esquecidas.'); };

  /* ---------- abrir/fechar ---------- */
  function open(o) { o = o ?? !panel.classList.contains('open'); panel.classList.toggle('open', o);
    panel.setAttribute('aria-hidden', o?'false':'true'); fab.setAttribute('aria-expanded', o?'true':'false'); if (o) setTimeout(()=>$('q').focus(),170); }
  fab.onclick = () => open(); $('close').onclick = () => open(false);
  $('info-btn').onclick = () => { const d=root.querySelector('details.adv'); d.open=!d.open; if(d.open) d.scrollIntoView({block:'nearest'}); };

  /* ---------- voz (Web Speech API) ---------- */
  let rec = null, listening = false;
  function listen() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { say('Voz indisponível neste navegador. Digite abaixo.'); $('q').focus(); return; }
    if (listening) return; rec = new SR(); rec.lang='pt-BR'; rec.interimResults=true; rec.maxAlternatives=1; listening=true;
    $('mic').classList.add('on'); say('🎤 Ouvindo…');
    rec.onresult = (e) => { const r=e.results[e.results.length-1]; $('q').value=r[0].transcript; if (r.isFinal){ say(`Entendi: “${r[0].transcript}”`); suggest(r[0].transcript); } };
    rec.onerror = (e) => say(e.error==='not-allowed' ? 'Permita o microfone para este site ou digite.' : 'Não ouvi. Tente de novo ou digite.');
    rec.onend = () => { listening=false; $('mic').classList.remove('on'); };
    try { rec.start(); } catch { listening=false; $('mic').classList.remove('on'); }
  }

  /* ---------- sugestões (≤4) ---------- */
  function renderOpts(top, topic) {
    opts.innerHTML = '';
    if (topic) { const pct=Math.round(topic.confidence*100); say(`Tópico: ${topic.topic} — ${pct}%. Escolha (1–4):`);
      meter.classList.add('on'); meter.firstElementChild.style.width=pct+'%'; meter.firstElementChild.style.background=ReiaNN.color(topic.confidence); }
    else { meter.classList.remove('on'); say('Escolha uma opção (1–4) e eu guio seu mouse:'); }
    if (!top.length) { meter.classList.remove('on'); say('Nenhum link encontrado. Tente outras palavras.'); return; }
    top.forEach((l,i)=>{ const b=document.createElement('button'); b.className='opt'; b.innerHTML=`<span class="n">${i+1}</span><span>${esc(l.text)}</span>`;
      b.setAttribute('aria-label',`Opção ${i+1}: ${l.text}`); b.onclick=()=>guide(l); opts.appendChild(b); });
    opts.firstChild?.focus();
  }
  function suggest(query) { query=(query||'').trim(); if(!query) return; const { top, topic } = rankLinks(query); renderOpts(top, topic); refineNeural(query, topic); }
  const dot = (a,b)=>{ let s=0,n=Math.min(a.length,b.length); for(let i=0;i<n;i++) s+=a[i]*b[i]; return s; };
  async function refineNeural(query, topic) {
    const links = pageLinks(); if (!links.length || !(chrome.runtime && chrome.runtime.sendMessage)) return;
    const q = query + ' ' + (topic && topic.confidence>0.5 ? (SIN[topic.topic]||'') : '');
    try { const res = await chrome.runtime.sendMessage({ type:'reia-rank-embed', texts:[q, ...links.map(l=>l.busca)] });
      if (!res || !res.ok || !Array.isArray(res.vectors) || res.vectors.length!==links.length+1) return;
      const [qv,...lv]=res.vectors; const scored=links.map((l,i)=>({l,s:dot(qv,lv[i])})).sort((a,b)=>b.s-a.s);
      renderOpts(scored.slice(0,4).map(x=>x.l), topic); } catch {}
  }

  /* ---------- halo guia (Localização) ---------- */
  let guideS=null, prev=null, nnModel=null;
  try { chrome.storage.local.get('warmthModel').then(s=>{ nnModel=s.warmthModel||null; }).catch(()=>{}); } catch {}
  const LEGEND = '<span class="lg"><i class="sw" style="background:var(--red)"></i>longe</span><span class="lg"><i class="sw" style="background:var(--amber)"></i>quase</span><span class="lg"><i class="sw" style="background:var(--blue)"></i>no alvo</span>';
  function guide(link) {
    open(false); clearGuide(); link.el.scrollIntoView({ block:'center', behavior:'smooth' });
    const old=link.el.style.outline; link.el.style.outline='5px solid var(--red)';
    guideS={ el:link.el, text:link.text, old, kind:'link' }; halo.style.display='block'; hint.style.display='block';
    hint.innerHTML=`Leve o mouse até <b>“${esc(link.text)}”</b> ${LEGEND} · <kbd>Enter</kbd> abre · <kbd>Esc</kbd> cancela`;
    window.addEventListener('mousemove', onMove, true); window.addEventListener('keydown', onKey, true); window.addEventListener('click', onClick, true);
  }
  function clearGuide() { if(!guideS) return; guideS.el.style.outline=guideS.old||''; halo.style.display='none'; hint.style.display='none';
    window.removeEventListener('mousemove',onMove,true); window.removeEventListener('keydown',onKey,true); window.removeEventListener('click',onClick,true); guideS=null; prev=null; }
  function onMove(e) {
    if (!guideS) return; const cur={x:e.clientX,y:e.clientY,t:performance.now()};
    const rect=guideS.el.getBoundingClientRect(), diag=Math.hypot(innerWidth,innerHeight);
    const f=ReiaNN.features(cur,prev,rect,diag); prev=cur; const w=ReiaNN.predict(f,nnModel); const c=ReiaNN.color(w);
    const size=Math.round(40+(1-w)*34); halo.style.width=halo.style.height=size+'px'; halo.style.margin=`${-size/2}px 0 0 ${-size/2}px`;
    halo.style.left=cur.x+'px'; halo.style.top=cur.y+'px'; halo.style.borderColor=c; halo.style.color=c; guideS.el.style.outlineColor=c;
  }
  function onKey(e) { if(!guideS) return; if(e.key==='Escape'){clearGuide();say('Guia cancelado.');} else if(e.key==='Enter'){ const u=guideS.el.getAttribute('href'); clearGuide(); if(u) location.href=guideS.el.href; } }
  function onClick(e) { if (guideS && guideS.el.contains(e.target)) clearGuide(); }

  /* ---------- Conteúdo: resumir, ler, perguntar ---------- */
  function summarize() {
    const out=[]; const h1=document.querySelector('h1'); if(h1&&h1.innerText.trim()) out.push(h1.innerText.trim());
    const hs=[...document.querySelectorAll('main h2, main h3, article h2, article h3, h2, h3')].slice(0,7);
    for (const h of hs) { if (out.length>=7) break; const t=h.innerText.trim(); if(!t||t.length>90) continue;
      let p=h.nextElementSibling; while(p && !/^(P|UL|OL|DIV)$/.test(p.tagName)) p=p.nextElementSibling;
      const first=(p?p.innerText.trim():'').split(/(?<=[.!?])\s/)[0]||''; out.push(first ? `${t}: ${first}` : t); }
    return [...new Set(out)].slice(0,7);
  }
  $('a-sum').onclick = () => { const o=$('out'); const items=summarize();
    o.classList.add('on'); o.innerHTML = items.length ? '<h4>Resumo</h4><ul>'+items.map(t=>`<li>${esc(t)}</li>`).join('')+'</ul>' : 'Não encontrei texto suficiente para resumir.';
    toast('Resumo gerado.'); };

  let reading=false, readEls=[];
  function readChunks() { return [...document.querySelectorAll('main h1,main h2,main h3,main p,article h1,article h2,article p,h1,h2,p')]
    .filter(e=>e.offsetParent!==null && e.innerText.trim().length>2).slice(0,60); }
  function readPage() {
    stopRead(); const synth=window.speechSynthesis; readEls=readChunks(); if(!readEls.length){ toast('Sem texto para ler.'); return; }
    $('a-read').classList.add('on'); reading=true; let i=0;
    const hl=(x)=>{ readEls.forEach(e=>e.style.background=''); if(readEls[x]){ readEls[x].style.background='rgba(47,159,208,.25)'; readEls[x].scrollIntoView({block:'center',behavior:'smooth'}); } };
    if (!synth || typeof SpeechSynthesisUtterance==='undefined') { hl(0); const step=()=>{ if(!reading)return; i++; if(i<readEls.length){hl(i);setTimeout(step,1300);} else stopRead(); }; setTimeout(step,1300); return; }
    const next=()=>{ if(!reading||i>=readEls.length){ stopRead(); return; } hl(i); const u=new SpeechSynthesisUtterance(readEls[i].innerText.trim());
      u.lang='pt-BR'; u.rate=prefs.speed; u.onend=()=>{i++;next();}; u.onerror=()=>{i++;next();}; try{synth.speak(u);}catch{i++;next();} };
    next(); toast('Lendo…');
  }
  function stopRead() { reading=false; try{window.speechSynthesis&&window.speechSynthesis.cancel();}catch{} readEls.forEach(e=>e.style.background=''); $('a-read').classList.remove('on'); }
  $('a-read').onclick = () => reading ? stopRead() : readPage();

  const KB = [
    { k:['inscri','prazo','ate quando','data','quando'], a:'Procure a seção de inscrição/edital para datas e prazos. No produto final respondo com base nos documentos oficiais da página.' },
    { k:['taxa','valor','custo','isen','preco'], a:'Valores e isenção costumam estar no edital. Aqui é um exemplo; a resposta final vem do RAG sobre os documentos.' },
    { k:['bolsa','auxilio','financ'], a:'Bolsas e auxílios geralmente ficam em “Para o estudante” ou no edital de bolsas. Resposta final via back-end RAG.' },
    { k:['contato','telefone','email','secretaria'], a:'O contato costuma estar no rodapé da página. Resposta final via back-end RAG.' },
  ];
  function answer(q){ const qn=norm(q); let best=null,h0=0; for(const it of KB){ const h=it.k.filter(k=>qn.includes(norm(k))).length; if(h>h0){h0=h;best=it;} }
    return best?best.a:'No produto final respondo com base nos documentos oficiais desta página (RAG). Este modelo é só um exemplo.'; }
  function ask() { const q=$('ask').value.trim(); if(!q) return; const log=$('qa');
    const me=document.createElement('div'); me.className='qa me'; me.textContent=q; log.appendChild(me);
    const a=document.createElement('div'); a.className='qa dor'; a.innerHTML=esc(answer(q))+'<span class="src">🟠 exemplo · back-end RAG planejado</span>'; log.appendChild(a); $('ask').value=''; a.scrollIntoView({block:'nearest'}); }
  $('ask-go').onclick = ask; $('ask').addEventListener('keydown', e=>{ if(e.key==='Enter') ask(); });

  /* ---------- Execução: guia passo a passo nos formulários ---------- */
  let fStep=-1, fFields=[];
  function startForm() {
    open(false); const fields=[...document.querySelectorAll('input:not([type=hidden]):not([type=submit]):not([type=button]), select, textarea')].filter(el=>el.offsetParent!==null);
    if (!fields.length) { toast('Nenhum campo de formulário visível nesta página.'); return; }
    fFields=fields.slice(0,12); fStep=-1; stepForm(); window.addEventListener('keydown', fKey, true);
  }
  function labelFor(el){ let t=''; if(el.id){ const l=document.querySelector(`label[for="${CSS.escape(el.id)}"]`); if(l)t=l.innerText.trim(); }
    if(!t) t=el.closest('label')?.innerText.trim()||el.getAttribute('aria-label')||el.getAttribute('placeholder')||el.name||'este campo'; return t.replace(/\s+/g,' ').slice(0,60); }
  function clearForm(){ if(fFields[fStep]) fFields[fStep].style.outline=''; hint.style.display='none'; stopRead(); fStep=-1; window.removeEventListener('keydown',fKey,true); }
  function fKey(e){ if(fStep<0) return; if(e.key==='Enter'&&!/^(BUTTON)$/.test(e.target.tagName)){e.preventDefault();stepForm();} else if(e.key==='Escape'){clearForm();toast('Guia encerrado.');} }
  function stepForm() {
    if (fFields[fStep]) fFields[fStep].style.outline='';
    fStep++;
    if (fStep>=fFields.length) { hint.style.display='block'; hint.innerHTML='✓ Campos percorridos. Revise e envie quando quiser. <kbd>Esc</kbd> fecha.'; toast('Guia concluído.'); window.removeEventListener('keydown',fKey,true); return; }
    const el=fFields[fStep]; el.style.outline='4px solid var(--exec)'; el.style.outlineOffset='3px';
    el.scrollIntoView({block:'center',behavior:'smooth'}); try{el.focus({preventScroll:true});}catch{}
    const msg=`Campo ${fStep+1}/${fFields.length}: ${labelFor(el)}`;
    hint.style.display='block'; hint.innerHTML=`<b>${esc(msg)}</b> · <kbd>Enter</kbd> próximo · <kbd>Esc</kbd> sai`;
    try{ const s=window.speechSynthesis; if(s&&typeof SpeechSynthesisUtterance!=='undefined'){ s.cancel(); const u=new SpeechSynthesisUtterance(msg); u.lang='pt-BR'; u.rate=prefs.speed; s.speak(u);} }catch{}
  }
  $('a-form').onclick = startForm;

  /* ---------- eventos globais ---------- */
  $('go').onclick = () => suggest($('q').value);
  $('mic').onclick = listen;
  $('q').addEventListener('keydown', e => { if(e.key==='Enter') suggest($('q').value); e.stopPropagation(); });
  panel.addEventListener('keydown', e => { if(e.key==='Escape' && !guideS && fStep<0) open(false);
    if(/^[1-4]$/.test(e.key) && e.target.id!=='q' && e.target.id!=='ask') opts.children[+e.key-1]?.click(); });
  window.addEventListener('keydown', e => { if(e.altKey && e.key.toLowerCase()==='v'){ e.preventDefault(); open(true); listen(); } });
  try { chrome.storage.onChanged.addListener(c => { if(c.warmthModel) nnModel=c.warmthModel.newValue; if(c.reiaPrefs && c.reiaPrefs.newValue){ prefs={...DEF,...c.reiaPrefs.newValue}; applyAll(); } }); } catch {}

  /* ---------- init ---------- */
  (async () => {
    try { const s = await chrome.storage.local.get('reiaPrefs'); if (s.reiaPrefs) prefs={...DEF, ...s.reiaPrefs}; } catch {}
    applyAll(); loadTopicNet();
  })();
})();
