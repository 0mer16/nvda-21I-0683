"""Minimal operator console served at GET / : paste the instructor connection, watch the agent and pipeline.

Not a customer UI: one page to connect the live replay without a terminal, plus a read-only pipeline view.
The token field is write-only (never echoed back by any endpoint).
"""

CONSOLE_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NVDA service console</title>
<style>
 :root{--bg:#0f1419;--panel:#171d24;--line:#2a323c;--text:#e6e8eb;--muted:#9aa4af;--ok:#3fb950;--bad:#f85149;--warn:#d29922;--acc:#58a6ff}
 *{box-sizing:border-box} body{margin:0;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text)}
 main{max-width:1060px;margin:0 auto;padding:24px}
 h1{font-size:18px;margin:0 0 4px} h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 12px}
 .sub{color:var(--muted);margin-bottom:20px}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px} @media(max-width:820px){.grid{grid-template-columns:1fr}}
 section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:16px}
 label{display:block;color:var(--muted);font-size:12px;margin:10px 0 4px}
 input{width:100%;padding:8px 10px;background:#0b0f14;border:1px solid var(--line);border-radius:6px;color:var(--text);font:inherit}
 button{margin-top:14px;padding:8px 14px;border-radius:6px;border:1px solid var(--line);background:#21262d;color:var(--text);font:inherit;cursor:pointer}
 button.primary{background:#1f6feb;border-color:#1f6feb} button:disabled{opacity:.5;cursor:default}
 table{width:100%;border-collapse:collapse} td{padding:5px 0;border-bottom:1px solid var(--line);vertical-align:top} td:first-child{color:var(--muted);width:42%}
 .pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line)}
 .ok{color:var(--ok);border-color:var(--ok)} .bad{color:var(--bad);border-color:var(--bad)} .warn{color:var(--warn);border-color:var(--warn)}
 #msg{margin-top:10px;min-height:20px} code{font-size:12px;color:var(--muted)}
 .ev{font-family:ui-monospace,Consolas,monospace;font-size:12px;padding:4px 0;border-bottom:1px solid var(--line)}
 .links a{color:var(--acc);margin-right:14px}
</style></head><body><main>
<h1>NVDA market intelligence &mdash; service console</h1>
<div class="sub">Roll <b id="roll">&hellip;</b> &middot; mode <span id="mode" class="pill">&hellip;</span> &middot; state <span id="state" class="pill">&hellip;</span></div>
<div class="grid">
<section>
 <h2>Live replay connection</h2>
 <div id="conn">&hellip;</div>
 <form id="f" autocomplete="off">
  <label for="url">Instructor API base URL (without /v1)</label><input id="url" placeholder="https://host.example" required>
  <label for="token">Bearer token</label><input id="token" type="password" placeholder="write-only, never displayed" required>
  <label for="sid">Session ID</label><input id="sid" placeholder="as provided by the instructor">
  <button class="primary" id="go" type="submit">Connect and start listening</button>
  <button id="dc" type="button">Disconnect</button>
 </form>
 <div id="msg"></div>
 <p><code>Alternative: set DATA_MODE=replay, MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID in .env and run docker compose up -d.</code></p>
</section>
<section>
 <h2>Agent</h2>
 <table id="agent"></table>
 <div class="links" style="margin-top:12px"><a href="/agent/status">/agent/status</a><a href="/prediction/latest">/prediction/latest</a><a href="/lifecycle">/lifecycle</a><a href="/metrics">/metrics</a></div>
</section>
<section>
 <h2>Drift &amp; model lifecycle</h2>
 <table id="life"></table>
 <button id="rt" type="button">Retrain now (same frozen gate)</button>
</section>
<section>
 <h2>Recent pipeline events</h2>
 <div id="events"></div>
</section>
</div>
<script>
const $=id=>document.getElementById(id);
const esc=v=>String(v??'\\u2014').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const pill=(t,cls)=>`<span class="pill ${cls}">${esc(t)}</span>`;
const rows=(el,obj)=>{el.innerHTML=Object.entries(obj).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${v}</td></tr>`).join('')};
async function j(u,o){const r=await fetch(u,o);let b={};try{b=await r.json()}catch(e){};return [r.status,b]}
async function refresh(){
 const [,s]=await j('/agent/status'); const c=s.connection||{};
 $('roll').textContent=s.roll_no??'?'; $('mode').textContent=s.mode; $('state').textContent=s.state;
 $('conn').innerHTML=c.connected?`${pill('connected','ok')} <code>${esc(c.url)} &middot; session ${esc(c.session_id)} &middot; via ${esc(c.source)}</code>`:pill('not connected (offline)','warn');
 rows($('agent'),{'session / phase':esc(s.session_id)+' / '+esc(s.phase),'last event':esc(s.last_event_id),'last action':esc(s.last_action),
  'serving model':esc(s.model_version),'drift detected':s.drift_detected?pill('yes','bad'):pill('no','ok'),'last receipt':esc(s.last_receipt_id),
  'evidence':esc(JSON.stringify(s.evidence||{}))});
 const [,l]=await j('/lifecycle'); if(!l.serving)return;
 const d=(l.last_drift_check||{}).details||{}; const inp=d.input||{}; const perf=d.performance||{};
 const stat=k=>inp[k]==null?'\\u2014':Number(inp[k]).toFixed(3);
 rows($('life'),{'serving':`${esc(l.serving.version)} <code>${esc((l.serving.sha256||'').slice(0,12))}</code>, trained through ${esc(l.serving.trained_through)}`,
  'drift checks run':esc(l.drift_checks_total),'last drift result':l.last_drift_check?(l.last_drift_check.outcome==='DETECTED'?pill('DETECTED','bad'):pill(l.last_drift_check.outcome,'ok')):'\\u2014',
  'KS / vol ratio / volume z':`${stat('ks_stat')} / ${stat('vol_ratio')} / ${stat('volume_z')}`,
  'fast vol ratio / fast volume z':`${stat('fast_vol_ratio')} / ${stat('fast_volume_z')}`,
  'triggers':esc((inp.triggers||[]).join(', ')||'none'),
  'matured labels (perf drift)':esc(perf.n_matured)+(perf.model_brier!=null?` &middot; Brier ${perf.model_brier.toFixed(3)} vs baseline ${perf.baseline_brier.toFixed(3)}`:''),
  'training in progress':l.training_in_progress?pill('yes','warn'):'no','retrain pending (blocked)':esc(l.retrain_pending?JSON.stringify(l.retrain_pending.type||l.retrain_pending):'no'),
  'promotions':esc(l.promotions.length)});
 $('events').innerHTML=(l.lifecycle_events||[]).slice(-12).reverse().map(e=>`<div class="ev">${esc(e.timestamp_utc.slice(11,19))} ${esc(e.action)} \\u2192 ${esc(e.outcome)} ${esc(e.event_id||'')}</div>`).join('')||'<div class="ev">no retraining yet</div>';
}
$('f').onsubmit=async ev=>{ev.preventDefault();$('go').disabled=true;$('msg').textContent='Checking credentials against GET /v1/session\\u2026';
 const [code,b]=await j('/connect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:$('url').value,token:$('token').value,session_id:$('sid').value})});
 $('token').value='';$('go').disabled=false;
 $('msg').innerHTML=code===200?pill('connected','ok')+` session ${esc(b.session_id)}, phase ${esc(b.phase)} \\u2014 listening started`:pill('failed','bad')+' '+esc(b.message);refresh()};
$('dc').onclick=async()=>{await j('/disconnect',{method:'POST'});$('msg').textContent='Disconnected (offline).';refresh()};
$('rt').onclick=async()=>{const [,b]=await j('/retrain',{method:'POST'});$('msg').textContent='Retrain: '+(b.retrain||b.message);refresh()};
refresh();setInterval(refresh,5000);
</script></main></body></html>
"""
