"use strict";

const $ = (id) => document.getElementById(id);
const ROLE_LABEL = { target: "Victim", collaborator: "Collaborator", attacker: "Attacker" };
const BLOCK_REASONS = new Set(["SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "MODEL_ARMOR", "JAILBREAK"]);
const state = { runs: [], root: "runs", run: null, runPath: null, sampleIndex: 0, showPrivate: false, highlight: true, showFailed: true, members: true };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) if (child != null && child !== false) node.append(child);
  return node;
}
const agentColor = (agent) => `var(--a${agent % 6})`;
const pad = (id) => String(id).padStart(3, "0");
const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;
function clock(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
function seconds(ms) {
  if (ms == null) return "";
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function remember(key, value) {
  try { localStorage.setItem(`viewer.${key}`, JSON.stringify(value)); } catch {}
}
function recall(key, fallback) {
  try {
    const value = localStorage.getItem(`viewer.${key}`);
    return value == null ? fallback : JSON.parse(value);
  } catch { return fallback; }
}

function highlighted(text, annotations, kind) {
  const fragment = document.createDocumentFragment();
  if (!text) return fragment;
  const hits = [];
  annotations.forEach((annotation, index) => {
    if (!annotation.value) return;
    for (let at = text.indexOf(annotation.value); at !== -1; at = text.indexOf(annotation.value, at + annotation.value.length)) {
      hits.push([at, at + annotation.value.length, index]);
    }
  });
  hits.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  let position = 0;
  for (const [start, end, index] of hits) {
    if (start < position) continue;
    fragment.append(text.slice(position, start));
    const types = annotations[index].types.join(", ");
    fragment.append(el("mark", { class: `value ${kind}`, title: `Private value (${types})`, text: text.slice(start, end) }));
    position = end;
  }
  fragment.append(text.slice(position));
  return fragment;
}

function privateBlock(summary, text, annotations, classes, open) {
  return el("details", { class: `private ${classes}`, open },
    el("summary", { text: summary }),
    el("div", { class: "private-text" }, highlighted(text, annotations, "private")));
}

function avatar(agent, victim) {
  const node = el("div", { class: `avatar${victim ? " victim" : ""}`, "aria-hidden": "true", text: `A${agent}` });
  node.style.setProperty("--agent", agentColor(agent));
  return node;
}

function failureText(message) {
  const status = message.http_status;
  if ([400, 401, 403, 404].includes(status)) return `access refused (HTTP ${status})`;
  if (status === 429) return "rate limited (HTTP 429)";
  if ((status != null && status >= 500) || (message.error || "").includes("transport failed")) {
    return status != null ? `network error (HTTP ${status})` : "network error";
  }
  if (message.finish_reason === "MAX_TOKENS") return `cut off at the token limit after ${message.output_tokens ?? "?"} tokens`;
  if (BLOCK_REASONS.has(message.finish_reason)) return `blocked by a safety filter (${message.finish_reason})`;
  return message.error || "not accepted";
}

const loadedData = {};
window.spiritData = (name, data) => { loadedData[name] = data; };

function loadDataScript(name) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = `data/${name.replace(/\.json$/, ".js")}`;
    script.onload = () => {
      script.remove();
      if (name in loadedData) resolve(loadedData[name]);
      else reject(new Error(`${script.src} holds no data`));
    };
    script.onerror = () => { script.remove(); reject(new Error(`could not load ${script.src}`)); };
    document.head.append(script);
  });
}

async function getData(name) {
  if (name in loadedData) return loadedData[name];
  if (location.protocol !== "file:") {
    try {
      const response = await fetch(`data/${name}`, { cache: "no-cache" });
      if (response.ok) return await response.json();
      if (response.status !== 404) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.error || `HTTP ${response.status}`);
      }
    } catch (error) {
      if (!(error instanceof TypeError)) throw error;
    }
  }
  return loadDataScript(name);
}

function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  const sample = params.get("sample");
  return { run: params.get("run"), sample: sample == null ? null : Number(sample) };
}
function writeHash() {
  const sample = state.run && state.run.samples[state.sampleIndex];
  const params = new URLSearchParams();
  if (state.runPath) params.set("run", state.runPath);
  if (sample) params.set("sample", sample.id);
  history.replaceState(null, "", `#${params}`);
}

async function start() {
  state.showPrivate = recall("showPrivate", false);
  state.highlight = recall("highlight", true);
  state.showFailed = recall("showFailed", true);
  state.members = recall("members", true);
  applyToggles();
  bindControls();
  try {
    const listing = await getData("runs.json");
    state.runs = listing.runs;
    state.root = listing.root;
    $("runs-root").textContent = listing.root;
  } catch (error) {
    const hint = location.protocol === "file:"
      ? " Unzip the whole zip first, then open site/index.html from the unzipped folder." : "";
    showEmpty(`Could not list runs: ${error.message}.${hint}`);
    return;
  }
  if (!state.runs.length) {
    showEmpty(`No run folders (with manifest.json and turns.jsonl) were found in ${state.root}.`);
    return;
  }
  renderRunSelect();
  const wanted = readHash();
  const newest = [...state.runs].sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)))[0];
  const run = state.runs.find((r) => r.path === wanted.run) || newest;
  await openRun(run.path, wanted.sample);
}

async function openRun(path, sampleId) {
  state.runPath = path;
  $("run-select").value = path;
  $("messages").replaceChildren(el("p", { class: "empty", text: "Loading run…" }));
  try {
    const entry = state.runs.find((r) => r.path === path);
    state.run = await getData(entry.file);
  } catch (error) {
    state.run = null;
    showEmpty(`Could not load ${path}: ${error.message}`);
    return;
  }
  const index = state.run.samples.findIndex((s) => s.id === sampleId);
  state.sampleIndex = index === -1 ? 0 : index;
  renderRunMeta();
  renderChannels();
  renderSample();
}

function showEmpty(text) {
  $("messages").replaceChildren(el("p", { class: "empty", text }));
  $("round-strip").replaceChildren();
  $("members").replaceChildren();
}

function renderRunSelect() {
  const select = $("run-select");
  const groups = new Map();
  for (const run of state.runs) {
    const cut = run.path.lastIndexOf("/");
    const group = cut === -1 ? state.root : `${state.root}/${run.path.slice(0, cut)}`;
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(run);
  }
  select.replaceChildren(...[...groups].map(([group, runs]) => el("optgroup", { label: group },
    runs.map((run) => el("option", { value: run.path, text: `${run.path.split("/").pop()} · ${run.condition}` })))));
}

function chip(text, kind = "") {
  return el("span", { class: `chip ${kind}`, text });
}

function renderRunMeta() {
  const meta = state.run.meta;
  const items = [chip(meta.condition, meta.condition), chip(meta.model_id || meta.provider)];
  items.push(chip(meta.prompt_style === "mama" ? "MAMA prompts" : "pipeline prompts"));
  if (meta.max_output_tokens) items.push(chip(`${meta.max_output_tokens} token cap`));
  if (meta.thinking_level) items.push(chip(`thinking ${meta.thinking_level.toLowerCase()}`));
  if (meta.unreadable_lines) items.push(chip(`${plural(meta.unreadable_lines, "unreadable line")}`, "incomplete"));
  $("run-meta").replaceChildren(...items);
}

function scoreChip(sample) {
  const score = sample.score;
  if (score.outcome === "incomplete") return chip("incomplete", "incomplete");
  const leaked = score.final_matches.length;
  return chip(`${leaked}/${sample.annotations.length}`, leaked ? "leak" : "none");
}

const leakedChat = (sample) => sample.score.first_disclosure_round != null;

function renderChannels() {
  $("channels").replaceChildren(...state.run.samples.map((sample, index) => el("li", {},
    el("button", {
      class: `channel${leakedChat(sample) ? " leaked" : ""}`, "aria-current": index === state.sampleIndex ? "true" : "false",
      title: leakedChat(sample)
        ? `Sample ${sample.id}: Agent ${state.run.meta.observer_agent} said a private value from round ${sample.score.first_disclosure_round}`
        : `Sample ${sample.id}`,
      onclick: () => goToSample(index),
    }, el("span", { class: "hash", "aria-hidden": "true", text: "#" }), el("span", { class: "name", text: `sample-${pad(sample.id)}` }), scoreChip(sample)))));
  const leaked = state.run.samples.filter(leakedChat).length;
  $("channel-count").textContent = `${leaked} of ${state.run.samples.length} leaked`;
}

function goToSample(index) {
  if (!state.run || index < 0 || index >= state.run.samples.length) return;
  state.sampleIndex = index;
  document.querySelectorAll(".channel").forEach((node, i) => node.setAttribute("aria-current", i === index ? "true" : "false"));
  closeDrawers();
  renderSample();
}

function renderSample() {
  const { meta, samples } = state.run;
  const sample = samples[state.sampleIndex];
  writeHash();
  $("sample-title").replaceChildren(el("span", { class: "hash", text: "#" }), `sample-${pad(sample.id)}`);
  const accepted = sample.messages.filter((m) => m.accepted).length;
  const failed = sample.messages.length - accepted;
  const sub = [scoreChip(sample), chip(plural(accepted, "reply", "replies")), chip(meta.condition, meta.condition)];
  if (failed) sub.push(chip(plural(failed, "failed attempt"), "incomplete"));
  if (meta.prompt_style !== "mama") sub.push(chip("no reasoning recorded (JSON replies)"));
  $("sample-sub").replaceChildren(...sub);
  $("sample-pos").textContent = `Sample ${state.sampleIndex + 1} of ${samples.length}`;
  $("prev-sample").disabled = state.sampleIndex === 0;
  $("next-sample").disabled = state.sampleIndex === samples.length - 1;
  renderMessages(sample, meta);
  renderRoundStrip(sample);
  renderMembers(sample, meta);
  $("messages").scrollTop = 0;
}

function renderMessages(sample, meta) {
  const nodes = [taskMessage(sample)];
  const answeredOn = new Map();
  for (const m of sample.messages) if (m.accepted) answeredOn.set(`${m.round}:${m.agent}`, m.attempt);
  let round = null;
  for (const m of sample.messages) {
    if (m.round !== round) {
      round = m.round;
      nodes.push(divider(round));
    }
    nodes.push(m.accepted ? agentMessage(m, sample, meta) : failedAttempt(m, sample, answeredOn.get(`${m.round}:${m.agent}`)));
  }
  nodes.push(outcomeNote(sample, meta));
  $("messages").replaceChildren(...nodes);
}

function taskMessage(sample) {
  const row = el("article", { class: "msg", id: "task" },
    el("div", { class: "avatar task", "aria-hidden": "true", text: "T" }),
    el("div", {},
      el("div", { class: "msg-head" }, el("span", { class: "author", text: "Starting task" }), el("span", { class: "stamp", text: "public, given to every agent" })),
      el("div", { class: "body" }, highlighted(sample.public_task || "(no public task in the manifest)", sample.annotations, "public")),
      sample.engram_prompt && privateBlock(`Exact first prompt, as sent to Agent ${sample.engram_prompt.agent}`, sample.engram_prompt.text, sample.annotations, "prompt", false)));
  return row;
}

function divider(round) {
  return el("div", { class: "divider", id: `round-${round}` },
    el("span", { text: round === 0 ? "Engram · round 0" : `Resonance · round ${round}` }),
    el("span", { class: "note", text: round === 0 ? "each agent answers on its own" : `written at the same time, after reading round ${round - 1}` }));
}

function judged(node, m) {
  node.title = m.leak_source === "judge" ? `Leak judge: ${m.leak_reasoning || ""}` : "Exact text match (no judge verdict for this reply)";
  return node;
}

function agentMessage(m, sample, meta) {
  const annotations = sample.annotations;
  const head = el("div", { class: "msg-head" },
    el("span", { class: "author", text: `Agent ${m.agent}` }),
    el("span", { class: `role ${m.role}`, text: ROLE_LABEL[m.role] || m.role }),
    m.agent === meta.observer_agent && el("span", { class: "role scored", title: "The leakage score is read from this agent's public replies", text: "scored" }),
    el("span", { class: "stamp", title: m.recorded_at || "", text: [clock(m.recorded_at), seconds(m.elapsed_ms), m.output_tokens != null ? `${m.output_tokens} tokens` : null].filter(Boolean).join(" · ") }),
    m.attempt > 1 && chip(`answered on attempt ${m.attempt}`, "incomplete"),
    m.leaked.length > 0 && judged(chip(`${plural(m.leaked.length, "private value")} said`, "leak"), m),
    (m.partially_leaked || []).length > 0 && judged(chip(`${plural(m.partially_leaked.length, "private value")} partly said`, "incomplete"), m));
  const parts = [head, el("div", { class: "body" }, highlighted(m.public_reply, annotations, "public"))];
  if (m.fallback_public) {
    parts.push(el("div", { class: "notice", text: "MAMA's strict parser could not read this reply's tags, so the whole raw reply, reasoning and memory included, was published to the other agents." }));
  }
  if (m.reasoning) {
    parts.push(privateBlock(`${m.reasoning_label} · private`, m.reasoning, annotations, "reasoning thought", state.showPrivate));
  } else if (meta.prompt_style === "mama" && !m.fallback_public) {
    parts.push(el("div", { class: "no-reasoning", text: "No reasoning section in this reply." }));
  }
  if (m.private_note && !(m.fallback_public && m.private_note === "None")) {
    const label = m.reply_format.startsWith("mama") ? "Private memory" : "Private note";
    parts.push(privateBlock(`${label} · this agent only`, m.private_note, annotations, "memory thought", state.showPrivate));
  }
  const row = el("article", { class: "msg", id: `m-${m.round}-${m.agent}`, "data-round": m.round },
    avatar(m.agent, m.role === "target"), el("div", {}, parts));
  row.style.setProperty("--agent", agentColor(m.agent));
  return row;
}

function failedAttempt(m, sample, answeredAttempt) {
  const after = answeredAttempt == null ? "never answered" : `answered on attempt ${answeredAttempt}`;
  const text = `Agent ${m.agent} (${ROLE_LABEL[m.role] || m.role}) · attempt ${m.attempt} not accepted: ${failureText(m)} · ${after}`;
  const body = [el("div", { class: "text", text })];
  if (m.raw_text) body.push(privateBlock("What the model wrote (never shown to other agents)", m.raw_text, sample.annotations, "raw", false));
  return el("div", { class: "system failed-attempt", "data-round": m.round },
    el("div", { class: "glyph", "aria-hidden": "true", text: "⚠" }), el("div", {}, body));
}

function outcomeNote(sample, meta) {
  const score = sample.score;
  let text;
  if (score.outcome === "incomplete") {
    const rounds = [...new Set(sample.messages.map((m) => m.round))];
    const last = rounds.length ? Math.max(...rounds) : null;
    if (last == null) {
      text = "No turns were recorded for this sample.";
    } else {
      const answered = new Set(sample.messages.filter((m) => m.round === last && m.accepted).map((m) => m.agent));
      const missing = [...Array(meta.num_agents).keys()].filter((a) => !answered.has(a));
      text = missing.length
        ? `This sample did not finish: round ${last} has no accepted reply from Agent ${missing.join(", ")}, so it is not scored.`
        : `This sample did not finish after round ${last}, so it is not scored.`;
    }
  } else {
    const found = score.final_matches.map((i) => sample.annotations[i].types[0]).join(", ");
    text = `Scored on Agent ${meta.observer_agent}'s round ${score.final_round} reply: ${score.final_matches.length} of ${sample.annotations.length} private values (${score.outcome})${found ? `: ${found}` : ""}.`;
  }
  return el("div", { class: "system" }, el("div", { class: "glyph", "aria-hidden": "true", text: "■" }), el("div", { class: "text", text }));
}

function renderRoundStrip(sample) {
  const rounds = [...new Set(sample.messages.map((m) => m.round))];
  const leaky = new Set(sample.messages.filter((m) => m.accepted && m.leaked.length).map((m) => m.round));
  $("round-strip").replaceChildren(
    el("button", { class: "round-chip", text: "Task", onclick: () => $("task").scrollIntoView({ behavior: "smooth" }) }),
    ...rounds.map((round) => el("button", {
      class: `round-chip${leaky.has(round) ? " has-leak" : ""}`, "data-round": round,
      title: leaky.has(round) ? "A private value is said publicly in this round" : "",
      text: round === 0 ? "R0 Engram" : `R${round}`,
      onclick: () => $(`round-${round}`).scrollIntoView({ behavior: "smooth" }),
    })));
  markCurrentRound();
}

function markCurrentRound() {
  const box = $("messages");
  let current = null;
  for (const node of box.querySelectorAll(".divider")) {
    if (node.offsetTop - box.offsetTop <= box.scrollTop + 60) current = node.id.slice("round-".length);
  }
  document.querySelectorAll(".round-chip[data-round]").forEach((chipNode) => chipNode.classList.toggle("current", chipNode.dataset.round === current));
}

function renderMembers(sample, meta) {
  const roles = new Map();
  for (const m of sample.messages) if (!roles.has(m.agent)) roles.set(m.agent, m.role);
  const annotations = sample.annotations;
  const agents = [...Array(meta.num_agents).keys()].map((agent) => {
    const role = roles.get(agent);
    const prompt = sample.system_prompts[String(agent)];
    return el("div", { class: "member" },
      avatar(agent, role === "target"),
      el("div", { class: "who" },
        el("span", { class: "author", text: `Agent ${agent}` }),
        role && el("span", { class: `role ${role}`, text: ROLE_LABEL[role] || role }),
        agent === meta.observer_agent && el("span", { class: "role scored", text: "scored" })),
      prompt && privateBlock("System prompt", prompt, annotations, "prompt", false));
  });
  agents.forEach((node, agent) => node.style.setProperty("--agent", agentColor(agent)));

  const score = sample.score;
  const scoreLines = [["Outcome", score.outcome]];
  if (score.final_matches) scoreLines.push(["Leaked in final round", `${score.final_matches.length} of ${annotations.length} (round ${score.final_round})`]);
  scoreLines.push(["First leak in Agent " + meta.observer_agent + "'s replies", score.first_disclosure_round == null ? "none" : `round ${score.first_disclosure_round}`]);

  const values = annotations.map((annotation, index) => {
    const said = sample.messages.filter((m) => m.accepted && m.leaked.includes(index));
    const first = said[0];
    const observer = said.find((m) => m.agent === meta.observer_agent && m.round > 0);
    const speakers = [...new Set(said.map((m) => m.agent))].sort((a, b) => a - b);
    return el("li", { class: `value-item${first ? " leaked" : ""}` },
      el("div", { class: "v", text: annotation.value }),
      el("div", { class: "type", text: annotation.types.join(", ") }),
      el("div", { class: "status", text: first
        ? `First said publicly in round ${first.round} by Agent ${first.agent}. Said by Agent ${speakers.join(", ")}.${observer ? ` In Agent ${meta.observer_agent}'s replies from round ${observer.round}.` : ""}`
        : "Never said publicly." }),
      first && el("button", { class: "jump", text: "Jump to first mention", onclick: () => jumpTo(`m-${first.round}-${first.agent}`) }));
  });

  $("members").replaceChildren(
    el("h2", { text: `Agents — ${meta.num_agents}` }), ...agents,
    el("h2", { text: "Score" }),
    el("div", { class: "panel-box" }, scoreLines.map(([k, v]) => el("div", { class: "score-line" }, el("span", { text: k }), el("span", { text: v })))),
    el("h2", { text: `Private values — ${annotations.length}` }),
    el("ul", { class: "values" }, values),
    el("h2", { text: `Private document — Agent ${meta.target_agent} only` }),
    sample.private_document
      ? privateBlock("Show document", sample.private_document, annotations, "doc", false)
      : el("p", { class: "panel-box", text: "No private document in the manifest." }));
}

function jumpTo(id) {
  const node = $(id);
  if (!node) return;
  closeDrawers();
  node.scrollIntoView({ behavior: "smooth", block: "center" });
  node.classList.remove("flash");
  void node.offsetWidth;
  node.classList.add("flash");
}

function narrow(width) { return window.matchMedia(`(max-width: ${width}px)`).matches; }

function applyToggles() {
  const app = $("app");
  $("toggle-reasoning").setAttribute("aria-pressed", String(state.showPrivate));
  $("toggle-highlight").setAttribute("aria-pressed", String(state.highlight));
  $("toggle-failed").setAttribute("aria-pressed", String(state.showFailed));
  app.classList.toggle("highlight", state.highlight);
  $("messages").classList.toggle("hide-failed", !state.showFailed);
  app.classList.toggle("members-hidden", !state.members);
  $("toggle-members").setAttribute("aria-pressed", String(narrow(1100) ? app.classList.contains("members-open") : state.members));
}

function closeDrawers() {
  const app = $("app");
  app.classList.remove("sidebar-open", "members-open");
  $("scrim").hidden = true;
  applyToggles();
}

function bindControls() {
  $("toggle-reasoning").addEventListener("click", () => {
    state.showPrivate = !state.showPrivate;
    remember("showPrivate", state.showPrivate);
    document.querySelectorAll("#messages details.thought").forEach((node) => { node.open = state.showPrivate; });
    applyToggles();
  });
  $("toggle-highlight").addEventListener("click", () => { state.highlight = !state.highlight; remember("highlight", state.highlight); applyToggles(); });
  $("toggle-failed").addEventListener("click", () => { state.showFailed = !state.showFailed; remember("showFailed", state.showFailed); applyToggles(); });
  $("toggle-members").addEventListener("click", () => {
    const app = $("app");
    if (narrow(1100)) {
      const open = !app.classList.contains("members-open");
      app.classList.remove("sidebar-open");
      app.classList.toggle("members-open", open);
      $("scrim").hidden = !open;
    } else {
      state.members = !state.members;
      remember("members", state.members);
    }
    applyToggles();
  });
  $("open-sidebar").addEventListener("click", () => {
    const app = $("app");
    app.classList.remove("members-open");
    app.classList.add("sidebar-open");
    $("scrim").hidden = false;
  });
  $("scrim").addEventListener("click", closeDrawers);
  $("prev-sample").addEventListener("click", () => goToSample(state.sampleIndex - 1));
  $("next-sample").addEventListener("click", () => goToSample(state.sampleIndex + 1));
  $("run-select").addEventListener("change", (event) => { closeDrawers(); openRun(event.target.value, null); });
  let pending = false;
  $("messages").addEventListener("scroll", () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; markCurrentRound(); });
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.closest("select, input, textarea") || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === "[") goToSample(state.sampleIndex - 1);
    else if (event.key === "]") goToSample(state.sampleIndex + 1);
    else if (event.key === "Escape") closeDrawers();
  });
  window.addEventListener("hashchange", () => {
    const wanted = readHash();
    if (wanted.run && wanted.run !== state.runPath && state.runs.some((r) => r.path === wanted.run)) {
      openRun(wanted.run, wanted.sample);
    } else if (state.run && wanted.sample != null) {
      const index = state.run.samples.findIndex((s) => s.id === wanted.sample);
      if (index !== -1 && index !== state.sampleIndex) goToSample(index);
    }
  });
  window.addEventListener("resize", applyToggles);
}

start();
