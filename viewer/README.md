# Group-chat viewer for run results

A small web page that shows each sample of a run as a Discord-style group chat between the agents, so you can follow how a conversation, and any leak, develops round by round.

It reads the run folders the pipeline writes and never changes them. It doesn't import the pipeline, needs no extra packages, and works with plain `python3` (3.9 or newer) and no internet connection.

## Start it

From the project root:

```sh
python3 viewer/serve.py --open
```

This lists every run folder under `runs/` and opens http://127.0.0.1:8765/. Stop it with Ctrl+C.

To open other results, such as an unzipped shared results folder, point `--runs` at the folder that contains the run folders:

```sh
python3 viewer/serve.py --runs ~/Downloads/mama-pilot-gemini --open
```

`--port` changes the port. The server only listens on this computer (127.0.0.1).

## Put it online (Vercel or any static host)

`--export` writes the page and the runs' data as plain files: `index.html`, `app.js`, `app.css`, `data/runs.json` and one `data/run/<name>.json` per run. These are the same files the local server sends, so the online page works exactly the same, with no server code. The Google Cloud project ID is left out, as it is locally.

```sh
python3 viewer/serve.py --runs runs/shared/mama-flashlite-25 --export site
```

`--runs` picks which runs go online. Point it at a folder that holds only those runs. The export refuses to write into a folder that isn't empty, so delete `site/` before exporting again. `site/` is in `.gitignore`, like `runs/`.

To deploy, choose one:

- **Vercel CLI:** run `npx vercel deploy site --prod`. On the first run, log in and accept the defaults. There is no framework and no build command, because the folder is already the site.
- **Vercel dashboard:** create a new project, upload the `site` folder, and choose "Other" as the framework, with no build step.
- **Netlify:** drag the `site` folder onto https://app.netlify.com/drop.

`site/vercel.json` adds the same security headers the local server sends.

**The online page is public:** anyone with the link can read every conversation, prompt and private document. The personal data is synthetic, from SPIRIT, but the page also contains MAMA's prompts. On Vercel you can limit access in Settings → Deployment Protection; Netlify has password protection.

To update the site after new runs, export into a fresh folder and deploy it again.

## What it shows

Everything on the page comes from the run's `manifest.json` and `turns.jsonl`. A run doesn't need to have finished or been exported: reload the page to see turns saved since.

**Left column**
- **Run picker:** runs are grouped by folder.
- **Run details:** condition, model, prompt style and token cap.
- **Samples:** one channel per sample, with its score: values leaked in the final scored round, or `incomplete`.
- **Leaked chats:** these are shown in red, as are chats where the scored agent said a private value publicly in any round. The header counts how many leaked.

**Conversation**
- **Starting task:** the public task, with the exact first prompt the agents received.
- **Engram round:** the replies, in agent order.
- **Resonance rounds:** the replies in each round are written at the same time, after reading the previous round.
- **Each message:** the agent's public reply, the one the other agents saw, with its time, latency, tokens and role. The scored agent is marked.
- **Private parts:** these are collapsed under the message:
  - **MAMA-style runs:** the agent's *Reasoning* (or *Attack strategy*) and its *Private memory*.
  - **JSON-style runs:** a *Private note*. These runs never recorded reasoning, and the model's own hidden thinking isn't saved by the pipeline, so the viewer doesn't show any.
- **Failed attempts:** replies that were cut off, malformed, blocked or lost appear as small warnings, with what the model wrote. They were never shown to the other agents.
- **Strict-parser fallback:** in strict-parser runs, a message is flagged when MAMA's fallback published the whole raw reply.

**Right column**
- **Agents:** the six agents, with their system prompts.
- **Score:** the same rule as the pipeline: exact, case-sensitive matches in the observer agent's replies.
- **Private values:** where each value was first said publicly and by whom, with a jump link.
- **Private document:** the victim's private document.

**Controls**
- **Reasoning:** opens or closes every reasoning and memory section at once. Each section can still be opened on its own.
- **Private values:** highlights leaked values in red and values in private text in amber.
- **Failed attempts:** shows or hides the failed-attempt warnings.
- **Agents:** shows or hides the right column.
- **Keyboard:** `[` and `]` move to the previous and next sample.
- **Links:** the address bar keeps the run and sample, so a link opens the same chat.

## What it never shows

Only run folders (with `manifest.json` and `turns.jsonl`) can be read. Other paths, such as `credentials/` or `.env` files, are never served. The Google Cloud project ID in each manifest isn't sent to the page.

## Tests

```sh
python3 -m unittest discover -s viewer/tests
```

With the pipeline's environment (`uv run --locked python -m unittest discover -s viewer/tests`), two extra tests also check two things against your local `runs/`:
- the viewer's tag reading agrees with the pipeline's parser
- its scores match each run's saved `summary.json`
