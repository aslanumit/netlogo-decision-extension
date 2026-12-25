# decision: fast decision models for NetLogo

Turtles do not chat with a language model here. They ask a fast **decision model**: it reads a turtle's situation once and gives a
probability for each of the options you name, without writing any text. On a laptop (Apple M5 Max) that takes about 30 milliseconds.

- **You describe, the model decides.** `decision:pick ["left" "straight" "right"]` returns one of your labels and nothing else;
  `decision:probabilities` returns how sure the model is of each.
- **Everything runs on your computer.** The extension downloads, starts and stops llama.cpp's `llama-server` itself. No Python, no account, no
  cloud.
- **Use a general decision model, or train your own.** The window Tools -> Decision Models lists general models that work here.
  A small language model trained for one NetLogo model works the same way: `demo/micro-sims/` has one for sheep.

The idea comes from decision models such as [Jev](https://vercel.com/i/what-is-jev) by TypeSafe AI and the open models that followed it.
They were made for software that has to choose quickly and often: which team gets a ticket, which button to press. Agents in a
simulation have to choose quickly and often too.

Status: MVP. Tested on an Apple Silicon Mac with NetLogo 7.1.0-alpha1 (the extension targets the
NetLogo 7.1 extension API). Windows and Linux code paths exist but are untested.

## Install

1. Download `decision-0.2.1.zip` from the
   [releases page](https://github.com/aslanumit/netlogo-decision-extension/releases), or build it with
   `sbt packageZip` (see Development).
2. Unzip it into a folder named `decision` inside NetLogo's extensions folder, so that you get
   `extensions/decision/decision.jar` and `extensions/decision/minimal-json-0.9.5.jar`:
   - macOS, per-user folder, NetLogo 7.0: `~/Library/Application Support/NetLogo/7.0/extensions/decision/`
   - macOS, per-user folder, NetLogo 7.1: `~/Library/Application Support/NetLogo/extensions/7.1/extensions/decision/`
     (checked with headless 7.1.0-alpha1; the GUI uses the same lookup code but hasn't been
     checked yet. The 7.0-style `.../NetLogo/7.1/extensions/` is not scanned by 7.1.)
   - or the `extensions/` folder inside the NetLogo installation, or a folder named `decision` next
     to your model file.
3. Start your model with `extensions [decision]`.

NetLogo 7.0 warns "created for a different version of the NetLogo Extension API ... 7.1" and then
tries to load the extension; 7.0 is not tested.

Headless (`netlogo-headless.sh`) searches the same folders, so no extra options are needed.

## Quick start

```netlogo
extensions [decision]

turtles-own [energy]

to setup
  clear-all
  decision:select-model "LiquidAI/d1-2B-GGUF:Q4_K_M"
  decision:context "A turtle walks on a grid. Which way does it go next?"
  create-turtles 10 [ set energy 10 ]
  reset-ticks
end

to go
  ask turtles [
    decision:describe-state (word "energy " energy ".")
    decision:include-properties ["heading" "pcolor"]
    let choice decision:pick ["left" "straight" "right"]
    if choice = "left" [ left 45 ]
    if choice = "right" [ right 45 ]
    fd 1
  ]
  tick
end
```

The first `setup` downloads `llama-server` and the model (1.1 GB). **Tools -> Decision Models** lists models that work with the
extension and downloads them (see [Decision Models window](#decision-models-window)).

The `demo/` folder in the zip has this as a working model (`Decision Demo.nlogox`) with the
BehaviorSpace experiments `smoke` and `timing`.

`demo/Wolf Sheep Decision.nlogox` is a copy of the Models Library's Wolf Sheep Predation with the
animals' random `move` replaced by a decision-model call:

- **Context:** before the sheep move, `go` sets `decision:context` to a short text saying the
  model is a sheep, how sheep gain and lose energy, and that it must pick the best heading. Wolves
  get a wolf version.
- **State:** each animal describes its energy and what it sees within 3 patches in each direction.
  Sheep see green patches and wolves; wolves see sheep.
- **Choice:** `decision:pick ["up" "right" "down" "left"]` gives the heading (0/90/180/270),
  then `fd 1`. The globals `sheep-picks` and `wolf-picks` count the picks of each heading.
- **Model:** the `model-name` chooser holds the general models of the Decision Models window, by default
  d1-2B. None of them was trained for this model. To add one, right-click the chooser, choose Edit, and
  add a line with the quoted reference or path.
- **Experiments:** `smoke` runs 3 ticks. `compare-models` runs every model for 100 ticks with three
  seeds each.

`decision:prompt` shows the context that is currently set. After `go` that is the wolf context,
even for a sheep. The model keeps the original's copyright and CC BY-NC-SA license (Info tab).

`demo/micro-sims/Wolf Sheep Predation - Decision.nlogox` is a copy of the Models Library's Wolf Sheep
Predation - Micro-Sims (Head & Wilensky), in which each animal tries out its moves in small simulations
of its surroundings. In the copy a language model can choose the moves instead:
`umitaslan/NetLogo-MicroSims-Sheep-0.8B-GGUF:BF16`, trained for the sheep on the best moves according to
those simulations. To run it:

1. Keep the three files of `demo/micro-sims/` in one folder. The model also uses NetLogo's LevelSpace
   extension, which comes with NetLogo.
2. Set `sheep-brain` to `decision model`, `wolf-brain` to `random` and `sheep-vision` to 5, and type
   `umitaslan/NetLogo-MicroSims-Sheep-0.8B-GGUF:BF16` into `decision-model`.
3. Leave the other settings as they are: the sheep model knows only these rules and this text.
4. Press `setup` (the first time, this downloads 1.6 GB) and `go`. A decision takes about 30 ms on an
   M5 Max, so a tick with 100 sheep takes about 3 s.

What the other settings do is in the model's Info tab. How the sheep model was trained and how well it does:
`docs/reports/2026-12-micro-sims-results.md`.

A fine-tuned model only works with the text it was trained on. Another context, other labels or another
layout of the state fall outside its training.

## Primitives

| Primitive | Kind | Context | What it does |
|---|---|---|---|
| `decision:select-model <string>` | command | any | Loads a model: a `.gguf` file path (`~/` means your home folder) or a Hugging Face reference. Starts `llama-server` and waits until it is ready. Calling it again with the model already loaded does nothing; a different model releases the old one. |
| `decision:set-server-path <string>` | command | any | Use this `llama-server` binary instead of the downloaded one. Call it before `select-model`. Relative paths are resolved against the model's folder. |
| `decision:context <string>` | command | any | Shared text put first in every prompt. |
| `decision:describe-state <string>` | command | turtle | This turtle's state text. Stays until set again. |
| `decision:include-properties <list of strings>` | command | turtle | Names of variables whose current values go into this turtle's prompt, e.g. `["xcor" "ycor" "color" "pcolor"]`. Turtle variables (built-in, `turtles-own`, breed variables) first, then the patch's. Case-insensitive. An unknown name is an error. |
| `decision:prompt` | reporter | turtle | The exact prompt text this turtle would send (for debugging). With a native decision model: the question on the first line, then the state (see [Native decision models](#native-decision-models)). |
| `decision:pick <list of strings>` | reporter | turtle | The label with the highest probability. Exact ties are broken with NetLogo's random number generator, so runs are reproducible under `random-seed`. |
| `decision:probabilities <list of strings>` | reporter | turtle | One probability per label, same order as the labels; they sum to 1. |
| `decision:capture-view` | command | any | Renders the whole view once, for later `decision:look` calls. See [Snapshots](#snapshots). |
| `decision:look <number>` | command | turtle | Stores this turtle's snapshot: what lies within that many patches in the captured view, turned so that the turtle faces up. Later `pick` / `probabilities` calls of the turtle send it. |
| `decision:forget-look` | command | turtle | Removes this turtle's snapshot. |
| `decision:export-look <string>` | command | turtle | Writes this turtle's snapshot to a PNG file. Relative paths are resolved against the model's folder. |
| `decision:set-snapshot-scale <number>` | command | observer | Pixels per patch of the captured view: a whole number from 1 to 128, default 32. |
| `decision:set-snapshot-orientation <string>` | command | observer | `"heading-up"` (default): later `look` calls turn the snapshot so that the turtle's heading points up. `"north-up"`: they leave it as the view shows it. |
| `decision:set-projector <string>` | command | any | The multimodal projector file (`.gguf`) for the next `select-model` with a `.gguf` path. An empty string clears it. |

Each `pick` / `probabilities` call is one request to the model. Put long text that all turtles share,
such as the rules of the world, into `decision:context`: from 400 characters on, the model reads it once
and continues from there for every turtle, which saves time (see "Limits"). `clear-all` clears the context and
the per-turtle states but keeps the loaded model, so `setup` can call `select-model` every time.
Context and turtle states belong to one model window (workspace); they are never shared between
BehaviorSpace runs.

## Prompt layout

The prompt of a turtle is these parts joined with a newline, empty parts skipped, no trailing
newline:

1. the `decision:context` text;
2. the properties line, `name value, name value.`, for example `heading 90, pcolor 55.`
   (values formatted as NetLogo prints them; read when `pick` / `probabilities` is called);
3. the `decision:describe-state` text;
4. `Answer:` (fixed).

Example, with a language model:

```
A turtle walks on a grid. Which way does it go next: left, straight or right?
heading 90, pcolor 0.
energy 10.
Answer:
```

## Snapshots

A turtle's request can carry a picture of what the turtle sees. This needs a model that takes
pictures: a `.gguf` model with its projector file (`decision:set-projector` before
`decision:select-model`), or a Hugging Face repository that holds a projector, which `llama-server`
fetches by itself.

```netlogo
to go
  decision:capture-view                 ; one render per tick
  ask sheep [
    decision:look 5                     ; this sheep's view within 5 patches
    decision:describe-state (word "You are a sheep. Energy: " round energy ".")
    set choice decision:pick ["left" "straight" "right"]
  ]
  ask sheep [ act choice ]
  tick
end
```

- **The captured view** is the whole world as the view draws it (patches, turtles with their
  shapes, colours and sizes, labels, the drawing layer), rendered at the snapshot scale. It does
  not depend on the view's patch size, on `follow` / `watch`, or on whether NetLogo runs headless.
  It stays until the next `capture-view` or `clear-all`; a `look` after `resize-world` or
  `set-snapshot-scale` needs a new capture. 3D is not supported.
- **A snapshot** is a square of `2 * ceiling radius + 1` patches per side, centred on the turtle's
  exact position and rotated so that its heading points up (352 x 352 pixels for radius 5 at scale
  32). After `decision:set-snapshot-orientation "north-up"` it is not rotated; the turtle's heading
  is then not in the picture unless its shape shows it, so put it into the state text if the model
  needs it. Pixels farther than `radius + 0.5` patches from the centre are black, which matches
  `in-radius`. Where the world wraps, the snapshot continues on the other side; where it does not,
  the outside is black. The turtle itself is at the centre. The radius can be at most half the
  smaller world dimension, rounded down.
- **The request** puts the picture before the prompt text; the text is unchanged.
  `decision:prompt` shows a first line `[snapshot <width>x<height>]` in its place.
- A snapshot stays with its turtle until the next `look`, `forget-look` or `clear-all`.
  `export-look` writes exactly the bytes that are sent.
- Errors: a `look` without a captured view; a snapshot sent to a model without a projector; a
  snapshot sent to a native decision model (not supported).

Checked headless against MLX on 60 pictures (`docs/reports/2026-12-snapshot-input-check.md`). The
GUI path renders on the event thread like NetLogo's own view export; it has not been tested yet.

## Readout rules

- Each label `L` is mapped to the token of `" " + L` (a space before the label). If that is not
  exactly one token for the loaded model, `pick` / `probabilities` fail with an error naming the label.
  There is no silent fallback to the first token.
- The probabilities are a softmax over the next-token logits of the passed labels only. Labels you do
  not pass are not considered, so you can mask options that are unavailable to a turtle.
- Labels must be non-empty, distinct strings.

These rules are for language models. Native decision models use the rules below.

## Native decision models

Some models are made for decisions: they answer questions about a state directly, with a probability for each
option. The general models in the [Decision Models window](#decision-models-window) are of this kind. `llama-server`
serves them through its `POST /v1/systemone` endpoint. After `decision:select-model`, the extension asks
`llama-server` (`GET /v1/models`) whether the model is one of these. If it is, `pick` and
`probabilities` go to that endpoint, and the NetLogo code stays the same:

```netlogo
decision:select-model "LiquidAI/d1-2B-GGUF:Q4_K_M"
```

- The `decision:context` text is the question. Without a context, the question is
  `Pick the best option.`
- The properties line and the `describe-state` text, joined with a newline, are the state. There is
  no `Answer:` line.
- The labels are the options, sent without descriptions. A label can be several words (`"turn left"`).
  The single-token rule does not apply.
- `probabilities` returns the model's probabilities in label order. `pick` breaks exact ties with
  NetLogo's random number generator, as for language models. A single label gets probability 1
  without a request.
- **Laya length check.** Laya reads the question and the options within a token budget stored in the
  model file (`max_head_tokens`), and `llama-server` would cut longer ones silently. Before each
  request, the extension counts their tokens with a safety margin. If they might not fit, `pick` and
  `probabilities` fail with an error giving the count and the limit. Each label may have at most 46
  tokens. Shorten the context or the labels if you get this error. A Laya model file without a budget
  is an error at `select-model`.
- **Laya's whole prompt** (question, options and state) must fit in 512 tokens, the batch size
  `llama-server` uses for it. A longer state is not cut. The request fails with
  `decision: llama-server /v1/systemone returned HTTP 500: ... input (N tokens) is too large to process ...`.
  An empty state is allowed.
- **Other models** have no such check. For the models of the window, the question, the options and the state must
  fit into the 4,096 tokens that the extension gives the server.
- Any model that `llama-server` reports as a decision model uses this path, but only the models of the window have been
  tested. Others may reject the request (for example a model that takes no question), or need a newer llama.cpp than the
  extension's. The error message from `llama-server` is shown with the `decision: ` prefix.

## The model argument

`decision:select-model` takes either

- a path to a `.gguf` file (relative paths are resolved against the model's folder, and a leading
  `~/` means your home folder; the file must exist), passed to `llama-server -m`; or
- a Hugging Face reference `<user>/<repo>` or `<user>/<repo>:<quant>`, passed to `llama-server -hf`.
  `llama-server` downloads the model into the Hugging Face cache (`~/.cache/huggingface/hub`, see
  "Decision Models window" for the environment variables that move it) if it
  is not there yet and reuses it afterwards.

## Decision Models window

In the NetLogo GUI, **Tools -> Decision Models** opens a window with the models that are known to work with
the extension, one card each:

| Model | By | Size | Time per decision | Good for | License |
|---|---|---|---|---|---|
| d1-2B, `LiquidAI/d1-2B-GGUF:Q4_K_M` | Liquid AI | 1.1 GB | 27 ms | the one to start with | LFM 1.0 |
| H2O Lightning 4B, `h2oai/h2o-lightning-4b-gguf:Q4_K_M` | H2O.ai | 2.7 GB | 72 ms | a second opinion: does a result depend on the model? | Apache-2.0 |
| NetLogo MicroSims Sheep, `umitaslan/NetLogo-MicroSims-Sheep-0.8B-GGUF:BF16` | Umit Aslan | 1.6 GB | 30 ms | only the sheep of `demo/micro-sims/` | CC BY-NC-SA 3.0 |

The first two are general decision models. The list holds only models whose makers publish files for llama.cpp themselves.
The times are from an M5 Max, for short descriptions. Liquid AI's license (LFM Open License 1.0) allows research and
non-commercial use, and commercial use by organizations with less than 10 million US dollars of yearly revenue; read it on
the model's page.

**Do they understand a situation?** General decision models were made for documents and tickets, not for agents, so test one before
you trust it. `tools/obvious_choices.py` asks 180 made-up questions whose answer nobody doubts, 20 of each kind:

| Right answers of 20 | By chance | d1-2B | H2O Lightning 4B |
|---|---|---|---|
| Sheep, told as a list: go to the only grass | 5 | 20 | 20 |
| ... avoid the only wolf | 15 | 20 | 2 |
| ... grass on two sides, a wolf on one | 5 | 20 | 12 |
| Sheep, told in sentences: go to the only grass | 5 | 20 | 20 |
| ... avoid the only wolf | 15 | 20 | 20 |
| ... grass on two sides, a wolf on one | 5 | 20 | 18 |
| Driving: speed up, keep the speed or brake | 7 | 20 | 13 |
| Following a rule ("people who feel ill stay home") | 10 | 20 | 20 |
| Comparing numbers ("sells above a price of 100") | 7 | 9 | 6 |

The last row is a warning: do the arithmetic in NetLogo and tell the model the result ("the price is high").

- **Download** fetches a model, with a progress bar and **Cancel** in its card. **Update** appears when
  huggingface.co has a newer version than the one on this computer.
- **Copy code** puts `decision:select-model "..."` on the clipboard, ready to paste into `setup`. To use only the
  name (in a chooser, for example), select it in the card.
- **Delete** removes a model's files from this computer, after asking in a popup (see below).
- **Also on this computer** lists the other GGUF models in the Hugging Face cache.

Choosing the menu item again reads everything anew.

- The item appears only while a model with `extensions [decision]` is open (NetLogo loads an
  extension only for models that declare it). It is in the main window's Tools menu and, when the
  Code tab is in its own window, in that window's Tools menu too. Headless runs and BehaviorSpace
  runs add no menu.
- **Also on this computer** holds what `decision:select-model "<user>/<repo>:<quant>"` would load from the cache,
  following the pinned llama.cpp release (`b11960`): only the version a repo's `refs/main` points
  to; no extra files such as `mmproj` image encoders or `imatrix` files; a model split into several
  files is one row (listed only when all parts are there). MLX, CoreML and safetensors models are
  not listed. `.gguf` files kept elsewhere (for example in `~/.netlogo-decision/models/`) are not
  listed either.
- The name in the copied code is `<user>/<repo>:<quant>`, for example `LiquidAI/d1-2B-GGUF:Q4_K_M`. When online,
  `llama-server` picks the first file in the repo's current file list whose name contains the quant
  followed by `.` or `-`. The window can only check the cached files, so it uses the name only when
  the tag is a common quant (such as `Q4_K_M`, `Q8_0`, `IQ4_XS`, `BF16`, `F32`) and no other cached
  file matches it. Otherwise (no tag, a tag that is part of the model name such as `1B`, `F16`,
  which also matches `BF16` files, or two cached files with the same tag) the row shows the file's
  path in the repo and Copy puts the file's absolute path on the clipboard, written with `/` so it
  works inside a NetLogo string. The path is always exact; the name can still pick another file if
  the repo online has several files with the same quant (for example two model variants).
- The cache folder is found the way `llama-server` finds it, from NetLogo's environment: the first
  of `LLAMA_CACHE`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME` + `/hub`, `XDG_CACHE_HOME` +
  `/huggingface/hub` that is set, else `~/.cache/huggingface/hub` (on Windows
  `%USERPROFILE%\.cache\huggingface\hub`). The window shows the folder it read.
- The menu uses internal NetLogo classes. If a NetLogo version changes them, the extension prints
  `decision: cannot add the Decision Models menu item: ...` and works without the menu.

### Downloading and deleting

The list of recommended models is part of the extension; their current files are looked up on huggingface.co when the
window opens. Without a network the cards stay, but nothing can be downloaded.

- A download goes into the Hugging Face cache, laid out as `llama-server -hf` would write it
  (`blobs/<sha256>`, a link in `snapshots/<commit>/`, `refs/main`), and is checked against the size and SHA-256 that
  Hugging Face publishes. `decision:select-model` then loads the model without downloading again, also offline.
- One download runs at a time. Cancel, an error, or opening another model (which unloads the
  extension) stops it and leaves no partial file where llama.cpp would use it; a download cut off by
  quitting NetLogo starts over next time.
- On Windows without the right to create symbolic links, the file is moved into `snapshots/`
  instead, as `llama-server` does.
- **Delete** removes the chosen model with its earlier versions; other models and other files of the same repo
  stay. Other programs that use the Hugging Face cache (Python's `huggingface_hub`, for example) lose the model
  too, so the window asks first. Content that `huggingface_hub` shares between repos goes only when nothing uses it any
  more. A model that is loaded in this NetLogo, or any model during a download, cannot be deleted.

## What the first run downloads, and where

The first `decision:select-model` can block for minutes. It downloads and unpacks `llama-server`
and then (for a Hugging Face reference) the model.

| What | Where |
|---|---|
| llama.cpp release `b11960` (macOS arm64: Metal build; other platforms: CPU builds), SHA-256 verified | `~/.netlogo-decision/llama.cpp/b11960/<asset name>/` |
| Model from a Hugging Face reference | `~/.cache/huggingface/hub/` |
| `llama-server` logs, one file per started server | `~/.netlogo-decision/logs/llama-server-<port>.log` |
| PIDs of started servers (for orphan cleanup) | `~/.netlogo-decision/servers.pids` |

Progress lines (`decision: downloading llama-server ...`, `decision: starting llama-server ...`, and
`decision: still starting llama-server (N s)...` every 15 seconds while waiting) are written to the
standard error stream and to the Command Center / console output. The first `setup` can still block
the GUI for minutes. In headless runs the console output is standard output, so these lines get
mixed into a BehaviorSpace table written with `--table -`; write the table to a file instead
(`--table results.csv`). Errors are shown as normal NetLogo runtime errors, all starting with
`decision: `, and include the tail of the server log when the server fails to start or dies.

`llama-server` runs on `127.0.0.1` on a free port with one slot (`-np 1`), a 4096-token context, no
cache of old prompts (`-cram 0`; it would replace the saved state after the context) and log verbosity 2 (`-lv 2`: warnings and errors only, so the log does not grow with every request).

## Servers and cleanup

- One server per model per Java process, shared by all workspaces in it (for example the parallel runs
  of a BehaviorSpace experiment). It stops when the last user closes the model or selects another
  model, and when NetLogo exits.
- If NetLogo crashes or is force-quit, the server can keep running until the next NetLogo start.
  Each line of `servers.pids` records the server PID, the NetLogo PID and the server's start time.
  At the next start the extension stops a recorded server only if its NetLogo process is gone, its
  PID is not also recorded for a running NetLogo, the process is a `llama-server` executable and
  its start time equals the recorded one (so a reused PID, such as your own Homebrew `llama-server`,
  is left alone). Lines in the old format (no start time) never cause a stop: they're kept while
  the NetLogo that wrote them is running and dropped after that.
- When the last workspace using a server releases it (closing the model or selecting another
  model), its `servers.pids` line is removed and its log file deleted. This also happens after a
  server died mid-run; the error message keeps the log's last 20 lines.
- To use your own `llama-server` (for example from Homebrew), call `decision:set-server-path`.

## Limits

- Only tested on an Apple Silicon Mac. Windows and Linux are untested and use CPU builds of
  llama.cpp (no CUDA/Vulkan).
- A crash or Force Quit can leave a server running until the next start of NetLogo.
- Parallel BehaviorSpace runs share one server, and it handles one request at a time (one slot), so
  parallel runs are not faster in their model calls. Results do not depend on which runs share the
  server.
- Speed: one request per `pick` / `probabilities` call, no batching. Nearly all the time goes into reading
  the prompt, so a shorter prompt or a longer shared context makes decisions faster: with 490 tokens,
  half of them context, a 0.8B model took 32 ms per decision instead of 47 on an M5 Max
  (`docs/reports/2026-12-24-shared-context-speed.md`). If parallel runs with different contexts share
  a server, they read their contexts again whenever they alternate; the results are the same. A model
  or server that cannot keep its state after the context reads the whole prompt every time.
- Each started server writes `llama-server-<port>.log` in `~/.netlogo-decision/logs/` (about 2 KB at
  startup, little afterwards). It is deleted when the last workspace releases the server, even if
  the server had died; logs of servers that failed to start, or that were left running by a
  NetLogo crash, stay until you delete them.
- The `Answer:` cue and the property-line format are fixed.
- Snapshots: one picture per request, placed before the text; no chat template is applied. With
  the GUI, snapshots are untested. A request with a picture took about 64 ms for a 0.8B model on an
  M5 Max, against about 20 ms without one.
- The extension is built for the NetLogo 7.1 API (against 7.1.0-alpha1); on 7.0 it prints a version
  warning and is untested.

## Development

Prerequisites: JDK 17 to 21 (sbt 1.10 does not run on newer JDKs), `sbt` 1.10.x. Build with the plugin
`org.nlogo:netlogo-extension-plugin:7.0.4` (resolved from Cloudsmith; see `build.sbt`), against NetLogo
7.1.0-alpha1.

```
export JAVA_HOME=/opt/homebrew/opt/openjdk@21   # or any JDK 17-21
sbt test          # unit tests, NetLogo language tests (tests.txt), shared-server test; fake server only
sbt packageZip    # builds decision-0.2.1.zip (jars, demo/, README.md, licenses)
google-java-format --dry-run --set-exit-if-changed src/main/java/decision/*.java src/test/java/*.java
```

The tests use a fake `llama-server` written in Java; they never download or start the real one. The
real end-to-end run is the demo model (see `docs/reports/2026-11-mvp-smoke.md`).

The Python in `tools/microsims/` collected the data, trained and evaluated the micro-sims model; the extension itself needs no
Python. Its tests run in a conda environment of their own:

```
conda env create -f tools/environment.yml
conda run -n decision-tools python -m pytest tools/tests -q
ruff check tools && ruff format --check tools
```

## License

The code of the extension and the tools is under the MIT license (see `LICENSE`). The demo models that build on NetLogo's models
library keep that library's license, CC BY-NC-SA 3.0 (see `demo/LICENSE.md`), and so does `tools/microsims/teacher.c`, which
follows the procedures of the library's micro-simulations. The language models on Hugging Face have the licenses listed under
"Published models". The extension uses llama.cpp (MIT), which it downloads, and minimal-json (MIT, see `LICENSE-minimal-json`).
