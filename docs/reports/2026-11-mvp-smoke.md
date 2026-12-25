# MVP end-to-end smoke (2026-11-01)

Machine: Apple M5 Max, macOS 27.2. NetLogo 7.1.0-alpha1 headless (`netlogo-headless.sh`, JDK 21).
Extension: `decision-0.1.0.zip` (built for API 7.0). Model: `ggml-org/Qwen3.5-0.8B-Base-GGUF:BF16`,
already in the Hugging Face cache (not downloaded by this run). Demo: `demo/Decision Demo.nlogox`.

## Deviations from the brief

1. **Wrong user extensions folder for NetLogo 7.1 (corrected later).** I unzipped into
   `~/Library/Application Support/NetLogo/7.1/extensions/decision/`, the first run failed with
   `Can't find extension: decision at position 12`, and I wrongly concluded that headless does not
   scan the user folder. The folder was wrong: NetLogo 7.1.0-alpha1 uses
   `~/Library/Application Support/NetLogo/extensions/7.1/extensions/` (7.0 uses
   `.../NetLogo/7.0/extensions/`). Confirmed in the fix wave with a headless model whose code is only
   `extensions [...]` plus `crt 1`: not found without an install and with an install in
   `.../NetLogo/7.1/extensions/`, found with an install in `.../NetLogo/extensions/7.1/extensions/`.
   The `-Dnetlogo.extensions.dir=...` option used for the runs below was therefore a workaround for a
   wrong path and is not needed with the correct folder. Not checked in the GUI (see below).
2. **Version warning.** NetLogo 7.1 loads the extension and prints, twice per run on stderr (once per
   extension load/workspace): `WARNING: You are attempting to open a NetLogo extension file that was created for a different version of the NetLogo Extension API. (This NetLogo uses Extension API 7.1; the extension uses NetLogo Extension API 7.0.) NetLogo can try to load the extension, but it might not work.` Nothing failed.
3. **`smoke` experiment has 2 repetitions** (brief: one experiment of 5 ticks). With `--threads 2` and a
   single repetition only one workspace exists, so server sharing would not be exercised.
4. `~/.netlogo-decision` did not exist before the run, so there was nothing to move aside.
5. `servers.pids` keeps the line of a server that exited normally (it is dropped by the next start's
   orphan cleanup); harmless, but the file is not emptied on clean shutdown.

## Step 3: smoke run

- First run (1 thread, 1 repetition, nothing installed): stderr showed
  `decision: downloading llama-server (llama-b11960-bin-macos-arm64.tar.gz)...` then
  `decision: starting llama-server with -hf ggml-org/Qwen3.5-0.8B-Base-GGUF:BF16...`; exit 0, 13 s
  wall in total (download and unpack of llama.cpp, 40 MB unpacked, plus model load from the HF cache).
  `~/.netlogo-decision/llama.cpp/b11960/llama-b11960-bin-macos-arm64/` exists (contains `llama-b11960/llama-server`).
- Run with `--experiment smoke --threads 2` (2 repetitions): exit 0, 4 s. stderr has exactly one
  `decision: starting llama-server` line. `pgrep -fl llama-server` during the run showed exactly one
  server (`--port 54739 -np 1 -c 4096 --no-webui -hf ggml-org/Qwen3.5-0.8B-Base-GGUF:BF16`), shared by both runs. After exit,
  `pgrep` showed none.
- Table: steps 0..5 for runs 1 and 2 (12 rows), `count turtles` 10, `sum probs0` 1 in every row (printed as
  exactly `1`, so within 1e-9). Example probabilities of turtle 0 (A, B, C):

  | run | step | A | B | C |
  |---|---|---|---|---|
  | 1 | 0 | 0.5209 | 0.2612 | 0.2179 |
  | 1 | 5 | 0.5244 | 0.2642 | 0.2114 |
  | 2 | 0 | 0.5234 | 0.2637 | 0.2129 |
  | 2 | 5 | 0.5301 | 0.2573 | 0.2126 |

  The untuned base model prefers A slightly (about 0.51-0.56); as expected, no quality claim.

## Step 4: orphan cleanup (headless)

1. Started the `timing` experiment in the background; as soon as `pgrep` showed the server
   (pid 84162, port 54789), `kill -9` on the NetLogo JVM I had started (pid 84131).
2. After the kill: the JVM was gone, the server was still running with ppid 1 (orphan);
   `servers.pids` held `84162 84131`.
3. Ran the smoke command again: exit 0, 5 s; the old server pid 84162 was gone afterwards
   (`ps -p 84162` empty), the new run started its own server (pid 84221), and no
   `llama-server` from `~/.netlogo-decision` was running after the run.

I only killed the JVM I started. Final check: `pgrep -fl "\.netlogo-decision.*llama-server"` is empty.

GUI part (for you to do): see below.

## Step 5: time per pick

`timing` experiment: `setup` (includes starting the server and 2 requests), then the metric
`time-picks 100` runs 100 `describe-state` + `include-properties` + `pick` calls over the 10 turtles
with `reset-timer`/`timer`: **2042 ms for 100 picks, about 20 ms per pick** (server already warm,
Metal on an M5 Max, prompts of about 45 tokens, one request at a time).

## Log volume

`llama-server-<port>.log` size per run: 55,546 bytes for 57 requests (smoke, 1 repetition) and 108,074
bytes for 113 requests (timing). The difference gives about **938 bytes per request** (52,528 B / 56
requests), plus a fixed part for startup. About 9.4 MB per 10,000 picks. Seven server logs now exist in
`~/.netlogo-decision/logs/`; they are never deleted.

## GUI check for you (not done by me)

Needs NetLogo 7.1.0-alpha1 GUI with the extension in `~/Library/Application Support/NetLogo/extensions/7.1/extensions/decision/`
(or in the application's `extensions/` folder). Start it from a terminal to see progress lines:

1. `"/Applications/NetLogo 7.1.0-alpha1/netlogo-gui.sh"` (or open the app; then you will not see stderr).
2. Open `demo/Decision Demo.nlogox`. Expected: the version warning dialog or message; then the model loads.
   If NetLogo says it cannot find the extension, report it (that would repeat the headless finding).
3. Click `setup`, then `go` (forever button) for some ticks. Expected: turtles move; the `probabilities
   of turtle 0` monitor shows three numbers that sum to 1.
4. In a terminal: `pgrep -fl llama-server` shows exactly one server whose path is under `~/.netlogo-decision`.
5. Close the model (File > New, or close the window). Expected: no such server a second later.
6. Optional: Force Quit NetLogo while the server runs, then start NetLogo again and open the demo;
   the old server should disappear after the extension loads.

## Open

- The extension was not verified in the NetLogo GUI.

## Commands used

Run from the repository root with `JAVA_HOME=/opt/homebrew/opt/openjdk@21` exported (bash or zsh). My runs
used a wrapper script that redirected stdout and stderr to files; here they print to the terminal.

```
export JAVA_HOME=/opt/homebrew/opt/openjdk@21
cd /path/to/the/repository          # the folder that contains demo/ (I used the mvp worktree)
REPO=$PWD
nlrun() {
  "/Applications/NetLogo 7.1.0-alpha1/netlogo-headless.sh" \
    --model "$REPO/demo/Decision Demo.nlogox" --table - "$@"
}
```

(I ran with the relative `--model "demo/Decision Demo.nlogox"`; the absolute path is equivalent.)

**Install** (zip built with `sbt packageZip`):

```
mkdir -p "$HOME/Library/Application Support/NetLogo/extensions/7.1/extensions/decision"
unzip -o decision-0.1.0.zip -d "$HOME/Library/Application Support/NetLogo/extensions/7.1/extensions/decision"
```

**Failure without the override** (Deviation 1): same line without the `-D` argument,
`"/Applications/NetLogo 7.1.0-alpha1/netlogo-headless.sh" --model "demo/Decision Demo.nlogox" --experiment smoke --threads 2 --table -`,
gave `Can't find extension: decision at position 12`, exit 1.

**Download run** (smoke still had 1 repetition; exit 0, 13 s; server port 54641, log `llama-server-54641.log`, 54k):

```
nlrun --experiment smoke --threads 1
ls ~/.netlogo-decision ~/.netlogo-decision/llama.cpp/b11960 ~/.netlogo-decision/logs
cat ~/.netlogo-decision/servers.pids
```

**Run with `--threads 2`, 1 repetition** (exit 0, 4 s; port 54715; 57 requests):

```
nlrun --experiment smoke --threads 2
```

**Shared-server run** (smoke edited to 2 repetitions; exit 0, 4 s; port 54739). Start in the background and
check the servers while it runs and after it ends:

```
nlrun --experiment smoke --threads 2 > smoke.out 2> smoke.err &
sleep 1; pgrep -fl llama-server     # one line: pid 83832, --port 54739
wait
pgrep -fl llama-server              # nothing, exit status 1
```

**Timing run** (port 54760; 113 requests; table row `"1","1","2041.9999999999998"`):

```
nlrun --experiment timing --threads 1
```

**Orphan test** (the pids in the comments are from my run). The block records the matching pids before
starting, and only pids that appear afterwards are used, so stale servers, other sessions' servers and other
NetLogo JVMs are never touched. It gives up after 120 s without killing anything. Paste it as a whole (bash or zsh):

```
orphan_test() {
  local jvm_pat='org.nlogo.headless.Main.*--experiment timing'
  local srv_pat='\.netlogo-decision/llama.cpp/b11960.*llama-server'
  local before_jvm before_srv jvm srv i
  before_jvm=$(pgrep -f "$jvm_pat" | sort)
  before_srv=$(pgrep -f "$srv_pat" | sort)
  nlrun --experiment timing --threads 1 > orphan.out 2> orphan.err &
  for i in $(seq 1 2400); do          # 2400 x 0.05 s = 120 s
    jvm=$(pgrep -f "$jvm_pat" | sort | comm -13 <(printf '%s\n' "$before_jvm") - | head -1)
    srv=$(pgrep -f "$srv_pat" | sort | comm -13 <(printf '%s\n' "$before_srv") - | head -1)
    [ -n "$jvm" ] && [ -n "$srv" ] && break
    sleep 0.05
  done
  if [ -z "$jvm" ] || [ -z "$srv" ]; then
    echo "no new NetLogo JVM and llama-server within 120 s; nothing was killed (check orphan.err)"
    return 1
  fi
  echo "new JVM $jvm, new server $srv"        # mine: 84131 and 84162 (port 54789)
  kill -9 "$jvm"
  sleep 1
  ps -p "$jvm" -o pid,command           # header only: JVM gone
  ps -p "$srv" -o pid,ppid,command      # server still running, ppid 1 (orphan)
  cat ~/.netlogo-decision/servers.pids  # 84162 84131
  nlrun --experiment smoke --threads 2 > rerun.out 2> rerun.err   # exit 0, 5 s; its own server was pid 84221
  ps -p "$srv" -o pid,command           # header only: old server gone
  pgrep -fl '\.netlogo-decision.*llama-server'    # nothing
}
orphan_test
```

The killed JVM is the one that is new since the block started, and it is not the shell function's subshell (`$!`
would be that); the JVM pid comes from `pgrep` as above. If another NetLogo timing run is started at the same
moment by someone else, check the printed pids before trusting them.

**Log byte counts:**

```
ls -l ~/.netlogo-decision/logs
wc -c ~/.netlogo-decision/logs/llama-server-54715.log ~/.netlogo-decision/logs/llama-server-54760.log
```

- `llama-server-54715.log` = 55,546 B, written by the `--threads 2`, 1-repetition smoke run (57 requests).
- `llama-server-54760.log` = 108,074 B, written by the timing run (113 requests).
- Per request: (108,074 - 55,546) / (113 - 57) = 938 B. Startup part: 55,546 - 57 x 938 = 108,074 - 113 x 938 = 2,080 B, about 2 KB.
