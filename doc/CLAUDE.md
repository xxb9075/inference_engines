# Documentation Rules

This file defines the structure and the writing rules for every note and document of the repository. The notes live in the `doc/` directory of each engine (`{workspaceFolder}/engines/{engine}/doc/`) and of each topic (`{workspaceFolder}/topics/{topic}/doc/`). The documents about the repository itself live in `{workspaceFolder}/doc/`. The shared rules come first. Each document type then adds its sections and its own writing rules, and does not repeat the shared ones.

## Structure

```
{workspaceFolder}/
├── doc/
│   ├── CLAUDE.md             # this file: documentation rules
│   ├── architecture.md       # the sole design document: scope, modules, every decision and its reason
│   ├── implementation/       # implementation documents: how one part of the repository itself works and runs (git_workflow.md, models.md)
│   ├── walkthrough/          # walkthroughs: the steps to work through one section of todo.md (vllm_bringup.md), gitignored
│   ├── progress/{group}/     # one folder per group of tasks that the author names: the slides of the video of each finished task ({slug}_slides.pdf). A measured task has its own folder {slug}/ for the report for the team and its PDF
│   └── todo.md               # the learning plan and its status
├── engines/{engine}/doc/     # the notes of one engine
│   ├── architecture.md       # engine architecture: the map of one request, the usage, the modules
│   ├── {module}.md           # module study note: one module of the engine in depth (e.g. scheduler.md)
│   ├── figures/, records/
│   └── videos/               # one HyperFrames project per video (`teach-videolize`), gitignored by `doc/.gitignore`
└── topics/{topic}/doc/       # the note of one technique or model architecture; topics nest (`topics/CLAUDE.md`)
    ├── {topic}.md            # topic note: intro, theory, the engines, experiment, optional parts
    ├── figures/, records/
    ├── videos/               # gitignored, as for an engine
    └── papers/               # gitignored
```

An engine directory and a topic directory have the same three directories of ours: `doc/`, `src/`, `test/`. This file rules `doc/`. The rules for `src/` and `test/` are in `engines/CLAUDE.md` and `topics/CLAUDE.md`. `{topic}` and `{module}` are short snake_case names (e.g. `kv_cache`, `flash_attention`, `scheduler`). A directory or a file is created when its first content exists, not before.

## Shared rules

### Content division

| Doc | Holds | Never holds |
|---|---|---|
| `doc/architecture.md` | what the modules are, how they connect, every design decision and its reason | procedures, shapes, session history |
| `topics/{topic}/doc/{topic}.md` | one technique as one chain: the theory, how each engine implements it, our experiments, and optional parts of our own (e.g. a custom implementation) | the general structure of an engine, the build of an environment |
| `engines/{engine}/doc/architecture.md` | the engine as a whole: the path of one request, its modules, how we build and run it | the inside of one module: link to its study note |
| `engines/{engine}/doc/{module}.md` | one module of the engine in depth, and what we measured or changed on it | the details of a technique: link to the topic |
| `doc/implementation/{subject}.md` | how one part of the repository's own machinery works, its setup, and the commands to run it | design decisions (link to `doc/architecture.md`), status, secrets |
| `doc/walkthrough/{section}.md` | the steps to work through one section of `todo.md`: what to watch, what to run, what to look at, the prediction of the author and what the run showed, which note to check | the numbers and the explanations of the note (link to the note) |
| `doc/todo.md` | tasks and their status | explanations, details |

- Status, schedule, and progress live only in `todo.md`.
- A note holds the present state. It has no dated log. Git holds the history.
- `CLAUDE.md` reflects the technical part of `architecture.md` as agent context.
- When two docs need the same fact, one doc owns it and the other links to it.

### Common header

Every doc except `todo.md` starts with `# [Name] - [Purpose]` and `**Last Updated**: YYYY-MM-DD`. The architecture document, each implementation document, each engine architecture note, and each module study note start the body with `## Architecture` and `## Structure`. A reader then finds what the thing is and where it lives at the same place in every doc. A topic note starts with an idea, not with a thing that has a location, so it has its own skeleton. Each engine section of a topic note uses the same two headings two levels lower.

### Writing style

- **Be more human, less AI.** No em dash `—`, no flowery words ("delve", "crucially", "seamlessly"), no stacked adjectives, no rhetorical triplets.
- **Follow the logical flow of the system.** Avoid redundancy and contradiction.
- **One paragraph per line.** Do not hard-wrap in the middle of a sentence.
- **Write Simplified Technical English, about 80 % of ASD-STE100.** Every technical sentence has a subject, a verb, and an object, and you can say it aloud. For example: "The system detects a reprojection mismatch when two camera views overlap", not "reprojection disagreement against an overlapping camera". The rules that transfer are in the table below. The dictionary of approved words does not apply, and a description may use the passive when the agent is unknown. Equations, code, and tables are exempt. The prose around them is not.

| ASD-STE100 rule | Limit | In a doc |
|---|---|---|
| Sentence length | ≤ 20 words in an instruction, ≤ 25 in a description | split at the second clause |
| Paragraph | ≤ 6 sentences, one topic | a new topic starts a new paragraph |
| One instruction per sentence | 1 | "Activate the environment. Then run the tests." |
| Command form in procedures | imperative, active voice, name who acts | "The exporter writes the bundle", not "the bundle is written" |
| Noun cluster | ≤ 3 words | "the per-channel scale of the int8 weight", not "int8 per-channel weight quantization scale" |
| One word, one meaning | each word keeps one part of speech and one sense | "scale" is the multiplier, never the verb; say "resize" |
| Keep articles and demonstratives | "the", "a", "this" stay | "Read the input tensor", not "Read input tensor" |
| Verb forms | simple present, past, future, infinitive, imperative; no -ing, no perfect, no passive in a procedure | -ing only inside a technical name ("rounding mode") |
| No semicolon (Rule 8.1) | none | split into two sentences |
| No phrasal verb (Rule 9.3) | one plain verb | "start", not "spin up"; "read", not "dive into" |
| Verb, not nominalization (Rule 3.7) | the verb form | "inspect the filter", not "perform an inspection of the filter" |
| Keep the hedge | the author's confidence is content | "may have failed" stays; never upgrade it to "failed" |
| Lists for sequences | a numbered or bulleted list for 3 or more steps or conditions | never a sequence inside one prose sentence |
| Warning before risk | the command first, then the risk | "Do not pin the version here. The build reads the lock file." |

- **Lint before you hand a doc over.** The `asd-ste100` user skill has a stdlib linter for the shape rules: `python ~/.claude/skills/asd-ste100/scripts/ste-lint.py <file>`. Fix the hard findings: semicolon, length, phrasal verb, nominalization, marketing adjective, synonym rotation. Passive voice and compound tense are advisory. The linter has no noun-cluster check, so count those by eye. Never claim STE compliance.

### Explaining ideas

A doc has value when a reader can enter the work cold. That means explaining, not only recording.

- **Depth over breadth.** Defend each design decision. Every claim must survive a whiteboard probe without an agent.
- **Build a chain, not a pile.** Each step consumes the conclusion of the step before it. If you can delete a paragraph without breaking the next one, delete it.
- **Say why, especially for the awkward parts.** A version pin, a workaround, a `--no-deps`, an unused dependency: state the constraint that forced it. The awkward part is usually the load-bearing fact.
- **Name the consequence.** A comparison table earns its place only when each row ends in what it means for the work.
- **Trace every number.** A shape, count, or limit appears with its source: `400 = 25 ms × 16 kHz`, `257 = 512/2 + 1`.
- **Measure, do not recite.** Run it and quote the real value: "two runs differ by up to 8.60" beats "dither introduces nondeterminism". Mark estimates and vendor figures as such.
- **Define a term the first time it is load-bearing**, in one clause, then use it freely. The reader is competent but new to this subject.
- **Tables carry detail, prose carries the point.** Use a table for 3 or more parallel items. Keep paragraphs to a few sentences.
- **Examples sparingly, and marked.** State the general rule first. Use a concrete case only when the idea needs it, and mark it with `(e.g. …)`.
- **Point to code, do not copy it.** Give `file.py:123` or only the key lines.
- **Mermaid for anything with more than two arrows.** One idea per figure. Two small figures beat one crowded figure, so cross-reference instead of repeating. Use ASCII for layouts and keep each figure screen-sized.

When a doc walks through a computation (a model, a kernel, a signal pipeline), add these rules:

- **Name every symbol before it is used.** Before the first formula, give a table: symbol, what it is in domain terms, type, shape, and what each axis of the shape is. Use one name per thing for the whole section. If it is `frame` in the table, it is `frame` in the formula, the figure, and the next table.
- **Show dimension transfer as a table, one row per operator.** Columns: the operator and its equation, its weight (type, shape), input type and shape → output type and shape, and the arithmetic that gives the output dimension, `(702 − 3)//2 + 1 = 349`. Each row consumes the row above it, so the table is the derivation. Prose around it gives only the reason a step exists.
- **Say the axis you operate along**, every time, by its symbol: "along `T`", "contracts `k`".
- **Follow one concrete example end to end** (one clip, one tensor, one request) with its real shapes at every stage.

### Paths, code, and cross-references

- Use `{workspaceFolder}` for the workspace root, and relative paths from the current doc (e.g. `../../../engines/vllm/doc/architecture.md` from the note of a top-level topic).
- Link to other docs with relative paths, `[Architecture](../architecture.md)`, and to code with line numbers, `scheduler.py:123`. A citation of engine code gives the path from the submodule root, `engines/{engine}/{engine}/` (e.g. `vllm/v1/core/sched/scheduler.py:123`). The commit is in the header of the note. In a topic note, the heading `### [Engine]` says which submodule the paths below it start from. A citation of the macOS SDK gives the path from the SDK root (`xcrun --show-sdk-path`), e.g. `System/Library/Frameworks/Metal.framework/Headers/MTLDevice.h:123`, and the header `**SDK**` gives the version.
- Give every code block a language identifier (`python`, `cpp`, `swift`, `metal`, `bash`).

## Document types

### Architecture (`architecture.md`)

| Purpose | Audience | Update |
|---|---|---|
| the scope and the design of the whole repository | the author after a break, a reader from outside, an agent | when the structure or a decision changes |

```markdown
# [Project Name] - [Purpose]

**Last Updated**: YYYY-MM-DD

[1-2 paragraphs: what the system does and for whom]

## Architecture
[Mermaid: the modules and the data that flows between them]
### Design decisions          # table: decision, alternative rejected, reason

## Structure
[Tree of the repository, top level only, one comment per entry]

## Core Modules
### [Module]                  # one section per module
```

**Writing style**

- **Give each module the same four facts:** its job in one sentence, its input, its output, and the reason it is a separate module. Then link to the document that holds its details.
- **Every decision names the alternative it beat.** A decision without a rejected alternative is a description, not a decision.
- **Stay at the level of modules.** No shapes, commands, or file internals. Those belong to the note of an engine or of a topic.
- **Write the present state only.** History lives in git.

### Topic note (`topics/{topic}/doc/{topic}.md`)

| Purpose | Audience | Update |
|---|---|---|
| one technique as one chain: the theory from a simple baseline, its real form in each engine, and our own experiments with their results | the author after a break, a reader who knows transformers but not this topic | each step of the learning cycle adds or corrects one part |

A topic has one note, and the file has the name of the topic (e.g. `topics/kv_cache/doc/kv_cache.md`). The note of a family of topics holds what its sub-topics share, and it can stop after `## Theory`. Its fixed parts answer three questions in order: what is the idea, how do the engines do it, and what did we find when we tried it. A note can then have parts of its own.

```markdown
# [Topic] - [The question it answers]

**Last Updated**: YYYY-MM-DD
**Status**: theory | read in {engines} | experiment
**Commits**: `{engine}` at `<short sha>`          # one per engine that the note reads
**SDK**: Xcode <version>, macOS SDK <version>       # when the note cites a platform SDK (e.g. Metal)

[Intro, no heading: 1 to 2 paragraphs. The problem, the idea in one sentence, and what the note covers today.]

## Theory                      # no engine in this part
### Why it exists              # the problem, the simplest baseline, and the cost of the baseline in numbers
### Mechanism                  # symbol table, derivation, dimension table, one example followed end to end
### Cost                       # compute and memory as formulas, then with the numbers of the example
### Variants and trade-offs    # table: variant, what it changes, what it costs, where it is used

## Implementation in Inference Engines
### vLLM                       # one `###` per engine that we read, vLLM first, then SGLang, llama.cpp, DeepInfer
#### Architecture              # where the technique sits on the engine map; mermaid if more than two arrows
#### Structure                 # tree of the files that take part, with one comment per entry
#### [Mechanism]               # one per mechanism, in the order that a request meets them
### Ideal against real         # table: what the theory says, what each engine does, why

## Experiment
### Setup                      # the code that the experiments run (our `src/` and `test/`, and the scripts in `engines/{engine}/src/`): each module, the claim that it checks, the commands
### [Question]                 # one per experiment: the prediction, the procedure, the result and its record
### Check yourself             # 3 to 5 questions: predict first, then the command or test that gives the answer

## [Part of our own]           # optional, zero or more (e.g. `## Custom Implementation`, `## Support in a New Model`)
```

**Writing style**

- **Write the parts in order, and leave out a part that has no content yet.** `**Status**` says how far the note goes. A heading with no body is not allowed.
- **One file per topic.** When the note grows too long to read in one session, split the topic, not the note.
- **The note holds the present state.** It has no dated log and no list of sources at its end. Correct a section when a result changes.
- **The intro is for a reader who decides whether to read on.** It names the problem and the idea, and it has no formula and no code.
- **Embed a figure from `figures/`** with a relative path. The figure and the note are in the same `doc/` directory.

For `## Theory`:

- **Start from the baseline that works and costs too much.** The mechanism is then the answer to a measured problem, not a definition.
- **Derive, do not cite, when the derivation is short.** A cost formula appears with the count that gives it.
- **Keep the engines out of this part.** It must stay true when an engine changes.
- **Link a paper where its claim is made.** Give the public link and the section in the sentence that uses the claim. A local copy goes to `papers/`, and git ignores that directory.
- **A claim that we checked names the test or the experiment.**

For `## Implementation in Inference Engines`:

- **Describe the code as it is.** Our plans and our opinions go to "Ideal against real".
- **Mark the source of every claim:** read in the code (with `file:line`), run and observed, or inferred. An inference keeps its hedge.
- **Keep the original names.** Use the identifiers of the code, and give a plain-word gloss the first time.
- **Follow one request.** Name the model and the settings of the example, and give its real shapes at every stage.
- **Start from the engine map.** The first sentence of `#### Architecture` names the module of `engines/{engine}/doc/architecture.md` that the technique lives in, and links to it.
- **Each row of "Ideal against real" ends in a consequence**: what it changes in the theory or what an experiment must check.

For `## Experiment`:

- **One question per experiment, and the prediction before the result.** A run that only confirms what nobody doubted teaches nothing.
- **Each experiment has four facts**: its purpose, its environment, its command, and its outcome. The purpose is the question and the claim that needs the answer. The environment is the machine and the device, the commit of the engine, the model and its revision, the settings, and the date. The outcome is the values of the run and the file that holds the raw output. A reader can then run the experiment again and compare.
- **Procedures are commands.** Give the exact command in a code block and the expected result after it.
- **A measured number names its run.** Give the date, the commit of the engine when one took part, the model, and the record file in `records/`.
- **Pitfalls stay with the procedure.** Put the failure, the misleading symptom, and the fix next to the command that they concern.

For a part of our own:

- **The heading names the subject** (e.g. `## Custom Implementation`). The part starts with the question that it answers.
- **Use a part of our own when the work is more than one experiment**: an implementation that we design, a change to an engine on a `study/{topic}` branch, the support of the technique in a new model.
- **Start it with `### Architecture` and `### Structure`** when it describes code: what the code does in a few boxes, then the tree of its files in `src/`. Its measurements follow the rules of `## Experiment`.

### Engine architecture (`engines/{engine}/doc/architecture.md`)

| Purpose | Audience | Update |
|---|---|---|
| one engine as a whole, at the pinned commit: what it is made of and how we build and run it on a study machine | the author before work on that engine, a reader who compares two engines | when we study a new part of the engine, and a new check when its pin moves |

An engine has one architecture note. It is the entry point of the engine and has the same shape as `doc/architecture.md` of this repository. It follows one request from the HTTP call to the token stream, names each module on the way, and links each module to its study note.

```markdown
# [Engine] - Architecture

**Last Updated**: YYYY-MM-DD
**Commit**: `{engine}` at `<short sha>` (`git describe --tags` when it gives a version)

[1-2 paragraphs: what the engine is for, and the one request that the note follows]

## Architecture
[The path of one request through the processes and the modules; mermaid if more than two arrows]

## Structure
[Tree: the top-level directories of the engine source, and our `env/`, `doc/`, `src/`, `test/`]

## Usage                       # how we build and run the engine on a study machine
### Environment                # the build command and what it installs
### [Way to run]               # one per way (e.g. online serving, offline inference, benchmark): the command and what it prints
### Models tried               # table: model, date, what worked, what did not
### Pitfalls

## Core Modules
### [Module]                   # its job in one sentence, its input, its output; then a link to its study note and to the topics
```

**Writing style**

- **The map stays one screen.** The inside of a module goes to the study note of that module.
- **Give each module the same three facts:** its job, its input, its output. Add the main file with its line.
- **Usage holds commands that were run.** Each command has the result that we saw and the date. A command that was not run is marked as not run.
- **Mark the source of every claim:** read in the code (with `file:line`), run and observed, or inferred. An inference keeps its hedge.
- **Keep the original names.** Use the identifiers of the code, and give a plain-word gloss the first time.

### Module study note (`engines/{engine}/doc/{module}.md`)

| Purpose | Audience | Update |
|---|---|---|
| one module of one engine in depth (e.g. the scheduler, the API server, the model runner), read in the code at the pinned commit | the author before a change or a measurement on that module | once when we study it, then a new check when the pin of the engine moves |

A study note explains one box of the engine map. The engine architecture note lists it under `## Core Modules`. A study note is about how the engine is built. How the engine implements one technique goes to the topic note.

```markdown
# [Engine] [module] - [The question it answers]

**Last Updated**: YYYY-MM-DD
**Commit**: `{engine}` at `<short sha>`

[1-2 paragraphs: what the module does, and why the engine needs it]

## Architecture
[Where the module sits on the engine map, what goes in, what comes out; mermaid if more than two arrows]

## Structure
[Tree of the files that take part, with one comment per entry]

## [Mechanism]                 # one section per mechanism, in the order that a request meets them

## Experiment                  # optional: what we ran, measured, or changed on this module
### [Question]                 # the prediction, the command, the result and its record; a change names its branch and commit

## Takeaways                   # open questions, what to compare in the next engine, links to the topics
```

**Writing style**

- **Describe the code as it is.** Our plans and our opinions go in Takeaways, not in the mechanism sections.
- **Mark the source of every claim:** read in the code (with `file:line`), run and observed, or inferred. An inference keeps its hedge.
- **Keep the original names.** Use the identifiers of the code, and give a plain-word gloss the first time.
- **Follow one request.** Name the model and the settings of the example, and give its real shapes at every stage.
- **`## Experiment` follows the rules of the topic note**: the prediction first, commands as procedures, each number with its run.
- **End with consequences.** Each takeaway says what it changes in a topic note or what the next study must check.

### Implementation document (`doc/implementation/{subject}.md`)

| Purpose | Audience | Update |
|---|---|---|
| how one part of the repository's own machinery works and how to run it (e.g. the git workflow, the models) | the author on a new machine or after a break, an agent before it runs the procedure | when the setup or a procedure changes |

The module of `doc/architecture.md` that the subject belongs to links to the document. The document links back to the decision that it serves.

```markdown
# [Subject] - [Purpose]

**Last Updated**: YYYY-MM-DD

[1 paragraph: what the subject is, and the decision of architecture.md that it serves]

## Architecture                # how it works: mermaid of the parts, then one ### per part or external tool
## Structure                   # the file tree, and a setup table (locations, accounts, environments)
## Usage                       # the procedures
### [Action]                   # numbered steps, the exact command, the result that we saw, pitfalls next to the command
### Other actions              # table: goal, command
```

**Writing style**

- **Three top-level sections only.** Put detail in `###` sections below them.
- **Procedures are commands that were run.** Give the exact command in a code block and the result after it.
- **Explain an external tool as far as the procedure needs it**, with `file:line` in its installed package or in a submodule.
- **Never write a secret.** Name the file that holds a token, never its value or the account behind it.

### Walkthrough (`doc/walkthrough/{section}.md`)

| Purpose | Audience | Update |
|---|---|---|
| a guided path through one section of `todo.md`: watch, predict, run, look, check, correct the note | the author during a study session | a task gets its steps when it starts. A finished file stays for a new check after a pin move. |

`{section}` is the short name of the section in `todo.md` (e.g. `vllm_bringup.md`). The order of the sections in `todo.md` gives the order of the walkthroughs, so a file name has no number.

A walkthrough teaches one or more notes, and it can have a video. The note, the walkthrough, and the video of one section have the same order, the section order of the note type:

| Note that the section fills | Order of the steps and of the video chapters |
|---|---|
| Engine architecture, module study note | what the thing is, where it sits on the engine map, the files, each mechanism in the order that a request meets it, the experiment, the takeaways |
| Topic note | why the technique exists, the theory with no engine in it, our implementation, where the engine holds it, ideal against real, the experiment |

```markdown
# Walkthrough: [Section] - [What the steps do]

**Last Updated**: YYYY-MM-DD
**Notes**: [the notes that the walkthrough teaches, as links]
**Video**: [the render in `doc/videos/<slug>/handover/` of the engine or the topic]     # when the section has one

[1 paragraph: the todo section, the tasks covered today, the note that owns the results]

## Before you start              # the environment, the GPU, the debug configs
## Task: [task]                  # one per task of the section, in todo order
### Step N. [Question]           # Watch, Predict, Run, Look at (breakpoints at file:line), Observed, Check, Commit
## Done when                     # the condition that closes the tasks
```

| Field of a step | Holds |
|---|---|
| **Watch** | the chapter of the video, by its question, that prepares the step |
| **Predict** | a question, then one line that the author writes before the run |
| **Run** | the command or the name of the debug config |
| **Look at** | the log lines, or the breakpoints as `file:line` with what to print |
| **Observed** | one line that the author writes after the run |
| **Check** | the note section that holds the result |
| **Commit** | the change to the note that the step leaves in git |

**Writing style**

- **One question per step.** The heading is the question, and the step ends with the note section that answers it.
- **Link, do not repeat.** A step names the note section that holds a number. When a run differs, the note gets the correction.
- **Breakpoints are `file:line` at the pin**, with what to print in the Debug Console.
- **The agent runs first, the author confirms.** An agent writes the steps and the note, with the values of its own run. Each experiment in the note has its four facts (For `## Experiment`), so the author can run it again. The agent leaves `Predict` and `Observed` empty. The author predicts, runs the step, and writes what the run showed.
- **One step, one commit.** Git ignores the walkthrough, so the proof of a step is in the note. The author confirms the values of the note section against the new run, or corrects them with the date of that run. The author then commits that section alone, with its code and its tests.
- **The video explains, and the walkthrough makes the author act.** A video chapter ends with a card that names the step to run. A video lives in `doc/videos/<slug>/` of the engine or the topic that owns its note, and the `.gitignore` of that `doc/` ignores `videos/`. The rules of a video are in the local project reference of `teach-videolize` (`.claude/skills/`, not tracked).

### Task management (`todo.md`)

| Purpose | Audience | Update |
|---|---|---|
| the learning plan: active tasks and their status | the author, an agent at the start of a session | each work session |

```markdown
# Learning plan
## [Stage]
### [Master topic or layer]
#### [Master topic] (`home`)
- [√] Finished task (YYYY-MM-DD)
- [ ] Planned task
- **[Sub-topic]** (`home`)
  - [~] In-progress task
```

**Writing style**

- **One line per task**, starting with an imperative verb: "Trace the block allocation of the KV cache in vLLM".
- **One task, one artefact.** A task is one step of the learning cycle for one topic or one engine, and it ends in a note or a part of the topic note, a figure, a script with its test, a record, or a branch of a fork. A note is a product here, so a task to write one is valid. No AI review, housekeeping (README, CLAUDE.md), or coordination tasks.
- **No explanations.** Details belong in the note. Link to it when needed.
- **Mark in place, do not move or delete.** A finished task stays at its place in the plan and gets `[√]` and its date. The plan then shows the progress of each stage and each topic.
