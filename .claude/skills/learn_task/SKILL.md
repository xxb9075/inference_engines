---
name: learn_task
description: Prepare one learning task as a complete study package, so that the author can then learn it alone. The package is the note with its documented experiments, the code and tests, the walkthrough, the video plan, and after one review the narrated video with its slides. Use when the user names a task of the todo list or a subject to learn and asks to prepare it.
---

Prepare one learning task end to end: the note, its experiments, the code and tests, the walkthrough, and the video with its slides.

**Runs**: The skill that owns each artefact. This skill has no script of its own.
**Output**: The artefacts of one task, each in the place that its own rules name (see [reference.md](reference.md)).
**Use when**: The user gives a task to learn, from the todo list or in words, and wants all study material for it in one pass. For only one artefact, or for a change to a finished video, use the skill of that artefact (`teach`, `teach_videolize`, ...).

## Steps

1. **Load the context.** Read [reference.md](reference.md). Then read the rule files that it names for the home of the task.
2. **Scope the task.** Find the task in the todo list, or write the task line that the list needs. Fill the scope table and list what exists already. Continue without a stop, unless the task is new, its home is not clear, or it needs a measurement that the user must approve.

   | Item of the scope | Example |
   |---|---|
   | the home | one engine, one topic, or both |
   | the note and the sections to fill | a module study note, with its mechanisms |
   | the question that the task answers | one sentence |
   | the running example | one request to one model |
   | the experiments, the code, the tests | two probes, one test, one record |
   | the walkthrough and the video | the file name, the slug, the chapters |

3. **Run the experiments.** Write each probe as a script in the code directory of the home. Run the running example and save each real output. Compute each number before a document uses it. Check each code location of the running example with a run: a trace, a probe, or a breakpoint.
4. **Write the note.** Fill the planned sections with the skill that owns that kind of explanation. Write each experiment with its four facts (see "Experiments"). Draw a figure where the rules ask for one.
5. **Write the code and its tests.** Write only what a claim of the note needs, or what the task asks to implement. Format, lint, type-check and test it with the project commands.
6. **Write the walkthrough.** Its steps have the order of the note. Each step has the fields that the walkthrough rules name. Leave the fields of the author empty.
7. **Plan the video.** Do steps 1 to 5 of `teach_videolize`: the storyboard and the script, in the order of the note. Use the outputs of step 3. Do not measure a second time for the video.
8. **Check the package.** Compare the note, the walkthrough and the video plan. They must have the same numbers, names, order and code locations. Lint the prose.
9. **Review with the user, and wait.** Give the review (see "Review"). Ask one question: start the video generation?
10. **Generate the video after the user confirms.** Do steps 6 to 9 of `teach_videolize`: narrate, compose, check, read the frames, render, measure the result, make the slides. Read the input from the files of the plan. Do not change a fact. If the plan lacks a fact, stop and report it. Then write the path of the render into the walkthrough and report the result.

## Experiments

The agent runs each experiment and writes its values. The author then runs it again and confirms. So each experiment has four facts, in the note and in the review:

| Fact | Holds |
|---|---|
| Purpose | the question that the experiment answers, and the claim of the note that needs it |
| Environment | the machine and the device, the commit of the code under study, the model and its revision, the settings, the date |
| Command | the exact command, or the script with its arguments, from the root of the repository |
| Outcome | the values that the run gave, the file that holds the raw output, and what the values mean for the claim |

## Review

The review of step 9 is short and has these parts. Nothing is committed.

| Part | Holds |
|---|---|
| Files | tracked files by walkthrough step (the commit of that step), then the local files |
| Experiments | one row per experiment with its four facts |
| Not measured | each statement that is inferred, with its place |
| Video plan | the question, the chapters, the count of beats, the length |
| Open ends | a rule that the task could not follow, a measurement that waits for approval, a part that the scope left out |
| For the author | reproduce and confirm each experiment, write the predictions, correct the note, commit |

## Rules

- **Each artefact follows its own rules.** This skill adds no format. The rule file and the skill of each artefact win. When two rules conflict, stop and report the conflict.
- **One fact, one owner.** The note owns each number and each explanation. The walkthrough links to the note. The video shows the same outputs that the note cites.
- **One order.** The note, the walkthrough and the video have the same section order.
- **Truth before text.** No claim without a run or a code location. An inferred statement keeps its hedge in each artefact.
- **One capture, two readers.** A probe that gives a number of the note is tracked code. The note and the video read the same output files.
- **The agent prepares, the author learns.** Never write a prediction or an observation of the author. Never commit, push, or mark a task as done.
- **Resume, do not overwrite.** Read the working tree first. Fill only what is missing. Keep each edit of the author.
- **The subject is read-only.** Code under study is not changed. A probe wraps it from outside.
- **A gate of the user stays a gate.** A measurement, an install, or an action on a device that needs approval waits for it, also inside this skill.
- **One stop at the end.** The video generation starts only after the review and the confirmation of the user.

## Additional resources

- The task sources, the homes, the place and the rules of each artefact, the commands, and the gates of this repository: [reference.md](reference.md)
