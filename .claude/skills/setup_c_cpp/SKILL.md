---
name: setup_c_cpp
description: Scaffold a new C or C++ project with the clang toolchain (clang-format + clang-tidy), Doxygen comments, git, and the matching VS Code setup. Use when starting a fresh C/C++ project. With a compiler + build system passed, also wires the build, compile_commands.json, a starter test, and VS Code IntelliSense; without, leaves the build to the user.
allowed-tools: Bash, Read, Write, AskUserQuestion
---

Scaffold a C/C++ project with clang-format (format), clang-tidy (lint), Doxygen comments, git, and a VS Code setup that runs the same tools with the same configuration. Self-contained and project-independent: run it in any empty/new project directory. The build system is the user's call: left out by default, wired only when a compiler + build system are supplied.

**Runs**: copy `.clang-format` + `.clang-tidy` + scaffold + `.vscode/` + `git init` [+ CMake build, test, IntelliSense].
**Output**: A C/C++ project ready to commit; with build args, a working build, one passing test, and `compile_commands.json` for IntelliSense and clang-tidy.
**Use when**: Starting a new C/C++ project from scratch.

## Step 1 — Language (C vs C++)

From the argument (`c` / `cpp` / `c++`), or ask if absent. Selects which asset folder to copy.

## Step 2 — Always: clang configs + git + scaffold

Copy the two templates from this skill's `assets/<lang>/` (`c` or `cpp`) to the project root:
```bash
cp <skill-dir>/assets/<lang>/.clang-format <skill-dir>/assets/<lang>/.clang-tidy ./
```
They are LLVM-base minimal configs with `WarningsAsErrors` set (a real lint gate). Adjust the `.clang-tidy` `HeaderFilterRegex` to the project's layout, and if the first run surfaces a domain-noise/false-positive check, append `,-<check>` to `Checks` rather than dropping the gate.

Then:
- `git init` (if the directory is not already in a git repo).
- `.gitignore`: `build/` and `.cache/` (clangd). Do not ignore `.vscode/`: its settings are part of the setup.
- A minimal layout: `src/` + `include/<name>/` (C++) or `src/` + `include/` (C), a starter `main.{c,cpp}`, and one header with one function. Document the public function in the header with a Doxygen comment (`/** @brief ... @param ... @return ... */`).
- Verify: `clang-format --dry-run -Werror $(find src include -type f)` is clean.

Also copy the bundled `git-format` skill into the project (it is project-level: it pairs with the repo's commit/push/pr skills and needs the in-repo `.clang-format`, so it does **not** belong at user level):
```bash
cp -r <skill-dir>/assets/git-format ./.claude/skills/
```
It formats only the C/C++ lines a git diff changed (`git clang-format`), keeping diffs minimal. Skip it if the project has no `.claude/skills/` convention.

## Step 3 — VS Code (always)

Write `.vscode/settings.json` and `.vscode/extensions.json`. A save then gives the same result as `clang-format`, and the editor shows the same clang-tidy findings as the command line, because both read the files in the project root.
```jsonc
// .vscode/settings.json
{
	// clang-format with .clang-format on save. No format when no .clang-format is found.
	"[c]": { "editor.defaultFormatter": "ms-vscode.cpptools", "editor.formatOnSave": true },
	"[cpp]": { "editor.defaultFormatter": "ms-vscode.cpptools", "editor.formatOnSave": true },
	"C_Cpp.formatting": "clangFormat",
	"C_Cpp.clang_format_style": "file",
	"C_Cpp.clang_format_fallbackStyle": "none",
	// clang-tidy with .clang-tidy, on open and on save.
	"C_Cpp.codeAnalysis.clangTidy.enabled": true,
	// Doxygen comments (/** + Enter). No author, e-mail, or version lines in the file comment: git holds them.
	"doxdocgen.file.fileOrder": ["file", "brief"]
}
```
```json
// .vscode/extensions.json
{
	"recommendations": ["ms-vscode.cpptools", "ms-vscode.cmake-tools", "cschlosser.doxdocgen"]
}
```
Leave `ms-vscode.cmake-tools` out when the build is not CMake.

## Step 4 — Build + test + IntelliSense (only if a compiler + build system are given)

The build system is project-specific: **do not guess it**. If the argument names a compiler (`gcc`/`clang`/`arm-none-eabi-gcc`/…) and a build system (`cmake`/`make`), wire the full flow. Otherwise **stop after Step 3** and tell the user to set up their build, then re-run with those args — or gather them now via AskUserQuestion (compiler, build system, C/C++ standard, cross-target if any).

**CMake**:
1. `CMakeLists.txt`: the standard (`set(CMAKE_CXX_STANDARD 17)` / `set(CMAKE_C_STANDARD 11)`), `set(CMAKE_EXPORT_COMPILE_COMMANDS ON)`, a library target for the code under `src/` with `include/` as its public include directory, the executable on `main`, and `enable_testing()` + one test executable registered with `add_test`.
2. A starter test `tests/test_<name>.{c,cpp}` that calls the header function and returns non-zero on a wrong result. No test framework until the project asks for one.
3. Configure with the compiler and Ninja when it is installed. Pass only the compiler of the language (`project(<name> CXX)` or `project(<name> C)`):
   ```bash
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=<c++>   # C: -DCMAKE_C_COMPILER=<cc>
   ```
4. VS Code: add to `.vscode/settings.json` so that CMake Tools uses the same build directory and IntelliSense reads the flags of the real build:
   ```jsonc
   "cmake.buildDirectory": "${workspaceFolder}/build",
   "cmake.generator": "Ninja",
   "C_Cpp.default.configurationProvider": "ms-vscode.cmake-tools",
   "C_Cpp.default.compileCommands": "${workspaceFolder}/build/compile_commands.json"
   ```

**Make or another build system**: generate the database with `bear -- make` (or `compiledb make`) and write `.vscode/c_cpp_properties.json` with `compilerPath` (the real compiler), `compileCommands`, `cStandard`/`cppStandard`, and `intelliSenseMode` (`linux-gcc-x64` / `linux-clang-x64` / `linux-gcc-arm` per compiler + target). `compilerPath` makes the system headers (`<stdint.h>` → `int32_t`) resolve even before a build.

**Cross compiler**: clang-tidy uses the clang frontend, which doesn't know a cross gcc's implicit include paths. Derive them from the compiler and pass them as extra args:
```bash
tgt=$("$CC" -dumpmachine)
incs=$("$CC" -E -Wp,-v -xc /dev/null 2>&1 | sed -n '/search starts here/,/End of search/p' | grep '^ /' | sed 's/^ /--extra-arg=-isystem/')
clang-tidy -p build --extra-arg=--target=$tgt $incs <source.c>
```

## Step 5 — Verify

```bash
clang-format --dry-run -Werror $(find src include tests -type f)
cmake --build build && ctest --test-dir build --output-on-failure
clang-tidy -p build src/*.c* tests/*.c*
```
Without a build (Step 4 skipped), only the first line applies.

## Rules

- **clang only** for format/lint: `.clang-format` / `.clang-tidy` at the project root.
- **One home per setting**: style in `.clang-format`, lint rules in `.clang-tidy`, flags and targets in the build files, editor behaviour (format on save, extensions, the build directory) in `.vscode/`.
- **Doxygen** for the comments of the public API in the headers.
- **Never invent the build system**: the default leaves it to the user; wire it only when supplied.
- Self-contained: the configs come from this skill's `assets/`; do not depend on any external repo or path.
- Stop after scaffolding: do **not** commit. Report what was created and the next step.
