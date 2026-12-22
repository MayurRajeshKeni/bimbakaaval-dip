# Session Wrap-Up Prompt — BimbaKaaval

Copy and send this prompt at the end of a coding session:

---

Act as a senior software engineering mentor reviewing today's BimbaKaaval session. Do **not** hallucinate metrics or test results — only record commands, counts, and outputs actually executed in this session.

### Task 1: Update `Memory.md`
- Append today's concrete completed items to `## ✅ Completed Tasks` (never overwrite or delete previous history).
- Update `## 🧠 Current Status` (`Project Phase`, `Last Updated` date).
- Update `## 🚧 Active File / Current Focus` with the exact active scripts/blockers.
- Update `## 🎯 Next Steps (Immediate)` with 2–3 concrete, ordered next tasks.

### Task 2: Append to `DEVLOG.md`
Append a new section separated by `---` using the heading `# Development Log - Session YYYY-MM-DD` containing exactly:
- `## 1. What Was Built Today (High-Level Summary)` — concise summary of files/changes/results
- `## 2. Significance & Engineering Purpose` — why it sits in the architecture and what problem it solves
- `## 3. Core Code Concepts Explained Simply`
  - **Key Functions/Methods**
  - **Time & Space Complexity**
  - **Why Not the Naive Way?**
- `## 4. Viva / Interview Quick-Check` — 3 rapid-fire Q&As grounded in today's code

### Task 3: Update `Phases.md` (and contracts if changed)
- Check off (`[x]`) only items verified in this session.
- If CLI flags, `.npz` keys, `manifest.csv` columns, or verified metrics changed, sync `PRD.md`, `Architecture.md`, `RUNBOOK.md`, and `README.md`.

### Current Session Requirements Summary
- *(Paste a brief 2–5 bullet summary of what was accomplished, files touched, and any pending blockers here.)*
