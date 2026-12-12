---
name: block-edit
description: Edit a file by replacing a block of code. Tolerant of small copy mistakes; refuses edits that would break Python syntax.
---

Run scripts/replace_block.py with run_skill_script. Its args are:

- path: the file, relative to the repository root
- old: the lines to replace, copied from read_file. If they are not found exactly, the block is
  matched on its first and last lines, so copy those two lines exactly.
- new: the replacement lines
- line: optional, a line number near the right place, used when old matches several places

The result starts with OK and shows the changed lines with line numbers, or starts with ERROR and
says what to do next. A Python edit that would not compile is refused and the file is unchanged.
