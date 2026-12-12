---
name: repo-search
description: Finds names, messages or paths in the repository in one call. For each term it prints where it is defined with the code, where the source uses it, and which tests mention it with the first such test.
---
Run scripts/locate.py with run_skill_script. Pass the terms as a list in args, up to six of them:
exact function, class, parameter or option names, distinctive message text, or file paths from the issue.

Example: run_skill_script(skill_name="repo-search", file_path="scripts/locate.py", args=["parse_header", "max_age", "fastapi/routing.py"])

The output is read-only information. Line numbers are those of the current files.
