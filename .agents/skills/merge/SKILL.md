---
name: merge
description: >-
  Merge the requested changes in the bno project. Invoke only when the user
  has explicitly requested merging, not for review, preparation, passing checks,
  or installation of this skill.
disable-model-invocation: true
metadata:
  delta-action: land
---

# Merge changes

If working on a separate feature branch, merge the feature branch with main. If origin/main is ahead, rebase changes on the tip of origin. Resolve merge conflicts automatically when the intended result is clear; if not, ask the user for clarification before proceeding. Omit unit tests from version control unless explicitly instructed otherwise. Push main to origin.
