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

Fetch origin/main, and rebase changes on the tip of origin if necessary. Resolve merge conflicts automatically when the intended result is clear; if not, ask the user for clarification before proceeding. Omit unit tests from version control unless explicitly instructed otherwise. Push to origin.
