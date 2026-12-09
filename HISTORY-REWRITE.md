# History rewrite (2026-12-09)

Every branch and tag in this repository was rewritten on 2026-12-09.

- The author and committer of every commit, and the tagger of every annotated tag, is now
  `Mesh Quay <93757150+meshquay@users.noreply.github.com>`. Older commits carried identities left
  over from an old local git setup (bogerman1, the MacBook hostname, worker and agent names).
- `Co-authored-by` trailers, `Generated with ...` footers and `Agent: ...` lines were removed from
  commit messages.
- File contents did not change: every rewritten branch and tag points at the same tree as before.
- Every commit SHA changed. `.history-rewrite/commit-map-2026-12-09.txt` maps old SHAs to new ones
  (`old new`, one commit per line). Use it to resolve a SHA quoted in notes, docs, issues or pull
  requests from before this date. SHAs quoted inside commit messages were already translated.

## Clones made before 2026-12-09

Do not push from such a clone as it is: that brings the old history back.

- No local work: `git fetch origin --prune --tags --force`, then `git reset --hard origin/<branch>`,
  or clone again.
- Local commits: `git rebase --onto <new> <old> <branch>`, where `<old>` is the upstream commit the
  work started from and `<new>` is its entry in the commit map. Trees are identical, so the rebase
  does not conflict.

## New commits

Commit as `user.name "Mesh Quay"` / `user.email "93757150+meshquay@users.noreply.github.com"`,
with no AI attribution trailers in the message.
