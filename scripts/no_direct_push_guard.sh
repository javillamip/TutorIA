#!/usr/bin/env bash
# Blocks any attempt to push directly to main. GitHub branch protection enforces this
# server-side too (enforce_admins:true, required PR, required status checks) - this is a
# second, local layer that fails fast before even reaching the network.
set -u

CMD="${1:-}"

# Explicit "git push ... main" as a plain branch arg, or as a refspec target
# (HEAD:main, foo:main, :refs/heads/main, foo:refs/heads/main).
if echo "$CMD" | grep -qE '^git[[:space:]]+push([[:space:]]|$)' \
   && echo "$CMD" | grep -qE '([[:space:]]|:)main([[:space:]]|$)|:refs/heads/main([[:space:]]|$)'; then
    echo "BLOCKED: direct push to main is forbidden. Branch, PR, CI, review, then merge only after explicit user approval." >&2
    exit 1
fi

# Bare "git push" / "git push origin" while checked out on main (relies on the current
# branch's upstream, which for main is main).
if echo "$CMD" | grep -qE '(^|[[:space:]])git[[:space:]]+push([[:space:]]+[^[:space:]]+)?[[:space:]]*$'; then
    current_branch=$(git -C "$(git rev-parse --show-toplevel 2>/dev/null || echo .)" branch --show-current 2>/dev/null)
    if [ "$current_branch" = "main" ]; then
        echo "BLOCKED: you're on main and this would push directly to it. Branch, PR, CI, review, then merge only after explicit user approval." >&2
        exit 1
    fi
fi

exit 0
