#!/usr/bin/env bash
# Blocks any attempt to push directly to main. GitHub branch protection enforces this
# server-side too - this is a second, local layer that fails fast before even reaching
# the network.
#
# Fails CLOSED whenever repo state can't be confidently determined (missing/invalid repo
# root, undetectable current branch), rather than silently allowing. A code review of the
# first version of this script found three real bypasses, all from trying to parse "is the
# target main?" out of the raw command string with a permissive regex: a multi-arg push
# while on main (e.g. `git push -u origin HEAD`) slipped through because only 0-or-1-token
# forms were checked; a `+main` force-push refspec wasn't recognized as targeting main; and
# cwd resolution failures were silently swallowed instead of failing closed. This version
# sidesteps most of that class of bug by blocking *every* push while checked out on main,
# unconditionally, rather than trying to determine whether a given push's argument list
# happens to target main.
set -u

CMD="${1:-}"
REPO_ROOT="${2:-}"

# Only care about git push invocations.
echo "$CMD" | grep -qE '(^|[[:space:]])git[[:space:]]+push([[:space:]]|$)' || exit 0

if [ -z "$REPO_ROOT" ] || [ ! -d "$REPO_ROOT/.git" ]; then
    echo "BLOCKED: repo root not provided or invalid for this git push - refusing rather than risking an unverified push to main." >&2
    exit 1
fi

current_branch=$(git -C "$REPO_ROOT" branch --show-current 2>/dev/null)
if [ -z "$current_branch" ]; then
    echo "BLOCKED: could not determine the current branch (detached HEAD, or an error) - refusing rather than risking an unverified push to main." >&2
    exit 1
fi

# On main: block every push unconditionally. There's no legitimate reason for this
# workflow to push anything while checked out on main - checkout a feature branch first.
# This is the deliberate design choice that avoids having to parse the command's argument
# list to guess whether it targets main (that parsing is exactly what broke last time).
if [ "$current_branch" = "main" ]; then
    echo "BLOCKED: you're on main. Every git push while on main is blocked, no exceptions - checkout a feature branch first." >&2
    exit 1
fi

# Even from a non-main branch, block any command that explicitly names main as a
# destination - covers "origin main", "HEAD:main", "+main", "somebranch:main",
# ":refs/heads/main", "+refs/heads/main", etc: "main" preceded by whitespace, ':', or '+',
# followed by whitespace/end - or refs/heads/main anywhere.
if echo "$CMD" | grep -qE '([[:space:]:+])main([[:space:]]|$)|refs/heads/main([[:space:]]|$)'; then
    echo "BLOCKED: this command explicitly targets main as the destination - forbidden regardless of your current branch." >&2
    exit 1
fi

exit 0
