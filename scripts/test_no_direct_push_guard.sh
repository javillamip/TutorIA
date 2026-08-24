#!/usr/bin/env bash
# Regression tests for no_direct_push_guard.sh. Run manually: bash scripts/test_no_direct_push_guard.sh
# (Not wired into `make test-unit` - this is a shell script guarding shell-invoked hooks, pytest
# isn't the natural home for it. But it must exist and be run whenever the guard changes - its
# absence the first time is exactly how 3 real bypasses shipped unnoticed in a code review.)
#
# Uses an isolated throwaway git repo in /tmp for branch-dependent cases, rather than checking
# out branches in the real working tree - no risk to actual repo state either way.
set -u

REAL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GUARD="$REAL_REPO_ROOT/scripts/no_direct_push_guard.sh"
FAIL=0

TMP_REPO=$(mktemp -d)
trap 'rm -rf "$TMP_REPO"' EXIT
git -C "$TMP_REPO" init -q -b main
git -C "$TMP_REPO" commit -q --allow-empty -m init
git -C "$TMP_REPO" checkout -q -b feature-branch

check() {
    local desc="$1" cmd="$2" branch="$3" expect="$4"
    git -C "$TMP_REPO" checkout -q "$branch" 2>/dev/null || { echo "SETUP FAILED: $desc"; FAIL=1; return; }
    "$GUARD" "$cmd" "$TMP_REPO" >/dev/null 2>&1
    actual=$?
    if { [ "$expect" = "block" ] && [ "$actual" -ne 0 ]; } || { [ "$expect" = "allow" ] && [ "$actual" -eq 0 ]; }; then
        echo "PASS: $desc"
    else
        echo "FAIL: $desc (expected $expect, branch=$branch -> exit $actual)"
        FAIL=1
    fi
}

check "explicit 'git push origin main'"                "git push origin main"             "feature-branch" block
check "'-u' flag variant"                               "git push -u origin main"          "feature-branch" block
check "refspec HEAD:main"                                "git push origin HEAD:main"       "feature-branch" block
check "delete-attempt refspec :refs/heads/main"          "git push origin :refs/heads/main" "feature-branch" block
check "force-push shorthand +main"                       "git push origin +main"           "feature-branch" block
check "multi-arg bare push while checked out on main"    "git push -u origin HEAD"          "main"           block
check "bare 'git push' while on main"                     "git push"                        "main"           block
check "feature branch push allowed"                       "git push origin feature-branch" "feature-branch" allow
check "unrelated command allowed"                          "git status"                      "feature-branch" allow

# Missing/invalid repo root must fail closed (block).
"$GUARD" "git push origin main" "" >/dev/null 2>&1
if [ $? -ne 0 ]; then echo "PASS: missing repo root fails closed"; else echo "FAIL: missing repo root did not fail closed"; FAIL=1; fi

"$GUARD" "git push origin main" "/not/a/real/path" >/dev/null 2>&1
if [ $? -ne 0 ]; then echo "PASS: invalid repo root fails closed"; else echo "FAIL: invalid repo root did not fail closed"; FAIL=1; fi

exit $FAIL
