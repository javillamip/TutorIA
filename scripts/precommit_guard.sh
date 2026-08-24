#!/usr/bin/env bash
# Guards against the exact mistake class found during this repo's adversarial security
# review: something that should be encrypted (per .gitattributes) about to be committed
# as plaintext, or a secret/db file staged despite .gitignore. Checked at the staged-blob
# level (git cat-file -p :<file>), not the working tree, so it reflects what's actually
# about to enter history.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1

fail=0

# 1. Anything staged whose path matches a git-crypt pattern in .gitattributes must have
#    a staged blob starting with the GITCRYPT magic header.
staged_files=$(git diff --cached --name-only --diff-filter=ACM)
for f in $staged_files; do
    attr=$(git check-attr filter -- "$f" | awk -F': ' '{print $3}')
    if [ "$attr" = "git-crypt" ]; then
        header=$(git cat-file -p ":$f" 2>/dev/null | head -c 10 | xxd -p 2>/dev/null)
        if [ "${header:0:20}" != "00474954435259505400" ]; then
            echo "BLOCKED: '$f' is supposed to be git-crypt encrypted (per .gitattributes) but the staged content is plaintext." >&2
            fail=1
        fi
    fi
done

# 2. Never allow .env or *.db files to be staged, regardless of .gitignore state.
for f in $staged_files; do
    case "$f" in
        *.env|.env|*/.env)
            echo "BLOCKED: '$f' looks like a secrets file and must never be committed." >&2
            fail=1
            ;;
        *.db)
            echo "BLOCKED: '$f' is a database file and must never be committed." >&2
            fail=1
            ;;
    esac
done

exit $fail
