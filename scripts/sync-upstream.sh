#!/usr/bin/env bash
set -euo pipefail

UPSTREAM_URL="${UPSTREAM_URL:-git@github.com-GT:fsgeek/khipumaq.git}"
UPSTREAM_BRANCH="${UPSTREAM_BRANCH:-main}"
TARGET_REF="${TARGET_REF:-refs/remotes/upstream/${UPSTREAM_BRANCH}}"

REPO_ROOT="$(git rev-parse --show-toplevel)"
GIT_DIR="$(git rev-parse --absolute-git-dir)"
MIRROR_DIR="${GIT_DIR}/upstream-sha1"

if [[ ! -d "${MIRROR_DIR}" ]]; then
  git clone --bare --single-branch --branch "${UPSTREAM_BRANCH}" "${UPSTREAM_URL}" "${MIRROR_DIR}"
else
  git -C "${MIRROR_DIR}" fetch origin "+refs/heads/${UPSTREAM_BRANCH}:refs/heads/${UPSTREAM_BRANCH}"
fi

git -C "${MIRROR_DIR}" fast-export \
  --signed-tags=strip \
  --refspec "refs/heads/${UPSTREAM_BRANCH}:${TARGET_REF}" \
  "refs/heads/${UPSTREAM_BRANCH}" \
| git -C "${REPO_ROOT}" fast-import --quiet

UPSTREAM_SHA256="$(git -C "${REPO_ROOT}" rev-parse --short "${TARGET_REF}")"
echo "Synced ${UPSTREAM_URL} (${UPSTREAM_BRANCH}) -> ${TARGET_REF} (${UPSTREAM_SHA256})"
echo "Next: git merge ${TARGET_REF#refs/remotes/}  (or git rebase ${TARGET_REF#refs/remotes/})"
