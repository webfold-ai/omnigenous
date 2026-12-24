#!/bin/bash
# item 708 lane: the box clone of omnigenous (public; HTTPS, no agent) on the item's branch,
# then the merge of main 4de3ce62 INTO the branch (the harness refuses a force push, so a literal
# rebase cannot reach the remote branch; a merge stands the branch on main with the same conflict
# resolution a rebase would take, and pushes without force). Idempotent: a second run fetches and
# resets to the remote head before merging. Run: 01-setup.sh [<remote-branch>]
set -u
W=<lane>
R=omnigenous
URL=https://github.com/webfold-ai/omnigenous.git
BR=${1:-yokoszn/item708-experts-on-device}
export GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0
mkdir -p "$W"
cd "$W" || exit 66
if [ ! -e "$R/.git" ]; then
  git clone -q --no-checkout "$URL" "$R" || { echo "clone failed"; exit 65; }
fi
cd "$R" || exit 66
git remote set-url origin "$URL" 2>/dev/null
git fetch -q origin main "$BR" || { echo "fetch failed"; exit 65; }
git checkout -q -B "$BR" FETCH_HEAD 2>/dev/null || git checkout -q "$BR"
git reset -q --hard "origin/$BR"
git branch -f main-tmp origin/main
echo "branch head: $(git rev-parse --short HEAD) $(git log -1 --format=%s | cut -c1-90)"
echo "main:        $(git rev-parse --short origin/main) $(git log -1 --format=%s origin/main | cut -c1-90)"
echo "merge-base:  $(git merge-base HEAD origin/main | cut -c1-12)"
echo "root free: $(df -Pm / | awk 'NR==2 {print $4}') MB   shm free: $(df -Pm /dev/shm | awk 'NR==2 {print $4}') MB"
